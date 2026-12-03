# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Triton versions of aiter's MiniMax-M3.1 TP1 norm kernels (``aiter.ops.
m3_tp1_prefill``'s ``norm_mx`` and ``mx8_quant``), with the same signatures and
the same bits.

``mx8_quant``: ``fp8_groups`` (``quantize_fp8``'s group math, the same MXFP8
rule) over 32-element groups of the flattened tensor; the codes go row-major or
into the ``shuffle_scale_w4`` layout. Pad rows of a w4 scale buffer stay
unwritten, as aiter's kernel leaves them.

``norm_mx``: one program a row, the row in [chunk groups, 32] chunks that
divide it (no masked lanes; a row no chunk divides is one masked chunk), every
load issued first. Pass 1 makes each chunk's input: RED4 sums the four route
rows in fp32 as ``0 + X0 + X1 + X2 + X3``, ADD3 makes ``bf16(x + x + s_add)``
(the doubling as an add, so nothing contracts into an FMA), both with aiter's
fp32 denormal flush; then the residual add in fp32 (``res_out`` its bf16) and
the sum of squares in the order of aiter's 512 threads of 16 elements: each
16-element run by ``v_mul`` then ``v_fmac`` from its first element, the runs by
the balanced tree in index order (aiter's DPP wave reduction, then its 8 waves),
the threads past the row adding zero. The scale is ``rsqrt(sum * rcp(n) +
eps)`` by ``v_rcp`` / ``v_fma`` / ``v_rsq``, as -ffast-math compiles aiter's
``rsqrtf(sum / n + eps)``. Pass 2 applies the Gemma RMSNorm and the MXFP8 /
MXFP4 epilogues on the bf16 norm output, chunk by chunk, a 32-group on adjacent
lanes. The chunk and warps come from a static per-m table.
"""

import torch
import triton
import triton.language as tl

from atom.model_ops.blockscale_kernels.quantization import (
    AMAX_FLOOR,
    FP8_MAX,
    FP8_TL_DTYPE,
    ceil_pow2_code,
    fp4_pack,
    fp8_groups,
    pow2_reciprocal,
)

__all__ = [
    "NORM_FOLD_H",
    "NORM_FOLD_MX8",
    "NORM_INPUT_MX8",
    "NORM_POST_BF16_MX8",
    "NORM_POST_BF16_MX8_MX4",
    "NORM_RED4_FOLD_H",
    "NORM_RED4_FOLD_MX8",
    "mx8_quant",
    "norm_mx",
]

_ADD3, _OUT_BF16, _MX8, _MX4, _RED4, _HOUT = 1, 2, 4, 8, 16, 32
NORM_INPUT_MX8 = _MX8
NORM_FOLD_MX8 = _ADD3 | _MX8
NORM_RED4_FOLD_MX8 = _RED4 | _ADD3 | _MX8
NORM_POST_BF16_MX8 = _OUT_BF16 | _MX8
NORM_POST_BF16_MX8_MX4 = _OUT_BF16 | _MX8 | _MX4
NORM_FOLD_H = _ADD3 | _HOUT
NORM_RED4_FOLD_H = _RED4 | _ADD3 | _HOUT
_FLAGS = frozenset(
    (
        NORM_INPUT_MX8,
        NORM_FOLD_MX8,
        NORM_RED4_FOLD_MX8,
        NORM_POST_BF16_MX8,
        NORM_POST_BF16_MX8_MX4,
        NORM_FOLD_H,
        NORM_RED4_FOLD_H,
    )
)

# tuned on MI355X (gfx950)
_MX8_BLOCK_G, _MX8_WARPS = 64, 2
# norm_mx launch per flag set: (largest m, groups a chunk, warps), the first
# entry whose m bound holds; swept on MI355X at n = 6144 (64-group chunks won
# at every m, so more warps leave a thread too few elements a chunk)
_M_ANY = 1 << 62
_NORM_CFG = {
    NORM_INPUT_MX8: ((_M_ANY, 64, 4),),
    NORM_FOLD_MX8: ((256, 64, 4), (2048, 64, 8), (_M_ANY, 64, 4)),
    NORM_RED4_FOLD_MX8: ((256, 64, 4), (_M_ANY, 64, 8)),
    NORM_POST_BF16_MX8: ((_M_ANY, 64, 4),),
    NORM_POST_BF16_MX8_MX4: ((_M_ANY, 64, 4),),
    NORM_FOLD_H: ((512, 64, 16), (2048, 64, 8), (_M_ANY, 64, 16)),
    NORM_RED4_FOLD_H: ((_M_ANY, 64, 16),),
}


@triton.jit
def _ftz(v):
    """aiter's fp32 denormal flush: a denormal becomes a zero of its sign."""
    return tl.where(tl.abs(v) < 2.0**-126, v * 0.0, v)


@triton.jit
def _w4_index(row, g, groups_per_row):
    """shuffle_scale_w4: 256-byte block (row / 32, group / 8), word (g % 4) * 16
    + row % 16, byte (g / 4) * 2 + row % 32 / 16."""
    rr = row % 32
    gg = g % 8
    block = (row // 32) * (groups_per_row // 8) + g // 8
    return block * 256 + ((gg % 4) * 16 + rr % 16) * 4 + (gg // 4) * 2 + rr // 16


@triton.jit
def _mx8_quant_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    n_groups,
    groups_per_row,
    W4: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    gid = tl.program_id(0).to(tl.int64) * BLOCK_G + tl.arange(0, BLOCK_G)
    gmask = gid < n_groups
    offs = gid[:, None] * 32 + tl.arange(0, 32)[None, :]
    x = tl.load(x_ptr + offs, gmask[:, None], other=0.0).to(tl.float32)
    q, code, _scale = fp8_groups(x)
    tl.store(q_ptr + offs, q, gmask[:, None])
    if W4:
        row = gid // groups_per_row
        si = _w4_index(row, gid - row * groups_per_row, groups_per_row)
    else:
        si = gid
    tl.store(s_ptr + si, code.to(tl.uint8), gmask)


@triton.jit
def _load(ptr, mask, EVEN: tl.constexpr):
    if EVEN:
        return tl.load(ptr)
    else:
        return tl.load(ptr, mask, other=0.0)


@triton.jit
def _store(ptr, v, mask, EVEN: tl.constexpr):
    if EVEN:
        tl.store(ptr, v)
    else:
        tl.store(ptr, v, mask)


@triton.jit
def _store_groups(ptr, v, gmask):
    """A [groups] value per group, stored from the chunk's [groups, 32] layout
    by the lane holding the group's element 0. With one element a thread that
    is the chunk's own layout; with more, Triton's coalescing still narrows the
    byte store and moves the value through LDS."""
    j = tl.arange(0, 32)[None, :]
    tl.store(ptr[:, None] + j, v[:, None], gmask[:, None] & (j == 0))


@triton.jit
def _sq_partials(f):
    """[groups, 32] -> [groups * 2]: each 16-element run's sum of squares in
    aiter's per-thread order (16 elements a thread, ``v_mul`` then ``v_fmac``
    from element 0 up)."""
    v: tl.constexpr = f.shape[0] * 2
    parts = (tl.reshape(f, [v, 2, 2, 2, 2]),)
    # split the 16 off bit by bit (lowest first): part k holds element
    # bitreverse4(k)
    for lvl in tl.static_range(4):
        nxt = ()
        for i in tl.static_range(1 << lvl):
            lo, hi = tl.split(parts[i])
            nxt = nxt + (lo, hi)
        parts = nxt
    acc = parts[0] * parts[0]
    for e in tl.static_range(1, 16):
        x = parts[((e & 1) << 3) | ((e & 2) << 1) | ((e & 4) >> 1) | ((e & 8) >> 3)]
        acc = tl.fma(x, x, acc)
    return acc


@triton.jit
def _tree_sum(p):
    """Sum of a [2^k] vector as the balanced tree in index order (pairs
    (2i, 2i + 1) first): aiter's DPP wave reduction and cross-wave combine."""
    for lvl in tl.static_range(p.shape[0].bit_length() - 1):
        lo, hi = tl.split(tl.reshape(p, [p.shape[0] // 2, 2]))
        p = lo + hi
    return tl.sum(p, 0)


@triton.jit
def _rcp(x):
    return tl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1", "=v,v", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _rsq(x):
    return tl.inline_asm_elementwise(
        "v_rsq_f32 $0, $1", "=v,v", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _norm_mx_kernel(
    x_ptr,
    s_add_ptr,
    res_ptr,
    w_ptr,
    res_out_ptr,
    out_ptr,
    q8_ptr,
    s8_ptr,
    q4_ptr,
    s4_ptr,
    eps,
    n,
    ADD3: tl.constexpr,
    OUT_BF16: tl.constexpr,
    MX8: tl.constexpr,
    MX4: tl.constexpr,
    RED4: tl.constexpr,
    HOUT: tl.constexpr,
    S8_W4: tl.constexpr,
    CHUNK_G: tl.constexpr,
    NCH: tl.constexpr,
    EVEN: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    gi = tl.arange(0, CHUNK_G)
    groups = n // 32
    # a chunk is [CHUNK_G, 32]: a group's 32 elements on adjacent lanes of one
    # warp, so its amax, quant and pack stay in registers and shuffles
    cols0 = gi[:, None] * 32 + tl.arange(0, 32)[None, :]
    base = row * n
    # every load first: a store between them would keep the next chunk's
    # loads behind it (the pointers may alias), a memory latency a chunk
    xs = ()
    ss = ()
    rs = ()
    ws = ()
    for c in tl.static_range(NCH):
        mask = (c * CHUNK_G + gi < groups)[:, None]
        cols = c * CHUNK_G * 32 + cols0
        if RED4:
            xr = x_ptr + base * 4 + cols
            for k in tl.static_range(4):
                xs = xs + (_load(xr + k * n, mask, EVEN),)
        else:
            xs = xs + (_load(x_ptr + base + cols, mask, EVEN),)
        if ADD3:
            ss = ss + (_load(s_add_ptr + base + cols, mask, EVEN),)
        if not HOUT:
            rs = rs + (_load(res_ptr + base + cols, mask, EVEN),)
            ws = ws + (_load(w_ptr + cols, mask, EVEN),)
    fs = ()
    sums = ()
    # pass 1, chunk by chunk: RED4 / fold, residual, res_out, sum of squares
    for c in tl.static_range(NCH):
        mask = (c * CHUNK_G + gi < groups)[:, None]
        cols = c * CHUNK_G * 32 + cols0
        if RED4:
            # moe_reduction's order, 0 + X0 first (a -0 route value sums to +0)
            acc = _ftz(0.0 + _ftz(xs[4 * c].to(tl.float32)))
            for k in tl.static_range(1, 4):
                acc = _ftz(acc + _ftz(xs[4 * c + k].to(tl.float32)))
            h = acc.to(tl.bfloat16).to(tl.float32)
        else:
            h = xs[c].to(tl.float32)
        if ADD3:
            h = _ftz(h)
            h = _ftz(_ftz(h + h) + _ftz(ss[c].to(tl.float32)))
            h = h.to(tl.bfloat16).to(tl.float32)
        if HOUT:
            _store(out_ptr + base + cols, h.to(tl.bfloat16), mask, EVEN)
        else:
            f = h + rs[c].to(tl.float32)
            _store(res_out_ptr + base + cols, f.to(tl.bfloat16), mask, EVEN)
            fs = fs + (f,)
            sums = sums + (_tree_sum(_sq_partials(f)),)
    if not HOUT:
        # the chunk sums, each a power-of-two subtree of aiter's 512-thread
        # tree, combined pairwise (an odd one out adds the zeros of the
        # threads past the row)
        for lvl in tl.static_range(4):
            if len(sums) > 1:
                nxt = ()
                for i in tl.static_range(len(sums) // 2):
                    nxt = nxt + (sums[2 * i] + sums[2 * i + 1],)
                if len(sums) % 2:
                    nxt = nxt + (sums[len(sums) - 1],)
                sums = nxt
        # aiter's rsqrtf(sum / n + eps) under -ffast-math: v_rcp, v_fma, v_rsq
        rcp = _rsq(tl.fma(sums[0], _rcp(n.to(tl.float32)), eps))
        # pass 2, chunk by chunk: the norm and its epilogues
        for c in tl.static_range(NCH):
            g = c * CHUNK_G + gi
            gmask = g < groups
            mask = gmask[:, None]
            cols = c * CHUNK_G * 32 + cols0
            w = ws[c].to(tl.float32)
            yb = ((fs[c] * rcp) * (w + 1.0)).to(tl.bfloat16)
            if OUT_BF16:
                _store(out_ptr + base + cols, yb, mask, EVEN)
            y = yb.to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(y), 1), AMAX_FLOOR)
            if MX8:
                # fp8_groups' rule on the shared amax
                code = ceil_pow2_code(amax * (1.0 / FP8_MAX))
                q = tl.minimum(
                    tl.maximum(y * pow2_reciprocal(code)[:, None], -FP8_MAX), FP8_MAX
                ).to(FP8_TL_DTYPE)
                _store(q8_ptr + base + cols, q, mask, EVEN)
                if S8_W4:
                    si = _w4_index(row, g, groups)
                else:
                    si = row * groups + g
                _store_groups(s8_ptr + si, code.to(tl.uint8), gmask)
            if MX4:
                # per_1x32 MXFP4: e8m0 = ceil_pow2(max(amax, 1e-10) / 6), then
                # E2M1 nearest-even of y / 2^(e - 127), saturating at 6
                u = (amax * (1.0 / 6.0)).to(tl.uint32, bitcast=True)
                e = tl.minimum(((u & 0x7FFFFFFF) + 0x7FFFFF) >> 23, 0xFF)
                mag = tl.abs(y * pow2_reciprocal(e)[:, None])
                cd = (mag > 0.25).to(tl.uint8)
                cd = tl.where(mag >= 0.75, 2, cd)
                cd = tl.where(mag > 1.25, 3, cd)
                cd = tl.where(mag >= 1.75, 4, cd)
                cd = tl.where(mag > 2.5, 5, cd)
                cd = tl.where(mag >= 3.5, 6, cd)
                cd = tl.where(mag > 5.0, 7, cd)
                sign = (y.to(tl.uint32, bitcast=True) >> 31).to(tl.uint8)
                packed = fp4_pack(cd, sign)
                pcols = g[:, None] * 16 + tl.arange(0, 16)[None, :]
                _store(q4_ptr + row * (n // 2) + pcols, packed, mask, EVEN)
                _store_groups(s4_ptr + row * groups + g, e.to(tl.uint8), gmask)


def _norm_config(flags, m, n):
    """(groups a chunk, chunks, unmasked, warps) of a norm_mx launch: the
    table's chunk, halved down to a power of two that divides the row (at least
    16 groups); a row with none is one masked chunk."""
    chunk_g, warps = next((g, w) for mm, g, w in _NORM_CFG[flags] if m <= mm)
    groups = n // 32
    while chunk_g >= 16 and groups % chunk_g:
        chunk_g //= 2
    if chunk_g < 16:
        return triton.next_power_of_2(groups), 1, False, warps
    return chunk_g, groups // chunk_g, True, warps


def _bytes(t):
    return None if t is None else t.view(torch.uint8)


def _fp8(t):
    return None if t is None else t.view(torch.float8_e4m3fn)


def is_supported() -> bool:
    """True on a gfx950 device (the FP8 / FP4 conversions these kernels emit);
    False without a GPU."""
    try:
        if not torch.cuda.is_available():
            return False
        return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx950"
    except (RuntimeError, AttributeError):
        return False


def mx8_quant(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor, w4: bool) -> None:
    """MXFP8 of a contiguous ``[rows, K]`` bf16 ``x`` into ``q`` (e4m3) and ``s``
    (e8m0 bytes, row-major ``[rows, K / 32]``, or ``shuffle_scale_w4`` over rows
    padded to 256 when ``w4``)."""
    k = x.shape[-1]
    if x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("mx8_quant: x must be a contiguous bf16 tensor")
    if k % 32 or (w4 and k % 256):
        raise ValueError(
            f"mx8_quant: K must be a multiple of 32 (256 with w4), got {k}"
        )
    rows = x.numel() // k
    srows = (rows + 255) // 256 * 256 if w4 else rows
    if q.numel() != x.numel() or s.numel() < srows * (k // 32):
        raise ValueError("mx8_quant: q must match x, s hold the scale bytes")
    n_groups = x.numel() // 32
    if n_groups:
        _mx8_quant_kernel[(triton.cdiv(n_groups, _MX8_BLOCK_G),)](
            x,
            _fp8(q),
            _bytes(s),
            n_groups,
            k // 32,
            W4=bool(w4),
            BLOCK_G=_MX8_BLOCK_G,
            num_warps=_MX8_WARPS,
        )


def norm_mx(
    flags: int,
    x: torch.Tensor,  # [m, n] bf16; [m, 4, n] under RED4
    s_add: torch.Tensor | None,  # [m, n] bf16, ADD3
    res: torch.Tensor | None,  # [m, n] bf16 residual (not HOUT)
    w: torch.Tensor | None,  # [n] bf16 Gemma weight (not HOUT)
    res_out: torch.Tensor | None,  # [m, n] bf16 = input + res (not HOUT)
    out_bf16: torch.Tensor | None,  # [m, n] bf16: the norm output, or the HOUT input
    q8: torch.Tensor | None,  # [m, n] e4m3, MX8
    s8: torch.Tensor | None,  # e8m0 bytes, [>= m, n / 32] or w4 over 256-row padding
    q4: torch.Tensor | None,  # [m, n / 2] fp4x2, MX4
    s4: torch.Tensor | None,  # [m, n / 32] e8m0, MX4
    eps: float,
    m: int,
    n: int,
    s8_w4: bool,
) -> None:
    """One launch of the fused norm; ``flags`` is one of the NORM_* sets. Every
    tensor is contiguous; outputs the flags do not write may be None."""
    flags = int(flags)
    if flags not in _FLAGS:
        raise ValueError(f"norm_mx: unsupported flags {flags}")
    if not 4096 < n <= 8192 or n % 32:
        raise ValueError(
            f"norm_mx: n must be in (4096, 8192] and a multiple of 32, got {n}"
        )
    if s8_w4 and (not flags & _MX8 or n % 256):
        raise ValueError("norm_mx: s8_w4 needs MX8 and n % 256 == 0")
    red4 = bool(flags & _RED4)
    if x.dtype != torch.bfloat16 or not x.is_contiguous() or x.shape[0] != m:
        raise ValueError(
            "norm_mx: x must be a contiguous bf16 [m, n] ([m, 4, n]) tensor"
        )
    if x.shape[-1] != n or (red4 and (x.dim() != 3 or x.shape[1] != 4)):
        raise ValueError("norm_mx: x must be [m, n], or [m, 4, n] under RED4")
    if m == 0:
        return
    chunk_g, nch, even, warps = _norm_config(flags, m, n)
    _norm_mx_kernel[(m,)](
        x,
        s_add,
        res,
        w,
        res_out,
        out_bf16,
        _fp8(q8),
        _bytes(s8),
        _bytes(q4),
        _bytes(s4),
        float(eps),
        n,
        ADD3=bool(flags & _ADD3),
        OUT_BF16=bool(flags & _OUT_BF16),
        MX8=bool(flags & _MX8),
        MX4=bool(flags & _MX4),
        RED4=red4,
        HOUT=bool(flags & _HOUT),
        S8_W4=bool(s8_w4),
        CHUNK_G=chunk_g,
        NCH=nch,
        EVEN=even,
        num_warps=warps,
    )
