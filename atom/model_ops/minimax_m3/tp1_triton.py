# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The MiniMax-M3.1 TP1 norm kernels (``norm_mx`` and ``mx8_quant``), ported
from the HIP ops of ROCm/aiter#9049 (closed; "aiter's" below means them), with
their signatures and their bits.

``mx8_quant``: ``fp8_groups`` (``quantize_fp8``'s group math, the same MXFP8
rule) over 32-element groups of the flattened tensor; the codes go row-major or
into the ``shuffle_scale_w4`` layout. Pad rows of a w4 scale buffer stay
unwritten, as aiter's kernel leaves them.

``norm_mx``'s norm sets run on Gluon (Triton with explicit layouts) in aiter's
thread map: one program a row, 8 warps, thread t holding the row's 16-element
run t (elements 16t to 16t + 15), so a 32-group is lanes 2g and 2g + 1 of one
warp and the threads past the row hold zeros. Every load goes first, as buffer
loads (no branch keeps a load behind the previous one's data). RED4 sums the
four route rows in fp32 as ``0 + X0 + X1 + X2 + X3``, ADD3 makes ``bf16(x + x +
s_add)`` (the doubling as an add, so nothing contracts into an FMA); then the
residual add in fp32 (``res_out`` its bf16) and the sum of squares in aiter's
order: each run by ``v_mul`` then ``v_fmac`` from its first element in the
thread's registers, the runs by the balanced tree in index order (aiter's DPP
wave reduction, then its 8 waves): the run pairs in a lane pair, then through
LDS twice, 8 groups a thread and then the 32 partials. The scale is
``rsqrt(sum * rcp(n) + eps)`` by ``v_rcp`` / ``v_fma`` / ``v_rsq``, as
-ffast-math compiles aiter's ``rsqrtf(sum / n + eps)``; the Gemma RMSNorm and
the MXFP8 / MXFP4 epilogues follow in registers on the bf16 norm output (FP4 by
gfx950's scaled conversion). The kernel runs with fp32 denormals flushed, as
aiter's build does, so every add and multiply flushes where aiter's does.

The HOUT sets (the fold alone) stay on a plain Triton kernel: the row in
[chunk groups, 32] chunks, every load first, aiter's denormal flush spelled
out; the chunk and warps from a static per-m table.
"""

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import cdna4

from atom.model_ops.blockscale_kernels.quantization import (
    AMAX_FLOOR,
    FP8_MAX,
    FP8_TL_DTYPE,
    fp8_groups,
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
# the HOUT sets' launch: (largest m, groups a chunk, warps), the first entry
# whose m bound holds; swept on MI355X at n = 6144
_M_ANY = 1 << 62
_FOLD_CFG = {
    NORM_FOLD_H: ((512, 64, 16), (2048, 64, 8), (_M_ANY, 64, 16)),
    NORM_RED4_FOLD_H: ((_M_ANY, 64, 16),),
}
# the norm sets' Gluon launch: 8 warps of 64 lanes, 16 elements a lane
_NORM_WARPS = gl.constexpr(8)
_NORM_GROUPS = gl.constexpr(256)  # 32-element groups a row, at most: n <= 8192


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
def _fold_kernel(
    x_ptr,
    s_add_ptr,
    out_ptr,
    n,
    RED4: tl.constexpr,
    CHUNK_G: tl.constexpr,
    NCH: tl.constexpr,
    EVEN: tl.constexpr,
):
    """The HOUT sets: ``out = bf16(r * 2 + s_add)``, ``r`` the input or under
    RED4 the bf16 route sum, with aiter's fp32 denormal flush."""
    row = tl.program_id(0).to(tl.int64)
    gi = tl.arange(0, CHUNK_G)
    groups = n // 32
    cols0 = gi[:, None] * 32 + tl.arange(0, 32)[None, :]
    base = row * n
    # every load first: a store between them would keep the next chunk's
    # loads behind it (the pointers may alias), a memory latency a chunk
    xs = ()
    ss = ()
    for c in tl.static_range(NCH):
        mask = (c * CHUNK_G + gi < groups)[:, None]
        cols = c * CHUNK_G * 32 + cols0
        if RED4:
            xr = x_ptr + base * 4 + cols
            for k in tl.static_range(4):
                xs = xs + (_load(xr + k * n, mask, EVEN),)
        else:
            xs = xs + (_load(x_ptr + base + cols, mask, EVEN),)
        ss = ss + (_load(s_add_ptr + base + cols, mask, EVEN),)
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
        h = _ftz(h)
        h = _ftz(_ftz(h + h) + _ftz(ss[c].to(tl.float32)))
        h = h.to(tl.bfloat16)
        if EVEN:
            tl.store(out_ptr + base + cols, h)
        else:
            tl.store(out_ptr + base + cols, h, mask)


@gluon.jit
def _gl_rcp(x):
    return gl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1", "=v,v", [x], dtype=gl.float32, is_pure=True, pack=1
    )


@gluon.jit
def _gl_rsq(x):
    return gl.inline_asm_elementwise(
        "v_rsq_f32 $0, $1", "=v,v", [x], dtype=gl.float32, is_pure=True, pack=1
    )


@gluon.jit
def _gl_ceil_pow2_code(value):
    bits = value.to(gl.uint32, bitcast=True)
    return (bits >> 23) + ((bits & 0x7FFFFF) != 0).to(gl.uint32)


@gluon.jit
def _gl_pow2_reciprocal(code):
    return (gl.maximum(254 - code.to(gl.int32), 0) << 23).to(gl.float32, bitcast=True)


@gluon.jit
def _gl_ld(ptr, offs, mask, EVEN: gl.constexpr):
    if EVEN:
        return cdna4.buffer_load(ptr, offs)
    else:
        return cdna4.buffer_load(ptr, offs, mask, other=0.0)


@gluon.jit
def _gl_st(ptr, offs, v, mask, EVEN: gl.constexpr):
    if EVEN:
        cdna4.buffer_store(v, ptr, offs)
    else:
        cdna4.buffer_store(v, ptr, offs, mask)


@gluon.jit
def _gl_tree_rows(p, R: gl.constexpr, K: gl.constexpr):
    """[R, K] -> [R]: each row's balanced tree in index order (pairs (2i,
    2i + 1) first), the row in one thread."""
    for _ in gl.static_range(K.bit_length() - 1):
        lo, hi = gl.split(gl.reshape(p, [R, p.shape[1] // 2, 2]))
        p = lo + hi
    return gl.reshape(p, [R])


@gluon.jit
def _norm_kernel(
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
    ADD3: gl.constexpr,
    OUT_BF16: gl.constexpr,
    MX8: gl.constexpr,
    MX4: gl.constexpr,
    RED4: gl.constexpr,
    S8_W4: gl.constexpr,
    EVEN: gl.constexpr,
):
    """The norm sets, one row a program (see the module docstring); a lane's
    [1, 2, 16] slice of the [groups, 2, 16] row tile is its 16-element run."""
    G: gl.constexpr = _NORM_GROUPS
    L3: gl.constexpr = gl.BlockedLayout(
        [1, 1, 16], [32, 2, 1], [_NORM_WARPS, 1, 1], [2, 1, 0]
    )
    LG: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, L3))
    LH: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(2, L3))
    LE: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(1, L3))
    # the block tree: 8 group sums a thread, then the 32 partials in every thread
    LT8: gl.constexpr = gl.BlockedLayout([1, 8], [64, 1], [_NORM_WARPS, 1], [1, 0])
    LT32: gl.constexpr = gl.BlockedLayout([1, 32], [64, 1], [_NORM_WARPS, 1], [1, 0])
    row = gl.program_id(0).to(gl.int64)
    groups = n // 32
    g = gl.arange(0, G, layout=LG)
    hh = gl.arange(0, 2, layout=LH)
    ee = gl.arange(0, 16, layout=LE)
    cols = g[:, None, None] * 32 + hh[None, :, None] * 16 + ee[None, None, :]
    gmask = g < groups
    mask = gmask[:, None, None] & (ee[None, None, :] < 16)
    base = row * n
    # buffer loads: the lanes past the row read zeros, without a branch that
    # would keep the next load behind this one's data
    if RED4:
        x0 = _gl_ld(x_ptr + base * 4, cols, mask, EVEN)
        x1 = _gl_ld(x_ptr + base * 4 + n, cols, mask, EVEN)
        x2 = _gl_ld(x_ptr + base * 4 + 2 * n, cols, mask, EVEN)
        x3 = _gl_ld(x_ptr + base * 4 + 3 * n, cols, mask, EVEN)
    else:
        x0 = _gl_ld(x_ptr + base, cols, mask, EVEN)
    if ADD3:
        sa = _gl_ld(s_add_ptr + base, cols, mask, EVEN)
    r = _gl_ld(res_ptr + base, cols, mask, EVEN)
    w = _gl_ld(w_ptr, cols, mask, EVEN)
    if RED4:
        # moe_reduction's order, 0 + X0 first (a -0 route value sums to +0)
        acc = 0.0 + x0.to(gl.float32)
        acc = acc + x1.to(gl.float32)
        acc = acc + x2.to(gl.float32)
        acc = acc + x3.to(gl.float32)
        h = acc.to(gl.bfloat16).to(gl.float32)
    else:
        h = x0.to(gl.float32)
    if ADD3:
        h = (h + h) + sa.to(gl.float32)
        h = h.to(gl.bfloat16).to(gl.float32)
    f = h + r.to(gl.float32)
    _gl_st(res_out_ptr + base, cols, f.to(gl.bfloat16), mask, EVEN)
    # each run's sum of squares, v_mul then v_fmac from element 0 up: the 16
    # split off bit by bit (lowest first), part k holding element bitreverse4(k)
    parts = (gl.reshape(f, [G, 2, 2, 2, 2, 2]),)
    for lvl in gl.static_range(4):
        nxt = ()
        for i in gl.static_range(1 << lvl):
            lo, hi = gl.split(parts[i])
            nxt = nxt + (lo, hi)
        parts = nxt
    sq = parts[0] * parts[0]
    for e in gl.static_range(1, 16):
        xe = parts[((e & 1) << 3) | ((e & 2) << 1) | ((e & 4) >> 1) | ((e & 8) >> 3)]
        sq = gl.fma(xe, xe, sq)
    # the block tree in index order: runs (2g, 2g + 1), then 8 groups a thread,
    # then the 32 partials
    gs = gl.sum(sq, 1)
    p8 = gl.convert_layout(gl.reshape(gs, [G // 8, 8]), LT8)
    p32 = gl.convert_layout(gl.reshape(_gl_tree_rows(p8, G // 8, 8), [1, G // 8]), LT32)
    total = _gl_tree_rows(p32, 1, G // 8)
    rn = _gl_rcp(gl.full_like(total, 0.0) + n.to(gl.float32))
    # aiter's rsqrtf(sum / n + eps) under -ffast-math: v_rcp, v_fma, v_rsq
    scale = gl.sum(_gl_rsq(gl.fma(total, rn, eps)), 0)
    y = (f * scale) * (w.to(gl.float32) + 1.0)
    yb = y.to(gl.bfloat16)
    if OUT_BF16:
        _gl_st(out_ptr + base, cols, yb, mask, EVEN)
    yf = yb.to(gl.float32)
    amax = gl.maximum(gl.max(gl.max(gl.abs(yf), 2), 1), AMAX_FLOOR)
    if MX8:
        # fp8_groups' rule on the shared amax
        code = _gl_ceil_pow2_code(amax * (1.0 / FP8_MAX))
        q = gl.minimum(
            gl.maximum(yf * _gl_pow2_reciprocal(code)[:, None, None], -FP8_MAX),
            FP8_MAX,
        ).to(FP8_TL_DTYPE)
        _gl_st(q8_ptr + base, cols, q, mask, EVEN)
        if S8_W4:
            # shuffle_scale_w4, as _w4_index
            rr = row % 32
            gg = g % 8
            blk = (row // 32) * (groups // 8) + g // 8
            si = blk * 256 + ((gg % 4) * 16 + rr % 16) * 4 + (gg // 4) * 2 + rr // 16
        else:
            si = row * groups + g
        gl.store(s8_ptr + si, code.to(gl.uint8), gmask)
    if MX4:
        # per_1x32 MXFP4: e8m0 = ceil_pow2(max(amax, 1e-10) / 6)
        u = (amax * (1.0 / 6.0)).to(gl.uint32, bitcast=True)
        e4 = gl.minimum(((u & 0x7FFFFFFF) + 0x7FFFFF) >> 23, 0xFF)
        # E2M1 of y / 2^(e - 127), nearest-even and saturating, two a byte
        # (low nibble first) by gfx950's scaled FP4 conversion
        sc = gl.zeros_like(yf) + (e4 << 23).to(gl.float32, bitcast=True)[:, None, None]
        y_lo, y_hi = gl.split(gl.reshape(yf, [G, 2, 8, 2]))
        sc_lo, _sc_hi = gl.split(gl.reshape(sc, [G, 2, 8, 2]))
        packed = gl.inline_asm_elementwise(
            "v_cvt_scalef32_pk_fp4_f32 $0, $1, $2, $3",
            "=v,v,v,v",
            [y_lo, y_hi, sc_lo],
            dtype=gl.uint32,
            is_pure=True,
            pack=1,
        ).to(gl.uint8)
        # the bytes' layout, named for their offsets (the split's own)
        L4: gl.constexpr = gl.SliceLayout(
            3,
            gl.BlockedLayout(
                [1, 1, 8, 2], [32, 2, 1, 1], [_NORM_WARPS, 1, 1, 1], [3, 2, 1, 0]
            ),
        )
        packed = gl.convert_layout(packed, L4)
        g4 = gl.arange(0, G, layout=gl.SliceLayout(1, gl.SliceLayout(2, L4)))
        h4 = gl.arange(0, 2, layout=gl.SliceLayout(0, gl.SliceLayout(2, L4)))
        j4 = gl.arange(0, 8, layout=gl.SliceLayout(0, gl.SliceLayout(1, L4)))
        pc = g4[:, None, None] * 16 + h4[None, :, None] * 8 + j4[None, None, :]
        pm = (g4 < groups)[:, None, None] & (j4[None, None, :] < 8)
        gl.store(q4_ptr + row * (n // 2) + pc, packed, pm)
        gl.store(s4_ptr + row * groups + g, e4.to(gl.uint8), gmask)


def _fold_config(flags, m, n):
    """(groups a chunk, chunks, unmasked, warps) of a HOUT launch: the table's
    chunk, halved down to a power of two that divides the row (at least 16
    groups); a row with none is one masked chunk."""
    chunk_g, warps = next((g, w) for mm, g, w in _FOLD_CFG[flags] if m <= mm)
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
    if flags & _HOUT:
        chunk_g, nch, even, warps = _fold_config(flags, m, n)
        _fold_kernel[(m,)](
            x,
            s_add,
            out_bf16,
            n,
            RED4=red4,
            CHUNK_G=chunk_g,
            NCH=nch,
            EVEN=even,
            num_warps=warps,
        )
        return
    _norm_kernel[(m,)](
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
        S8_W4=bool(s8_w4),
        EVEN=n == 32 * _NORM_GROUPS.value,
        num_warps=_NORM_WARPS.value,
        # aiter's build flushes fp32 denormals; so does this kernel
        allow_flush_denorm=True,
    )
