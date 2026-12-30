# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Attention prologue and KV-cache store of the Muse verify step in ONE kernel (gfx950).

Primary path (gfx950, page-64 / 16-byte-lane caches): one FlyDSL wave64 launch runs
the whole prologue+store with bit-exact arithmetic, 16-byte packed writes and a 64-bit
per-block cache base; other shapes/layouts fall back to the Triton kernel below.

The FlyDSL prologue (k1_prologue.py) writes bf16 q/k/v; `_muse_verify_qkv_store`
(fixed_fp8.py) then re-reads them, casts to E4M3 and scatters K/V into the paged cache.
Both live in the verify decode graph of every layer.  This kernel does the whole job from the raw
fused projection `qkv` in one launch:

    per-head weightless RMSNorm of q and k (fp32, sum of squares in the FlyDSL lane/butterfly order),
    q * qk_scale, round to bf16, neox RoPE in fp32 on the bf16 values (bf16 cos/sin), round to bf16,
    v untouched  ->  E4M3FN bytes (`_bf16_to_e4m3fn_bytes`, the same rounding as the store kernel)
    q  -> q8 [rows, 32, 64]      k, v -> paged cache (same addressing as `_muse_verify_qkv_store`).

Numerics follow the two kernels it replaces: every product that feeds a sum is a product of two
bf16 values (exact in fp32), so FMA contraction cannot change a result; the sum of squares has the
FlyDSL prologue's order (lane partial ((a0^2+a1^2)+b0^2)+b1^2, then the 16-lane butterfly: tl.sum
over a 16-lane axis is the same tree; 0 of 320,000 tested sums differ).  No atomics, deterministic.

It must run inside the attention op (the cache is not an op input of the compiled graph):
MuseFixedFp8Attention.rope_cache runs its bound `PrologueStore` (from `bind_prologue_store`)
when the batch is a verify or packed prefill batch.
"""

import functools

import torch
import triton
import triton.language as tl

from atom.models.muse_spark.fixed_fp8 import _bf16_to_e4m3fn_bytes

HQ, HK, HV, D = 32, 4, 4, 64
HEADS = HQ + HK + HV  # 40 heads of 64 in the fused projection, columns [q | k | v]
HB = 8  # heads per program: programs 0..3 = q heads, program 4 = 4 k heads then 4 v heads

PAGE = 64  # gfx950 Muse paged-cache block size (tokens per page)
LANES = 16  # bytes per 128-bit shuffled-cache lane group


@triton.jit
def _prologue_store_kernel(
    qkv,
    pos,
    cos,
    sin,
    slots,
    q8,
    k_cache,
    v_cache,
    qkv_s0,
    eps,
    qscale,
    cache_k0: tl.constexpr,
    cache_k1: tl.constexpr,
    cache_v0: tl.constexpr,
    cache_v1: tl.constexpr,
    ROPE: tl.constexpr,
    PAGE: tl.constexpr,
    LANES: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    grp = tl.program_id(1)
    h = grp * 8 + tl.arange(0, 8)  # global head ids of this program
    lane = tl.arange(0, 16)
    base = qkv + row * qkv_s0 + h[:, None] * 64 + 2 * lane[None, :]
    a0 = tl.load(base).to(tl.float32)  # dims 2l
    a1 = tl.load(base + 1).to(tl.float32)  # dims 2l+1
    b0 = tl.load(base + 32).to(tl.float32)  # dims 32+2l
    b1 = tl.load(base + 33).to(tl.float32)  # dims 33+2l
    s = tl.sum(
        a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1, axis=1
    )  # lane partials, then the 16-lane butterfly (same tree as the FlyDSL kernel)
    inv = tl.math.rsqrt(s * (1.0 / 64.0) + eps)  # [8]
    is_q = h < 32
    is_v = h >= 36
    f = tl.where(is_q, qscale, 1.0)[:, None]
    ii = inv[:, None]
    r0 = (a0 * ii * f).to(tl.bfloat16).to(tl.float32)  # round 1: norm * q_scale -> bf16
    r1 = (a1 * ii * f).to(tl.bfloat16).to(tl.float32)
    r2 = (b0 * ii * f).to(tl.bfloat16).to(tl.float32)
    r3 = (b1 * ii * f).to(tl.bfloat16).to(tl.float32)
    if ROPE:
        p = tl.load(pos + row).to(tl.int64)
        c0 = tl.load(cos + p * 32 + 2 * lane).to(tl.float32)[None, :]
        c1 = tl.load(cos + p * 32 + 2 * lane + 1).to(tl.float32)[None, :]
        s0 = tl.load(sin + p * 32 + 2 * lane).to(tl.float32)[None, :]
        s1 = tl.load(sin + p * 32 + 2 * lane + 1).to(tl.float32)[None, :]
        o0 = r0 * c0 - r2 * s0
        o1 = r1 * c1 - r3 * s1
        o2 = r2 * c0 + r0 * s0
        o3 = r3 * c1 + r1 * s1
    else:
        o0, o1, o2, o3 = r0, r1, r2, r3
    vv = is_v[:, None]
    # bf16 results (v is the projection's own bf16 value)
    x0 = tl.where(vv, a0, o0).to(tl.bfloat16)
    x1 = tl.where(vv, a1, o1).to(tl.bfloat16)
    x2 = tl.where(vv, b0, o2).to(tl.bfloat16)
    x3 = tl.where(vv, b1, o3).to(tl.bfloat16)
    y0 = _bf16_to_e4m3fn_bytes(x0)
    y1 = _bf16_to_e4m3fn_bytes(x1)
    y2 = _bf16_to_e4m3fn_bytes(x2)
    y3 = _bf16_to_e4m3fn_bytes(x3)
    d0 = 2 * lane[None, :]
    if grp < 4:
        qo = q8 + row * 2048 + h[:, None] * 64 + d0
        tl.store(qo, y0)
        tl.store(qo + 1, y1)
        tl.store(qo + 32, y2)
        tl.store(qo + 33, y3)
    else:
        slot = tl.load(slots + row).to(tl.int64)
        if slot >= 0:
            block = slot // PAGE
            off = slot % PAGE
            kh = (h - 32)[:, None]  # k heads 0..3 (rows 0..3 of the program)
            kmask = (h < 36)[:, None] & (lane[None, :] >= 0)
            vh = (h - 36)[:, None]
            vmask = vv & (lane[None, :] >= 0)
            for j in tl.static_range(4):
                dim = d0 + (j % 2) + (32 if j >= 2 else 0)
                if j == 0:
                    y = y0
                elif j == 1:
                    y = y1
                elif j == 2:
                    y = y2
                else:
                    y = y3
                ka = (
                    block * cache_k0
                    + kh * cache_k1
                    + (dim // LANES * PAGE + off) * LANES
                    + dim % LANES
                )
                tl.store(k_cache + ka, y, mask=kmask)
                va = (
                    block * cache_v0
                    + vh * cache_v1
                    + (off // LANES * 64 + dim) * LANES
                    + off % LANES
                )
                tl.store(v_cache + va, y, mask=vmask)


# FlyDSL wave64 implementation (gfx950): same arithmetic as the Triton kernel above.
_flydsl_ready = False


def _ensure_flydsl():
    """Import FlyDSL and its AITER helpers on first kernel build.

    Returns ``(_run_compiled, fx)`` so callers bind their launcher and stream
    helper locally instead of reading lazily bound module globals.
    """
    global _flydsl_ready, flyc, fx, bld, bst, rsrc, _run_compiled
    global const_expr, gpu, rocdl, fmath, Int32, Int64, T
    if _flydsl_ready:
        return _run_compiled, fx
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.mega_moe_tp.common import bld, bst, rsrc
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
    from flydsl.expr import const_expr, gpu, rocdl
    from flydsl.expr import math as fmath
    from flydsl.expr.typing import Int32, Int64, T

    _flydsl_ready = True
    return _run_compiled, fx


def _uni_i32(v):
    """Wave-uniform i32 (v_readfirstlane): used for the per-wave slot/block values."""
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v)))


def _unpack2(x):
    """i32 holding two bf16 (lo = element 0) -> two fp32 scalars (bf16 bits are the top half of fp32)."""
    lo = (x << fx.Int32(16)).bitcast(fx.Float32)
    hi = (x & fx.Int32(-65536)).bitcast(fx.Float32)
    return lo, hi


def _e4m3_byte(bits):
    """Exact ``_bf16_to_e4m3fn_bytes`` on a bf16 bit pattern (0..0xFFFF) in Int32."""
    bits = fx.Int32(bits)
    mag = bits & fx.Int32(0x7FFF)
    sign = (bits >> fx.Int32(8)) & fx.Int32(0x80)
    normal = (
        (mag + fx.Int32(7) + ((mag >> fx.Int32(4)) & fx.Int32(1))) >> fx.Int32(4)
    ) - fx.Int32(960)
    shift = fx.max(
        fx.Int32(1),
        fx.min(fx.Int32(8), fx.Int32(125) - (mag >> fx.Int32(7))),
    )
    mantissa = fx.Int32(128) + (mag & fx.Int32(127))
    sub = (
        mantissa
        + (fx.Int32(1) << (shift - fx.Int32(1)))
        - fx.Int32(1)
        + ((mantissa >> shift) & fx.Int32(1))
    ) >> shift
    code = (mag < fx.Int32(0x3C80)).select(
        (mag < fx.Int32(0x3A80)).select(fx.Int32(0), sub), normal
    )
    return (mag > fx.Int32(0x43E8)).select(fx.Int32(127), code) | sign


GATHER_WIDTH = 64


def _gather_chunks(pair16, lane, group_base):
    """Gather eight lanes' 2-byte pairs (dims 4k..4k+3 per even lane) into two 16-byte
    vectors: lane l&8==0 gathers dims 0..15 (or 32..47), lane l&8==8 dims 16..31
    (or 48..63).  All lanes execute the bpermutes; only lanes l&7==0 store.

    ``gpu.shuffle_idx`` offsets are physical wave-lane indices, so the width must be
    the whole wave (64): width 16 would add the 16-lane subgroup base again and read
    the next head / wrap past lane 63 for h_local > 0."""
    other = pair16.shuffle_xor(1, 16)
    dwords = pair16 | (other << fx.Int32(16))
    base = group_base + (lane & fx.Int32(8))
    return fx.Vector.from_elements(
        [
            gpu.shuffle_idx(dwords, base, GATHER_WIDTH),
            gpu.shuffle_idx(dwords, base + fx.Int32(2), GATHER_WIDTH),
            gpu.shuffle_idx(dwords, base + fx.Int32(4), GATHER_WIDTH),
            gpu.shuffle_idx(dwords, base + fx.Int32(6), GATHER_WIDTH),
        ],
        fx.Int32,
    )


@functools.cache
def build_store(rope: bool = True):
    _ensure_flydsl()

    @flyc.kernel(
        name=f"muse_k1_prologue_store_r{int(rope)}",
        known_block_size=[64, 1, 1],
    )
    def kernel(
        qkv_addr: Int64,
        pos_addr: Int64,
        cos_addr: Int64,
        sin_addr: Int64,
        slots_addr: Int64,
        q8_addr: Int64,
        k_cache_addr: Int64,
        v_cache_addr: Int64,
        qkv_row_bytes: Int32,
        qkv_total: Int64,
        slots_row_bytes: Int32,
        slots_total: Int64,
        pos_row_bytes: Int32,
        pos_total: Int64,
        cos_total: Int64,
        sin_total: Int64,
        q8_total: Int64,
        cache_k0: Int64,
        cache_k1: Int32,
        cache_v0: Int64,
        cache_v1: Int32,
        eps: fx.Float32,
        qscale: fx.Float32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        row = fx.Int32(gpu.block_id("x"))
        grp = fx.Int32(gpu.block_id("y"))
        h_local = tid >> fx.Int32(4)
        lane = tid & fx.Int32(15)
        group_base = h_local * fx.Int32(16)
        h = grp * fx.Int32(4) + h_local

        qkv_rs = rsrc(qkv_addr, qkv_total)
        qoff = row * qkv_row_bytes + h * fx.Int32(128) + lane * fx.Int32(4)
        raw_a = fx.Int32(bld(qkv_rs, qoff, 0, T.i32))
        raw_b = fx.Int32(bld(qkv_rs, qoff + fx.Int32(64), 0, T.i32))

        is_q = grp < fx.Int32(8)
        is_qk = grp < fx.Int32(9)
        store_lane = (lane & fx.Int32(7)) == fx.Int32(0)
        if is_qk:
            sc = is_q.select(qscale, fx.Float32(1.0))
            a0, a1 = _unpack2(raw_a)
            b0, b1 = _unpack2(raw_b)
            ss = a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1
            for off in (8, 4, 2, 1):
                ss = ss + ss.shuffle_xor(off, 16)
            inv = fmath.rsqrt(ss * fx.Float32(1.0 / 64.0) + eps)
            n = (
                fx.Vector.from_elements(
                    [a0 * inv * sc, a1 * inv * sc, b0 * inv * sc, b1 * inv * sc],
                    fx.Float32,
                )
                .to(fx.BFloat16)
                .to(fx.Float32)
            )
            r0, r1, r2, r3 = n[0], n[1], n[2], n[3]
            if const_expr(rope):
                pos_rs = rsrc(pos_addr, pos_total)
                pos = fx.Int32(bld(pos_rs, row * pos_row_bytes, 0, T.i32))
                poff = pos * fx.Int32(64) + lane * fx.Int32(4)
                cos_rs = rsrc(cos_addr, cos_total)
                sin_rs = rsrc(sin_addr, sin_total)
                c0, c1 = _unpack2(fx.Int32(bld(cos_rs, poff, 0, T.i32)))
                s0, s1 = _unpack2(fx.Int32(bld(sin_rs, poff, 0, T.i32)))
                # Explicit FMA matches the contracted Triton arithmetic (the RHS
                # product is rounded separately, the LHS product rides the FMA).
                o0 = fmath.fma(r0, c0, -(r2 * s0))
                o1 = fmath.fma(r1, c1, -(r3 * s1))
                o2 = fmath.fma(r2, c0, r0 * s0)
                o3 = fmath.fma(r3, c1, r1 * s1)
            else:
                o0, o1, o2, o3 = r0, r1, r2, r3
            xbits = (
                fx.Vector.from_elements([o0, o1, o2, o3], fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Int32)
            )
            lo_pair = xbits[0]
            hi_pair = xbits[1]
            y0 = _e4m3_byte(lo_pair & fx.Int32(0xFFFF))
            y1 = _e4m3_byte((lo_pair >> fx.Int32(16)) & fx.Int32(0xFFFF))
            y2 = _e4m3_byte(hi_pair & fx.Int32(0xFFFF))
            y3 = _e4m3_byte((hi_pair >> fx.Int32(16)) & fx.Int32(0xFFFF))
            vec_a = _gather_chunks(y0 | (y1 << fx.Int32(8)), lane, group_base)
            vec_b = _gather_chunks(y2 | (y3 << fx.Int32(8)), lane, group_base)
            if is_q:
                q8_rs = rsrc(q8_addr, q8_total)
                if store_lane:
                    doff = (
                        row * fx.Int32(2048)
                        + h * fx.Int32(64)
                        + (lane & fx.Int32(8)) * fx.Int32(2)
                    )
                    bst(vec_a, q8_rs, doff, 0, 0)
                    bst(vec_b, q8_rs, doff + fx.Int32(32), 0, 0)
            else:
                slots_rs = rsrc(slots_addr, slots_total)
                slot = _uni_i32(
                    fx.Int32(bld(slots_rs, row * slots_row_bytes, 0, T.i32))
                )
                has_slot = slot >= fx.Int32(0)
                if has_slot:
                    blk = slot >> fx.Int32(6)
                    off = slot & fx.Int32(63)
                    # 64-bit block base (SGPR uniform: blk/off are wave-uniform; the
                    # per-head h_local stays in the 32-bit local offset so the SRD
                    # stays uniform and never becomes a waterfall loop).
                    k_blk_addr = k_cache_addr + fx.Int64(blk) * cache_k0
                    k_blk_bytes = fx.Int64(3) * fx.Int64(cache_k1) + fx.Int64(4096)
                    k_rs = rsrc(k_blk_addr, k_blk_bytes)
                    kbase = h_local * cache_k1 + off * fx.Int32(16)
                    if store_lane:
                        ch = (lane & fx.Int32(8)) >> fx.Int32(3)
                        bst(
                            vec_a,
                            k_rs,
                            kbase + ch * fx.Int32(1024),
                            0,
                            0,
                        )
                        bst(
                            vec_b,
                            k_rs,
                            kbase + (ch + fx.Int32(2)) * fx.Int32(1024),
                            0,
                            0,
                        )
        else:
            y0 = _e4m3_byte(raw_a & fx.Int32(0xFFFF))
            y1 = _e4m3_byte((raw_a >> fx.Int32(16)) & fx.Int32(0xFFFF))
            y2 = _e4m3_byte(raw_b & fx.Int32(0xFFFF))
            y3 = _e4m3_byte((raw_b >> fx.Int32(16)) & fx.Int32(0xFFFF))
            slots_rs = rsrc(slots_addr, slots_total)
            slot = _uni_i32(fx.Int32(bld(slots_rs, row * slots_row_bytes, 0, T.i32)))
            has_slot = slot >= fx.Int32(0)
            if has_slot:
                blk = slot >> fx.Int32(6)
                off = slot & fx.Int32(63)
                v_blk_addr = v_cache_addr + fx.Int64(blk) * cache_v0
                v_blk_bytes = fx.Int64(3) * fx.Int64(cache_v1) + fx.Int64(4096)
                v_rs = rsrc(v_blk_addr, v_blk_bytes)
                vbase = (
                    h_local * cache_v1
                    + (off >> fx.Int32(4)) * fx.Int32(1024)
                    + (off & fx.Int32(15))
                    + lane * fx.Int32(32)
                )
                bst(fx.Int8(y0), v_rs, vbase, 0, 0)
                bst(fx.Int8(y1), v_rs, vbase + fx.Int32(16), 0, 0)
                bst(fx.Int8(y2), v_rs, vbase + fx.Int32(512), 0, 0)
                bst(fx.Int8(y3), v_rs, vbase + fx.Int32(528), 0, 0)

    default_stream = fx.Stream(None)

    @flyc.jit
    def launch(
        qkv_addr: Int64,
        pos_addr: Int64,
        cos_addr: Int64,
        sin_addr: Int64,
        slots_addr: Int64,
        q8_addr: Int64,
        k_cache_addr: Int64,
        v_cache_addr: Int64,
        rows: Int32,
        qkv_row_bytes: Int32,
        qkv_total: Int64,
        slots_row_bytes: Int32,
        slots_total: Int64,
        pos_row_bytes: Int32,
        pos_total: Int64,
        cos_total: Int64,
        sin_total: Int64,
        q8_total: Int64,
        cache_k0: Int64,
        cache_k1: Int32,
        cache_v0: Int64,
        cache_v1: Int32,
        eps: fx.Float32,
        qscale: fx.Float32,
        stream: fx.Stream = default_stream,
    ):
        kernel(
            qkv_addr,
            pos_addr,
            cos_addr,
            sin_addr,
            slots_addr,
            q8_addr,
            k_cache_addr,
            v_cache_addr,
            qkv_row_bytes,
            qkv_total,
            slots_row_bytes,
            slots_total,
            pos_row_bytes,
            pos_total,
            cos_total,
            sin_total,
            q8_total,
            cache_k0,
            cache_k1,
            cache_v0,
            cache_v1,
            eps,
            qscale,
        ).launch(
            grid=(fx.Int64(rows), 10, 1),
            block=(64, 1, 1),
            stream=stream,
        )

    return launch


def _span_bytes(t):
    if t.numel() == 0:
        return 0
    off = sum((n - 1) * s for n, s in zip(t.shape, t.stride())) + 1
    return off * t.element_size()


def _cache_layout_ok(k_cache, v_cache) -> bool:
    """The fixed part of the packed store's layout: the page-64 / 16-byte-lane
    shuffled cache with the 32 q + 4 k + 4 v head geometry, and a 64-bit block
    base plus a 32-bit intra-block offset (a >2 GiB pool is fine while one
    block's span stays below 2 GiB)."""
    f8 = torch.float8_e4m3fn
    if (k_cache.dtype, k_cache.ndim) != (f8, 5) or (
        v_cache.dtype,
        v_cache.ndim,
    ) != (f8, 5):
        return False
    page, lanes = k_cache.shape[-2:]
    ks, vs = k_cache.stride(), v_cache.stride()
    k0, k1, v0, v1 = ks[0], ks[1], vs[0], vs[1]
    return not (
        (page, lanes) != (PAGE, LANES)
        or k_cache.shape[1:] != (HK, D // lanes, page, lanes)
        or v_cache.shape[1:] != (HV, page // lanes, D, lanes)
        or (ks[4], ks[3], ks[2]) != (1, lanes, page * lanes)
        or (vs[4], vs[3], vs[2]) != (1, lanes, D * lanes)
        or min(k0, k1, v0, v1) < 0
        or any(s % 16 for s in (k0, k1, v0))
        or k_cache.data_ptr() % 16
        or v_cache.data_ptr() % 4
        or 3 * k1 + 4096 >= (1 << 31)
        or 3 * v1 + 4096 >= (1 << 31)
    )


class PrologueStore:
    """One attention layer's packed prologue+store over its KV cache.

    Bound once per layer cache: the cache layout, the projection geometry / dtype,
    the rotary ``cos`` / ``sin`` views and the FlyDSL decision
    (``uses_flydsl``: the layer's ``k1``, gfx950 + FlyDSL + shape, decided by
    ``k1_decision``) are fixed for the process and checked in
    ``bind_prologue_store``.  Each call checks only what changes per step: the
    ``slots`` / ``positions`` tensors and the row-dependent spans.
    """

    __slots__ = ("device", "k_cache", "rope", "uses_flydsl", "v_cache")

    def __init__(self, k_cache, v_cache, rope: bool, uses_flydsl: bool):
        self.k_cache = k_cache
        self.v_cache = v_cache
        self.rope = bool(rope)
        self.uses_flydsl = bool(uses_flydsl)
        self.device = k_cache.device

    def accepts(
        self,
        qkv: torch.Tensor,
        positions,
        slots: torch.Tensor,
    ) -> bool:
        """Whether this step's row count and step tensors fit the bound store
        (the fixed cache layout, projection geometry and rotary views were
        checked once at bind)."""
        rows = qkv.shape[0]
        if (
            slots.ndim != 1
            or slots.stride(0) != 1
            or slots.numel() < rows
            or slots.dtype not in (torch.int32, torch.int64)
            or slots.data_ptr() % 4
            or slots.device != self.device
        ):
            return False
        spans = [_span_bytes(qkv), _span_bytes(slots), rows * HQ * D]
        if self.rope:
            if (
                positions is None
                or positions.ndim != 1
                or positions.stride(0) != 1
                or positions.numel() < rows
                or positions.dtype not in (torch.int32, torch.int64)
                or positions.data_ptr() % 4
                or positions.device != self.device
            ):
                return False
            spans.append(_span_bytes(positions))
        return all(span < (1 << 31) for span in spans)

    def __call__(
        self,
        qkv: torch.Tensor,
        positions,
        cos,
        sin,
        qk_scale: float,
        eps: float,
        slots: torch.Tensor,
    ) -> torch.Tensor:
        """``qkv [rows, >=2560]`` bf16 with unit column stride; cos/sin
        ``[max_pos, 32]`` bf16 (None = no RoPE); slots ``[>=rows]`` (negative =
        skip the cache write).  Returns q8 ``[rows, 32, 64]`` E4M3."""
        rows = qkv.shape[0]
        q8 = torch.empty((rows, HQ, D), dtype=torch.float8_e4m3fn, device=qkv.device)
        if rows == 0:
            return q8
        if self.uses_flydsl:
            _prologue_store_flydsl(
                self.k_cache,
                self.v_cache,
                qkv,
                positions,
                cos,
                sin,
                qk_scale,
                eps,
                slots,
                q8,
            )
        else:
            _launch_triton_prologue_store(
                qkv,
                positions,
                cos,
                sin,
                qk_scale,
                eps,
                self.k_cache,
                self.v_cache,
                slots,
                q8,
            )
        return q8


def bind_prologue_store(
    k_cache,
    v_cache,
    rope: bool,
    uses_flydsl: bool,
    qkv: torch.Tensor,
    cos,
    sin,
) -> PrologueStore | None:
    """The layer's bound packed store for ``k_cache`` / ``v_cache``, or None
    where the cache layout, the projection geometry/dtype or the fixed rotary
    views do not fit the kernels.  ``uses_flydsl`` is the layer's fused-kernel
    decision (the ``k1`` decision: gfx950 + FlyDSL + Muse shape); False keeps
    the Triton kernel.  The cache, qkv and cos / sin layouts are fixed for the
    process, so they are checked here once; each call then checks only the
    step's ``slots`` / ``positions`` and row-dependent spans."""
    if not _cache_layout_ok(k_cache, v_cache):
        return None
    device = k_cache.device
    if (
        qkv.ndim != 2
        or qkv.dtype != torch.bfloat16
        or qkv.stride(1) != 1
        or qkv.shape[1] < HEADS * D
        or qkv.stride(0) <= 0
        or qkv.stride(0) % 2
        or qkv.data_ptr() % 4
        or qkv.device != device
    ):
        return None
    if (cos is not None) != bool(rope):
        return None
    if cos is not None and (
        sin is None
        or (cos.dtype, cos.ndim, cos.stride()) != (torch.bfloat16, 2, (D // 2, 1))
        or (sin.dtype, sin.ndim, sin.stride()) != (torch.bfloat16, 2, (D // 2, 1))
        or cos.shape[1] != D // 2
        or sin.shape[1] != D // 2
        or cos.device != device
        or sin.device != device
        or cos.data_ptr() % 4
        or sin.data_ptr() % 4
        or _span_bytes(cos) >= (1 << 31)
        or _span_bytes(sin) >= (1 << 31)
    ):
        return None
    return PrologueStore(k_cache, v_cache, rope, uses_flydsl)


def _prologue_store_flydsl(
    k_cache,
    v_cache,
    qkv,
    positions,
    cos,
    sin,
    qk_scale,
    eps,
    slots,
    q8,
):
    rope = cos is not None
    run, fx = _ensure_flydsl()
    fn = build_store(rope)
    run(
        fn,
        qkv.data_ptr(),
        positions.data_ptr() if rope else 0,
        cos.data_ptr() if rope else 0,
        sin.data_ptr() if rope else 0,
        slots.data_ptr(),
        q8.data_ptr(),
        k_cache.data_ptr(),
        v_cache.data_ptr(),
        qkv.shape[0],
        qkv.stride(0) * qkv.element_size(),
        _span_bytes(qkv),
        slots.element_size(),
        _span_bytes(slots),
        8 if rope and positions.dtype == torch.int64 else 4,
        _span_bytes(positions) if rope else 0,
        _span_bytes(cos) if rope else 0,
        _span_bytes(sin) if rope else 0,
        _span_bytes(q8),
        k_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(1),
        float(eps),
        float(qk_scale),
        fx.Stream(torch.cuda.current_stream()),
    )


_WARMED = set()


def _warm_cache(device):
    k_cache = torch.zeros(
        (1, HK, D // LANES, PAGE, LANES),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    v_cache = torch.zeros(
        (1, HV, PAGE // LANES, D, LANES),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    return k_cache, v_cache


def warm_up(device=None):
    """Build and load both FlyDSL prologue-store variants (rope on/off) before graph capture."""
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    else:
        device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx in _WARMED:
        return
    with torch.cuda.device(device):
        qkv = torch.zeros((1, HEADS * D), dtype=torch.bfloat16, device=device)
        positions = torch.zeros((1,), dtype=torch.int64, device=device)
        cos = torch.zeros((1, D // 2), dtype=torch.bfloat16, device=device)
        sin = torch.zeros((1, D // 2), dtype=torch.bfloat16, device=device)
        slots = torch.zeros((1,), dtype=torch.int64, device=device)
        k_cache, v_cache = _warm_cache(device)
        for use_rope in (True, False):
            PrologueStore(k_cache, v_cache, use_rope, True)(
                qkv,
                positions,
                cos if use_rope else None,
                sin if use_rope else None,
                1.0,
                1e-6,
                slots,
            )
    _WARMED.add(idx)


def _launch_triton_prologue_store(
    qkv, positions, cos, sin, qk_scale, eps, k_cache, v_cache, slots, q8
):
    rows = qkv.shape[0]
    rope = cos is not None
    page, lanes = k_cache.shape[-2:]
    z = qkv
    _prologue_store_kernel[(rows, HEADS // HB)](
        qkv,
        positions if rope else z,
        cos if rope else z,
        sin if rope else z,
        slots,
        q8.view(torch.uint8),
        k_cache.view(torch.uint8),
        v_cache.view(torch.uint8),
        qkv.stride(0),
        float(eps),
        float(qk_scale),
        k_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(1),
        rope,
        page,
        lanes,
        num_warps=2,
    )
