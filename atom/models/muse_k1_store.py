# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Attention prologue and KV-cache store of the Muse verify step in ONE Triton kernel (gfx950).

The FlyDSL prologue (muse_k1_prologue.py) writes bf16 q/k/v; `_muse_verify_qkv_store`
(muse_fixed_fp8.py) then re-reads them, casts to E4M3 and scatters K/V into the paged cache.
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
MuseFixedFp8Attention.rope_cache calls `prologue_store` when the batch is a verify batch.
"""

import torch
import triton
import triton.language as tl

from atom.models.muse_fixed_fp8 import _bf16_to_e4m3fn_bytes

HQ, HK, HV, D = 32, 4, 4, 64
HEADS = HQ + HK + HV  # 40 heads of 64 in the fused projection, columns [q | k | v]
HB = 8  # heads per program: programs 0..3 = q heads, program 4 = 4 k heads then 4 v heads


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


def prologue_store(qkv, positions, cos, sin, qk_scale, eps, k_cache, v_cache, slots):
    """qkv [rows, >=2560] bf16 with unit column stride; cos/sin [max_pos, 32] bf16 contiguous (None = no RoPE);
    k_cache/v_cache the shuffled E4M3 pages; slots [>=rows] (negative = skip the cache write).
    Returns q8 [rows, 32, 64] E4M3."""
    rows = qkv.shape[0]
    rope = cos is not None
    assert (
        qkv.dtype == torch.bfloat16 and qkv.stride(1) == 1 and qkv.shape[1] >= HEADS * D
    )
    assert k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
    page, lanes = k_cache.shape[-2:]
    assert k_cache.shape[1:] == (HK, D // lanes, page, lanes)
    assert v_cache.shape[1:] == (HV, page // lanes, D, lanes)
    assert slots.ndim == 1 and slots.stride(0) == 1 and slots.numel() >= rows
    q8 = torch.empty((rows, HQ, D), dtype=torch.float8_e4m3fn, device=qkv.device)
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
    return q8
