# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM-owned DFlash2 draft-state materialization kernels.

These kernels bind ATOM's private draft-KV pool layout, graph-resident slot
mapping and multi-layer fixed-stride state. They are not attention or
convolution primitives consumed from AIter; AIter owns the subsequent
``unified_attention`` read.

The unfused reference is ``RMSNorm`` (or ``DualRMSNorm``), AIter's cached
RoPE, a clamp to the fp8 range and ``reshape_and_cache_flash``. One launch
covers every query/KV head of up to ``num_layers`` layers.
"""

import torch
import triton
import triton.language as tl

# Fixed gfx950 defaults for the currently admitted profiles: MHA D=64/128,
# MLA LORA=512 and a 1024-lane range tile. They are separate decisions so a
# future offline sweep can update one without silently changing the others.
# No optimality claim is attached to these graph-captured, mutating kernels.
_MHA_KV_NUM_WARPS = 1
_MLA_KV_NUM_WARPS = 2
_RANGE_NUM_WARPS = 4


@triton.jit
def _norm_rope(x_ptr, w_ptr, d, partner, cos, sin, eps, D: tl.constexpr):
    """bf16 RMSNorm then bf16 neox RoPE of one head, as fp32 values."""
    x = tl.load(x_ptr + d).to(tl.float32)
    xp = tl.load(x_ptr + partner).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    n = (x * rstd * tl.load(w_ptr + d).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    n_p = (xp * rstd * tl.load(w_ptr + partner).to(tl.float32)).to(tl.bfloat16)
    n_p = n_p.to(tl.float32)
    rotated = tl.where(d < D // 2, -n_p, n_p)
    return (n * cos + rotated * sin).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _dflash2_norm_rope_cache_kernel(
    q_ptr,
    q_stride_t,
    q_out_ptr,
    k_ptr,
    v_ptr,
    kv_stride_t,
    kv_stride_l,
    qw_ptr,
    kw_ptr,
    w_stride_l,
    cos_ptr,
    sin_ptr,
    cs_stride_pos,
    pos_ptr,
    slot_ptr,
    k_cache_ptr,
    v_cache_ptr,
    cache_stride_l,
    cache_stride_block,
    cache_stride_slot,
    cache_stride_head,
    k_scale_ptr,
    v_scale_ptr,
    eps,
    NQ: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    IS_FP8: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    t = tl.program_id(0)
    head = tl.program_id(1)
    layer = tl.program_id(2)
    d = tl.arange(0, D)
    half = D // 2
    partner = tl.where(d < half, d + half, d - half)
    pos = tl.load(pos_ptr + t).to(tl.int64)
    cos = tl.load(cos_ptr + pos * cs_stride_pos + d % half).to(tl.float32)
    sin = tl.load(sin_ptr + pos * cs_stride_pos + d % half).to(tl.float32)
    t64 = t.to(tl.int64)
    if head < NQ:
        q = _norm_rope(
            q_ptr + t64 * q_stride_t + head * D,
            qw_ptr + layer * w_stride_l,
            d,
            partner,
            cos,
            sin,
            eps,
            D,
        )
        tl.store(
            q_out_ptr + (t64 * NQ + head) * D + d, q.to(q_out_ptr.dtype.element_ty)
        )
    else:
        kv_head = head - NQ
        slot = tl.load(slot_ptr + t).to(tl.int64)
        if slot >= 0:
            src = t64 * kv_stride_t + layer.to(tl.int64) * kv_stride_l + kv_head * D
            k = _norm_rope(
                k_ptr + src, kw_ptr + layer * w_stride_l, d, partner, cos, sin, eps, D
            )
            v = tl.load(v_ptr + src + d).to(tl.float32)
            if IS_FP8:
                k = tl.minimum(tl.maximum(k / tl.load(k_scale_ptr), -FP8_MAX), FP8_MAX)
                v = tl.minimum(tl.maximum(v / tl.load(v_scale_ptr), -FP8_MAX), FP8_MAX)
            dst = (
                layer.to(tl.int64) * cache_stride_l
                + (slot // PAGE) * cache_stride_block
                + (slot % PAGE) * cache_stride_slot
                + kv_head * cache_stride_head
            )
            tl.store(k_cache_ptr + dst + d, k.to(k_cache_ptr.dtype.element_ty))
            tl.store(v_cache_ptr + dst + d, v.to(v_cache_ptr.dtype.element_ty))


@triton.jit
def _rope_interleaved(x_ptr, d, cos, sin):
    """bf16 GPT-J (interleaved) RoPE of one lane, as fp32 values."""
    x = tl.load(x_ptr + d).to(tl.float32)
    xp = tl.load(x_ptr + (d ^ 1)).to(tl.float32)
    rotated = tl.where(d % 2 == 0, -xp, xp)
    return (x * cos + rotated * sin).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _dflash2_mla_rows_kernel(
    q_lat_ptr,
    q_lat_stride_h,
    q_lat_stride_t,
    q_pe_ptr,
    q_pe_stride_t,
    q_pe_stride_h,
    q_out_ptr,
    kv_ptr,
    kv_stride_t,
    kv_stride_l,
    w_ptr,
    w_stride_l,
    cos_ptr,
    sin_ptr,
    cs_stride_pos,
    pos_ptr,
    slot_ptr,
    k_cache_ptr,
    v_cache_ptr,
    cache_stride_l,
    cache_stride_block,
    cache_stride_slot,
    k_scale_ptr,
    v_scale_ptr,
    eps,
    NQ: tl.constexpr,
    LORA: tl.constexpr,
    PE: tl.constexpr,
    PAGE: tl.constexpr,
    IS_FP8: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    t = tl.program_id(0)
    head = tl.program_id(1)
    layer = tl.program_id(2)
    lat = tl.arange(0, LORA)
    d = tl.arange(0, PE)
    pos = tl.load(pos_ptr + t).to(tl.int64)
    cos = tl.load(cos_ptr + pos * cs_stride_pos + d // 2).to(tl.float32)
    sin = tl.load(sin_ptr + pos * cs_stride_pos + d // 2).to(tl.float32)
    t64 = t.to(tl.int64)
    if head < NQ:
        dst = q_out_ptr + (t64 * NQ + head) * (LORA + PE)
        x = tl.load(q_lat_ptr + head * q_lat_stride_h + t64 * q_lat_stride_t + lat)
        tl.store(dst + lat, x)
        pe = _rope_interleaved(
            q_pe_ptr + t64 * q_pe_stride_t + head * q_pe_stride_h, d, cos, sin
        )
        tl.store(dst + LORA + d, pe.to(q_out_ptr.dtype.element_ty))
    else:
        slot = tl.load(slot_ptr + t).to(tl.int64)
        if slot >= 0:
            row = kv_ptr + t64 * kv_stride_t + layer.to(tl.int64) * kv_stride_l
            x = tl.load(row + lat).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) / LORA + eps)
            w = tl.load(w_ptr + layer * w_stride_l + lat).to(tl.float32)
            n = (x * rstd * w).to(tl.bfloat16).to(tl.float32)
            pe = _rope_interleaved(row + LORA, d, cos, sin)
            nk, pk, nv, pv = n, pe, n, pe
            if IS_FP8:
                k_scale = tl.load(k_scale_ptr)
                v_scale = tl.load(v_scale_ptr)
                nk = tl.minimum(tl.maximum(n / k_scale, -FP8_MAX), FP8_MAX)
                pk = tl.minimum(tl.maximum(pe / k_scale, -FP8_MAX), FP8_MAX)
                nv = tl.minimum(tl.maximum(n / v_scale, -FP8_MAX), FP8_MAX)
                pv = tl.minimum(tl.maximum(pe / v_scale, -FP8_MAX), FP8_MAX)
            dst = (
                layer.to(tl.int64) * cache_stride_l
                + (slot // PAGE) * cache_stride_block
                + (slot % PAGE) * cache_stride_slot
            )
            ty = k_cache_ptr.dtype.element_ty
            tl.store(k_cache_ptr + dst + lat, nk.to(ty))
            tl.store(k_cache_ptr + dst + LORA + d, pk.to(ty))
            tl.store(v_cache_ptr + dst + lat, nv.to(ty))
            tl.store(v_cache_ptr + dst + LORA + d, pv.to(ty))


def dflash2_mla_rows(
    q_lat: torch.Tensor | None,  # [NQ, T, LORA] (inner stride 1) or None
    q_pe: torch.Tensor | None,  # [T, NQ, PE] (inner stride 1) or None
    kv: torch.Tensor,  # [T, LORA + PE] of the first layer (row stride free)
    kv_stride_l: int,  # elements from one layer's kv to the next's
    num_layers: int,
    positions: torch.Tensor,  # [T]
    slot_mapping: torch.Tensor,  # [T], -1 skips the row's write
    norm_weight: torch.Tensor,  # [LORA], or the first of num_layers
    w_stride_l: int,
    eps: float,
    cos_cache: torch.Tensor,  # [max_pos, PE // 2]
    sin_cache: torch.Tensor,
    k_cache: torch.Tensor,  # [blocks, PAGE, 1, LORA + PE] of the first layer
    v_cache: torch.Tensor,
    cache_stride_l: int,
    k_scale: torch.Tensor | None,  # [1]; an fp8 cache's, read by every layer
    v_scale: torch.Tensor | None,
) -> torch.Tensor | None:
    """The MLA form of `dflash2_norm_rope_cache`, for a draft whose cache row
    is the latent ``[rmsnorm(kv_c), rope(k_pe)]`` stored as both K and V,
    with interleaved RoPE. Returns the query ``[q_lat, rope(q_pe)]`` as a new
    contiguous ``[T, NQ, LORA + PE]`` when ``q_lat`` is given (``num_layers``
    1); writes every layer's latent at ``slot_mapping``."""
    T, width = kv.shape[0], k_cache.shape[-1]
    pe_dim = 2 * cos_cache.shape[-1]
    lora = width - pe_dim
    if k_cache[0, 0].numel() != width or v_cache.stride() != k_cache.stride():
        raise ValueError("DFlash2 MLA write needs one latent head, K and V alike")
    if k_cache.stride(-1) != 1 or kv.stride(-1) != 1:
        raise ValueError("DFlash2 MLA write needs a unit inner stride")
    is_fp8 = k_cache.dtype.itemsize == 1
    if is_fp8 and (k_scale is None or v_scale is None):
        raise ValueError("DFlash2 MLA write to an fp8 cache needs its scales")
    nq = 0 if q_lat is None else q_lat.shape[0]
    if nq and (
        num_layers != 1
        or q_lat.shape[-1] != lora
        or q_pe.shape[-1] != pe_dim
        or q_lat.stride(-1) != 1
        or q_pe.stride(-1) != 1
    ):
        raise ValueError("DFlash2 MLA write takes one layer's [NQ, T, LORA] query")
    q_out = None if q_lat is None else kv.new_empty((T, nq, width))
    if T == 0:
        return q_out
    _dflash2_mla_rows_kernel[(T, nq + 1, num_layers)](
        kv if q_lat is None else q_lat,
        0 if q_lat is None else q_lat.stride(0),
        0 if q_lat is None else q_lat.stride(1),
        kv if q_pe is None else q_pe,
        0 if q_pe is None else q_pe.stride(0),
        0 if q_pe is None else q_pe.stride(1),
        kv if q_out is None else q_out,
        kv,
        kv.stride(0),
        kv_stride_l,
        norm_weight,
        w_stride_l,
        cos_cache,
        sin_cache,
        cos_cache.stride(0),
        positions,
        slot_mapping,
        k_cache,
        v_cache,
        cache_stride_l,
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache if k_scale is None else k_scale,
        k_cache if v_scale is None else v_scale,
        eps,
        NQ=nq,
        LORA=lora,
        PE=pe_dim,
        PAGE=k_cache.shape[1],
        IS_FP8=is_fp8,
        FP8_MAX=float(torch.finfo(k_cache.dtype).max) if is_fp8 else 0.0,
        num_warps=_MLA_KV_NUM_WARPS,
    )
    return q_out


def layer_stride(tensors) -> int:
    """The element stride from each tensor to the next, if one fixed stride
    holds all of them (same dtype, shape and strides); else -1."""
    first = tensors[0]
    if len(tensors) == 1:
        return 0
    size = first.element_size()
    step = tensors[1].data_ptr() - first.data_ptr()
    if step % size:
        return -1
    for i, t in enumerate(tensors):
        if (
            t.dtype != first.dtype
            or t.shape != first.shape
            or t.stride() != first.stride()
            or t.data_ptr() - first.data_ptr() != i * step
        ):
            return -1
    return step // size


def dflash2_norm_rope_cache(
    q: torch.Tensor | None,  # [T, NQ * D] (row stride free) or None
    k: torch.Tensor,  # [T, NKV * D] of the first layer (row stride free)
    v: torch.Tensor,  # [T, NKV * D] of the first layer, same strides as k
    kv_stride_l: int,  # elements from one layer's k/v to the next's
    num_layers: int,
    positions: torch.Tensor,  # [T]
    slot_mapping: torch.Tensor,  # [T], -1 skips the row's write
    q_weight: torch.Tensor | None,  # [D], or the first of num_layers
    k_weight: torch.Tensor,  # [D], or the first of num_layers
    w_stride_l: int,
    eps: float,
    cos_cache: torch.Tensor,  # [max_pos, D // 2]
    sin_cache: torch.Tensor,
    k_cache: torch.Tensor,  # [blocks, PAGE, NKV, D] of the first layer
    v_cache: torch.Tensor,
    cache_stride_l: int,
    k_scale: torch.Tensor | None,  # [1]; an fp8 cache's, read by every layer
    v_scale: torch.Tensor | None,
) -> torch.Tensor | None:
    """Norm + RoPE ``q`` into a new contiguous ``[T, NQ * D]`` (returned);
    norm + RoPE ``k`` and write it and ``v`` at ``slot_mapping`` for every
    layer. ``q`` is the one layer's when given (``num_layers`` 1)."""
    T = k.shape[0]
    _, page, nkv, D = k_cache.shape
    if v_cache.stride() != k_cache.stride() or k.stride() != v.stride():
        raise ValueError("DFlash2 KV write needs K and V at the same strides")
    if (
        k_cache.stride(-1) != 1
        or k.stride(-1) != 1
        or (q is not None and q.stride(-1) != 1)
    ):
        raise ValueError("DFlash2 KV write needs a unit inner stride")
    is_fp8 = k_cache.dtype.itemsize == 1
    if is_fp8 and (k_scale is None or v_scale is None):
        raise ValueError("DFlash2 KV write to an fp8 cache needs its scales")
    nq = 0 if q is None else q.shape[1] // D
    if nq and num_layers != 1:
        raise ValueError("DFlash2 KV write takes a query for one layer only")
    q_out = None if q is None else q.new_empty((T, nq * D))
    if T == 0:
        return q_out
    _dflash2_norm_rope_cache_kernel[(T, nq + nkv, num_layers)](
        k if q is None else q,
        0 if q is None else q.stride(0),
        k if q_out is None else q_out,
        k,
        v,
        k.stride(0),
        kv_stride_l,
        k_weight if q_weight is None else q_weight,
        k_weight,
        w_stride_l,
        cos_cache,
        sin_cache,
        cos_cache.stride(0),
        positions,
        slot_mapping,
        k_cache,
        v_cache,
        cache_stride_l,
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache if k_scale is None else k_scale,
        k_cache if v_scale is None else v_scale,
        eps,
        NQ=nq,
        D=D,
        PAGE=page,
        IS_FP8=is_fp8,
        FP8_MAX=float(torch.finfo(k_cache.dtype).max) if is_fp8 else 0.0,
        num_warps=_MHA_KV_NUM_WARPS,
    )
    return q_out


@triton.jit
def _positions_in_range_kernel(pos_ptr, n, max_row, ok_ptr, BLOCK: tl.constexpr):
    bad = tl.zeros((BLOCK,), dtype=tl.int32)
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        p = tl.load(pos_ptr + offs, mask=offs < n, other=0)
        bad += ((p < 0) | (p > max_row)).to(tl.int32)
    tl.store(ok_ptr, tl.sum(bad, axis=0) == 0)


def positions_in_range(positions: torch.Tensor, max_row: int) -> torch.Tensor:
    """A one-element bool tensor: every position lies in [0, max_row]."""
    ok = torch.empty(1, dtype=torch.bool, device=positions.device)
    _positions_in_range_kernel[(1,)](
        positions,
        positions.numel(),
        max_row,
        ok,
        BLOCK=1024,
        num_warps=_RANGE_NUM_WARPS,
    )
    return ok[0]
