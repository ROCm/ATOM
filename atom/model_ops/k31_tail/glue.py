# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The released Kimi-K3.1 DSpark draft's K/V glue in one launch each (Triton).

* ``block_glue``: a block layer's q / k norm, RoPE, fp8 saturation and cache
  write, four launches before (34 us a layer at 54 rows, 20 of them RoPE's);
* ``context_store``: the same for the context rows of every layer at once, from
  one GEMM over the layers' stacked k / v weight rows, and the rows' ring tags:
  21 launches before.

The formulas and their roundings are those of the launches they replace (RMSNorm
in fp32 rounded to the activations' dtype, AITER's cached NeoX RoPE on the rounded
values, clamp, cast); the norm sums its squares in another order, so an element may
move by one step of its dtype. Both write a flat K and V plane of the window ring
(``Planes``).
"""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

HEADS = 16  # q heads a program


@triton.jit
def _norm_rope(lo, hi, w_lo, w_hi, cos, sin, eps, HD: tl.constexpr, act: tl.constexpr):
    """RMSNorm of heads given as their two halves [H, HD / 2], then NeoX RoPE."""
    r = tl.rsqrt(
        (tl.sum(lo * lo, axis=1) + tl.sum(hi * hi, axis=1))[:, None] / HD + eps
    )
    lo = (lo * r * w_lo).to(act).to(tl.float32)
    hi = (hi * r * w_hi).to(act).to(tl.float32)
    return (lo * cos - hi * sin).to(act), (hi * cos + lo * sin).to(act)


@triton.jit
def _to_cache(x, scale_ptr, fmax, FP8: tl.constexpr, out_ty: tl.constexpr):
    if FP8:
        x = x.to(tl.float32)
        # a NaN passes, as in torch.clamp
        x = tl.where(x < -fmax, -fmax, tl.where(x > fmax, fmax, x))
        x = x * (1 / tl.load(scale_ptr))
    return x.to(out_ty)


@triton.jit
def _store_kv(
    src,
    w_ptr,
    k_ptr,
    v_offset,
    scale_ptr,
    slot,
    cos,
    sin,
    eps,
    fmax,
    NKV: tl.constexpr,
    HD: tl.constexpr,
    FP8: tl.constexpr,
):
    """One row's [k | v] of one layer at ``src`` into ring slot ``slot`` (< 0: none)."""
    HALF: tl.constexpr = HD // 2
    d = tl.arange(0, HALF)[None, :]
    h = tl.arange(0, NKV)[:, None]
    ok = (slot >= 0) & (h >= 0) & (d >= 0)
    out_ty = k_ptr.dtype.element_ty
    dst = k_ptr + tl.maximum(slot, 0) * (NKV * HD) + h * HD + d
    k = src + h * HD + d
    lo, hi = _norm_rope(
        tl.load(k).to(tl.float32),
        tl.load(k + HALF).to(tl.float32),
        tl.load(w_ptr + d).to(tl.float32),
        tl.load(w_ptr + HALF + d).to(tl.float32),
        cos,
        sin,
        eps,
        HD,
        src.dtype.element_ty,
    )
    tl.store(dst, _to_cache(lo, scale_ptr, fmax, FP8, out_ty), mask=ok)
    tl.store(dst + HALF, _to_cache(hi, scale_ptr, fmax, FP8, out_ty), mask=ok)
    v = k + NKV * HD
    dst = dst + v_offset
    tl.store(dst, _to_cache(tl.load(v), scale_ptr, fmax, FP8, out_ty), mask=ok)
    tl.store(
        dst + HALF, _to_cache(tl.load(v + HALF), scale_ptr, fmax, FP8, out_ty), mask=ok
    )


@triton.jit
def _block_glue_kernel(
    qkv_ptr,
    positions_ptr,
    slots_ptr,
    q_out_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    k_ptr,
    scale_ptr,
    v_offset,
    qkv_stride,
    max_position,
    eps,
    fmax,
    NQ: tl.constexpr,
    NKV: tl.constexpr,
    HD: tl.constexpr,
    HEADS: tl.constexpr,
    FP8: tl.constexpr,
):
    """Row ``t``: ``HEADS`` q heads a program, its k and v in the last one."""
    t = tl.program_id(0)
    part = tl.program_id(1)
    HALF: tl.constexpr = HD // 2
    d = tl.arange(0, HALF)[None, :]
    pos = tl.minimum(tl.load(positions_ptr + t).to(tl.int64), max_position)
    cos = tl.load(cos_ptr + pos * HALF + d).to(tl.float32)
    sin = tl.load(sin_ptr + pos * HALF + d).to(tl.float32)
    row = qkv_ptr + t.to(tl.int64) * qkv_stride
    if part * HEADS >= NQ:
        slot = tl.load(slots_ptr + t).to(tl.int64)
        _store_kv(
            row + NQ * HD,
            kw_ptr,
            k_ptr,
            v_offset,
            scale_ptr,
            slot,
            cos,
            sin,
            eps,
            fmax,
            NKV,
            HD,
            FP8,
        )
        return
    h = part * HEADS + tl.arange(0, HEADS)[:, None]
    ok = (h < NQ) & (d >= 0)
    q = h * HD + d
    lo, hi = _norm_rope(
        tl.load(row + q, mask=ok, other=0.0).to(tl.float32),
        tl.load(row + q + HALF, mask=ok, other=0.0).to(tl.float32),
        tl.load(qw_ptr + d).to(tl.float32),
        tl.load(qw_ptr + HALF + d).to(tl.float32),
        cos,
        sin,
        eps,
        HD,
        qkv_ptr.dtype.element_ty,
    )
    out = q_out_ptr + t.to(tl.int64) * (NQ * HD) + q
    tl.store(out, lo, mask=ok)
    tl.store(out + HALF, hi, mask=ok)


@triton.jit
def _context_store_kernel(
    kv_ptr,
    positions_ptr,
    slots_ptr,
    tag_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    k_ptr,
    scale_ptr,
    layer_offset,
    v_offset,
    max_position,
    dump,
    eps,
    fmax,
    L: tl.constexpr,
    NKV: tl.constexpr,
    HD: tl.constexpr,
    FP8: tl.constexpr,
):
    """Row ``t`` of layer ``layer``; layer 0's program tags the row's ring slot with
    its position (`dspark_fused_prep._ring_tag_write_kernel`)."""
    t = tl.program_id(0)
    layer = tl.program_id(1)
    HALF: tl.constexpr = HD // 2
    d = tl.arange(0, HALF)[None, :]
    position = tl.load(positions_ptr + t).to(tl.int64)
    slot = tl.load(slots_ptr + t).to(tl.int64)
    pos = tl.minimum(position, max_position)
    cos = tl.load(cos_ptr + pos * HALF + d).to(tl.float32)
    sin = tl.load(sin_ptr + pos * HALF + d).to(tl.float32)
    row = kv_ptr + t.to(tl.int64) * (L * 2 * NKV * HD) + layer * (2 * NKV * HD)
    _store_kv(
        row,
        kw_ptr + layer * HD,
        k_ptr + layer.to(tl.int64) * layer_offset,
        v_offset,
        scale_ptr,
        slot,
        cos,
        sin,
        eps,
        fmax,
        NKV,
        HD,
        FP8,
    )
    if layer == 0:
        tl.store(tag_ptr + tl.where(slot >= 0, slot, dump), position.to(tl.int32))


class Planes(NamedTuple):
    """The ring's K and V planes as the stores address them: layer 0's K plane, flat
    ``[ring slots, kv heads, head dim]``; element offsets to the next layer's and to a
    layer's own V plane; the one scale of an fp8 ring."""

    k0: torch.Tensor
    layer_offset: int
    v_offset: int
    scale: torch.Tensor

    @property
    def fp8(self) -> bool:
        return self.k0.element_size() == 1

    @property
    def fmax(self) -> float:
        return float(torch.finfo(self.k0.dtype).max) if self.fp8 else 0.0


def planes_of(bindings, num_kv_heads: int, head_dim: int) -> tuple[Planes | None, str]:
    """``(Planes, "")`` for the layers' bound caches, or ``(None, why not)``."""
    k0 = bindings[0].k_cache
    if k0.dim() != 4 or tuple(k0.shape[2:]) != (num_kv_heads, head_dim):
        return None, f"cache of shape {tuple(k0.shape)}"
    if k0.dtype not in (torch.float8_e4m3fn, torch.bfloat16):
        return None, f"cache in {k0.dtype}"
    scale = bindings[0].k_scale
    if scale.numel() != 1 or scale.dtype != torch.float32:
        return None, "no single fp32 scale"
    offsets = []
    for b in bindings:
        for c in (b.k_cache, b.v_cache):
            if (c.shape, c.dtype) != (k0.shape, k0.dtype) or not c.is_contiguous():
                return None, "planes that differ or are not contiguous"
        if b.k_scale is not scale or b.v_scale is not scale:
            return None, "scales that differ"
        base = k0.data_ptr()
        offsets.append([c.data_ptr() - base for c in (b.k_cache, b.v_cache)])
    layer = offsets[1][0] if len(offsets) > 1 else 0
    v = offsets[0][1]
    if any(o != [i * layer, i * layer + v] for i, o in enumerate(offsets)):
        return None, "planes that are not one stride apart"
    size = k0.element_size()
    return Planes(k0, layer // size, v // size, scale), ""


def block_glue(
    qkv: torch.Tensor,  # [N, (NQ + 2 NKV) * HD]
    positions: torch.Tensor,  # [N]
    slots: torch.Tensor,  # [N] ring slots, < 0: not written
    q_weight: torch.Tensor,  # [HD]
    k_weight: torch.Tensor,  # [HD]
    eps: float,
    rope,  # AITER's RotaryEmbedding: cos_cache / sin_cache [positions, .., HD / 2]
    planes: Planes,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """q normed and rotated ``[N, NQ * HD]``; k normed and rotated, and v, saturated and
    written at ``slots``."""
    n = qkv.shape[0]
    q_out = qkv.new_empty((n, num_heads * head_dim))
    _block_glue_kernel[(n, -(-num_heads // HEADS) + 1)](
        qkv,
        positions,
        slots,
        q_out,
        q_weight,
        k_weight,
        rope.cos_cache,
        rope.sin_cache,
        planes.k0,
        planes.scale,
        planes.v_offset,
        qkv.stride(0),
        rope.cos_cache.shape[0] - 1,
        float(eps),
        planes.fmax,
        NQ=num_heads,
        NKV=num_kv_heads,
        HD=head_dim,
        HEADS=HEADS,
        FP8=planes.fp8,
        num_warps=1,
    )
    return q_out


def context_store(
    kv: torch.Tensor,  # [N, L * 2 * NKV * HD]: a row's [k | v] layer after layer
    positions: torch.Tensor,  # [N]
    slots: torch.Tensor,  # [N]
    tag_store: torch.Tensor,  # int32, one dump element past the ring's tags
    k_weights: torch.Tensor,  # [L, HD]
    eps: float,
    rope,
    planes: Planes,
    num_kv_heads: int,
    head_dim: int,
) -> None:
    """Every layer's K and V of the context rows, and their tags."""
    layers = k_weights.shape[0]
    _context_store_kernel[(kv.shape[0], layers)](
        kv,
        positions,
        slots,
        tag_store,
        k_weights,
        rope.cos_cache,
        rope.sin_cache,
        planes.k0,
        planes.scale,
        planes.layer_offset,
        planes.v_offset,
        rope.cos_cache.shape[0] - 1,
        tag_store.shape[0] - 1,
        float(eps),
        planes.fmax,
        L=layers,
        NKV=num_kv_heads,
        HD=head_dim,
        FP8=planes.fp8,
        num_warps=1,
    )
