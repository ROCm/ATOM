# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The QSA prologues in one launch each, on gfx950.

- `qsa_gqa_prologue_fp8`: a decode step's Gemma RMSNorm of the Q / K heads
  (`DualRMSNorm`, ATOM's Triton `fused_qk_norm`), partial interleaved mRoPE
  (`qsa_apply_mrope`) and the per-(slot, head) FP8 K / V cache write
  (`qsa_store_quantized_rows`).
- `qsa_norm_rope` / `qsa_norm_rope_store_rows`: the indexer's Gemma RMSNorm
  (`GemmaRMSNorm`, aiter's `rmsnorm2d_fwd`) + mRoPE of the index Q, and of
  the pooled keys together with their store into the BF16 compressed cache
  (`qsa_store_rows`).

The expressions are those of the separate kernels (the shared `@triton.jit`
pieces: `_gemma_norm_mrope_head`, also the mono fallback draft's
`qsa_norm_rope_cache`, over `_rotate_mrope` and `_store_fp8_row`); the norm's
sum of squares is reduced in another order, so a rare element is one BF16
step off. A head's RoPE partner is gathered from its normalized row. One
program a (token, head), as `qsa_apply_mrope` launches.
"""

import torch
import triton
import triton.language as tl
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.triton.utils.fast_launch import fast_launch

from atom.model_ops.qwen4_exp.ops.qsa import (
    _FMT_FP8,
    FP8_MAX,
    _cache_format,
    _interleaved_mrope_axis,
    _mrope_cos_sin,
    _rotate_mrope,
    _store_fp8_row,
    rope_axis_stride,
)


@triton.jit
def _gemma_norm_mrope_head(
    src,
    weight_ptr,
    eps,
    cos_ptr,
    sin_ptr,
    token_positions_ptr,
    pos_axis_stride,
    dims,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    SECTION_H: tl.constexpr,
    SECTION_W: tl.constexpr,
):
    """Gemma RMSNorm (`1 + weight`) of the head at `src`, rounded to its
    dtype, then partial interleaved mRoPE at the token's positions
    (`token_positions_ptr`, its T row; H / W rows `pos_axis_stride` apart)."""
    dmask = dims < HEAD_DIM
    x = tl.load(src + dims, mask=dmask, other=0.0).to(tl.float32)
    w = tl.load(weight_ptr + dims, mask=dmask, other=0.0).to(tl.float32) + 1.0
    rstd = tl.rsqrt(tl.sum(x * x, 0) / HEAD_DIM + eps)
    normed = (x * rstd * w).to(src.dtype.element_ty)
    half = ROTARY_DIM // 2
    freq = dims % half
    axis = _interleaved_mrope_axis(freq, SECTION_H, SECTION_W)
    position = tl.load(token_positions_ptr + axis * pos_axis_stride)
    cos, sin = _mrope_cos_sin(cos_ptr, sin_ptr, position, freq, ROTARY_DIM, normed)
    paired = tl.where(dims < half, dims + half, dims - half)
    partner = tl.gather(normed, paired, axis=0).to(tl.float32)
    return _rotate_mrope(normed, partner, cos, sin, dims, ROTARY_DIM)


@triton.jit
def _qsa_gqa_prologue_fp8_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_q_ptr,
    q_weight_ptr,
    k_weight_ptr,
    eps,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    slots_ptr,
    k_cache_ptr,
    k_scale_ptr,
    v_cache_ptr,
    v_scale_ptr,
    q_token_stride,
    k_token_stride,
    v_token_stride,
    v_head_stride,
    pos_axis_stride,
    pos_token_stride,
    stride_cache_slot,
    stride_cache_head,
    stride_scale_slot,
    stride_scale_head,
    num_slots,
    Q_HEADS: tl.constexpr,
    K_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    SECTION_H: tl.constexpr,
    SECTION_W: tl.constexpr,
    FP8_MAX_C: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    dims = tl.arange(0, BLOCK_D)
    dmask = dims < HEAD_DIM
    is_q = head < Q_HEADS
    if is_q:
        src = q_ptr + token * q_token_stride + head * HEAD_DIM
        weight_ptr = q_weight_ptr
    else:
        src = k_ptr + token * k_token_stride + (head - Q_HEADS) * HEAD_DIM
        weight_ptr = k_weight_ptr
    result = _gemma_norm_mrope_head(
        src,
        weight_ptr,
        eps,
        cos_ptr,
        sin_ptr,
        pos_ptr + token * pos_token_stride,
        pos_axis_stride,
        dims,
        HEAD_DIM,
        ROTARY_DIM,
        SECTION_H,
        SECTION_W,
    )
    if is_q:
        tl.store(
            out_q_ptr + (token * Q_HEADS + head) * HEAD_DIM + dims, result, mask=dmask
        )
    else:
        kv_head = head - Q_HEADS
        slot = tl.load(slots_ptr + token)
        if (slot >= 0) & (slot < num_slots):
            slot = slot.to(tl.int64)
            cache_offset = slot * stride_cache_slot + kv_head * stride_cache_head + dims
            scale_offset = slot * stride_scale_slot + kv_head * stride_scale_head
            _store_fp8_row(
                k_cache_ptr,
                k_scale_ptr,
                cache_offset,
                scale_offset,
                result.to(tl.float32),
                dmask,
                FP8_MAX_C,
            )
            value = tl.load(
                v_ptr + token * v_token_stride + kv_head * v_head_stride + dims,
                mask=dmask,
                other=0.0,
            ).to(tl.float32)
            _store_fp8_row(
                v_cache_ptr,
                v_scale_ptr,
                cache_offset,
                scale_offset,
                value,
                dmask,
                FP8_MAX_C,
            )


_qsa_gqa_prologue_fp8 = fast_launch(
    _qsa_gqa_prologue_fp8_kernel, by_specialization=True
)


@triton.jit
def _qsa_norm_rope_kernel(
    x_ptr,
    weight_ptr,
    eps,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    dst_ptr,
    slots_ptr,
    x_token_stride,
    x_head_stride,
    pos_axis_stride,
    pos_token_stride,
    dst_slot_stride,
    dst_head_stride,
    num_slots,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    SECTION_H: tl.constexpr,
    SECTION_W: tl.constexpr,
    IS_CACHE_STORE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """`_gemma_norm_mrope_head` of one (token, head): to row `token` of a
    dense output, or (IS_CACHE_STORE) to cache slot `slots[token]`, skipping
    negative / out-of-range slots."""
    token = tl.program_id(0)
    head = tl.program_id(1)
    if IS_CACHE_STORE:
        slot = tl.load(slots_ptr + token)
        if (slot < 0) | (slot >= num_slots):
            return
        dst = dst_ptr + slot.to(tl.int64) * dst_slot_stride + head * dst_head_stride
    else:
        dst = dst_ptr + (token * NUM_HEADS + head) * HEAD_DIM
    dims = tl.arange(0, BLOCK_D)
    result = _gemma_norm_mrope_head(
        x_ptr + token * x_token_stride + head * x_head_stride,
        weight_ptr,
        eps,
        cos_ptr,
        sin_ptr,
        pos_ptr + token * pos_token_stride,
        pos_axis_stride,
        dims,
        HEAD_DIM,
        ROTARY_DIM,
        SECTION_H,
        SECTION_W,
    )
    tl.store(dst + dims, result.to(dst_ptr.dtype.element_ty), mask=dims < HEAD_DIM)


_qsa_norm_rope = fast_launch(_qsa_norm_rope_kernel, by_specialization=True)


def qsa_prologue_arch_supported() -> bool:
    """Whether this GPU takes the fused prologues: gfx950, the arch they are
    tested and measured on. Elsewhere (gfx1250's QSA ops among them) the
    separate kernels run."""
    return get_gfx_runtime() == "gfx950"


def qsa_norm_rope_supported(rotary_emb) -> bool:
    """Whether `qsa_norm_rope` serves this RoPE on this GPU: interleaved mRoPE
    (whose sections `get_rope` always sets), on gfx950."""
    return qsa_prologue_arch_supported() and getattr(
        rotary_emb, "mrope_interleaved", False
    )


def qsa_gqa_prologue_supported(rotary_emb, k_scale) -> bool:
    """Whether `qsa_gqa_prologue_fp8` serves a layer: `qsa_norm_rope`'s RoPE
    rule, and a quantized K/V cache (a QSA KV cache is BF16 or FP8, and only
    FP8 has scales)."""
    return qsa_norm_rope_supported(rotary_emb) and k_scale is not None


def _check_norm_rope_inputs(x, weight):
    """`(num_tokens, num_heads, head_dim)` of `qsa_norm_rope`'s `x`."""
    if x.ndim != 3:
        raise ValueError("x must be [tokens, heads, dim]")
    num_tokens, num_heads, head_dim = x.shape
    if x.stride(-1) != 1:
        raise ValueError("x must have a unit inner stride")
    if weight.shape != (head_dim,):
        raise ValueError("the norm weight must be [dim]")
    return num_tokens, num_heads, head_dim


def _launch_norm_rope(
    x, weight, eps, rotary_emb, positions, dst, slots, dst_strides, num_slots
):
    num_tokens, num_heads, head_dim = x.shape
    sections = rotary_emb.mrope_section
    _qsa_norm_rope[(num_tokens, num_heads)](
        x,
        weight,
        eps,
        rotary_emb.cos_cache,
        rotary_emb.sin_cache,
        positions,
        dst,
        dst if slots is None else slots,
        x.stride(0),
        x.stride(1),
        rope_axis_stride(positions, num_tokens),
        positions.stride(-1),
        *dst_strides,
        num_slots,
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        ROTARY_DIM=rotary_emb.rotary_dim,
        SECTION_H=sections[1],
        SECTION_W=sections[2],
        IS_CACHE_STORE=slots is not None,
        BLOCK_D=1 << (head_dim - 1).bit_length(),
        # One (token, head) a program, launched as `qsa_apply_mrope` is.
        num_warps=1,
        enable_fp_fusion=False,
    )


def qsa_norm_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    rotary_emb,
    positions: torch.Tensor,
) -> torch.Tensor:
    """Gemma RMSNorm (`1 + weight`) + interleaved mRoPE of `x` `(num_tokens,
    num_heads, head_dim)` (unit inner stride) in one launch, the arithmetic
    of `GemmaRMSNorm` + `qsa_apply_mrope`: a new `(num_tokens, num_heads,
    head_dim)` tensor."""
    num_tokens, num_heads, head_dim = _check_norm_rope_inputs(x, weight)
    out = torch.empty(num_tokens, num_heads, head_dim, dtype=x.dtype, device=x.device)
    if num_tokens:
        _launch_norm_rope(x, weight, eps, rotary_emb, positions, out, None, (0, 0), 0)
    return out


def qsa_norm_rope_store_rows(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    rotary_emb,
    positions: torch.Tensor,
    cache: torch.Tensor,
    slots: torch.Tensor,
) -> None:
    """`qsa_norm_rope`, each token's heads written straight into slot
    `slots[token]` of the BF16 `cache` `(num_pages, page_size, num_heads,
    head_dim)`, as `qsa_store_rows` writes (negative slots skipped). An FP8
    cache keeps per-row scales this store does not write
    (`qsa_store_quantized_rows`), so it is refused."""
    num_tokens, num_heads, head_dim = _check_norm_rope_inputs(x, weight)
    if slots.shape[0] < num_tokens:
        raise ValueError("a cache store needs a slot for every row")
    if (
        cache.ndim != 4
        or cache.shape[2] != num_heads
        or cache.shape[3] != head_dim
        or cache.stride(-1) != 1
    ):
        raise ValueError(
            "cache must be [pages, page, heads, dim] like x, contiguous in dim"
        )
    if cache.dtype != torch.bfloat16:
        raise ValueError("cache must be BF16: an FP8 cache needs its row scales")
    cache_slots = cache.view(-1, num_heads, head_dim)
    if num_tokens:
        _launch_norm_rope(
            x,
            weight,
            eps,
            rotary_emb,
            positions,
            cache_slots,
            slots,
            cache_slots.stride()[:2],
            cache_slots.shape[0],
        )


def qsa_gqa_prologue_fp8(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    rotary_emb,
    positions: torch.Tensor,
    slots: torch.Tensor,
    k_cache: torch.Tensor,
    k_scale: torch.Tensor,
    v_cache: torch.Tensor,
    v_scale: torch.Tensor,
) -> torch.Tensor:
    """Gemma-normed + rotated Q `(num_tokens, num_heads, head_dim)`; K / V go
    to the FP8 cache with their per-(slot, head) scales.

    q `(num_tokens, num_heads * head_dim)` and k `(num_tokens, num_kv_heads *
    head_dim)` with unit inner strides (packed token strides allowed); v
    `(num_tokens, num_kv_heads, head_dim)`.
    """
    if q.ndim != 2 or k.ndim != 2 or v.ndim != 3:
        raise ValueError("q / k must be [tokens, heads * dim], v [tokens, heads, dim]")
    num_tokens = q.shape[0]
    num_kv_heads, head_dim = v.shape[1], v.shape[2]
    num_heads = q.shape[1] // head_dim
    if (
        q.shape[1] != num_heads * head_dim
        or tuple(k.shape) != (num_tokens, num_kv_heads * head_dim)
        or v.shape[0] != num_tokens
    ):
        raise ValueError("q, k and v disagree on tokens, heads or head_dim")
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        raise ValueError("q, k and v must be contiguous in the head dim")
    if q_weight.shape != (head_dim,) or k_weight.shape != (head_dim,):
        raise ValueError("the Q / K norm weights must be [head_dim]")
    if (
        _cache_format(k_cache, k_scale) != _FMT_FP8
        or _cache_format(v_cache, v_scale) != _FMT_FP8
    ):
        raise ValueError("the fused prologue writes an FP8 K/V cache")
    if (
        k_cache.ndim != 4
        or tuple(k_cache.shape[2:]) != (num_kv_heads, head_dim)
        or k_cache.stride(-1) != 1
        or v_cache.shape != k_cache.shape
    ):
        raise ValueError(
            "K/V caches must be [pages, page, kv_heads, dim], dim-contiguous"
        )
    if k_scale.shape != k_cache.shape[:3] or v_scale.shape != k_scale.shape:
        raise ValueError("K/V scales must be [pages, page, kv_heads]")
    axis_stride = rope_axis_stride(positions, num_tokens)
    if slots.shape[0] < num_tokens:
        raise ValueError("slot mapping is shorter than the tokens")
    # `(num_slots, num_kv_heads, ...)` views of the paged caches and scales.
    k_cache_slots = k_cache.view(-1, num_kv_heads, head_dim)
    v_cache_slots = v_cache.view(k_cache_slots.shape)
    k_scale_slots = k_scale.view(-1, num_kv_heads)
    v_scale_slots = v_scale.view(k_scale_slots.shape)
    if (
        v_cache_slots.stride() != k_cache_slots.stride()
        or v_scale_slots.stride() != k_scale_slots.stride()
    ):
        raise ValueError("the K and V caches (and scales) must share a layout")
    query = torch.empty(num_tokens, num_heads, head_dim, dtype=q.dtype, device=q.device)
    if num_tokens == 0:
        return query
    sections = rotary_emb.mrope_section
    _qsa_gqa_prologue_fp8[(num_tokens, num_heads + num_kv_heads)](
        q,
        k,
        v,
        query,
        q_weight,
        k_weight,
        eps,
        rotary_emb.cos_cache,
        rotary_emb.sin_cache,
        positions,
        slots,
        k_cache_slots,
        k_scale_slots,
        v_cache_slots,
        v_scale_slots,
        q.stride(0),
        k.stride(0),
        v.stride(0),
        v.stride(1),
        axis_stride,
        positions.stride(-1),
        k_cache_slots.stride(0),
        k_cache_slots.stride(1),
        k_scale_slots.stride(0),
        k_scale_slots.stride(1),
        k_cache_slots.shape[0],
        Q_HEADS=num_heads,
        K_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        ROTARY_DIM=rotary_emb.rotary_dim,
        SECTION_H=sections[1],
        SECTION_W=sections[2],
        FP8_MAX_C=FP8_MAX,
        BLOCK_D=1 << (head_dim - 1).bit_length(),
        # One (token, head) a program, launched as `qsa_apply_mrope` is.
        num_warps=1,
        enable_fp_fusion=False,
    )
    return query
