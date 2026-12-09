# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""
Triton fused kernel: GemmaRMSNorm + RoPE + KV cache write for Qwen3-Next.

Accepts separate q, k, v tensors (after torch.split from QKVGParallelLinear):
  - Q: GemmaRMSNorm + neox RoPE → contiguous q_out
  - K: GemmaRMSNorm + neox RoPE → contiguous k_out + FP8 quant SHUFFLE cache write
  - V: FP8 quant + SHUFFLE cache write (no norm, no RoPE)

Returns freshly allocated contiguous (q_out, k_out).

With ``qkv_partials`` the q/k/v views are still unreduced: their GEMM
(aiter.gemm_a8w8_bpreshuffle_splitk_deferred) left the fp32 split-K partials,
which the kernel sums here exactly as aiter's standalone split-K reduce does and
writes back into q/k/v, so they read as if the reduce kernel had run.
"""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _splitk_reduced(ptr, split_stride, offs, NUM_SPLITS: tl.constexpr):
    # aiter's gemm_a8w8_splitk_reduce, element for element: an fp32 sum in split
    # order, rounded once to bf16 (round to nearest even).
    acc = tl.load(ptr + offs)
    for s in tl.static_range(1, NUM_SPLITS):
        acc += tl.load(ptr + s * split_stride + offs)
    return acc.to(tl.bfloat16)


@triton.jit
def _fused_qkv_norm_rope_cache_kernel(
    # Separate Q, K, V input pointers (may be strided views from torch.split)
    q_ptr,
    q_stride_t,
    k_ptr,
    k_stride_t,
    v_ptr,
    v_stride_t,
    # Contiguous output pointers
    q_out_ptr,
    k_out_ptr,
    # Norm weights
    qw_ptr,
    kw_ptr,
    # RoPE cos/sin caches: [max_pos, rotary_dim//2]
    cos_cache_ptr,
    sin_cache_ptr,
    cos_sin_stride_pos,
    # Positions
    pos_ptr,
    # KV cache pointers (SHUFFLE layout)
    k_cache_ptr,
    v_cache_ptr,
    # KV cache strides (5D SHUFFLE: [num_blocks, num_kv_heads, D//X, block_size, X])
    kc_stride_block,
    kc_stride_head,
    kc_stride_dx,
    kc_stride_slot,
    kc_stride_x,
    # V cache strides (5D SHUFFLE: [num_blocks, num_kv_heads, block_size//X, head_dim, X])
    vc_stride_block,
    vc_stride_head,
    vc_stride_sc,
    vc_stride_d,
    vc_stride_x,
    # KV scale pointers (per-token scales: [num_blocks, num_kv_heads, block_size])
    k_scale_ptr,
    v_scale_ptr,
    ks_stride_block,
    ks_stride_head,
    vs_stride_block,
    vs_stride_head,
    # Slot mapping
    slot_mapping_ptr,
    # M-RoPE parameters
    pos_stride_row,  # stride between position rows (for 2D positions)
    # Split-K partials of the packed row q/k/v slice (NUM_SPLITS > 0 only):
    # fp32 [NUM_SPLITS, >= T, row], and q/k/v's columns in that row.
    part_ptr,
    part_stride_split,
    part_stride_t,
    q_part_col,
    k_part_col,
    v_part_col,
    # Dimensions
    num_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    eps: tl.constexpr,
    # Cache layout
    BLOCK_SIZE: tl.constexpr,
    X_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    ROTARY_DIM_HALF: tl.constexpr,
    IS_FP8: tl.constexpr,
    FP8_AMAX: tl.constexpr,
    # M-RoPE section boundaries (cumulative)
    MROPE_S0: tl.constexpr = 0,
    MROPE_S1: tl.constexpr = 0,
    IS_MROPE: tl.constexpr = False,
    # Interleaved M-RoPE (Qwen3.5): frequency f takes h when f % 3 == 1 and
    # f < 3 * section_h, w when f % 3 == 2 and f < 3 * section_w, else t --
    # the rule triton_mrope.py and aiter's MRotaryEmbedding apply.
    MROPE_INTERLEAVED: tl.constexpr = False,
    MROPE_SH: tl.constexpr = 0,
    MROPE_SW: tl.constexpr = 0,
    NUM_SPLITS: tl.constexpr = 0,
):
    # Grid: (num_tokens * (num_heads + num_kv_heads),)
    pid = tl.program_id(0)
    total_heads = num_heads + num_kv_heads
    token_id = pid // total_heads
    head_id = pid % total_heads

    d_offs = tl.arange(0, BLOCK_D)

    if head_id < num_heads:
        # ============ Q head processing: GemmaRMSNorm + RoPE ============
        h = head_id
        # Input offset uses strided layout
        q_in_offset = token_id * q_stride_t + h * BLOCK_D

        # Load q from strided input
        if NUM_SPLITS > 0:
            q_part = part_ptr + token_id * part_stride_t + q_part_col + h * BLOCK_D
            q_red = _splitk_reduced(q_part, part_stride_split, d_offs, NUM_SPLITS)
            tl.store(q_ptr + q_in_offset + d_offs, q_red)
            q = q_red.to(tl.float32)
        else:
            q = tl.load(q_ptr + q_in_offset + d_offs).to(tl.float32)

        # GemmaRMSNorm: x * rsqrt(mean(x^2) + eps) * (1 + weight)
        variance = tl.sum(q * q, axis=0) / BLOCK_D
        q_normed = q * tl.math.rsqrt(variance + eps)
        qw = tl.load(qw_ptr + d_offs).to(tl.float32)
        q_normed = q_normed * (1.0 + qw)

        # RoPE (neox-style, partial rotary)
        rot_mask = d_offs < ROTARY_DIM
        first_half_mask = d_offs < ROTARY_DIM_HALF
        d_cos_idx = tl.where(
            first_half_mask,
            d_offs,
            tl.where(
                d_offs < ROTARY_DIM,
                d_offs - ROTARY_DIM_HALF,
                tl.zeros_like(d_offs),
            ),
        )

        if IS_MROPE:
            # M-RoPE: per-dim position selection based on mrope_section
            pos_t = tl.load(pos_ptr + 0 * pos_stride_row + token_id)
            pos_h = tl.load(pos_ptr + 1 * pos_stride_row + token_id)
            pos_w = tl.load(pos_ptr + 2 * pos_stride_row + token_id)
            if MROPE_INTERLEAVED:
                use_h = ((d_cos_idx % 3) == 1) & (d_cos_idx < MROPE_SH * 3)
                use_w = ((d_cos_idx % 3) == 2) & (d_cos_idx < MROPE_SW * 3)
                pos_per_dim = tl.where(use_h, pos_h, tl.where(use_w, pos_w, pos_t))
            else:
                pos_per_dim = tl.where(
                    d_cos_idx < MROPE_S0,
                    pos_t,
                    tl.where(d_cos_idx < MROPE_S1, pos_h, pos_w),
                )
            cos_base = pos_per_dim * cos_sin_stride_pos
        else:
            pos = tl.load(pos_ptr + token_id)
            cos_base = pos * cos_sin_stride_pos

        cos_vals = tl.load(
            cos_cache_ptr + cos_base + d_cos_idx, mask=rot_mask, other=1.0
        ).to(tl.float32)
        sin_vals = tl.load(
            sin_cache_ptr + cos_base + d_cos_idx, mask=rot_mask, other=0.0
        ).to(tl.float32)

        # Neox RoPE rotation in registers (no global memory scratch)
        gather_idx = tl.where(
            first_half_mask,
            d_offs + ROTARY_DIM_HALF,
            tl.where(d_offs < ROTARY_DIM, d_offs - ROTARY_DIM_HALF, d_offs),
        )
        if NUM_SPLITS > 0:
            # Other lanes wrote the reduced row; recompute it rather than read it.
            q_gathered_raw = _splitk_reduced(
                q_part, part_stride_split, gather_idx, NUM_SPLITS
            ).to(tl.float32)
        else:
            q_gathered_raw = tl.load(q_ptr + q_in_offset + gather_idx).to(tl.float32)
        qw_gathered = tl.load(qw_ptr + gather_idx).to(tl.float32)
        q_gathered_normed = (
            q_gathered_raw * tl.math.rsqrt(variance + eps) * (1.0 + qw_gathered)
        )
        q_rot = tl.where(first_half_mask, -q_gathered_normed, q_gathered_normed)
        q_rot = tl.where(rot_mask, q_rot, 0.0)

        q_roped = q_normed * cos_vals + q_rot * sin_vals

        # Write to contiguous q_out: [T, num_heads * BLOCK_D]
        q_out_offset = token_id * (num_heads * BLOCK_D) + h * BLOCK_D
        tl.store(
            q_out_ptr + q_out_offset + d_offs,
            q_roped.to(q_out_ptr.dtype.element_ty),
        )
    else:
        # ============ KV head processing ============
        kv_h = head_id - num_heads

        # --- K: GemmaRMSNorm + RoPE → contiguous k_out + cache write ---
        # Input offset uses strided layout
        k_in_offset = token_id * k_stride_t + kv_h * BLOCK_D
        if NUM_SPLITS > 0:
            k_part = part_ptr + token_id * part_stride_t + k_part_col + kv_h * BLOCK_D
            k_red = _splitk_reduced(k_part, part_stride_split, d_offs, NUM_SPLITS)
            tl.store(k_ptr + k_in_offset + d_offs, k_red)
            k = k_red.to(tl.float32)
        else:
            k = tl.load(k_ptr + k_in_offset + d_offs).to(tl.float32)

        # GemmaRMSNorm on k
        k_variance = tl.sum(k * k, axis=0) / BLOCK_D
        k_normed = k * tl.math.rsqrt(k_variance + eps)
        kw = tl.load(kw_ptr + d_offs).to(tl.float32)
        k_normed = k_normed * (1.0 + kw)

        # RoPE on k (neox-style, partial rotary)
        rot_mask = d_offs < ROTARY_DIM
        first_half_mask = d_offs < ROTARY_DIM_HALF
        d_cos_idx = tl.where(
            first_half_mask,
            d_offs,
            tl.where(
                d_offs < ROTARY_DIM, d_offs - ROTARY_DIM_HALF, tl.zeros_like(d_offs)
            ),
        )

        if IS_MROPE:
            pos_t = tl.load(pos_ptr + 0 * pos_stride_row + token_id)
            pos_h = tl.load(pos_ptr + 1 * pos_stride_row + token_id)
            pos_w = tl.load(pos_ptr + 2 * pos_stride_row + token_id)
            if MROPE_INTERLEAVED:
                use_h = ((d_cos_idx % 3) == 1) & (d_cos_idx < MROPE_SH * 3)
                use_w = ((d_cos_idx % 3) == 2) & (d_cos_idx < MROPE_SW * 3)
                pos_per_dim = tl.where(use_h, pos_h, tl.where(use_w, pos_w, pos_t))
            else:
                pos_per_dim = tl.where(
                    d_cos_idx < MROPE_S0,
                    pos_t,
                    tl.where(d_cos_idx < MROPE_S1, pos_h, pos_w),
                )
            cos_base = pos_per_dim * cos_sin_stride_pos
        else:
            pos = tl.load(pos_ptr + token_id)
            cos_base = pos * cos_sin_stride_pos

        cos_vals = tl.load(
            cos_cache_ptr + cos_base + d_cos_idx, mask=rot_mask, other=1.0
        ).to(tl.float32)
        sin_vals = tl.load(
            sin_cache_ptr + cos_base + d_cos_idx, mask=rot_mask, other=0.0
        ).to(tl.float32)

        # Neox RoPE rotation in registers
        gather_idx = tl.where(
            first_half_mask,
            d_offs + ROTARY_DIM_HALF,
            tl.where(d_offs < ROTARY_DIM, d_offs - ROTARY_DIM_HALF, d_offs),
        )
        if NUM_SPLITS > 0:
            k_gathered_raw = _splitk_reduced(
                k_part, part_stride_split, gather_idx, NUM_SPLITS
            ).to(tl.float32)
        else:
            k_gathered_raw = tl.load(k_ptr + k_in_offset + gather_idx).to(tl.float32)
        kw_gathered = tl.load(kw_ptr + gather_idx).to(tl.float32)
        k_gathered_normed = (
            k_gathered_raw * tl.math.rsqrt(k_variance + eps) * (1.0 + kw_gathered)
        )
        k_rot = tl.where(first_half_mask, -k_gathered_normed, k_gathered_normed)
        k_rot = tl.where(rot_mask, k_rot, 0.0)

        k_roped = k_normed * cos_vals + k_rot * sin_vals

        # Write to contiguous k_out: [T, num_kv_heads * BLOCK_D]
        k_out_offset = token_id * (num_kv_heads * BLOCK_D) + kv_h * BLOCK_D
        tl.store(
            k_out_ptr + k_out_offset + d_offs,
            k_roped.to(k_out_ptr.dtype.element_ty),
        )

        # --- V: load for cache write (no norm, no RoPE) ---
        v_in_offset = token_id * v_stride_t + kv_h * BLOCK_D
        if NUM_SPLITS > 0:
            v_part = part_ptr + token_id * part_stride_t + v_part_col + kv_h * BLOCK_D
            v = _splitk_reduced(v_part, part_stride_split, d_offs, NUM_SPLITS)
            tl.store(v_ptr + v_in_offset + d_offs, v)
        else:
            v = tl.load(v_ptr + v_in_offset + d_offs)

        # === KV cache write (SHUFFLE layout) ===
        slot = tl.load(slot_mapping_ptr + token_id).to(tl.int64)
        if slot >= 0:
            block_idx = slot // BLOCK_SIZE
            slot_in_block = slot % BLOCK_SIZE

            if IS_FP8:
                # FP8 per-token quantization for k
                k_abs_max = tl.max(tl.abs(k_roped), axis=0)
                k_scale = k_abs_max / FP8_AMAX
                k_scale = tl.where(k_scale == 0.0, 1.0, k_scale)
                k_quant = (k_roped / k_scale).to(k_cache_ptr.dtype.element_ty)

                tl.store(
                    k_scale_ptr
                    + block_idx * ks_stride_block
                    + kv_h * ks_stride_head
                    + slot_in_block,
                    k_scale,
                )
            else:
                k_quant = k_roped.to(k_cache_ptr.dtype.element_ty)

            # K cache SHUFFLE write: [num_blocks, num_kv_heads, head_dim//X, block_size, X]
            k_quant_2d = tl.reshape(k_quant, (BLOCK_D // X_SIZE, X_SIZE))
            dx_offs = tl.arange(0, BLOCK_D // X_SIZE).to(tl.int64)
            x_offs = tl.arange(0, X_SIZE).to(tl.int64)
            k_cache_ptrs = (
                k_cache_ptr
                + block_idx * kc_stride_block
                + kv_h * kc_stride_head
                + dx_offs[:, None] * kc_stride_dx
                + slot_in_block * kc_stride_slot
                + x_offs[None, :] * kc_stride_x
            )
            tl.store(k_cache_ptrs, k_quant_2d)

            if IS_FP8:
                # FP8 per-token quantization for v
                v_f32 = v.to(tl.float32)
                v_abs_max = tl.max(tl.abs(v_f32), axis=0)
                v_scale = v_abs_max / FP8_AMAX
                v_scale = tl.where(v_scale == 0.0, 1.0, v_scale)
                v_quant = (v_f32 / v_scale).to(v_cache_ptr.dtype.element_ty)

                tl.store(
                    v_scale_ptr
                    + block_idx * vs_stride_block
                    + kv_h * vs_stride_head
                    + slot_in_block,
                    v_scale,
                )
            else:
                v_quant = v.to(v_cache_ptr.dtype.element_ty)

            # V cache SHUFFLE write: [num_blocks, num_kv_heads, block_size//X, head_dim, X]
            slot_chunk = slot_in_block // X_SIZE
            x_off = slot_in_block % X_SIZE
            v_cache_ptrs = (
                v_cache_ptr
                + block_idx * vc_stride_block
                + kv_h * vc_stride_head
                + slot_chunk * vc_stride_sc
                + d_offs.to(tl.int64) * vc_stride_d
                + x_off * vc_stride_x
            )
            tl.store(v_cache_ptrs, v_quant)


def triton_fused_norm_rope_cache(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    positions: Tensor,
    q_norm: torch.nn.Module,
    k_norm: torch.nn.Module,
    rotary_emb: torch.nn.Module,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    k_cache: Tensor,
    v_cache: Tensor,
    k_scale: Tensor | None,
    v_scale: Tensor | None,
    slot_mapping: Tensor,
    kv_cache_dtype: str,
    qkv_partials: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """GemmaRMSNorm + RoPE + KV cache write for Qwen3-Next.

    Accepts separate q, k, v tensors (from QKVGParallelLinear split).
    Inputs may be strided views from torch.split.
    - Q: GemmaRMSNorm + RoPE → freshly allocated contiguous q_out
    - K: GemmaRMSNorm + RoPE → freshly allocated contiguous k_out
         + FP8 quant SHUFFLE cache write
    - V: FP8 quant SHUFFLE cache write (no norm, no RoPE)

    ``qkv_partials``: the claimed split-K partials (``aiter.splitk_partials``) of
    the bf16 packed row that q, k and v slice, which must then cover that whole
    row; they are reduced here and written back into q, k and v.

    Returns contiguous (q_out, k_out).
    """
    T = q.shape[0]
    eps = q_norm.variance_epsilon
    rotary_dim = rotary_emb.rotary_dim

    # Separate cos/sin caches: [max_pos, rotary_dim//2]
    cos_cache = rotary_emb.cos_cache.squeeze(-2).squeeze(-2)
    sin_cache = rotary_emb.sin_cache.squeeze(-2).squeeze(-2)

    is_fp8 = kv_cache_dtype == "fp8"
    # From the destination tensor, not the FP8 type this build prefers: a scale
    # is only right if it is the range of what receives it. K and V are two
    # views of one pool, so one answer covers both.
    fp8_amax = float(torch.finfo(k_cache.dtype).max)

    block_size = k_cache.shape[3]  # k_cache: [B, H, D//X, block_size, X]
    x_size = k_cache.shape[4]

    # Detect M-RoPE (2D positions: [3, num_tokens])
    is_mrope = positions.ndim == 2
    mrope_section = getattr(rotary_emb, "mrope_section", None)
    if is_mrope:
        assert mrope_section is not None, "M-RoPE requires rotary_emb.mrope_section"
        s0 = mrope_section[0]
        s1 = s0 + mrope_section[1]
        interleaved = bool(getattr(rotary_emb, "mrope_interleaved", False))
        sh, sw = mrope_section[1], mrope_section[2]
        pos_stride_row = positions.stride(0)
    else:
        s0 = 0
        s1 = 0
        interleaved = False
        sh = sw = 0
        pos_stride_row = 0

    # Allocate contiguous output tensors
    q_out = q.new_empty((T, num_heads * head_dim), dtype=q.dtype)
    k_out = k.new_empty((T, num_kv_heads * head_dim), dtype=k.dtype)

    total_heads = num_heads + num_kv_heads
    grid = (T * total_heads,)

    num_splits = 0
    part_cols = (0, 0, 0)
    if qkv_partials is not None:
        num_splits, _, row = qkv_partials.shape
        base = q.storage_offset()
        part_cols = tuple(t.storage_offset() - base for t in (q, k, v))
        if not (
            q.dtype == k.dtype == v.dtype == torch.bfloat16
            and q.stride(0) == k.stride(0) == v.stride(0) == row
            and q.untyped_storage().data_ptr() == k.untyped_storage().data_ptr()
            and q.untyped_storage().data_ptr() == v.untyped_storage().data_ptr()
            and base % row == 0
            and part_cols == (0, q.shape[-1], q.shape[-1] + k.shape[-1])
            and part_cols[2] + v.shape[-1] == row
            and qkv_partials.dtype == torch.float32
            and qkv_partials.shape[1] >= T
            and qkv_partials.stride()[1:] == (row, 1)
        ):
            raise ValueError(
                "qkv_partials must be the fp32 split-K partials of the bf16 packed "
                "[q | k | v] row that q, k and v slice"
            )

    _fused_qkv_norm_rope_cache_kernel[grid](
        q,
        q.stride(0),
        k,
        k.stride(0),
        v,
        v.stride(0),
        q_out,
        k_out,
        q_norm.weight,
        k_norm.weight,
        cos_cache,
        sin_cache,
        cos_cache.stride(0),
        positions,
        k_cache,
        v_cache,
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        k_cache.stride(4),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        v_cache.stride(3),
        v_cache.stride(4),
        k_scale if k_scale is not None else q,  # dummy pointer when no scale
        v_scale if v_scale is not None else q,
        k_scale.stride(0) if k_scale is not None and k_scale.dim() >= 1 else 0,
        k_scale.stride(1) if k_scale is not None and k_scale.dim() >= 2 else 0,
        v_scale.stride(0) if v_scale is not None and v_scale.dim() >= 1 else 0,
        v_scale.stride(1) if v_scale is not None and v_scale.dim() >= 2 else 0,
        slot_mapping,
        pos_stride_row,
        qkv_partials if qkv_partials is not None else q,  # dummy when unused
        qkv_partials.stride(0) if qkv_partials is not None else 0,
        qkv_partials.stride(1) if qkv_partials is not None else 0,
        *part_cols,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        eps=eps,
        BLOCK_SIZE=block_size,
        X_SIZE=x_size,
        BLOCK_D=head_dim,
        ROTARY_DIM=rotary_dim,
        ROTARY_DIM_HALF=rotary_dim // 2,
        IS_FP8=is_fp8,
        FP8_AMAX=fp8_amax,
        MROPE_S0=s0,
        MROPE_S1=s1,
        IS_MROPE=is_mrope,
        MROPE_INTERLEAVED=interleaved,
        MROPE_SH=sh,
        MROPE_SW=sw,
        NUM_SPLITS=num_splits,
    )

    return q_out, k_out


@triton.jit
def _layers_kv_norm_rope_cache_kernel(
    kv_ptr,  # [T, >= L * 2 * num_kv_heads * BLOCK_D]: layer l's K then V columns
    kv_stride_t,
    kv_layer_cols,  # columns between two layers' K
    kw_ptr,  # [L, BLOCK_D] the layers' k_norm weights
    cos_cache_ptr,
    sin_cache_ptr,
    cos_sin_stride_pos,
    pos_ptr,
    k_cache_ptr,  # layer 0's; layer l's at + cache_off[l] (elements)
    v_cache_ptr,
    cache_off_ptr,  # [L] int64: layer l's cache (K and V alike) past layer 0's
    kc_stride_block,
    kc_stride_head,
    kc_stride_dx,
    kc_stride_slot,
    kc_stride_x,
    vc_stride_block,
    vc_stride_head,
    vc_stride_sc,
    vc_stride_d,
    vc_stride_x,
    k_scale_ptr,
    v_scale_ptr,
    scale_off_ptr,  # [L] int64: layer l's scales past layer 0's
    ks_stride_block,
    ks_stride_head,
    vs_stride_block,
    vs_stride_head,
    slot_mapping_ptr,
    num_kv_heads: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    X_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    ROTARY_DIM_HALF: tl.constexpr,
    IS_FP8: tl.constexpr,
    FP8_AMAX: tl.constexpr,
):
    """`_fused_qkv_norm_rope_cache_kernel`'s KV heads (no query heads, no
    M-RoPE, no split-K partials) for every layer of a K/V-only write in one
    launch: program (token x kv head, layer). Each program is that kernel's
    for its layer, op for op, so the bytes are its."""
    pid = tl.program_id(0)
    layer = tl.program_id(1)
    token_id = pid // num_kv_heads
    kv_h = pid % num_kv_heads
    k_ptr = kv_ptr + layer * kv_layer_cols
    v_ptr = k_ptr + num_kv_heads * BLOCK_D
    k_stride_t = kv_stride_t
    v_stride_t = kv_stride_t
    kw_ptr = kw_ptr + layer * BLOCK_D
    cache_off = tl.load(cache_off_ptr + layer)
    k_cache_ptr = k_cache_ptr + cache_off
    v_cache_ptr = v_cache_ptr + cache_off
    if IS_FP8:
        scale_off = tl.load(scale_off_ptr + layer)
        k_scale_ptr = k_scale_ptr + scale_off
        v_scale_ptr = v_scale_ptr + scale_off

    d_offs = tl.arange(0, BLOCK_D)

    # --- K: GemmaRMSNorm + RoPE + cache write ---
    k_in_offset = token_id * k_stride_t + kv_h * BLOCK_D
    k = tl.load(k_ptr + k_in_offset + d_offs).to(tl.float32)

    # GemmaRMSNorm on k
    k_variance = tl.sum(k * k, axis=0) / BLOCK_D
    k_normed = k * tl.math.rsqrt(k_variance + eps)
    kw = tl.load(kw_ptr + d_offs).to(tl.float32)
    k_normed = k_normed * (1.0 + kw)

    # RoPE on k (neox-style, partial rotary)
    rot_mask = d_offs < ROTARY_DIM
    first_half_mask = d_offs < ROTARY_DIM_HALF
    d_cos_idx = tl.where(
        first_half_mask,
        d_offs,
        tl.where(d_offs < ROTARY_DIM, d_offs - ROTARY_DIM_HALF, tl.zeros_like(d_offs)),
    )
    pos = tl.load(pos_ptr + token_id)
    cos_base = pos * cos_sin_stride_pos
    cos_vals = tl.load(
        cos_cache_ptr + cos_base + d_cos_idx, mask=rot_mask, other=1.0
    ).to(tl.float32)
    sin_vals = tl.load(
        sin_cache_ptr + cos_base + d_cos_idx, mask=rot_mask, other=0.0
    ).to(tl.float32)

    gather_idx = tl.where(
        first_half_mask,
        d_offs + ROTARY_DIM_HALF,
        tl.where(d_offs < ROTARY_DIM, d_offs - ROTARY_DIM_HALF, d_offs),
    )
    k_gathered_raw = tl.load(k_ptr + k_in_offset + gather_idx).to(tl.float32)
    kw_gathered = tl.load(kw_ptr + gather_idx).to(tl.float32)
    k_gathered_normed = (
        k_gathered_raw * tl.math.rsqrt(k_variance + eps) * (1.0 + kw_gathered)
    )
    k_rot = tl.where(first_half_mask, -k_gathered_normed, k_gathered_normed)
    k_rot = tl.where(rot_mask, k_rot, 0.0)

    k_roped = k_normed * cos_vals + k_rot * sin_vals

    # --- V: as is ---
    v_in_offset = token_id * v_stride_t + kv_h * BLOCK_D
    v = tl.load(v_ptr + v_in_offset + d_offs)

    # === KV cache write (SHUFFLE layout) ===
    slot = tl.load(slot_mapping_ptr + token_id).to(tl.int64)
    if slot >= 0:
        block_idx = slot // BLOCK_SIZE
        slot_in_block = slot % BLOCK_SIZE

        if IS_FP8:
            k_abs_max = tl.max(tl.abs(k_roped), axis=0)
            k_scale = k_abs_max / FP8_AMAX
            k_scale = tl.where(k_scale == 0.0, 1.0, k_scale)
            k_quant = (k_roped / k_scale).to(k_cache_ptr.dtype.element_ty)

            tl.store(
                k_scale_ptr
                + block_idx * ks_stride_block
                + kv_h * ks_stride_head
                + slot_in_block,
                k_scale,
            )
        else:
            k_quant = k_roped.to(k_cache_ptr.dtype.element_ty)

        k_quant_2d = tl.reshape(k_quant, (BLOCK_D // X_SIZE, X_SIZE))
        dx_offs = tl.arange(0, BLOCK_D // X_SIZE).to(tl.int64)
        x_offs = tl.arange(0, X_SIZE).to(tl.int64)
        k_cache_ptrs = (
            k_cache_ptr
            + block_idx * kc_stride_block
            + kv_h * kc_stride_head
            + dx_offs[:, None] * kc_stride_dx
            + slot_in_block * kc_stride_slot
            + x_offs[None, :] * kc_stride_x
        )
        tl.store(k_cache_ptrs, k_quant_2d)

        if IS_FP8:
            v_f32 = v.to(tl.float32)
            v_abs_max = tl.max(tl.abs(v_f32), axis=0)
            v_scale = v_abs_max / FP8_AMAX
            v_scale = tl.where(v_scale == 0.0, 1.0, v_scale)
            v_quant = (v_f32 / v_scale).to(v_cache_ptr.dtype.element_ty)

            tl.store(
                v_scale_ptr
                + block_idx * vs_stride_block
                + kv_h * vs_stride_head
                + slot_in_block,
                v_scale,
            )
        else:
            v_quant = v.to(v_cache_ptr.dtype.element_ty)

        slot_chunk = slot_in_block // X_SIZE
        x_off = slot_in_block % X_SIZE
        v_cache_ptrs = (
            v_cache_ptr
            + block_idx * vc_stride_block
            + kv_h * vc_stride_head
            + slot_chunk * vc_stride_sc
            + d_offs.to(tl.int64) * vc_stride_d
            + x_off * vc_stride_x
        )
        tl.store(v_cache_ptrs, v_quant)


class LayersKvNormRopeCache:
    """`triton_fused_norm_rope_cache` of a K/V-only write (no query heads) for
    several layers at once, in one launch: the layers' K/V side by side in one
    row (layer l's K at column ``l * 2 * kv``, its V right after), one
    position and slot a row, one rotary table; each layer its own k_norm and
    cache. The same bytes as one call a layer.

    ``of`` checks that the layers fit (equal shapes, strides and dtypes, one
    eps and one rotary table, each layer's cache at a whole-element offset
    from the first's) and returns None otherwise. The offsets are taken once:
    the caches must stay where they are bound."""

    def __init__(self, kw, cache0, cache_off, scale_off, cos_cache, sin_cache, meta):
        self.kw, self.cache0 = kw, cache0
        self.cache_off, self.scale_off = cache_off, scale_off
        self.cos_cache, self.sin_cache, self.meta = cos_cache, sin_cache, meta

    @staticmethod
    def of(k_norms, rotary_embs, caches, num_kv_heads, head_dim, kv_cache_dtype):
        """``caches``: each layer's ``(k_cache, v_cache, k_scale, v_scale)``."""
        if not caches or any(c is None for c in caches):
            return None
        k0, v0, ks0, vs0 = caches[0]
        is_fp8 = kv_cache_dtype == "fp8"
        rot0 = rotary_embs[0]
        eps = k_norms[0].variance_epsilon
        for (k, v, ks, vs), norm, rot in zip(caches, k_norms, rotary_embs):
            if (
                k.shape != k0.shape
                or v.shape != v0.shape
                or k.stride() != k0.stride()
                or v.stride() != v0.stride()
                or k.dtype != k0.dtype
                or v.dtype != v0.dtype
                or norm.variance_epsilon != eps
                or tuple(norm.weight.shape) != (head_dim,)
                or rot.rotary_dim != rot0.rotary_dim
                or getattr(rot, "mrope_section", None) is not None
                or not torch.equal(rot.cos_cache, rot0.cos_cache)
                or not torch.equal(rot.sin_cache, rot0.sin_cache)
            ):
                return None
            # a layer's K and V the same whole number of elements past layer 0's
            elem = k0.element_size()
            dk = k.data_ptr() - k0.data_ptr()
            if (
                dk != v.data_ptr() - v0.data_ptr()
                or dk % elem
                or v.element_size() != elem
            ):
                return None
            if is_fp8:
                if ks is None or vs is None or ks.stride() != ks0.stride():
                    return None
                ds = ks.data_ptr() - ks0.data_ptr()
                if ds != vs.data_ptr() - vs0.data_ptr() or ds % ks0.element_size():
                    return None
        device = k0.device
        elem = k0.element_size()
        cache_off = torch.tensor(
            [(c[0].data_ptr() - k0.data_ptr()) // elem for c in caches],
            dtype=torch.int64,
            device=device,
        )
        scale_off = torch.tensor(
            [
                (
                    (c[2].data_ptr() - ks0.data_ptr()) // ks0.element_size()
                    if is_fp8
                    else 0
                )
                for c in caches
            ],
            dtype=torch.int64,
            device=device,
        )
        kw = torch.stack([n.weight.detach() for n in k_norms]).contiguous()
        meta = {
            "num_kv_heads": num_kv_heads,
            "eps": eps,
            "BLOCK_SIZE": k0.shape[3],
            "X_SIZE": k0.shape[4],
            "BLOCK_D": head_dim,
            "ROTARY_DIM": rot0.rotary_dim,
            "ROTARY_DIM_HALF": rot0.rotary_dim // 2,
            "IS_FP8": is_fp8,
            "FP8_AMAX": float(torch.finfo(k0.dtype).max),
        }
        cos0 = rot0.cos_cache.squeeze(-2).squeeze(-2)
        sin0 = rot0.sin_cache.squeeze(-2).squeeze(-2)
        return LayersKvNormRopeCache(
            kw, caches[0], cache_off, scale_off, cos0, sin0, meta
        )

    def write(self, kv: Tensor, positions: Tensor, slot_mapping: Tensor) -> None:
        """Every layer's K/V rows of ``kv`` ``[T, L * 2 * kv]`` into its cache."""
        k0, v0, ks0, vs0 = self.cache0
        num_layers = self.kw.shape[0]
        m = self.meta
        kv_cols = 2 * m["num_kv_heads"] * m["BLOCK_D"]
        T = kv.shape[0]
        assert kv.stride(1) == 1 and kv.shape[1] >= num_layers * kv_cols
        if T == 0:
            return
        fp8 = m["IS_FP8"]
        _layers_kv_norm_rope_cache_kernel[(T * m["num_kv_heads"], num_layers)](
            kv, kv.stride(0), kv_cols, self.kw, self.cos_cache, self.sin_cache,
            self.cos_cache.stride(0), positions, k0, v0, self.cache_off,
            *k0.stride(), *v0.stride(),
            ks0 if fp8 else kv, vs0 if fp8 else kv, self.scale_off,
            ks0.stride(0) if fp8 and ks0.dim() >= 1 else 0,
            ks0.stride(1) if fp8 and ks0.dim() >= 2 else 0,
            vs0.stride(0) if fp8 and vs0.dim() >= 1 else 0,
            vs0.stride(1) if fp8 and vs0.dim() >= 2 else 0,
            slot_mapping, **m,
        )  # fmt: skip
