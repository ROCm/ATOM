# SPDX-License-Identifier: MIT
"""Sparse attention over contiguous MXFP8 or NVFP4 CSA and MXFP8 SWA planes.

CSA and SWA have independent row spaces. A prefill's SWA source contains
the current batch's rings followed by the current chunk; decode uses the ring directly.
The fused MXFP8 path consumes the same independent data/scale planes.
Legacy packed rows remain accepted by the standalone wrappers.
"""

import torch
from aiter.ops.fused_norm_rope_attn_rope_cast import (
    fused_norm_rope_attn_rope_cast,
    is_fused_norm_rope_attn_rope_cast_supported,
)
from aiter.ops.mla_sparse_prefill import mla_sparse_prefill_v41

from atom.model_ops.blockscale_kernels.quantization import FP8_DTYPE
from atom.model_ops.v4_kernels import sparse_attn_v4_paged_2src_reference
from atom.utils.decorators import mark_trace

try:
    from aiter.ops.fused_norm_rope_attn_rope_cast import FusedAttentionTailPlan
except ImportError:  # AITER builds predating ROCm/aiter#9115.
    FusedAttentionTailPlan = None


def decode_tail_plan(step, ratio, query, pool, ring, prefix, pptr, extend, eptr):
    """Share a plan across layers reading this step's CSR pair for the same ratio."""
    # Older AITER wheels may expose the plan class without its eligibility API.
    supports = getattr(FusedAttentionTailPlan, "is_supported", None)
    if supports is None or not supports(query, pool, ring, prefix, extend):
        return None
    if step.tail_plans is None:
        step.tail_plans = {}
    if ratio not in step.tail_plans:
        # The constructor records the update after fill_step_indptrs on this stream.
        step.tail_plans[ratio] = FusedAttentionTailPlan(pptr, eptr)
    return step.tail_plans[ratio]


# Re-export the AITER predicate; the operator owns its capability rules.
fused_attention_available = is_fused_norm_rope_attn_rope_cast_supported


def _split(rows, dim, scale_dtype=torch.float8_e8m0fnu):
    """View the data and scale bytes for MXFP8 (D + D/32) or NVFP4
    (D/2 + D/16) rows without copying either source."""
    fp4 = scale_dtype == torch.float8_e4m3fn
    data_dtype = torch.uint8 if fp4 else FP8_DTYPE
    width = dim // 2 if fp4 else dim
    if isinstance(rows, tuple):
        values, scales = rows
        if not values.is_contiguous() or not scales.is_contiguous():
            raise ValueError("KV data and scale planes must each be contiguous")
        return values.view(data_dtype), scales.view(scale_dtype)
    return rows[:, :width].view(data_dtype), rows[:, width:].view(scale_dtype)


@mark_trace
def sparse_attn_v41_paged_2src(
    query,
    pool,
    kv_indices_prefix,
    kv_indptr_prefix,
    kv,
    kv_indices_extend,
    kv_indptr_extend,
    attn_sink,
    softmax_scale,
    out=None,
    *,
    pool_scale_dtype=torch.float8_e8m0fnu,
    num_kv_splits=None,
):
    """Sparse attention with MXFP8 queries: each token attends to its
    prefix rows of `pool` and its extend rows of `kv`.

    Args:
      query:   `(values [T, H, D] fp8, scales [T, H, D // 32] E8M0)`.
      pool:    CSA planes: MXFP8 `(data [rows, D], scale [rows, D // 32])`,
        or NVFP4 `(data [rows, D // 2], scale [rows, D // 16])`.
      kv:      the SWA pair: ring plus current chunk (prefill), or ring (decode).
        Both planes are contiguous; each source has its own CSR row space.
      kv_indices_* / kv_indptr_*: int32 CSR row lists into each source.
      out:     optional `[T, H, D]` bf16 output.
      pool_scale_dtype: E8M0 for MXFP8 CSA, or E4M3 for NVFP4 CSA.
      num_kv_splits: optional AITER split override; otherwise AITER chooses it.
    """
    values, scales = query
    dim = values.shape[-1]
    return mla_sparse_prefill_v41(
        values,
        scales,
        *_split(pool, dim, pool_scale_dtype),
        kv_indices_prefix,
        kv_indptr_prefix,
        *_split(kv, dim),
        kv_indices_extend,
        kv_indptr_extend,
        attn_sink,
        softmax_scale,
        out=out,
        num_kv_splits=num_kv_splits,
    )


@mark_trace
def fused_sparse_attn_v41_paged_2src(
    query,
    pool,
    kv_indices_prefix,
    kv_indptr_prefix,
    kv,
    kv_indices_extend,
    kv_indptr_extend,
    attn_sink,
    softmax_scale,
    *,
    rope,
    positions,
    out=None,
    out_scale=None,
    plan_context=None,
):
    """Raw BF16 Q to inverse-rotated MXFP8 output."""
    dim = query.shape[-1]
    pool = _split(pool, dim)
    kv = _split(kv, dim)
    tail_plan = None
    if plan_context is not None:
        step, ratio = plan_context
        tail_plan = decode_tail_plan(
            step,
            ratio,
            query,
            pool,
            kv,
            kv_indices_prefix,
            kv_indptr_prefix,
            kv_indices_extend,
            kv_indptr_extend,
        )
    output, output_scale, _ = fused_norm_rope_attn_rope_cast(
        query,
        *pool,
        kv_indices_prefix,
        kv_indptr_prefix,
        *kv,
        kv_indices_extend,
        kv_indptr_extend,
        attn_sink,
        softmax_scale,
        out=out,
        out_scale=out_scale,
        cos=rope.cos_cache,
        sin=rope.sin_cache,
        positions=positions.flatten(),
        q_is_rotated=False,
        q_norm=False,
        num_splits=0,
        **({"tail_plan": tail_plan} if tail_plan is not None else {}),
    )
    return output, output_scale


def dequantize_rows(values, scales):
    """MXFP8 `(values [..., D], scales [..., D // 32])` as fp32."""
    groups = values.float().unflatten(-1, (-1, 32))
    steps = torch.exp2(scales.view(torch.uint8).float() - 127)
    return (groups * steps[..., None]).flatten(-2)


def sparse_attn_v41_paged_2src_reference(
    query,
    pool,
    kv_indices_prefix,
    kv_indptr_prefix,
    kv,
    kv_indices_extend,
    kv_indptr_extend,
    attn_sink,
    softmax_scale,
):
    """The same attention on the dequantized rows, through V4's reference."""
    values, scales = query
    dim = values.shape[-1]
    return sparse_attn_v4_paged_2src_reference(
        dequantize_rows(values, scales),
        dequantize_rows(*_split(pool, dim)),
        kv_indices_prefix,
        kv_indptr_prefix,
        dequantize_rows(*_split(kv, dim)),
        kv_indices_extend,
        kv_indptr_extend,
        attn_sink,
        softmax_scale,
    )
