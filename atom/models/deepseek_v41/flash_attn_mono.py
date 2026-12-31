# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DEP4 decode attention monokernel dispatchers for 32-layer SWA/REUSE layers."""

from __future__ import annotations

import torch
from aiter.ops import dsv41_attn_mono
from aiter.ops.flydsl.dep4 import active as dep4_active

from atom.config import get_current_atom_config
from atom.model_ops.attentions.deepseek_v41.a8w4_attention import (
    supports_fused_a8w4_attention,
)
from atom.model_ops.attentions.deepseek_v41.fp8_attention import (
    _split as _split_kv_planes,
)
from atom.model_ops.blockscale_kernels.quantization import FP8_DTYPE
from atom.model_ops.layernorm import DualRMSNormMXFP8
from atom.utils import forward_context
from atom.utils.region_graph import _recorder
from atom.utils.tbo.ubatching import tbo_active

from .flash_profile import is_flash_decode_step


def tr_hybrid_configured(ctx=None) -> bool:
    if ctx is None:
        ctx = forward_context.get_forward_context()
    if ctx.tr_graph is not None:
        return True
    try:
        atom_cfg = get_current_atom_config()
    except AssertionError:
        return False
    cg_mode = atom_cfg.compilation_config.cudagraph_mode
    return cg_mode is not None and cg_mode.uses_tr_hybrid()


def decode_mono_context_allowed(ctx) -> bool:
    fwd = ctx.context
    if fwd is None:
        return True
    if not is_flash_decode_step(fwd):
        return False
    mode = fwd.forward_mode
    return not (
        mode is not None
        and mode.use_cudagraph is False
        and not ctx.in_hipgraph
        and not torch.cuda.is_current_stream_capturing()
    )


def _common_swa_decode_eligible(
    layer,
    hidden: torch.Tensor,
    hidden_scale: torch.Tensor | None,
    cache,
    step,
    rope,
    queries,
    hidden_fp8: torch.Tensor | None,
    bucket_set,
) -> tuple[torch.Tensor, tuple[int, ...], int, object, torch.Tensor] | None:
    if (
        torch.compiler.is_compiling()
        or _recorder() is not None
        or tbo_active()
        or layer.compressor is not None
        or layer.indexer is not None
        or queries is not None
        or hidden_scale is None
        or not step.decode
        or not step.requests
        or not cache.packed
        or not cache.window_fp8
        or (layer.heads, layer.head_dim, layer.groups, layer.o_rank)
        != (64, 512, 8, 1024)
        or layer.wo_b.tp_size != 1
        or not layer._fuse_woa_quant
        or layer.wqkv_a.runs_bf16
        or layer.wq_b.runs_bf16
        or layer.wo_a.runs_bf16
        or layer.wo_b.runs_bf16
        or layer.wqkv_a.bias is not None
        or layer.wq_b.bias is not None
        or not isinstance(layer.qk_norm, DualRMSNormMXFP8)
        or rope.rope_dim != 64
    ):
        return None

    ctx = forward_context.get_forward_context()
    if tr_hybrid_configured(ctx) or not decode_mono_context_allowed(ctx):
        return None
    meta = ctx.attn_metadata
    if meta is not None and not isinstance(meta, dict) and meta.image_mask is not None:
        return None
    if int(step.max_q_len) != 6:
        return None

    x_src = hidden if hidden_fp8 is None else hidden_fp8
    if x_src.dtype != FP8_DTYPE:
        return None
    leading_shape = tuple(hidden.shape[:-1])
    num_tokens = hidden.shape[:-1].numel()
    if num_tokens not in bucket_set or int(step.running_tokens) != num_tokens:
        return None

    ring_const = dsv41_attn_mono.RING_CONST
    window = cache.geometry.window(layer.spec.layer_id, cache.num_pages)
    if (
        int(window.ring_slots) != ring_const
        or int(window.slot_rows) != ring_const
        or int(window.ring_stride) != ring_const
        or int(window.run_rows) != ring_const
        or int(window.ring_start) == 1
        or int(window.ring_start) < 0
    ):
        return None

    positions = cache.rope_positions(step)
    if positions.dtype != torch.int64:
        return None

    q_shape = (num_tokens, layer.heads, layer.head_dim)
    if not supports_fused_a8w4_attention(
        x_src.device, q_shape, layer.softmax_scale, rope
    ):
        return None
    return x_src, leading_shape, num_tokens, window, positions


def try_decode_qkv_q_mono(
    layer,
    hidden: torch.Tensor,
    hidden_scale: torch.Tensor | None,
    cache,
    step,
    rope,
    queries,
    hidden_fp8: torch.Tensor | None,
) -> torch.Tensor | None:
    """3-op front fusion (`wqkv_a + dual_rmsnorm_fused_kv_ring + wq_b_iod4`) for 144..384 tokens."""
    if not dsv41_attn_mono.sandwich_iod_enabled() or not dep4_active():
        return None
    checked = _common_swa_decode_eligible(
        layer,
        hidden,
        hidden_scale,
        cache,
        step,
        rope,
        queries,
        hidden_fp8,
        dsv41_attn_mono.QKV_Q_BUCKET_SET,
    )
    if checked is None:
        return None
    x_src, leading_shape, num_tokens, window, positions = checked
    ring_data, ring_scale = _split_kv_planes(
        cache.ring_view(layer.spec.layer_id), layer.head_dim
    )
    return dsv41_attn_mono.try_qkv_q_iod_mono(
        x_fp8=x_src.reshape(num_tokens, -1),
        x_scale=hidden_scale.reshape(num_tokens, -1),
        wqkv_w=layer.wqkv_a.weight,
        wqkv_ws=layer.wqkv_a.weight_scale,
        q_norm_w=layer.qk_norm.q_norm.weight,
        k_norm_w=layer.qk_norm.k_norm.weight,
        eps_q=layer.qk_norm.q_norm.eps,
        eps_k=layer.qk_norm.k_norm.eps,
        amax_floor=layer.qk_norm.amax_floor,
        wqb_w=layer.wq_b.weight,
        wqb_ws=layer.wq_b.weight_scale,
        cos_cache=rope.cos_cache,
        sin_cache=rope.sin_cache,
        positions=positions.flatten(),
        ring_data=ring_data.view(torch.uint8),
        ring_scale=ring_scale.view(torch.uint8),
        batch_ids=step.batch_ids,
        cu_seqlens_q=step.cu_seqlens_q,
        slots=step.slots,
        ring_start=int(window.ring_start),
        ring_slots=int(window.ring_slots),
        slot_rows=int(window.slot_rows),
        ring_stride=int(window.ring_stride),
        run_rows=int(window.run_rows),
        leading_shape=leading_shape,
    )


def try_decode_attn_mono(
    layer,
    hidden: torch.Tensor,
    hidden_scale: torch.Tensor | None,
    cache,
    step,
    rope,
    queries,
    hidden_fp8: torch.Tensor | None,
) -> torch.Tensor | None:
    """7-op full attention decode monokernel for 6..96 tokens."""
    if (
        not dsv41_attn_mono.enabled()
        or layer.wo_a.bias is not None
        or layer.wo_b.bias is not None
    ):
        return None
    checked = _common_swa_decode_eligible(
        layer,
        hidden,
        hidden_scale,
        cache,
        step,
        rope,
        queries,
        hidden_fp8,
        dsv41_attn_mono.BUCKET_SET,
    )
    if checked is None:
        return None
    x_src, leading_shape, num_tokens, window, positions = checked
    prefix, prefix_indptr, second, second_indptr = cache.attention_indices(
        layer.spec, step, a8w4=True
    )
    csa_data, csa_scale = _split_kv_planes(
        cache.main_view(layer.spec.kv_owner), layer.head_dim, torch.float8_e4m3fn
    )
    ring_data, ring_scale = _split_kv_planes(
        cache.ring_view(layer.spec.layer_id), layer.head_dim
    )
    return dsv41_attn_mono.try_attn_mono(
        x_fp8=x_src.reshape(num_tokens, -1),
        x_scale=hidden_scale.reshape(num_tokens, -1),
        wqkv_w=layer.wqkv_a.weight,
        wqkv_ws=layer.wqkv_a.weight_scale,
        q_norm_w=layer.qk_norm.q_norm.weight,
        k_norm_w=layer.qk_norm.k_norm.weight,
        eps_q=layer.qk_norm.q_norm.eps,
        eps_k=layer.qk_norm.k_norm.eps,
        amax_floor=layer.qk_norm.amax_floor,
        wqb_w=layer.wq_b.weight,
        wqb_ws=layer.wq_b.weight_scale,
        cos_cache=rope.cos_cache,
        sin_cache=rope.sin_cache,
        positions=positions.flatten(),
        ring_data=ring_data.view(torch.uint8),
        ring_scale=ring_scale.view(torch.uint8),
        batch_ids=step.batch_ids,
        cu_seqlens_q=step.cu_seqlens_q,
        slots=step.slots,
        ring_start=int(window.ring_start),
        ring_slots=int(window.ring_slots),
        slot_rows=int(window.slot_rows),
        ring_stride=int(window.ring_stride),
        run_rows=int(window.run_rows),
        csa_data=csa_data,
        csa_scale=csa_scale,
        kv_indptr_prefix=prefix_indptr,
        kv_indices_prefix=prefix,
        kv_indptr_extend=second_indptr,
        kv_indices_extend=second,
        attn_sink=layer.attn_sink,
        softmax_scale=layer.softmax_scale,
        woa_w=layer.wo_a.weight,
        woa_ws=layer.wo_a.weight_scale,
        wob_w=layer.wo_b.weight,
        wob_ws=layer.wo_b.weight_scale,
        leading_shape=leading_shape,
    )
