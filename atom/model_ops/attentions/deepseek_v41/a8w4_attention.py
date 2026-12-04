# SPDX-License-Identifier: MIT
"""A8W4 attention over NVFP4 CSA and MXFP8 SWA source planes."""

import torch
from aiter.ops.mla_sparse_prefill import get_mla_sparse_prefill_v41_backend

from atom.utils import envs

try:
    from aiter.ops.mla_sparse_prefill_v41_asm import _asm_sparse_prefill_v41
except ImportError:
    _asm_sparse_prefill_v41 = None


def _a8w4_backend(query, softmax_scale, q_dtype, q_shape=None):
    if envs.ATOM_DSV41_A8W4_ATTN == "off":
        return None
    if q_shape is None:
        q_shape = (query.shape[:-2].numel(), *query.shape[-2:])
    return get_mla_sparse_prefill_v41_backend(
        query.device,
        q_shape,
        unified_kv_dtype=torch.uint8,
        softmax_scale=softmax_scale,
        q_dtype=q_dtype,
        q_scale_dtype=torch.float8_e8m0fnu,
        unified_kv_scale_dtype=torch.float8_e4m3fn,
        kv_dtype=torch.float8_e4m3fn,
        kv_scale_dtype=torch.float8_e8m0fnu,
        layout="contiguous",
    )


def supports_a8w4_attention(query, softmax_scale):
    """Query before Q preparation; AITER owns all native backend eligibility.

    Describe the contiguous quantized planes produced below, not the BF16
    input. AITER's public V4.1 capability API is a required dependency.
    """
    return _a8w4_backend(query, softmax_scale, torch.float8_e4m3fn) is not None


def supports_fused_a8w4_attention(query, softmax_scale, rope, *, q_shape=None):
    """Check the raw-Q, quantized-output ASM interface."""
    return (
        _asm_sparse_prefill_v41 is not None
        and query.dtype == torch.bfloat16
        and rope.rope_dim == 64
        and rope.cos_cache.dtype == rope.sin_cache.dtype == torch.bfloat16
        and _a8w4_backend(query, softmax_scale, torch.bfloat16, q_shape) == "asm"
    )


def configured_a8w4_attention(config, device):
    """Check the target path for offline calibration compatibility.

    A one-token query tests whether this deployment can use A8W4 at all.
    Layer preparation still checks each live shape, including backend limits.
    This startup-only probe uses the same capability query as attention.
    """
    if config.kv_cache_dtype != "fp4" or envs.ATOM_DSV41_A8W4_ATTN == "off":
        return False
    model = config.hf_config
    tp = 1 if config.enable_dp_attention else config.tensor_parallel_size
    device = (
        torch.device("cuda", device)
        if isinstance(device, int)
        else torch.device(device)
    )
    query = torch.empty(
        (1, model.num_attention_heads // tp, model.head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    scale = model.head_dim**-0.5
    if supports_a8w4_attention(query, scale):
        return True
    # Native V4.1 constructs contiguous BF16 RoPE tables. Match the
    # fused output's eight-head grouping when checking the new ASM ABI.
    return (
        _asm_sparse_prefill_v41 is not None
        and getattr(model, "qk_rope_head_dim", None) == 64
        and getattr(model, "o_groups", 0) // tp * 8 == query.shape[-2]
        and _a8w4_backend(query, scale, torch.bfloat16) == "asm"
    )
