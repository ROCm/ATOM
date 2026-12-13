# SPDX-License-Identifier: MIT
"""A8W4 attention over NVFP4 CSA and MXFP8 SWA source planes."""

import functools

import torch
from aiter.ops.mla_sparse_prefill import get_mla_sparse_prefill_v41_backend

from atom.utils import envs


def _a8w4_backend(device, q_shape, softmax_scale, q_dtype, **rope_metadata):
    return get_mla_sparse_prefill_v41_backend(
        device,
        q_shape,
        unified_kv_dtype=torch.uint8,
        softmax_scale=softmax_scale,
        q_dtype=q_dtype,
        q_scale_dtype=torch.float8_e8m0fnu,
        unified_kv_scale_dtype=torch.float8_e4m3fn,
        kv_dtype=torch.float8_e4m3fn,
        kv_scale_dtype=torch.float8_e8m0fnu,
        layout="contiguous",
        **rope_metadata,
    )


def supports_a8w4_attention(query, softmax_scale):
    """Query before Q preparation; AITER owns all native backend eligibility.

    Describe the contiguous quantized planes produced below, not the BF16
    input. AITER's public V4.1 capability API is a required dependency.
    """
    if envs.ATOM_DSV41_A8W4_ATTN == "off":
        return False
    shape = (query.shape[:-2].numel(), *query.shape[-2:])
    return (
        _a8w4_backend(query.device, shape, softmax_scale, torch.float8_e4m3fn)
        is not None
    )


def supports_fused_a8w4_attention(device, q_shape, softmax_scale, rope):
    """Check the raw-Q, quantized-output ASM interface."""
    return envs.ATOM_DSV41_A8W4_ATTN != "off" and _fused_a8w4_supported(
        device,
        q_shape,
        softmax_scale,
        rope.rope_dim,
        rope.cos_cache.dtype,
        rope.sin_cache.dtype,
    )


@functools.lru_cache
def _fused_a8w4_supported(
    device, q_shape, softmax_scale, rope_dim, cos_dtype, sin_dtype
):
    # Layers share this device/shape contract, including the projected row count.
    # Ask AITER whether ASM is a candidate before using its ASM-only RoPE kwargs.
    if _a8w4_backend(device, q_shape, softmax_scale, torch.bfloat16) != "asm":
        return False
    return (
        _a8w4_backend(
            device,
            q_shape,
            softmax_scale,
            torch.bfloat16,
            rope_dim=rope_dim,
            cos_dtype=cos_dtype,
            sin_dtype=sin_dtype,
        )
        == "asm"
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
    heads = model.num_attention_heads // tp
    shape = (1, heads, model.head_dim)
    scale = model.head_dim**-0.5
    if _a8w4_backend(device, shape, scale, torch.float8_e4m3fn) is not None:
        return True
    # Native V4.1 constructs contiguous BF16 RoPE tables. Match the
    # fused output's eight-head grouping when checking the new ASM ABI.
    return model.o_groups // tp * 8 == heads and _fused_a8w4_supported(
        device,
        shape,
        scale,
        model.qk_rope_head_dim,
        torch.bfloat16,
        torch.bfloat16,
    )
