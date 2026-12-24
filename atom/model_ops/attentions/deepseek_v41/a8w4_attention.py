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
    shape = (query.shape[:-2].numel(), *query.shape[-2:])
    return (
        _a8w4_backend(query.device, shape, softmax_scale, torch.float8_e4m3fn)
        is not None
    )


def supports_fused_a8w4_attention(
    device_or_query, q_shape_or_scale, scale_or_rope, rope=None, *, q_shape=None
):
    """Check the raw-Q, quantized-output ASM interface.

    Supports both ``(device, q_shape, softmax_scale, rope)`` and
    ``(query, softmax_scale, rope, *, q_shape=None)``. H16 uses the
    quantized-Q interface even when inverse RoPE is fused; never pass its
    buffers to the H64 raw-Q entry.
    """
    if rope is None:
        query = device_or_query
        softmax_scale = q_shape_or_scale
        rope_obj = scale_or_rope
        if getattr(query, "dtype", torch.bfloat16) != torch.bfloat16:
            return False
        raw_shape = query.shape if q_shape is None else q_shape
        shape = (
            raw_shape
            if len(raw_shape) == 3 and isinstance(raw_shape[0], int)
            else (
                int(torch.Size(raw_shape[:-2]).numel()),
                int(raw_shape[-2]),
                int(raw_shape[-1]),
            )
        )
        device = getattr(query, "device", None)
    else:
        device = device_or_query
        shape = tuple(q_shape_or_scale)
        softmax_scale = scale_or_rope
        rope_obj = rope
    if shape[-2] == 16:
        return False
    if "_fused_a8w4_supported" in globals():
        return _fused_a8w4_supported(
            device,
            shape,
            softmax_scale,
            rope_obj.rope_dim,
            rope_obj.cos_cache.dtype,
            rope_obj.sin_cache.dtype,
        )
    return (
        _a8w4_backend(
            device,
            shape,
            softmax_scale,
            torch.bfloat16,
            rope_dim=rope_obj.rope_dim,
            cos_dtype=rope_obj.cos_cache.dtype,
            sin_dtype=rope_obj.sin_cache.dtype,
        )
        == "asm"
    )


@functools.lru_cache
def _fused_a8w4_supported(
    device, q_shape, softmax_scale, rope_dim, cos_dtype, sin_dtype
):
    # Layers share this device/shape contract, including the projected row count.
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
