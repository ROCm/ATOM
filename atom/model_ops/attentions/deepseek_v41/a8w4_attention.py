# SPDX-License-Identifier: MIT
"""A8W4 attention over NVFP4 CSA and MXFP8 SWA source planes."""

import torch
from aiter.ops.mla_sparse_prefill import get_mla_sparse_prefill_v41_backend

from atom.model_ops.linear import native_group32_runs_bf16
from atom.utils import envs


def a8w4_attention_backend(query, softmax_scale, wo_a_runs_bf16):
    """Query before Q preparation; AITER owns all native backend eligibility.

    Return the AITER backend that serves A8W4 over the contiguous NVFP4 CSA /
    MXFP8 SWA planes, or None. Each contract is described with its own Q:
    "asm" is the fused Q/O entry, raw BF16 Q in (forward RoPE and MXFP8 quant
    in-kernel) and inverse-rotated MXFP8 O out, which feeds the group32 FP8
    `wo_a` GEMM directly, so it is not offered where `wo_a` runs BF16
    (``wo_a_runs_bf16``); "opus" reads MXFP8 Q with E8M0 scales and returns
    BF16 attention. AITER's public V4.1 capability API is a required
    dependency.
    """
    if envs.ATOM_DSV41_A8W4_ATTN == "off":
        return None
    shape = (query.shape[:-2].numel(), *query.shape[-2:])
    planes = {
        "unified_kv_dtype": torch.uint8,
        "softmax_scale": softmax_scale,
        "unified_kv_scale_dtype": torch.float8_e4m3fn,
        "kv_dtype": torch.float8_e4m3fn,
        "kv_scale_dtype": torch.float8_e8m0fnu,
        "layout": "contiguous",
    }
    if (
        not wo_a_runs_bf16
        and get_mla_sparse_prefill_v41_backend(
            query.device, shape, q_dtype=torch.bfloat16, **planes
        )
        == "asm"
    ):
        return "asm"
    if (
        get_mla_sparse_prefill_v41_backend(
            query.device,
            shape,
            q_dtype=torch.float8_e4m3fn,
            q_scale_dtype=torch.float8_e8m0fnu,
            **planes,
        )
        == "opus"
    ):
        return "opus"
    return None


def configured_a8w4_attention(config, device):
    """Check the target path for offline calibration compatibility.

    A one-token query tests whether this deployment can use A8W4 at all.
    Layer preparation still checks each live shape, including backend limits.
    This startup-only probe asks the same backend decision as attention,
    with the `wo_a` the layers will have.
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
    return (
        a8w4_attention_backend(query, model.head_dim**-0.5, native_group32_runs_bf16())
        is not None
    )
