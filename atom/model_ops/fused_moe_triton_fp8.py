# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""128x128 block-FP8 experts on aiter's Triton MoE GEMM (moe_gemm_a8w8_blockscale).

aiter's gfx1250 fused_moe has no FP8 expert kernel, so Fp8MoEMethod runs
per_1x128 experts here on gfx1250. The weights keep their checkpoint bytes and
[gate | up] order; the kernel reads [E, K, N] views of them through strides.
"""

import torch
from aiter import ActivationType, QuantType, dtypes, get_hip_quant
from aiter.jit.utils.chip_info import get_gfx_runtime

_BLOCK = 128


def use_triton_blockscale_experts(quant_type: QuantType, use_ep: bool) -> bool:
    """Whether per_1x128 FP8 experts take the Triton path instead of fused_moe."""
    return (
        quant_type == QuantType.per_1x128
        and not use_ep
        and get_gfx_runtime() in ("gfx1250", "gfx1250-strict")
    )


def triton_blockscale_layout(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """[E, N, K] weight and [E, N/128, K/128] scale as the kernel's [E, K, N] views."""
    if scale.dtype != torch.float32:
        # e8m0 (ue8m0 checkpoints) restates as fp32 exactly.
        scale = scale.to(torch.float32)
    return weight.transpose(-2, -1), scale.transpose(-2, -1)


def identity_expert_map(num_experts: int, device: torch.device) -> torch.Tensor:
    """Expert ids map to themselves; the trailing -1 is the non-local sentinel."""
    return torch.cat(
        [
            torch.arange(num_experts, dtype=torch.int32),
            torch.tensor([-1], dtype=torch.int32),
        ]
    ).to(device)


def triton_blockscale_fused_experts(
    x: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
    *,
    activation: ActivationType = ActivationType.Silu,
    swiglu_limit: float = 0.0,
    apply_router_weight_on_input: bool = False,
    scheduled_tokens_gpu: torch.Tensor | None = None,
) -> torch.Tensor:
    """SiLU-gated experts: x -> GEMM1 -> act(gate) * up -> GEMM2, summed over top-k.

    ``w13`` / ``w2`` and their scales are the views from ``triton_blockscale_layout``.
    ``scheduled_tokens_gpu`` masks the rows past the real token count.
    """
    from aiter.ops.triton.fusions.fused_clamp_act_mul import fused_clamp_act_mul
    from aiter.ops.triton.moe.moe_op_gemm_a8w8_blockscale import (
        moe_gemm_a8w8_blockscale,
    )

    from atom.model_ops.fused_moe_triton import routing_from_dispatched

    if activation != ActivationType.Silu:
        raise NotImplementedError(
            f"block-FP8 Triton experts implement SiLU only, got {activation}"
        )
    assert x.ndim == 2 and x.dtype == torch.bfloat16
    num_experts, _, n2 = w13.shape
    assert n2 % (2 * _BLOCK) == 0, "gate and up halves must each be 128-aligned"

    routing_data, gather_idx, scatter_idx, _, _ = routing_from_dispatched(
        topk_weights,
        topk_ids,
        expert_map,
        num_experts,
        scheduled_tokens_gpu,
    )
    gammas = routing_data.gate_scal

    x_q, x_scale = get_hip_quant(QuantType.per_1x128)(x, quant_dtype=dtypes.fp8)
    gate_up = moe_gemm_a8w8_blockscale(
        x_q,
        w13,
        x_scale,
        w13_scale,
        routing_data=routing_data,
        gather_indx=gather_idx,
        gammas=gammas if apply_router_weight_on_input else None,
        out_dtype=x.dtype,
        per_row_x_scale=True,
    )
    inter_q, inter_scale = fused_clamp_act_mul(
        gate_up.view(-1, n2),
        swiglu_limit=swiglu_limit,
        activation="silu",
        dtype_quant=dtypes.fp8,
        quant_block_size=_BLOCK,
    )
    return moe_gemm_a8w8_blockscale(
        inter_q,
        w2,
        inter_scale,
        w2_scale,
        routing_data=routing_data,
        scatter_indx=scatter_idx,
        gammas=None if apply_router_weight_on_input else gammas,
        out_dtype=x.dtype,
        per_row_x_scale=True,
    )
