# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Muse Spark's preselected, top-1 BF16 expert slots on gfx1250."""

import torch
from aiter import ActivationType
from aiter.ops.shuffle import interleave_gate_up_rows
from aiter.ops.triton.moe.moe_op_gemm_a16w16 import moe_gemm_a16w16
from aiter.ops.triton.moe.reduce import reduce_grouped

from atom.model_ops.fused_moe_triton import routing_from_dispatched
from atom.model_ops.moe import UnquantizedFusedMoEMethod
from atom.utils.custom_register import direct_register_custom_op


class MuseSparkBF16MoEMethod(UnquantizedFusedMoEMethod):
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # The Gluon GEMMs read row-major E,K,N, with GUGU columns in GEMM1.
        layer.w13_weight.data = (
            interleave_gate_up_rows(layer.w13_weight.data).transpose(1, 2).contiguous()
        )
        layer.w2_weight.data = layer.w2_weight.data.transpose(1, 2).contiguous()
        if getattr(layer, "expert_map", None) is not None:
            return
        experts = layer.w13_weight.shape[0]
        expert_map = torch.arange(
            experts + 1, device=layer.w13_weight.device, dtype=torch.int32
        )
        expert_map[-1] = -1
        layer.register_buffer("bf16_slot_expert_map", expert_map, persistent=False)

    def apply(
        self,
        layer,
        x,
        topk_weights,
        topk_ids,
        global_num_experts=-1,
        expert_map=None,
        apply_router_weight_on_input=False,
        activation=ActivationType.Silu,
        prefix="",
        x_scale=None,
        scheduled_tokens_gpu=None,
    ):
        if (
            topk_ids.shape[1] != 1
            or apply_router_weight_on_input
            or activation != ActivationType.Silu
            or x_scale is not None
            or scheduled_tokens_gpu is not None
        ):
            raise NotImplementedError(
                "gfx1250 Muse BF16 experts require unquantized, preselected top-1 SiLU slots."
            )
        route, gather, scatter, valid, _ = routing_from_dispatched(
            topk_weights,
            topk_ids,
            layer.bf16_slot_expert_map if expert_map is None else expert_map,
            layer.w13_weight.shape[0],
            None,
        )
        intermediate = moe_gemm_a16w16(
            x,
            layer.w13_weight,
            routing_data=route,
            gather_indx=gather,
            apply_swiglu=True,
            alpha=1.0,
            limit=None,
            swiglu_add_residual=False,
        )
        output = moe_gemm_a16w16(
            intermediate,
            layer.w2_weight,
            routing_data=route,
            scatter_indx=scatter if expert_map is None else None,
            gammas=route.gate_scal,
        )
        if expert_map is None:
            return output
        # Restore preselected slots and write zero for experts owned by another rank.
        return reduce_grouped(
            output.unsqueeze(0),
            scatter.view(-1, 1),
            torch.empty_like(output),
            indx_valid=valid.view(-1, 1),
        )


def _bf16_slots_ep_fake(
    x: torch.Tensor,
    ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    expert_map: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((ids.numel(), x.shape[1]))


def _bf16_slots_ep(
    x: torch.Tensor,
    ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    expert_map: torch.Tensor,
) -> torch.Tensor:
    """``MuseSparkBF16MoEMethod.apply`` over the top-k ids themselves: one row
    per token in ``x`` (GEMM1 reads row ``gate // top_k``), unweighted output
    rows in token-major, slot-minor order, zeros for another rank's experts.

    Gate ``row * top_k + slot`` is the gate the pre-expanded top-1 slots had,
    so the sort, the tiles and every output row match that path."""
    from aiter.ops.flydsl.grouped_moe_gfx1250 import _slot_unit_weights

    if ids.numel() == 0:
        return _bf16_slots_ep_fake(x, ids, w13, w2, expert_map)
    tokens, topk = ids.shape
    route, gather, scatter, valid, _ = routing_from_dispatched(
        _slot_unit_weights(tokens, topk, x.device),
        ids,
        expert_map,
        w13.shape[0],
        None,
    )
    intermediate = moe_gemm_a16w16(
        x,
        w13,
        routing_data=route,
        gather_indx=gather,
        apply_swiglu=True,
        alpha=1.0,
        limit=None,
        swiglu_add_residual=False,
    )
    output = moe_gemm_a16w16(
        intermediate, w2, routing_data=route, gammas=route.gate_scal
    )
    return reduce_grouped(
        output.unsqueeze(0),
        scatter.view(-1, 1),
        torch.empty_like(output),
        indx_valid=valid.view(-1, 1),
    )


muse_bf16_slots_ep = direct_register_custom_op(
    "muse_bf16_slots_ep", _bf16_slots_ep, [], _bf16_slots_ep_fake
)
