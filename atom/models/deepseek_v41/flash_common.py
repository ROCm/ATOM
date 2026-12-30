# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Shared Flash profile building blocks for gfx1250 TP4 and DEP4 subclasses."""

from __future__ import annotations

import torch
from aiter import ActivationType
from aiter.ops import shuffle
from aiter.ops.dsv41_post_w4 import get_post_w4_ext, try_rmsnorm_mxfp8_bf16
from aiter.ops.flydsl.kernels.dspark_rtk_gfx1250 import (
    preload_dspark_rtk_gfx1250,
    try_dspark_rtk_gfx1250,
)
from aiter.ops.shuffle import interleave_gate_up_rows

from atom.model_loader import loader
from atom.model_ops.blockscale import native_quant_linear
from atom.model_ops.layernorm import RMSNorm
from atom.model_ops.moe import Mxfp4MoEMethod
from atom.model_ops.utils import atom_parameter
from atom.utils import envs
from atom.utils.forward_context import get_forward_context, pass_scheduled_tokens_gpu
from atom.utils.tbo.ubatching import tbo_active

from .moe import _text_only_step, v41_record_tbo_expert_output
from .runtime import DeepseekV41RuntimeModel


class FlashIodMxfp4MoEMethod(Mxfp4MoEMethod):
    """Mxfp4MoEMethod subclass enabling relayout-capable FlyDSL weight shuffling."""

    @classmethod
    def from_base(cls, method):
        if (
            type(method) is not Mxfp4MoEMethod
            or not method.is_gfx1250
            or method.use_triton
            or method.use_triton_ep
            or method.use_triton_decode
        ):
            raise ValueError("Target layer is incompatible with FlashIodMxfp4MoEMethod")
        sub = cls.__new__(cls)
        sub.__dict__.update(vars(method))
        return sub

    def _process_weight_layout_after_loading(self, layer):
        is_silu = layer.activation == ActivationType.Silu
        if not (is_silu and loader.MOE_PREPARE_FINALIZE):
            super()._process_weight_layout_after_loading(layer)
            return
        for name, gate_up in (("w13_weight", True), ("w2_weight", False)):
            weight = getattr(layer, name)
            scale = getattr(layer, name + "_scale")
            packed_weight, packed_scale = shuffle.moe_shuffle_weight_scale(
                weight,
                scale.reshape(-1, scale.shape[-1]),
                experts_cnt=self.num_experts,
                is_guinterleave=self.is_guinterleave,
                gate_up=gate_up,
                allow_relayout=True,
            )
            weight.data = packed_weight
            weight.is_shuffled = True
            setattr(layer, name + "_scale", atom_parameter(packed_scale))
        if self.is_guinterleave and layer.w13_bias is not None:
            layer.w13_bias.data = interleave_gate_up_rows(layer.w13_bias.data)
        layer.use_fused_silu_gugu = True


def local_routes(experts) -> bool:
    """True when expert_pass consumes logical routes with no row-changing collective."""
    return (
        not experts.gathers_dp_rows
        and not experts.reduce_results
        and not experts.moe_parallel_config.pcp_merge
        and experts.moe_parallel_config.dp_logical_ratio == 1
        and experts.sp_mega_moe is None
    )


def try_draft_rtk_routes(layer, x: torch.Tensor):
    num_tokens = x.shape[0]
    experts = layer.experts
    gate_weight = layer.gate.weight
    if not (
        1 <= num_tokens <= 640
        and tuple(gate_weight.shape) == (layer.n_routed_experts, layer.dim)
        and local_routes(experts)
        and not layer._use_comm_fused_dispatch
        and experts._shared_in_expert is None
        and experts.balance_router_logits is None
        and _text_only_step()
        and not tbo_active()
    ):
        return None
    ctx = get_forward_context()
    if ctx.context is not None and ctx.context.is_prefill:
        return None
    if not torch.cuda.is_current_stream_capturing():
        preload_dspark_rtk_gfx1250(x.device)
    return try_dspark_rtk_gfx1250(
        x=x,
        gate_weight=gate_weight,
        correction_bias=layer.gate.e_score_correction_bias,
        routed_scaling_factor=layer.routed_scaling_factor,
        topk=experts.top_k,
        renormalize=bool(experts.renormalize),
        scoring_func=experts.scoring_func,
        num_fused_shared_experts=experts.num_fused_shared_experts,
        num_valid_rows=pass_scheduled_tokens_gpu(num_tokens),
    )


def run_shared_expert(layer, x: torch.Tensor, x_fp8=None, x_scale=None):
    shared_experts = layer.shared_experts
    if shared_experts is None:
        return None
    if x_fp8 is not None and x_scale is not None and shared_experts.reads_mxfp8_input():
        return shared_experts(x, x_fp8=x_fp8, x_scale=x_scale)
    return shared_experts(x)


class FlashDraftMoEMixin:
    """Draft-stage MoE routing and IOD weight relayout for Flash TP4 and DEP4."""

    def _init_flash_draft_moe(self) -> None:
        self.experts.quant_method = FlashIodMxfp4MoEMethod.from_base(
            self.experts.quant_method
        )

    def single_stream_moe_forward(self, x, x_fp8=None, x_scale=None):
        routes = try_draft_rtk_routes(self, x)
        if routes is None:
            return super().single_stream_moe_forward(x, x_fp8, x_scale)
        shared = run_shared_expert(self, x, x_fp8, x_scale)
        routed = self.experts.expert_pass(x, *routes, placed=False)
        v41_record_tbo_expert_output(routed)
        return self.combine_outputs(
            routed, shared, prefix=f"{self.prefix}.combine_outputs"
        )

    def dual_stream_moe_forward(self, x):
        if self._use_comm_fused_dispatch:
            return super().dual_stream_moe_forward(x)
        routes = try_draft_rtk_routes(self, x)
        if routes is None:
            return super().dual_stream_moe_forward(x)
        routed_stream = torch.cuda.current_stream(x.device)
        self.alt_stream.wait_stream(routed_stream)
        if self.experts.combine_accepts_shared(x.shape[0]):
            with torch.cuda.stream(self.alt_stream):
                shared = run_shared_expert(self, x)
                ready = None
                if shared is not None:
                    ready = torch.cuda.Event()
                    ready.record(self.alt_stream)
            if shared is not None:
                shared.record_stream(routed_stream)
            routed = self.experts.expert_pass(
                x,
                *routes,
                shared_add=shared,
                shared_ready=ready,
                placed=False,
            )
            v41_record_tbo_expert_output(routed)
            return self.combine_outputs(
                routed, None, prefix=f"{self.prefix}.combine_outputs"
            )
        routed = self.experts.expert_pass(x, *routes, placed=False)
        v41_record_tbo_expert_output(routed)
        try:
            with torch.cuda.stream(self.alt_stream):
                shared = run_shared_expert(self, x)
            if shared is not None:
                shared.record_stream(routed_stream)
        finally:
            routed_stream.wait_stream(self.alt_stream)
        return self.combine_outputs(
            routed, shared, prefix=f"{self.prefix}.combine_outputs"
        )


class FlashDSparkMixin:
    """Fused RMSNorm + MXFP8 quant prologue on DSpark context-KV projection."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        get_post_w4_ext(allow_compile=True)

    def _project_context_kv(
        self,
        taps,
        weight,
        weight_scale,
        native_a8_group_rows,
        num_layers: int,
        output_size_per_linear: int,
    ):
        projected_taps = self._project_taps(taps)
        norm_op = self.mtp[0].main_norm
        fused_norm = None
        if (
            not envs.ATOM_USE_MODEL_SENSITIVE_RMSNORM
            and isinstance(norm_op, RMSNorm)
            and norm_op.x_pad_to_multiple == 0
            and not norm_op.fused_allreduce
            and not norm_op.use_fused_quant
        ):
            fused_norm = try_rmsnorm_mxfp8_bf16(
                projected_taps, norm_op.weight, norm_op.eps
            )
        if fused_norm is not None:
            normed_fp8, normed_scale = fused_norm
            return native_quant_linear(
                normed_fp8,
                weight,
                weight_scale,
                x_scale=normed_scale,
                weight_group_rows=native_a8_group_rows,
                weight_preshuffled=weight.is_shuffled,
            ).unflatten(-1, (num_layers, output_size_per_linear))
        return native_quant_linear(
            norm_op(projected_taps),
            weight,
            weight_scale,
            weight_group_rows=native_a8_group_rows,
            weight_preshuffled=weight.is_shuffled,
        ).unflatten(-1, (num_layers, output_size_per_linear))


class FlashRuntimeModel(DeepseekV41RuntimeModel):
    """Immutable-weight base for admitted Flash runtime model subclasses."""

    post_load_in_place = False
    _weights_loaded = False

    def post_load(self) -> None:
        self._weights_loaded = True

    def placement_reserve_bytes(self, config) -> int:
        return 0

    def weight_reload_refusal(self) -> str | None:
        if self._weights_loaded:
            return "Flash serving weights are immutable; restart the worker."
        return None

    def synced_experts_refusal(self) -> str | None:
        return self.weight_reload_refusal()

    def before_weight_write(self) -> None:
        if (reason := self.weight_reload_refusal()) is not None:
            raise RuntimeError(reason)

    def load_weights(self, weights):
        self.before_weight_write()
        return super().load_weights(weights)
