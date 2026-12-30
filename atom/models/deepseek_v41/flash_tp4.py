# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Build-bound subclasses for the gfx1250 TP4 C16 compact Flash profile."""

from __future__ import annotations

import torch
from aiter import ActivationType, QuantType
from aiter.dist.communication_op import (
    tensor_model_parallel_all_reduce_gather_reduce_add,
)
from aiter.dist.parallel_state import get_tp_group
from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.ops.flydsl import c16_phase2
from aiter.ops.flydsl.grouped_moe_gfx1250 import (
    shuffle_tp4_compact_weights,
    tp4_compact_moe,
)

from atom.config import get_current_atom_config
from atom.distributed.group_agreement import group_max
from atom.model_ops.attentions.deepseek_v41.fp8_attention import (
    fused_h16_sparse_attn_v41_paged_2src,
)
from atom.model_ops.deepseek_v41.mhc_pre_delayed import fuse_quant_supported
from atom.model_ops.module_dispatch_ops import _dual_stream_is_active
from atom.model_ops.moe import Mxfp4MoEMethod
from atom.model_ops.utils import atom_parameter
from atom.utils.decorators import mark_trace
from atom.utils.forward_context import get_forward_context, pass_scheduled_tokens_gpu
from atom.utils.region_graph import eager_region

from .attention import Attention, _live_rows
from .dspark import DeepseekV41DSpark, DraftAttention, DraftBlock
from .flash_common import FlashDraftMoEMixin, FlashDSparkMixin, FlashRuntimeModel
from .flash_profile import is_flash_decode_step
from .moe import MoE
from .runtime import RuntimeBlock


class FlashTp4Attention(Attention):
    """TP4 C16 attention: 2-D flat wo_b Lamport AR and fused H16 inverse RoPE."""

    def __init__(self, config, spec, *, compress_stream=None, index_stream=None):
        super().__init__(
            config, spec, compress_stream=compress_stream, index_stream=index_stream
        )
        self._flat_wo_b = (
            get_tp_group().world_size == 4
            and config.hidden_size == 5120
            and (self.groups, self.o_rank) == (2, 1024)
        )

    def _project_wo_b(self, y: torch.Tensor, leading_shape, scale=None) -> torch.Tensor:
        lead = (-1,) if self._flat_wo_b else leading_shape
        k_dim = self.groups * self.o_rank
        x = y.view(*lead, k_dim)
        out = (
            self.wo_b(x)
            if scale is None
            else self.wo_b(x, x_scale=scale.view(*lead, k_dim // 32))
        )
        return out.view(*leading_shape, out.shape[-1]) if self._flat_wo_b else out

    def _attend_h16(self, query, cache, step, queries, prepared, rope):
        if not (
            cache.packed
            and (self.heads, self.head_dim, self.groups) == (16, 512, 2)
            and not self.wo_a.runs_bf16
            and query.dtype == torch.bfloat16
            and (prepared is None or prepared[0])
        ):
            return None
        x_fp8, x_scale = self._fused_output_buffers(
            query.shape[:-2].numel(), query.device
        )
        self._attend_h16_inverse(
            query,
            cache,
            step,
            queries,
            prepared,
            rope,
            x_fp8,
            x_scale.view(torch.uint8),
        )
        return x_fp8, x_scale

    @eager_region(live=_live_rows)
    def _attend_h16_inverse(
        self, query, cache, step, queries, prepared, rope, out_fp8, out_scale
    ) -> None:
        out_scale_e8m0 = out_scale.view(torch.float8_e8m0fnu)
        if not step.requests:
            self._zero_mxfp8(out_fp8, out_scale_e8m0)
            return
        if prepared is None:
            prepared = step.attention_inputs
        a8w4, query_fp8, kv, window_kv = prepared
        step.attention_inputs = None
        if not a8w4 or query_fp8 is None:
            raise RuntimeError("TP4 H16 inverse RoPE fusion requires A8W4 FP8 queries")
        prefix, prefix_indptr, second, second_indptr = (
            cache.attention_indices(self.spec, step, a8w4=True)
            if queries is None
            else queries.indices(cache, self.spec, a8w4=True)
        )
        positions = (
            cache.rope_positions(step) if queries is None else queries.positions
        ).flatten()
        attending = tuple(part.flatten(0, 1) for part in query_fp8)
        pool = cache.main_view(self.spec.kv_owner)
        if step.decode:
            cache.write_window(self.spec.layer_id, window_kv, step)
            second_src = cache.ring_view(self.spec.layer_id)
        else:
            second_src = kv
        fused_h16_sparse_attn_v41_paged_2src(
            attending,
            pool,
            prefix,
            prefix_indptr,
            second_src,
            second,
            second_indptr,
            self.attn_sink,
            self.softmax_scale,
            positions=positions,
            cos_cache=rope.cos_cache,
            sin_cache=rope.sin_cache,
            out_fp8=out_fp8,
            out_scale=out_scale_e8m0,
        )
        if not step.decode:
            cache.write_window(self.spec.layer_id, window_kv, step)


class FlashCompactMxfp4MoEMethod(Mxfp4MoEMethod):
    """Single-copy compact GUGU MXFP4 MoE method for TP4 target layers."""

    _compact_ready = False
    c16_prequant = True
    c16_reduce = staticmethod(tensor_model_parallel_all_reduce_gather_reduce_add)

    @classmethod
    def from_base(cls, method) -> FlashCompactMxfp4MoEMethod:
        if (
            type(method) is not Mxfp4MoEMethod
            or not method.is_gfx1250
            or not method.is_guinterleave
            or not method.fp8_activations
            or method.use_triton
            or method.use_triton_decode
            or method.use_triton_ep
            or method.use_flydsl_herd
            or method.fused_experts is not None
            or method.quant_type != QuantType.per_1x32
        ):
            raise ValueError(
                "Target layer is incompatible with FlashCompactMxfp4MoEMethod"
            )
        sub = cls.__new__(cls)
        sub.__dict__.update(vars(method))
        return sub

    def _process_weight_layout_after_loading(self, layer) -> None:
        if (
            layer.activation != ActivationType.Silu
            or self.num_experts != 384
            or layer.top_k != 6
            or layer.hidden_size != 5120
            or layer.intermediate_size_per_partition != 576
            or self.intermediate_size != 640
            or layer.num_fused_shared_experts != 0
            or layer.apply_router_weight_on_input
            or layer.w13_bias is not None
            or layer.w2_bias is not None
            or layer.expert_mask is not None
            or layer._comm_fused_moe is not None
        ):
            raise ValueError("Target MoE geometry disagrees with compact TP4 ABI")
        w1, w2, s1, s2, inter_size = shuffle_tp4_compact_weights(
            layer.w13_weight.data,
            layer.w2_weight.data,
            layer.w13_weight_scale.data,
            layer.w2_weight_scale.data,
        )
        layer.w13_weight.data = w1
        layer.w2_weight.data = w2
        layer.w13_weight.is_shuffled = True
        layer.w2_weight.is_shuffled = True
        layer.w13_weight_scale = atom_parameter(s1)
        layer.w2_weight_scale = atom_parameter(s2)
        self.intermediate_size = inter_size
        self.intermediate_pad = 0
        layer.use_fused_silu_gugu = True
        self._compact_ready = True

    def apply_compact_tp4(
        self,
        layer,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation,
        apply_router_weight_on_input: bool,
        scheduled_tokens_gpu: torch.Tensor | None,
        *,
        prequant: tuple[torch.Tensor, torch.Tensor] | None = None,
        defer: bool = False,
    ):
        if (
            self.fused_experts is not None
            or layer.expert_mask is not None
            or apply_router_weight_on_input
        ):
            raise ValueError("Incompatible compact TP4 expert dispatch")
        options = {}
        if prequant is not None:
            x, options["x_scale"] = prequant
        if defer:
            options["defer_gather_reduce"] = True
        return tp4_compact_moe(
            x,
            layer.w13_weight,
            layer.w2_weight,
            topk_weights,
            topk_ids,
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            activation=activation,
            swiglu_limit=layer.swiglu_limit,
            decode=c16_phase2.active(),
            num_local_tokens=scheduled_tokens_gpu,
            **options,
        )

    @mark_trace
    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        global_num_experts: int = -1,
        expert_map: torch.Tensor | None = None,
        apply_router_weight_on_input: bool = False,
        activation: ActivationType = ActivationType.Silu,
        prefix: str = "",
        x_scale: torch.Tensor | None = None,
        scheduled_tokens_gpu: torch.Tensor | None = None,
        shared_add: torch.Tensor | None = None,
        shared_ready: torch.cuda.Event | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            x_scale is not None
            or shared_add is not None
            or shared_ready is not None
            or out is not None
        ):
            raise ValueError("Incompatible compact TP4 expert dispatch")
        return self.apply_compact_tp4(
            layer,
            x,
            topk_weights,
            topk_ids,
            activation,
            apply_router_weight_on_input,
            scheduled_tokens_gpu,
        )


@torch_compile_guard(
    mutates_args=[],
    gen_fake=lambda x, x_fp8, x_scale, prefix: torch.empty_like(x),
)
def v41_compact_moe_mxfp8(
    x: torch.Tensor, x_fp8: torch.Tensor, x_scale: torch.Tensor, prefix: str
) -> torch.Tensor:
    no_compile = get_forward_context().no_compile_layers
    if prefix in no_compile:
        layer = no_compile[prefix]
    else:
        layer = get_current_atom_config().compilation_config.static_forward_context[
            prefix
        ]
    if _dual_stream_is_active(layer, x.shape[0]):
        return layer.dual_stream_moe_forward(x, x_fp8, x_scale)
    return layer.single_stream_moe_forward(x, x_fp8, x_scale)


class FlashTp4MoE(MoE):
    """TP4 C16 target MoE with prequantized decode input and deferred gather+AR."""

    def __init__(
        self,
        config,
        layer_id,
        prefix="",
        *,
        quant_config,
        alt_stream=None,
        enable_eplb=True,
    ):
        super().__init__(
            config,
            layer_id,
            prefix=prefix,
            quant_config=quant_config,
            alt_stream=alt_stream,
            enable_eplb=enable_eplb,
        )
        self.experts.quant_method = FlashCompactMxfp4MoEMethod.from_base(
            self.experts.quant_method
        )

    def takes_mxfp8_input(self) -> bool:
        return (
            self.shared_experts is not None
            and self.shared_experts.reads_mxfp8_input()
            and not self._use_comm_fused_dispatch
        )

    def _c16_forward(self, x: torch.Tensor, *, dual: bool, x_fp8=None, x_scale=None):
        experts = self.experts
        method: FlashCompactMxfp4MoEMethod = experts.quant_method
        num_tokens = x.shape[0]
        small = 0 < num_tokens <= 96
        reduce_fn = method.c16_reduce if small else None
        prequant = None
        if (
            small
            and num_tokens > 32
            and method.c16_prequant
            and x_fp8 is not None
            and x_scale is not None
            and x_fp8.shape == x.shape
            and x_scale.shape == (num_tokens, x.shape[1] // 32)
            and x_fp8.dtype == torch.float8_e4m3fn
            and x_scale.dtype in (torch.float8_e8m0fnu, torch.uint8)
            and x_fp8.device == x_scale.device == x.device
            and x_fp8.is_contiguous()
            and x_scale.is_contiguous()
        ):
            prequant = (x_fp8, x_scale)
        if dual:
            main_stream = torch.cuda.current_stream(x.device)
            self.alt_stream.wait_stream(main_stream)
            c16_phase2.on_stream_fork(x.device)
        try:
            if dual:
                with torch.cuda.stream(self.alt_stream):
                    shared = (
                        self.shared_experts(x)
                        if x_fp8 is None
                        else self.shared_experts(x, x_fp8=x_fp8, x_scale=x_scale)
                    )
                shared.record_stream(main_stream)
            elif x_fp8 is None:
                shared = self.shared_experts(x)
            else:
                shared = self.shared_experts(x, x_fp8=x_fp8, x_scale=x_scale)
            logits = experts._routing_logits(x, self.router_logits(x))
            weights, ids, placed = experts._route(x, logits, may_place=True)
            if not placed:
                weights, ids = method.place_experts(experts, weights, ids)
            routed = method.apply_compact_tp4(
                experts,
                x,
                weights,
                ids,
                experts.activation,
                experts.apply_router_weight_on_input,
                pass_scheduled_tokens_gpu(num_tokens),
                prequant=prequant,
                defer=reduce_fn is not None,
            )
        finally:
            if dual:
                main_stream.wait_stream(self.alt_stream)
                c16_phase2.on_stream_join(x.device)
        if reduce_fn is not None:
            grouped_out, topids_to_rows, gather_w = routed
            return reduce_fn(grouped_out, topids_to_rows, gather_w, shared)
        return self.combine_outputs(
            routed, shared, prefix=f"{self.prefix}.combine_outputs"
        )

    def single_stream_moe_forward(self, x, x_fp8=None, x_scale=None):
        if c16_phase2.active():
            return self._c16_forward(x, dual=False, x_fp8=x_fp8, x_scale=x_scale)
        return super().single_stream_moe_forward(x, x_fp8, x_scale)

    def dual_stream_moe_forward(self, x, x_fp8=None, x_scale=None):
        if c16_phase2.active():
            return self._c16_forward(x, dual=True, x_fp8=x_fp8, x_scale=x_scale)
        if (
            x_fp8 is not None
            and self.shared_experts is not None
            and not self._use_comm_fused_dispatch
            and not self.experts.combine_accepts_shared(x.shape[0])
        ):
            main_stream = torch.cuda.current_stream(x.device)
            self.alt_stream.wait_stream(main_stream)
            try:
                with torch.cuda.stream(self.alt_stream):
                    shared = self.shared_experts(x, x_fp8=x_fp8, x_scale=x_scale)
                shared.record_stream(main_stream)
                routed, is_complete = self.routed_expert_forward(x)
            finally:
                main_stream.wait_stream(self.alt_stream)
            if is_complete:
                return routed
            return self.combine_outputs(
                routed, shared, prefix=f"{self.prefix}.combine_outputs"
            )
        return super().dual_stream_moe_forward(x)

    def forward(
        self,
        hidden: torch.Tensor,
        hidden_fp8: torch.Tensor | None = None,
        hidden_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        width = hidden.shape[-1]
        flat = hidden.reshape(-1, width)
        if hidden_fp8 is None:
            return torch.ops.aiter.maybe_dual_stream_forward(flat, self.prefix).view_as(
                hidden
            )
        return v41_compact_moe_mxfp8(
            flat,
            hidden_fp8.reshape(-1, width),
            hidden_scale.reshape(-1, width // 32),
            self.prefix,
        ).view_as(hidden)


class FlashTp4RuntimeBlock(RuntimeBlock):
    attention_cls = FlashTp4Attention
    moe_cls = FlashTp4MoE


class FlashTp4RuntimeModel(FlashRuntimeModel):
    block_cls = FlashTp4RuntimeBlock

    def __init__(self, atom_config):
        self._atom_config = atom_config
        super().__init__(atom_config)

    def post_load(self) -> None:
        if not self.layers or not all(
            isinstance(block.ffn.experts.quant_method, FlashCompactMxfp4MoEMethod)
            and block.ffn.experts.quant_method._compact_ready
            for block in self.layers
        ):
            raise RuntimeError(
                "TP4 compact layout was not prepared on every target layer"
            )
        fuse_ok = fuse_quant_supported()
        for block in self.layers:
            layer = block.ffn
            self._atom_config.compilation_config.static_forward_context[
                layer.prefix
            ] = layer
            block.hc_ffn_fuse_quant = (
                block.hc_ffn_fn_packed is not None
                and fuse_ok
                and layer.takes_mxfp8_input()
            )
        super().post_load()

    def placement_reserve_bytes(self, config) -> int:
        del config
        reserve = c16_phase2.RESERVE_BYTES
        tp_group = get_tp_group()
        if tp_group.world_size > 1:
            reserve = group_max(reserve, tp_group.cpu_group)
        return reserve

    def forward(self, input_ids, positions, inputs_embeds=None):
        forward = get_forward_context()
        enabled = is_flash_decode_step(forward.context, require_unified=True)
        prepare = enabled and forward.in_hipgraph
        with c16_phase2.decode_scope(enabled, prepare=prepare):
            return super().forward(input_ids, positions, inputs_embeds)


class FlashTp4DraftAttention(DraftAttention, FlashTp4Attention):
    pass


class FlashTp4DraftMoE(FlashDraftMoEMixin, MoE):
    def __init__(
        self,
        config,
        layer_id,
        prefix="",
        *,
        quant_config,
        alt_stream=None,
        enable_eplb=True,
    ):
        super().__init__(
            config,
            layer_id,
            prefix=prefix,
            quant_config=quant_config,
            alt_stream=alt_stream,
            enable_eplb=enable_eplb,
        )
        self._init_flash_draft_moe()


class FlashTp4DraftBlock(DraftBlock):
    attention_cls = FlashTp4DraftAttention
    moe_cls = FlashTp4DraftMoE


class FlashTp4DSpark(FlashDSparkMixin, DeepseekV41DSpark):
    draft_block_cls = FlashTp4DraftBlock
