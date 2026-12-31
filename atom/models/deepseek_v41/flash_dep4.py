# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Build-bound subclasses for the gfx1250 DEP4 Flash profile."""

from __future__ import annotations

import torch
from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.ops.dsv41_attn_mono import end_attn_mono_step, reset_attn_mono_step
from aiter.ops.dsv41_moe_pre_mono import (
    end_moe_pre_mono_step,
    reset_moe_pre_mono_step,
    try_moe_pre_mono,
    try_rtk_mono,
)
from aiter.ops.flydsl import dep4
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.stages.combine_dep4 import (
    arm_combine_mhc_epilogue,
    clear_combine_mhc_epilogue,
)

from atom.model_ops.deepseek_v41.mhc import (
    SinglePassHCState,
    mhc_post_supported,
    post_reduce_supported,
)
from atom.model_ops.fused_moe.mori_v2_prepare_finalize import MoriV2ModularKernel
from atom.model_ops.module_dispatch_ops import _dual_stream_is_active
from atom.utils.forward_context import get_forward_context, pass_scheduled_tokens_gpu
from atom.utils.region_graph import _recorder, eager_region
from atom.utils.tbo.ubatching import tbo_active

from .attention import Attention, _live_rows
from .config import AttentionMode
from .dspark import DeepseekV41DSpark, DraftBlock
from .flash_attn_mono import (
    decode_mono_context_allowed,
    try_decode_attn_mono,
    try_decode_qkv_q_mono,
)
from .flash_common import (
    FlashDraftMoEMixin,
    FlashDSparkMixin,
    FlashIodMxfp4MoEMethod,
    FlashRuntimeModel,
    local_routes,
    run_shared_expert,
)
from .flash_profile import is_flash_decode_step
from .moe import MoE, v41_record_tbo_expert_output
from .runtime import RuntimeBlock


class _CollapsedHCState:
    """Terminal mHC state already collapsed to [T, H] by combine epilogue mode 2."""

    __slots__ = ("_hidden",)

    def __init__(self, hidden: torch.Tensor):
        self._hidden = hidden

    def collapse(self) -> torch.Tensor:
        return self._hidden

    def settle(self):
        raise RuntimeError("A collapsed mHC output has no residual streams")

    def fields(self):
        raise RuntimeError("A collapsed mHC output cannot cross a stage boundary")


def _fake_ffn_output(output, residual, pre, post, comb, layer_name):
    return (
        torch.empty_like(residual),
        torch.empty_like(pre),
        torch.empty_like(output),
        torch.empty_like(post),
        torch.empty_like(comb),
    )


@torch_compile_guard(mutates_args=["hidden"], gen_fake=lambda hidden: None)
@eager_region()
def v41_flash_dep4_reset_mono(hidden: torch.Tensor) -> None:
    reset_moe_pre_mono_step(hidden.device)
    reset_attn_mono_step(hidden.device)


@torch_compile_guard(mutates_args=["hidden"], gen_fake=lambda hidden: None)
@eager_region()
def v41_flash_dep4_end_mono(hidden: torch.Tensor) -> None:
    end_moe_pre_mono_step(hidden.device)
    end_attn_mono_step(hidden.device)


@torch_compile_guard(mutates_args=[], gen_fake=_fake_ffn_output)
def v41_flash_dep4_ffn(
    output: torch.Tensor,
    residual: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    context = get_forward_context()
    layer, _ = context.no_compile_layers[layer_name]
    return layer._ffn_forward_tensors(output, residual, pre, post, comb)


def _target_decode_capturing() -> bool:
    """Defer shared-expert launch only while recording a target decode graph."""
    if torch.compiler.is_compiling() or not torch.cuda.is_current_stream_capturing():
        return False
    fc = get_forward_context()
    if not fc.in_hipgraph or not is_flash_decode_step(fc.context):
        return False
    mode = fc.context.forward_mode
    if _recorder() is not None:
        return fc.tr_graph == "record" and not (
            mode is not None and mode.prefill_token_graph
        )
    return fc.tr_graph is None


def _decode_text_only_step() -> bool:
    if tbo_active():
        return False
    ctx = get_forward_context()
    if not decode_mono_context_allowed(ctx):
        return False
    meta = ctx.attn_metadata
    if (
        meta is None
        or isinstance(meta, dict)
        or meta.image_mask is not None
        or meta.queries is not None
    ):
        return False
    return bool(meta.step is not None and meta.step.decode)


class FlashDep4Attention(Attention):
    """DEP4 target attention with 7-op (6..96) and 3-op (144..384) decode mono."""

    def forward(
        self, hidden, hidden_scale, cache, step, rope, queries=None, *, hidden_fp8=None
    ):
        mono_out = try_decode_attn_mono(
            self, hidden, hidden_scale, cache, step, rope, queries, hidden_fp8
        )
        if mono_out is not None:
            return mono_out
        qkv_q_out = try_decode_qkv_q_mono(
            self, hidden, hidden_scale, cache, step, rope, queries, hidden_fp8
        )
        if qkv_q_out is not None:
            step.attention_inputs = False, None, None, None
            x_fp8, x_scale = self._fused_output_buffers(
                qkv_q_out.shape[:-2].numel(), qkv_q_out.device
            )
            self._attend_fused_a8w4(
                qkv_q_out,
                None,
                cache,
                step,
                rope,
                queries,
                x_fp8,
                x_scale.view(torch.uint8),
            )
            return self._project_quantized_out(
                x_fp8, x_scale, qkv_q_out.shape[:-2], qkv_q_out.dtype
            )
        return super().forward(
            hidden, hidden_scale, cache, step, rope, queries, hidden_fp8=hidden_fp8
        )

    @eager_region(live=_live_rows)
    def _attend_fused_a8w4(
        self, query, kv_normed, cache, step, rope, queries, out, out_scale
    ):
        if not step.requests:
            self._zero_mxfp8(out, out_scale)
            return
        if kv_normed is None:
            _, _, kv, window_kv = step.attention_inputs
            step.attention_inputs = None
        else:
            kv, window_kv = cache.rope_quant_window(
                self.spec.layer_id, None, kv_normed, rope, step, a8w4=True
            )
        self._attend(
            query,
            cache,
            step,
            queries,
            (True, None, kv, window_kv),
            rope=rope,
            fused=True,
            out=out,
            out_scale=out_scale,
        )


class FlashDep4MoE(MoE):
    """DEP4 target MoE with pre-routed mono, RTK router, IOD relayout, and deferred shared."""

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
        self.experts.quant_method = FlashIodMxfp4MoEMethod.from_base(
            self.experts.quant_method
        )

    def decode_mono_eligible(self) -> bool:
        experts = self.experts
        return (
            tuple(self.gate.weight.shape) == (self.n_routed_experts, self.dim)
            and not self._use_comm_fused_dispatch
            and local_routes(experts)
            and experts.tp_size == 1
            and experts._shared_in_expert is None
            and experts.balance_router_logits is None
            and _decode_text_only_step()
        )

    def _try_rtk_routes(self, x: torch.Tensor):
        if not self.decode_mono_eligible():
            return None
        experts = self.experts
        return try_rtk_mono(
            x=x,
            gate_weight=self.gate.weight,
            correction_bias=self.gate.e_score_correction_bias,
            routed_scaling_factor=self.routed_scaling_factor,
            topk=experts.top_k,
            renormalize=bool(experts.renormalize),
            scoring_func=experts.scoring_func,
            num_fused_shared_experts=experts.num_fused_shared_experts,
            num_valid_rows=pass_scheduled_tokens_gpu(x.shape[0]),
            layer_id=self.layer_id,
        )

    def _can_defer_shared(self) -> bool:
        method = self.experts.quant_method
        if method.use_triton_ep or not isinstance(
            method.fused_experts, MoriV2ModularKernel
        ):
            return False
        mega = method.fused_experts.prepare_finalize.mega
        return (
            mega is not None
            and mega.accepts_shared_producer is True
            and _target_decode_capturing()
        )

    def _dual_stream_with_shared_mxfp8(self, x, x_fp8, x_scale, pre_routes=None):
        routed_stream = torch.cuda.current_stream(x.device)
        self.alt_stream.wait_stream(routed_stream)
        had_pre_routes = pre_routes is not None
        if pre_routes is None:
            pre_routes = self._try_rtk_routes(x)
        if self.experts.combine_accepts_shared(x.shape[0]):
            router_logits = None if pre_routes is not None else self.router_logits(x)

            def produce_shared():
                with torch.cuda.stream(self.alt_stream):
                    shared = run_shared_expert(self, x, x_fp8, x_scale)
                    if shared is None:
                        return None, None
                    ready = torch.cuda.Event()
                    ready.record(self.alt_stream)
                shared.record_stream(routed_stream)
                return shared, ready

            if had_pre_routes and self._can_defer_shared():
                shared, shared_ready = produce_shared, None
            else:
                shared, shared_ready = produce_shared()
            if pre_routes is not None:
                routed = self.experts.expert_pass(
                    x,
                    *pre_routes,
                    shared_add=shared,
                    shared_ready=shared_ready,
                    placed=False,
                )
                v41_record_tbo_expert_output(routed)
                return self.combine_outputs(
                    routed, None, prefix=f"{self.prefix}.combine_outputs"
                )
            return self._routed_with_shared_in_combine(
                x, shared, shared_ready, router_logits=router_logits
            )
        if pre_routes is not None:
            routed = self.experts.expert_pass(x, *pre_routes, placed=False)
            v41_record_tbo_expert_output(routed)
        else:
            routed, is_complete = self.routed_expert_forward(x)
            if is_complete:
                return routed
        try:
            with torch.cuda.stream(self.alt_stream):
                shared = run_shared_expert(self, x, x_fp8, x_scale)
            if shared is not None:
                shared.record_stream(routed_stream)
        finally:
            routed_stream.wait_stream(self.alt_stream)
        return self.combine_outputs(
            routed, shared, prefix=f"{self.prefix}.combine_outputs"
        )

    def forward_pre_routed(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        x_fp8: torch.Tensor | None = None,
        x_scale: torch.Tensor | None = None,
        dual: bool | None = None,
    ) -> torch.Tensor:
        if dual is None:
            dual = _dual_stream_is_active(self, x.shape[0])
        routes = (topk_weights, topk_ids)
        if dual:
            return self._dual_stream_with_shared_mxfp8(
                x, x_fp8, x_scale, pre_routes=routes
            )
        shared = run_shared_expert(self, x, x_fp8, x_scale)
        routed = self.experts.expert_pass(x, *routes, placed=False)
        v41_record_tbo_expert_output(routed)
        return self.combine_outputs(
            routed, shared, prefix=f"{self.prefix}.combine_outputs"
        )

    def single_stream_moe_forward(self, x, x_fp8=None, x_scale=None):
        routes = self._try_rtk_routes(x)
        if routes is not None:
            return self.forward_pre_routed(
                x, routes[0], routes[1], x_fp8=x_fp8, x_scale=x_scale, dual=False
            )
        return super().single_stream_moe_forward(x, x_fp8, x_scale)

    def dual_stream_moe_forward(self, x):
        if not self._use_comm_fused_dispatch and self.decode_mono_eligible():
            return self._dual_stream_with_shared_mxfp8(x, None, None)
        return super().dual_stream_moe_forward(x)


class FlashDep4BlockMixin:
    """Single implementation of pre-MoE mono + fused MegaMoE combine mHC epilogue."""

    _fuse_combine_ep_mode: int = 0

    def _try_ffn_moe_pre_mono(self, output, residual, pre, post, comb):
        hc_packed = self.hc_ffn_fn_packed
        if hc_packed is None or not isinstance(self.ffn, FlashDep4MoE):
            return None
        if not self.ffn.decode_mono_eligible():
            return None
        *_, hc_mult, hidden = residual.shape
        num_tokens = residual.numel() // (hc_mult * hidden)
        return try_moe_pre_mono(
            residual=residual,
            pre_mix=pre,
            sublayer_output=output,
            post_mix=post,
            combination=comb,
            hc_fn_packed=hc_packed,
            hc_scale=self.hc_ffn_scale,
            hc_base=self.hc_ffn_base,
            norm_weight=self.ffn_norm.weight,
            **self.hc_options,
            norm_eps=self.ffn_norm.eps,
            gate_weight=self.ffn.gate.weight,
            correction_bias=self.ffn.gate.e_score_correction_bias,
            routed_scaling_factor=self.ffn.routed_scaling_factor,
            topk=self.ffn.experts.top_k,
            renormalize=bool(self.ffn.experts.renormalize),
            scoring_func=self.ffn.experts.scoring_func,
            num_fused_shared_experts=self.ffn.experts.num_fused_shared_experts,
            num_valid_rows=pass_scheduled_tokens_gpu(num_tokens),
            layer_id=self.ffn.layer_id,
        )

    def _run_pre_routed_ffn(self, normed, quant_out, quant_scale, tw, ti):
        hidden = normed.shape[-1]
        shared = self.ffn.shared_experts
        pass_mxfp8 = shared is not None and shared.reads_mxfp8_input()
        return self.ffn.forward_pre_routed(
            normed.reshape(-1, hidden),
            tw,
            ti,
            x_fp8=quant_out.reshape(-1, hidden) if pass_mxfp8 else None,
            x_scale=quant_scale.reshape(-1, hidden // 32) if pass_mxfp8 else None,
        ).view_as(normed)

    def _prepare_or_pre_route_ffn(self, output, residual, pre, post, comb):
        pre_routed = self._try_ffn_moe_pre_mono(output, residual, pre, post, comb)
        if pre_routed is not None:
            (
                new_residual,
                normed_bf16,
                quant_out,
                quant_scale,
                next_pre,
                post_out,
                comb_out,
                tw,
                ti,
            ) = pre_routed

            def run_ffn():
                return self._run_pre_routed_ffn(
                    normed_bf16, quant_out, quant_scale, tw, ti
                )

            return new_residual, next_pre, post_out, comb_out, normed_bf16, run_ffn

        normed, new_residual, next_pre, post_out, comb_out = self.prepare_ffn(
            output, residual, pre, post, comb
        )
        normed_bf16 = normed[0] if isinstance(normed, tuple) else normed

        def run_ffn():
            return self.ffn(*normed) if isinstance(normed, tuple) else self.ffn(normed)

        return new_residual, next_pre, post_out, comb_out, normed_bf16, run_ffn

    def _ffn_forward_tensors(self, output, residual, pre, post, comb):
        (
            new_residual,
            next_pre,
            post_out,
            comb_out,
            _,
            run_ffn,
        ) = self._prepare_or_pre_route_ffn(output, residual, pre, post, comb)
        return new_residual, next_pre, run_ffn(), post_out, comb_out

    def _can_arm_combine_epilogue(
        self, x_bf16: torch.Tensor, residual: torch.Tensor, ep_mode: int
    ) -> bool:
        if self.ffn.tp_size != 1:
            return False
        if ep_mode == 1:
            return bool(
                residual.is_cuda
                and residual.is_contiguous()
                and x_bf16.is_contiguous()
                and mhc_post_supported(
                    residual.shape[-1], residual.shape[-2], residual.dtype
                )
            )
        return bool(post_reduce_supported(x_bf16, residual))

    def _ffn_forward_fused_epilogue(self, output, residual, pre, post, comb):
        ep_mode = self._fuse_combine_ep_mode
        (
            new_residual,
            next_pre,
            post_out,
            comb_out,
            normed_bf16,
            run_ffn,
        ) = self._prepare_or_pre_route_ffn(output, residual, pre, post, comb)
        ep_out = None
        slot = None
        if self._can_arm_combine_epilogue(normed_bf16, new_residual, ep_mode):
            ep_out = (
                torch.empty_like(new_residual)
                if ep_mode == 1
                else torch.empty_like(normed_bf16)
            )
            slot = arm_combine_mhc_epilogue(
                ep_mode,
                ep_out,
                new_residual,
                post_out,
                comb_out,
                next_pre,
                expects_shared=self.ffn.shared_experts is not None,
            )
        try:
            ffn_out = run_ffn()
        finally:
            if slot is not None:
                clear_combine_mhc_epilogue(slot)
        if slot is not None and slot.consumed:
            if ep_mode == 1:
                return SinglePassHCState(ep_out, next_pre)
            return _CollapsedHCState(ep_out)
        return self.finish_ffn(ffn_out, new_residual, next_pre, post_out, comb_out)


class FlashDep4RuntimeBlock(FlashDep4BlockMixin, RuntimeBlock):
    attention_cls = FlashDep4Attention
    moe_cls = FlashDep4MoE

    def ffn_forward(self, output, residual, pre, post, comb):
        if not torch.compiler.is_compiling() and self._fuse_combine_ep_mode in (1, 2):
            return self._ffn_forward_fused_epilogue(output, residual, pre, post, comb)
        new_residual, next_pre, ffn_out, post_out, comb_out = v41_flash_dep4_ffn(
            output, residual, pre, post, comb, self.layer_name
        )
        return self.finish_ffn(ffn_out, new_residual, next_pre, post_out, comb_out)


class FlashDep4RuntimeModel(FlashRuntimeModel):
    block_cls = FlashDep4RuntimeBlock

    def __init__(self, atom_config):
        super().__init__(atom_config)
        for idx in range(len(self.layers) - 1):
            if self.layers[idx + 1].engram is not None:
                self.layers[idx]._fuse_combine_ep_mode = 1
        if self.layers:
            self.layers[-1]._fuse_combine_ep_mode = 2

    def begin_forward(self, hidden, engram_embeddings):
        v41_flash_dep4_reset_mono(hidden)
        super().begin_forward(hidden, engram_embeddings)

    def end_forward(self, hidden, engram_embeddings):
        super().end_forward(hidden, engram_embeddings)
        v41_flash_dep4_end_mono(hidden)

    def placement_reserve_bytes(self, config) -> int:
        spec = config.speculative_config
        num_spec = 0 if spec is None else spec.num_speculative_tokens
        max_tokens = config.max_num_seqs * (num_spec + 1)
        hf_cfg = config.hf_config
        total_layers = hf_cfg.num_hidden_layers + (
            hf_cfg.num_nextn_predict_layers if num_spec > 0 else 0
        )
        index_layers = sum(
            1
            for layer_spec in self.topology
            if layer_spec.mode in (AttentionMode.FULL, AttentionMode.REINDEX)
        )
        return dep4.reserve_bytes(max_tokens, total_layers, index_layers=index_layers)

    def forward(self, input_ids, positions, inputs_embeds=None):
        forward = get_forward_context()
        context = forward.context
        device_tensor = input_ids if input_ids is not None else inputs_embeds
        is_cuda = isinstance(device_tensor, torch.Tensor) and device_tensor.is_cuda
        capturing = forward.in_hipgraph or (
            is_cuda and torch.cuda.is_current_stream_capturing()
        )
        try:
            if not is_flash_decode_step(context, require_unified=False):
                return super().forward(input_ids, positions, inputs_embeds)
            with dep4.decode_scope(
                prepare=context is None or context.forward_mode is None
            ):
                return super().forward(input_ids, positions, inputs_embeds)
        finally:
            if capturing:
                dev = (
                    device_tensor.device
                    if isinstance(device_tensor, torch.Tensor)
                    else None
                )
                end_moe_pre_mono_step(dev)
                end_attn_mono_step(dev)


class FlashDep4DraftMoE(FlashDraftMoEMixin, MoE):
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


class FlashDep4DraftBlock(FlashDep4BlockMixin, DraftBlock):
    moe_cls = FlashDep4DraftMoE

    def __init__(
        self, config, spec, stage, prefix="", *, moe_quant_config, alt_stream=None
    ):
        super().__init__(
            config,
            spec,
            stage,
            prefix=prefix,
            moe_quant_config=moe_quant_config,
            alt_stream=alt_stream,
        )
        if stage == config.num_nextn_predict_layers - 1:
            self._fuse_combine_ep_mode = 2

    def ffn_forward(self, output, residual, pre, post, comb):
        if not torch.compiler.is_compiling() and self._fuse_combine_ep_mode in (1, 2):
            return self._ffn_forward_fused_epilogue(output, residual, pre, post, comb)
        return super().ffn_forward(output, residual, pre, post, comb)


class FlashDep4DSpark(FlashDSparkMixin, DeepseekV41DSpark):
    draft_block_cls = FlashDep4DraftBlock

    def block_backbone(self, input_ids, positions, num_draft):
        fc = get_forward_context()
        prepare = (fc.context is None or fc.context.forward_mode is None) and bool(
            fc.in_hipgraph
        )
        with dep4.decode_scope(prepare=prepare):
            return super().block_backbone(input_ids, positions, num_draft)

    def forward_spec(self, input_ids, positions, num_draft=None):
        """Uncaptured whole-block helper; DSparkProposer captures block_backbone directly."""
        width = self.block_size if num_draft is None else num_draft
        return self.head_and_sample(
            DeepseekV41DSpark.block_backbone(self, input_ids, positions, width),
            input_ids,
            width,
        )
