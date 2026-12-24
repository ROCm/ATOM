# SPDX-License-Identifier: MIT
"""V4.1 routed experts: V4's MoE with image-specific routing bias.

The two models share this layer. Routing is `sqrtsoftplus` with a
selection-only per-expert bias, renormalized top-k and a `routed_scaling_factor`;
the experts use the inherited V4 quantization, clamped SwiGLU and whole-expert
ownership. The routed FP4 experts take MXFP8 activations, as the checkpoint's
reference runs them: aiter's gfx950 default for them is MXFP4, which put the
routed output ~12% off the reference and cost ~1.4pp of GSM8K. Activation
format, routing-weight placement and kernel dispatch are owned by V4/FusedMoE.
`DeepseekV4Args` reads all of it off the V4.1 config by its HF names, so V4's
`MoE` constructs directly. vLLM's ROCm V4.1 reuses the V4 MoE the same way.

The gate's GEMM at decode widths (`router_supported`) is the fixed-order router
GEMV of `atom.model_ops.deepseek_v41.router`, the one the mono decode's MoE
kernel runs, so the two decode paths route alike bit for bit; other widths and
shapes keep the gate's own GEMM.

`bias_vl` is the one V4.1-only tensor: a second routing bias for image sentinel
tokens. Mixed image/text prefills use the shared fused two-bias router;
expert dispatch, quantization, shared overlap and combination stay in V4.

Where the shared expert is native MXFP8 (`takes_mxfp8_input`, including C16
dual-stream target layers), it reads the MXFP8 pair of its input that the FFN
seam writes with the norm, so neither it nor C16 routed decode launches a
separate quantize of its own. When `aiter` lacks `gate_up_silu_mxfp8_32`,
`Expert._gate_up_silu_applies()` dynamically probes via `try`/`getattr` and
falls back to `ROCm/ATOM:main`'s `gate_up_proj + fused_clamp_act_mul` /
`silu_and_mul_mxfp8_fuse` path with zero hard import errors.

The shared expert is its own module unless it has the routed experts' format:
an FP4PTPC checkpoint's per-channel FP8 one is fused into the routed experts
that online quantization makes per-channel FP8 (FusedMoE's fused shared slot).
"""

import os

import torch
from aiter.jit.utils.torch_guard import torch_compile_guard

try:
    from aiter.ops.dsv41_moe_pre_mono import try_rtk_mono
except ImportError:
    try_rtk_mono = None

try:
    from aiter.ops.flydsl.kernels.dspark_rtk_gfx1250 import (
        preload_dspark_rtk_gfx1250,
        try_dspark_rtk_gfx1250,
    )
except ImportError:
    preload_dspark_rtk_gfx1250 = None
    try_dspark_rtk_gfx1250 = None

from atom.config import get_current_atom_config
from atom.model_ops import compact_tp4
from atom.model_ops.deepseek_v41.fused_route import FusedRoute, PlacedTopk, first_route
from atom.model_ops.deepseek_v41.router import (
    router_logits as fixed_order_router_logits,
)
from atom.model_ops.deepseek_v41.router import router_supported
from atom.model_ops.module_dispatch_ops import _dual_stream_is_active
from atom.model_ops.moe import FusedMoE
from atom.model_ops.topK import mm_topk, topk_meta_rows
from atom.model_ops.utils import atom_parameter
from atom.models.deepseek_v4 import DeepseekV4Args
from atom.models.deepseek_v4 import MoE as V4MoE
from atom.models.deepseek_v41.config import FP4PTPC_RECIPE
from atom.utils.forward_context import get_forward_context, pass_scheduled_tokens_gpu


@torch_compile_guard(mutates_args=["output"], gen_fake=lambda output: None)
def v41_record_tbo_expert_output(output: torch.Tensor) -> None:
    # Keep this runtime stream dependency in compiled execution as well.
    from atom.utils.tbo.ubatching import tbo_active

    if tbo_active():
        output.record_stream(torch.cuda.current_stream())


def _text_only_step() -> bool:
    """No image rows this step: `MoE._topk` routes with the one bias."""
    return getattr(get_forward_context().attn_metadata, "image_mask", None) is None


def _has_backbone_gate(layer) -> bool:
    gate = getattr(layer, "gate", None)
    w = getattr(gate, "weight", None)
    return isinstance(w, torch.Tensor) and tuple(w.shape) == (384, 5120)


def _decode_text_only_step() -> bool:
    """Main target decode step with no image mask and no bounded-replay query slice."""
    from atom.utils.tbo.ubatching import tbo_active

    if tbo_active():
        return False
    ctx = get_forward_context()
    fwd = getattr(ctx, "context", None)
    if fwd is not None:
        if getattr(fwd, "is_prefill", False) or getattr(fwd, "is_draft", False):
            return False
        mode = getattr(fwd, "forward_mode", None)
        if mode is not None and (
            bool(getattr(getattr(mode, "sync", None), "any_rank_has_prefill", False))
            or (
                getattr(mode, "use_cudagraph", None) is False
                and not bool(getattr(ctx, "in_hipgraph", False))
                and not torch.cuda.is_current_stream_capturing()
            )
        ):
            return False
    meta = getattr(ctx, "attn_metadata", None)
    if meta is None:
        return False
    if (
        getattr(meta, "image_mask", None) is not None
        or getattr(meta, "queries", None) is not None
    ):
        return False
    step = getattr(meta, "step", None)
    return bool(step is not None and getattr(step, "decode", False))


def _is_non_gfx1250_gpu() -> bool:
    if torch.version.hip is None or not torch.cuda.is_available():
        return False
    arch = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).gcnArchName.split(":")[0]
    return arch != "gfx1250"


def _decode_mono_eligible_for(layer) -> bool:
    experts = getattr(layer, "experts", None)
    return (
        os.environ.get("ATOM_DSV41_MOE_PRE_MONO", "1") == "1"
        and not _is_non_gfx1250_gpu()
        and not getattr(layer, "_c16", False)
        and not getattr(layer, "_is_draft_layer", False)
        and _has_backbone_gate(layer)
        and not getattr(layer, "_use_comm_fused_dispatch", False)
        and experts is not None
        and getattr(experts, "_shared_in_expert", None) is None
        and getattr(experts, "balance_router_logits", None) is None
        and _decode_text_only_step()
    )


def _draft_rtk_eligible_for(layer, rows: int | None = None) -> bool:
    experts = getattr(layer, "experts", None)
    gate = getattr(layer, "gate", None)
    gate_w = getattr(gate, "weight", None)
    if not (
        getattr(layer, "_is_draft_layer", False)
        and try_dspark_rtk_gfx1250 is not None
        and os.environ.get("ATOM_DSPARK_RTK_FUSED", "1") == "1"
        and os.environ.get("AITER_DSPARK_RTK_FUSED", "1") == "1"
        and (rows is None or 1 <= int(rows) <= 640)
        and gate_w is not None
        and tuple(getattr(gate_w, "shape", ())) == (128, 5120)
        and experts is not None
        and not getattr(layer, "_c16", False)
        and not getattr(layer, "_use_comm_fused_dispatch", False)
        and getattr(experts, "_shared_in_expert", None) is None
        and getattr(experts, "balance_router_logits", None) is None
        and _text_only_step()
    ):
        return False
    if torch.version.hip is not None:
        dev = getattr(gate_w, "device", None)
        if dev is not None and getattr(dev, "type", None) == "cuda":
            arch = torch.cuda.get_device_properties(dev).gcnArchName.split(":")[0]
            if arch != "gfx1250":
                return False
    from atom.utils.tbo.ubatching import tbo_active

    ctx = get_forward_context()
    fwd = getattr(ctx, "context", None)
    return not tbo_active() and not (
        fwd is not None and getattr(fwd, "is_prefill", False)
    )


def _try_rtk_routes_for(layer, x: torch.Tensor):
    experts = getattr(layer, "experts", None)
    if _draft_rtk_eligible_for(layer, x.shape[0]):
        if (
            preload_dspark_rtk_gfx1250 is not None
            and not torch.cuda.is_current_stream_capturing()
        ):
            preload_dspark_rtk_gfx1250(x.device)
        res = try_dspark_rtk_gfx1250(
            x=x,
            gate_weight=layer.gate.weight,
            correction_bias=layer.gate.e_score_correction_bias,
            routed_scaling_factor=layer.routed_scaling_factor,
            topk=experts.top_k,
            renormalize=bool(experts.renormalize),
            scoring_func=experts.scoring_func,
            num_fused_shared_experts=experts.num_fused_shared_experts,
            num_valid_rows=pass_scheduled_tokens_gpu(x.shape[0]),
        )
        if res is not None:
            return res
    if try_rtk_mono is None or not _decode_mono_eligible_for(layer):
        return None
    return try_rtk_mono(
        x=x,
        gate_weight=layer.gate.weight,
        correction_bias=layer.gate.e_score_correction_bias,
        routed_scaling_factor=layer.routed_scaling_factor,
        topk=experts.top_k,
        renormalize=bool(experts.renormalize),
        scoring_func=experts.scoring_func,
        num_fused_shared_experts=experts.num_fused_shared_experts,
        num_valid_rows=pass_scheduled_tokens_gpu(x.shape[0]),
        layer_id=getattr(layer, "layer_id", 0),
    )


@torch_compile_guard(
    mutates_args=[],
    gen_fake=lambda x, x_fp8, x_scale, prefix: torch.empty_like(x),
)
def v41_compact_moe_mxfp8(
    x: torch.Tensor, x_fp8: torch.Tensor, x_scale: torch.Tensor, prefix: str
) -> torch.Tensor:
    # Keep the FFN MXFP8 pair as explicit graph inputs across both single-stream
    # and dual-stream target forwards so neither shared nor routed re-quantizes x.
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


class MoE(V4MoE):
    _c16 = False

    def __init__(
        self,
        config,
        layer_id: int,
        prefix: str = "",
        *,
        quant_config,
        alt_stream: torch.cuda.Stream | None = None,
        enable_eplb: bool = True,
    ):
        args = DeepseekV4Args.from_hf_config(config)
        args.quant_config = quant_config
        args.moe_fp8_activations = True
        super().__init__(
            layer_id,
            args,
            prefix=prefix,
            alt_stream=alt_stream,
            enable_eplb=enable_eplb,
        )
        if config.fp4ptpc and not self._fuse_shared_into_routed:
            # Standalone, the per-channel FP8 shared expert has no GEMM at TP4.
            raise ValueError(f"{prefix}: {FP4PTPC_RECIPE}")
        self.gate.bias_vl = atom_parameter(
            torch.empty(args.n_routed_experts, dtype=torch.float32)
        )

        self.experts.custom_routing_function = self._topk
        # `_topk` on a text-only step (its bias and scaling factor), in one
        # launch with the placement: `FusedRoute` at decode widths, else, where
        # EPLB places the layer, aiter's top-k writing the physical slots.
        route = (
            self.experts,
            self.gate.e_score_correction_bias,
            self.routed_scaling_factor,
        )
        placed = PlacedTopk.for_layer(*route, applies=_text_only_step)
        if placed is not None:
            atom_cfg = get_current_atom_config()
            if not (atom_cfg.eplb_enable and self.experts.use_ep):
                placed = None
        self.experts.fused_route = first_route(
            FusedRoute.for_layer(*route, applies=_text_only_step), placed
        )

    def _topk(self, hidden_states, gating_output, topk, renormalize):
        image_mask = getattr(get_forward_context().attn_metadata, "image_mask", None)
        num_shared = self.experts.num_fused_shared_experts
        if image_mask is None:
            return FusedMoE.select_experts(
                hidden_states=hidden_states,
                router_logits=gating_output,
                top_k=topk,
                use_grouped_topk=False,
                renormalize=renormalize,
                scoring_func="sqrtsoftplus",
                e_score_correction_bias=self.gate.e_score_correction_bias,
                num_fused_shared_experts=num_shared,
                routed_scaling_factor=self.routed_scaling_factor,
            )
        rows = gating_output.shape[0]
        if num_shared:
            # Routed columns first; the shared ones are prefilled.
            weights, ids = topk_meta_rows(rows)
        else:
            ids = torch.empty(
                (rows, topk), dtype=torch.int32, device=gating_output.device
            )
            weights = torch.empty(
                (rows, topk), dtype=torch.float32, device=gating_output.device
            )
        mm_topk(
            ids=None,
            gating_output=gating_output,
            bias=self.gate.e_score_correction_bias,
            bias_alt=self.gate.bias_vl,
            hash_table=None,
            vocab_size=0,
            renormalize=renormalize,
            scaling=self.routed_scaling_factor,
            out_ids=ids[:, :topk],
            out_weights=weights[:, :topk],
            image_mask=image_mask.flatten(),
            num_valid_rows=pass_scheduled_tokens_gpu(rows),
        )
        return weights, ids

    def router_logits(self, x: torch.Tensor) -> torch.Tensor:
        """The gate: at decode widths the fixed-order router GEMV that the mono
        decode's MoE kernel runs too, else the gate's own GEMM."""
        if router_supported(x, self.gate.weight):
            return fixed_order_router_logits(x, self.gate.weight)
        return self.gate(x)

    def takes_mxfp8_input(self) -> bool:
        """C16 target layers carry the FFN MXFP8 pair across single- and dual-stream via `v41_compact_moe_mxfp8`."""
        if self._c16:
            return (
                self.shared_experts is not None
                and "forward" not in vars(self.shared_experts)
                and self.shared_experts.reads_mxfp8_input()
                and not self._use_comm_fused_dispatch
            )
        return super().takes_mxfp8_input()

    def _decode_mono_eligible(self) -> bool:
        return _decode_mono_eligible_for(self)

    def _try_rtk_routes(self, x: torch.Tensor):
        return _try_rtk_routes_for(self, x)

    def _run_shared_expert(self, x: torch.Tensor, x_fp8=None, x_scale=None):
        if self.shared_experts is None:
            return None
        if (
            x_fp8 is not None
            and x_scale is not None
            and self.shared_experts.reads_mxfp8_input()
        ):
            return self.shared_experts.forward(x, x_fp8=x_fp8, x_scale=x_scale)
        return self.shared_experts.forward(x)

    def _dual_stream_with_shared_mxfp8(self, x, x_fp8, x_scale, pre_routes=None):
        routed_stream = torch.cuda.current_stream(x.device)
        self.alt_stream.wait_stream(routed_stream)
        had_pre_routes = pre_routes is not None
        if pre_routes is None:
            pre_routes = self._try_rtk_routes(x)
        if self.experts.combine_accepts_shared(x.shape[0]):
            router_logits = None if pre_routes is not None else self.router_logits(x)
            from atom.utils.region_graph import (
                decode_token_graph_capturing,
                note_unjoined_side_stream,
            )

            eventless_sh = os.environ.get(
                "AITER_MEGA_EVENTLESS_SHARED", "0"
            ) == "1" and decode_token_graph_capturing(
                is_draft_layer=bool(getattr(self, "_is_draft_layer", False))
            )
            if had_pre_routes and decode_token_graph_capturing(
                is_draft_layer=bool(getattr(self, "_is_draft_layer", False))
            ):

                def produce_shared():
                    with torch.cuda.stream(self.alt_stream):
                        sh = self._run_shared_expert(x, x_fp8, x_scale)
                        sh_ready = None
                        if sh is not None and not eventless_sh:
                            sh_ready = torch.cuda.Event()
                            sh_ready.record(self.alt_stream)
                    if sh is not None and eventless_sh:
                        note_unjoined_side_stream(self.alt_stream)
                    if sh is not None:
                        sh.record_stream(routed_stream)
                        return sh, (self.alt_stream if eventless_sh else sh_ready)
                    return None, None

                routed = self.experts.forward_impl(
                    x,
                    None,
                    shared_add=produce_shared,
                    shared_ready=None,
                    pre_routes=pre_routes,
                )
                v41_record_tbo_expert_output(routed)
                return self.combine_outputs(
                    routed, None, prefix=f"{self.prefix}.combine_outputs"
                )
            with torch.cuda.stream(self.alt_stream):
                shared = self._run_shared_expert(x, x_fp8, x_scale)
                shared_ready = None
                if shared is not None and not eventless_sh:
                    shared_ready = torch.cuda.Event()
                    shared_ready.record(self.alt_stream)
            if shared is not None and eventless_sh:
                note_unjoined_side_stream(self.alt_stream)
            if shared is not None:
                shared.record_stream(routed_stream)
            sync_obj = (
                (self.alt_stream if eventless_sh else shared_ready)
                if shared is not None
                else None
            )
            if pre_routes is not None:
                routed = self.experts.forward_impl(
                    x,
                    None,
                    shared_add=shared,
                    shared_ready=sync_obj,
                    pre_routes=pre_routes,
                )
                v41_record_tbo_expert_output(routed)
                return self.combine_outputs(
                    routed, None, prefix=f"{self.prefix}.combine_outputs"
                )
            return self._routed_with_shared_in_combine(
                x,
                shared,
                sync_obj,
                router_logits=router_logits,
            )
        shared_done = False
        try:
            if pre_routes is not None:
                routed = self.experts.forward_impl(x, None, pre_routes=pre_routes)
                v41_record_tbo_expert_output(routed)
                is_complete = False
            else:
                routed, is_complete = self.routed_expert_forward(x)
            if is_complete:
                return routed
            with torch.cuda.stream(self.alt_stream):
                shared = self._run_shared_expert(x, x_fp8, x_scale)
            shared.record_stream(routed_stream)
            shared_done = True
        finally:
            if shared_done:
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
        shared = self._run_shared_expert(x, x_fp8, x_scale)
        if (
            shared is not None
            and not torch.compiler.is_compiling()
            and self.experts.combine_accepts_shared(x.shape[0])
        ):
            routed = self.experts.forward_impl(
                x, None, shared_add=shared, shared_ready=None, pre_routes=routes
            )
            v41_record_tbo_expert_output(routed)
            return self.combine_outputs(
                routed, None, prefix=f"{self.prefix}.combine_outputs"
            )
        routed = self.experts.forward_impl(x, None, pre_routes=routes)
        v41_record_tbo_expert_output(routed)
        return self.combine_outputs(
            routed, shared, prefix=f"{self.prefix}.combine_outputs"
        )

    def _c16_forward(self, x, *, dual, x_fp8=None, x_scale=None):
        """Compact target decode, including the ordinary gather + TP reduction."""
        experts = self.experts
        method = experts.quant_method
        rows = x.shape[0]
        small = 0 < rows <= 96
        # Every rank reduces the whole bucket, including zero scheduled rows.
        reduce = method.c16_reduce if small else None
        prequant = None
        if (
            small
            and rows > 32
            and method.c16_prequant
            and x_fp8 is not None
            and x_scale is not None
            and x_fp8.shape == x.shape
            and x_scale.shape == (rows, x.shape[1] // 32)
            and x_fp8.dtype == torch.float8_e4m3fn
            and x_scale.dtype in (torch.float8_e8m0fnu, torch.uint8)
            and x_fp8.device == x_scale.device == x.device
            and x_fp8.is_contiguous()
            and x_scale.is_contiguous()
        ):
            prequant = x_fp8, x_scale
        if dual:
            main_stream = torch.cuda.current_stream(x.device)
            self.alt_stream.wait_stream(main_stream)
            compact_tp4.on_stream_fork(x.device)
        try:
            if dual:
                with torch.cuda.stream(self.alt_stream):
                    if x_fp8 is None:
                        shared = self.shared_experts.forward(x)
                    else:
                        shared = self.shared_experts.forward(
                            x, x_fp8=x_fp8, x_scale=x_scale
                        )
                shared.record_stream(main_stream)
            elif x_fp8 is not None:
                shared = self.shared_experts(x, x_fp8=x_fp8, x_scale=x_scale)
            else:
                shared = self.shared_experts(x)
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
                pass_scheduled_tokens_gpu(rows),
                prequant=prequant,
                defer=reduce is not None,
            )
        finally:
            if dual:
                # record_stream protects storage but does not order the read.
                main_stream.wait_stream(self.alt_stream)
                compact_tp4.on_stream_join(x.device)
        if reduce is not None:
            grouped_out, topids_to_rows, gather_w = routed
            return reduce(grouped_out, topids_to_rows, gather_w, shared)
        return self.combine_outputs(
            routed, shared, prefix=f"{self.prefix}.combine_outputs"
        )

    def single_stream_moe_forward(self, x, x_fp8=None, x_scale=None):
        if getattr(self, "_c16", False) and compact_tp4.decode_active():
            return self._c16_forward(x, dual=False, x_fp8=x_fp8, x_scale=x_scale)
        rtk_fn = getattr(self, "_try_rtk_routes", None)
        routes = None if rtk_fn is None else rtk_fn(x)
        if routes is not None:
            return self.forward_pre_routed(
                x, routes[0], routes[1], x_fp8=x_fp8, x_scale=x_scale, dual=False
            )
        return super().single_stream_moe_forward(x, x_fp8, x_scale)

    def dual_stream_moe_forward(self, x, x_fp8=None, x_scale=None):
        if getattr(self, "_c16", False) and compact_tp4.decode_active():
            return self._c16_forward(x, dual=True, x_fp8=x_fp8, x_scale=x_scale)
        if (
            getattr(self, "_c16", False)
            and x_fp8 is not None
            and not self._use_comm_fused_dispatch
            and not self.experts.combine_accepts_shared(x.shape[0])
        ):
            main_stream = torch.cuda.current_stream(x.device)
            self.alt_stream.wait_stream(main_stream)
            try:
                with torch.cuda.stream(self.alt_stream):
                    shared = self.shared_experts.forward(
                        x, x_fp8=x_fp8, x_scale=x_scale
                    )
                shared.record_stream(main_stream)
                routed, is_complete = self.routed_expert_forward(x)
            finally:
                main_stream.wait_stream(self.alt_stream)
            if is_complete:
                return routed
            return self.combine_outputs(
                routed, shared, prefix=f"{self.prefix}.combine_outputs"
            )
        dual_mxfp8_fn = getattr(self, "_dual_stream_with_shared_mxfp8", None)
        if (
            dual_mxfp8_fn is not None
            and not getattr(self, "_c16", False)
            and not getattr(self, "_use_comm_fused_dispatch", False)
            and (
                getattr(self, "_decode_mono_eligible", lambda: False)()
                or _draft_rtk_eligible_for(self, x.shape[0])
            )
        ):
            return dual_mxfp8_fn(x, x_fp8, x_scale)
        return super().dual_stream_moe_forward(x)

    def routed_expert_forward(
        self,
        x: torch.Tensor,
        shared_partial: torch.Tensor | None = None,
        router_logits: torch.Tensor | None = None,
        before_stage2_for_rows=None,
        before_shared_add=None,
        stage2_stream: torch.cuda.Stream | None = None,
        shared_ready: torch.cuda.Event | None = None,
    ) -> tuple[torch.Tensor, bool]:
        routed, is_complete = super().routed_expert_forward(
            x,
            shared_partial=shared_partial,
            router_logits=router_logits,
            before_stage2_for_rows=before_stage2_for_rows,
            before_shared_add=before_shared_add,
            stage2_stream=stage2_stream,
            shared_ready=shared_ready,
        )
        v41_record_tbo_expert_output(routed)
        return routed, is_complete

    def routed_with_shared_mxfp8(self, x, x_fp8, x_scale):
        routed = super().routed_with_shared_mxfp8(x, x_fp8, x_scale)
        v41_record_tbo_expert_output(routed)
        return routed

    def forward(self, hidden, hidden_fp8=None, hidden_scale=None):
        """``hidden_fp8`` / ``hidden_scale``: the MXFP8 pair of ``hidden`` that
        the FFN seam writes with the norm, for the shared expert in place of
        its own quantize launch; only where `takes_mxfp8_input` holds."""
        width = hidden.shape[-1]
        flat = hidden.reshape(-1, width)
        if hidden_fp8 is None:
            if self._c16:
                return torch.ops.aiter.maybe_dual_stream_forward(
                    flat, self.prefix
                ).view_as(hidden)
            return super().forward(flat).view_as(hidden)
        codes = hidden_fp8.reshape(-1, width)
        scales = hidden_scale.reshape(-1, width // 32)
        if self._c16:
            return v41_compact_moe_mxfp8(flat, codes, scales, self.prefix).view_as(
                hidden
            )
        return self.single_stream_moe_forward(flat, codes, scales).view_as(hidden)
