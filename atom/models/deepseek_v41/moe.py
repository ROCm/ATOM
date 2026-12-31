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

Where the shared expert is native MXFP8 and runs on the layer's stream, it
reads the MXFP8 pair of its input that the FFN seam writes with the norm
(`takes_mxfp8_input`), so it launches no quantize of its own.

The shared expert is its own module unless it has the routed experts' format:
an FP4PTPC checkpoint's per-channel FP8 one is fused into the routed experts
that online quantization makes per-channel FP8 (FusedMoE's fused shared slot).
"""

import logging

import torch
from aiter.jit.utils.torch_guard import torch_compile_guard

from atom.config import get_current_atom_config
from atom.model_ops.blockscale import quantize_fp8
from atom.model_ops.deepseek_v41.fused_route import FusedRoute, PlacedTopk, first_route
from atom.model_ops.deepseek_v41.router import (
    router_logits as fixed_order_router_logits,
)
from atom.model_ops.deepseek_v41.router import router_supported
from atom.model_ops.moe import FusedMoE
from atom.model_ops.topK import mm_topk, topk_meta_rows
from atom.model_ops.utils import atom_parameter
from atom.models.deepseek_v4 import DeepseekV4Args
from atom.models.deepseek_v4 import MoE as V4MoE
from atom.models.deepseek_v41.config import FP4PTPC_RECIPE
from atom.models.deepseek_v41.persistent_shared import (
    build_persistent_shared,
    persistent_shared_supported,
    prepare_weights,
    refresh_weights_in_place,
)
from atom.utils.forward_context import get_forward_context, pass_scheduled_tokens_gpu

logger = logging.getLogger("atom")


@torch_compile_guard(mutates_args=["output"], gen_fake=lambda output: None)
def v41_record_tbo_expert_output(output: torch.Tensor) -> None:
    # Keep this runtime stream dependency in compiled execution as well.
    from atom.utils.tbo.ubatching import tbo_active

    if tbo_active():
        output.record_stream(torch.cuda.current_stream())


def _text_only_step() -> bool:
    """No image rows this step: `MoE._topk` routes with the one bias."""
    return getattr(get_forward_context().attn_metadata, "image_mask", None) is None


class MoE(V4MoE):
    """DeepSeek-V4.1 MoE with optional FP4/FP8 MegaMoE persistent shared experts."""

    post_load_in_place = True
    _persistent_weights = None
    _persistent_eager_handle = None
    _persistent_capable: bool | None = None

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
        self._persistent_weights = None
        self._persistent_captured_handles: dict[int, object] = {}
        self._persistent_eager_handle = None
        self._persistent_capable: bool | None = None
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
        # Where its routing is the one taken, with EPLB on and EP. Which layers
        # EPLB places is EPLB's own map (`eplb_places`), asked per step.
        placed = PlacedTopk.for_layer(*route, applies=_text_only_step)
        if placed is not None:
            config = get_current_atom_config()
            if not (config.eplb_enable and self.experts.use_ep):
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
        # create_comm_fused_moe_backend excludes TBO (and DP > 1), so TBO
        # returns the fallback routed output before shared combine/mHC.
        # This marker protects consumers after dispatch returns; it cannot
        # fence an internal combine in a backend returning is_complete=True.
        v41_record_tbo_expert_output(routed)
        return routed, is_complete

    def routed_with_shared_mxfp8(self, x, x_fp8, x_scale):
        routed = super().routed_with_shared_mxfp8(x, x_fp8, x_scale)
        v41_record_tbo_expert_output(routed)
        return routed

    @torch.inference_mode()
    def post_load(self) -> None:
        """Refresh packed persistent shared weights in place after weight load.

        Preserves tensor addresses baked into captured CUDA graphs; only clears
        the uncaptured eager handle when weights have not been packed yet.
        """
        if self._persistent_weights is not None and self.shared_experts is not None:
            refresh_weights_in_place(self._persistent_weights, self.shared_experts)
        else:
            self._persistent_eager_handle = None
        self._persistent_capable = None

    @torch.inference_mode()
    def after_weight_update(self) -> None:
        """Refresh packed persistent shared weights in place after rollout sync."""
        self.post_load()

    def _use_persistent_shared(self, num_tokens: int) -> bool:
        if (
            self._persistent_capable is False
            or not num_tokens
            or self.tp_size != 1
            or self.shared_experts is None
        ):
            return False
        if torch.compiler.is_compiling():
            if not getattr(MoE, "_persistent_shared_compile_logged", False):
                logger.info(
                    "Persistent shared expert skipped during torch.compile tracing"
                )
                MoE._persistent_shared_compile_logged = True
            return False
        capable = self._persistent_capable
        if capable is None:
            capable = persistent_shared_supported(self.experts, self.shared_experts)
            self._persistent_capable = capable
            if not capable:
                return False
        return self.experts.combine_accepts_shared(num_tokens)

    def _run_persistent_shared(self, x, x_fp8=None, x_scale=None):
        if self._persistent_weights is None:
            self._persistent_weights = prepare_weights(self.shared_experts)
        if x_fp8 is None:
            x_fp8, x_scale = quantize_fp8(x)
        num_tokens = x_fp8.shape[0]
        x_scale_u8 = x_scale.view(torch.uint8)
        capturing = x_fp8.is_cuda and torch.cuda.is_current_stream_capturing()
        handles = self.__dict__.setdefault("_persistent_captured_handles", {})
        captured = handles.get(num_tokens)
        if captured is not None:
            shared = build_persistent_shared(
                x_fp8, x_scale_u8, self._persistent_weights, cached_handle=captured
            )
            handles[num_tokens] = shared
        elif capturing:
            shared = build_persistent_shared(
                x_fp8, x_scale_u8, self._persistent_weights
            )
            handles[num_tokens] = shared
        else:
            shared = build_persistent_shared(
                x_fp8,
                x_scale_u8,
                self._persistent_weights,
                cached_handle=self._persistent_eager_handle,
            )
            self._persistent_eager_handle = shared
        logits = self.experts._routing_logits(x, self.router_logits(x))
        routed = self.experts.forward_impl(x, logits, shared_add=shared)
        v41_record_tbo_expert_output(routed)
        return routed

    def single_stream_moe_forward(self, x, x_fp8=None, x_scale=None):
        if not self._use_persistent_shared(x.shape[0]):
            return super().single_stream_moe_forward(x, x_fp8, x_scale)
        return self._run_persistent_shared(x, x_fp8, x_scale)

    def dual_stream_moe_forward(self, x):
        if self._use_persistent_shared(x.shape[0]):
            return self._run_persistent_shared(x)
        return super().dual_stream_moe_forward(x)

    def forward(self, hidden, hidden_fp8=None, hidden_scale=None):
        """``hidden_fp8`` / ``hidden_scale``: the MXFP8 pair of ``hidden`` that
        the FFN seam writes with the norm, for the shared expert in place of
        its own quantize launch; only where `takes_mxfp8_input` holds."""
        width = hidden.shape[-1]
        if hidden_fp8 is None:
            return super().forward(hidden.reshape(-1, width)).view_as(hidden)
        return self.single_stream_moe_forward(
            hidden.reshape(-1, width),
            hidden_fp8.reshape(-1, width),
            hidden_scale.reshape(-1, width // 32),
        ).view_as(hidden)
