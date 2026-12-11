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

import torch
from aiter.jit.utils.torch_guard import torch_compile_guard

from atom.config import get_current_atom_config
from atom.model_ops.deepseek_v41.fused_route import FusedRoute
from atom.model_ops.deepseek_v41.router import (
    router_logits as fixed_order_router_logits,
)
from atom.model_ops.deepseek_v41.router import router_supported
from atom.model_ops.fused_moe.mori_v2_shared_expert import (
    prepare_gate_up,
    prepare_shared_call,
    shared_experts_type,
)
from atom.model_ops.moe import FusedMoE, Mxfp4MoEMethod
from atom.model_ops.topK import mm_topk, topk_meta_rows
from atom.model_ops.utils import atom_parameter
from atom.models.deepseek_v4 import DeepseekV4Args
from atom.models.deepseek_v4 import MoE as V4MoE
from atom.models.deepseek_v41.config import FP4PTPC_RECIPE
from atom.mono.weights.layer import _unshuffle_linear_weight
from atom.utils import envs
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


class MoE(V4MoE):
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
        # launch with the placement.
        self.experts.fused_route = FusedRoute.for_layer(
            self.experts,
            self.gate.e_score_correction_bias,
            self.routed_scaling_factor,
            applies=_text_only_step,
        )
        self.register_buffer("_local_shared_gate_up", None, persistent=False)
        self.register_buffer("_local_shared_gate_up_scale", None, persistent=False)
        self._use_local_shared = (
            envs.ATOM_MORI_V2_MXFP8_SHARED
            and envs.ATOM_MORI_V2
            and envs.ATOM_MEGA_STAGE2_FUSED
            and self.experts.moe_parallel_config.use_mori_kernels
            and layer_id < args.n_layers
            and args.swiglu_limit > 0
            and self._has_local_shared_layout()
            and shared_experts_type() is not None
        )
        if self._use_local_shared:
            get_current_atom_config().compilation_config.static_forward_context[
                prefix
            ] = self

    def _has_local_shared_layout(self) -> bool:
        method = self.experts.quant_method
        shared = self.shared_experts
        if (
            shared is None
            or not isinstance(method, Mxfp4MoEMethod)
            or not method.is_gfx1250
            or method.use_triton
            or method.use_triton_ep
            or self.experts.combine_output_is_reduced()
            or self.experts.gathers_dp_rows
        ):
            return False
        gate, down = shared.gate_up_proj, shared.w2
        hidden, inter = down.weight.shape
        return (
            hidden > 0
            and inter > 0
            and hidden % 256 == 0
            and inter % 128 == 0
            and gate.weight.shape == (2 * inter, hidden)
            and all(
                linear.native_a8_group_rows == 32
                and not linear.runs_bf16
                and linear.weight.dtype == torch.float8_e4m3fn
                and linear.weight_scale is not None
                and linear.weight_scale.dtype in (torch.uint8, torch.float8_e8m0fnu)
                and linear.weight_scale.shape[0] * 32 == linear.weight.shape[0]
                and linear.weight_scale.shape[1] * 32 == linear.weight.shape[1]
                for linear in (gate, down)
            )
        )

    def process_weights_after_loading(self) -> None:
        if self._use_local_shared:
            gate = self.shared_experts.gate_up_proj
            with torch.no_grad():
                self._local_shared_gate_up, self._local_shared_gate_up_scale = (
                    prepare_gate_up(
                        _unshuffle_linear_weight(gate.weight), gate.weight_scale
                    )
                )

    def _local_shared_forward(self, x, x_fp8=None, x_scale=None):
        if self._local_shared_gate_up is None or not (
            self.experts.combine_accepts_local_shared(x.shape[0])
        ):
            return None
        down = self.shared_experts.w2
        if not getattr(down.weight, "is_shuffled", False):
            return None
        # A zero-token rank still participates in routed EP. The clamped
        # shared path changes only local work, so it can omit the workspace.
        shared_experts = None
        if x.shape[0] > 0:
            shared_experts = prepare_shared_call(
                x,
                x_fp8,
                x_scale,
                self._local_shared_gate_up,
                self._local_shared_gate_up_scale,
                down.weight,
                down.weight_scale,
            )
        routed, _ = self.experts.forward_maybe_comm_fused(
            x, self.router_logits(x), None, shared_experts=shared_experts
        )
        v41_record_tbo_expert_output(routed)
        return self.combine_outputs(
            routed, None, prefix=f"{self.prefix}.combine_outputs"
        )

    def single_stream_moe_forward(self, x, x_fp8=None, x_scale=None):
        out = self._local_shared_forward(x, x_fp8, x_scale)
        if out is not None:
            return out
        return super().single_stream_moe_forward(x, x_fp8, x_scale)

    def dual_stream_moe_forward(self, x):
        out = self._local_shared_forward(x)
        if out is not None:
            return out
        return super().dual_stream_moe_forward(x)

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
        before_stage2_for_rows=None,
        before_shared_add=None,
        stage2_stream: torch.cuda.Stream | None = None,
        shared_ready: torch.cuda.Event | None = None,
    ) -> tuple[torch.Tensor, bool]:
        routed, is_complete = self.experts.forward_maybe_comm_fused(
            x,
            self.router_logits(x),
            shared_partial,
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

    def forward(self, hidden, hidden_fp8=None, hidden_scale=None):
        """``hidden_fp8`` / ``hidden_scale``: the MXFP8 pair of ``hidden`` that
        the FFN seam writes with the norm, for the shared expert in place of
        its own quantize launch; only where `takes_mxfp8_input` holds."""
        width = hidden.shape[-1]
        if self._use_local_shared:
            return torch.ops.aiter.maybe_dual_stream_forward(
                hidden.reshape(-1, width),
                self.prefix,
                None if hidden_fp8 is None else hidden_fp8.reshape(-1, width),
                None if hidden_scale is None else hidden_scale.reshape(-1, width // 32),
            ).view_as(hidden)
        if hidden_fp8 is None:
            return super().forward(hidden.reshape(-1, width)).view_as(hidden)
        return self.single_stream_moe_forward(
            hidden.reshape(-1, width),
            hidden_fp8.reshape(-1, width),
            hidden_scale.reshape(-1, width // 32),
        ).view_as(hidden)
