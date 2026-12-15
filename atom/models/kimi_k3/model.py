# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""Inference-only Kimi-K3 text model.

The checkpoint is multimodal, but ATOM serves the text path here.  The language
weights live under ``language_model.*`` in the checkpoint, so this module keeps
the same object hierarchy and skips the vision tower/projector tensors.
"""

import functools
import logging
from collections.abc import Callable
from typing import ClassVar

import torch
from aiter import ActivationType, QuantType, dtypes
from aiter.dist.communication_op import tensor_model_parallel_all_reduce
from aiter.dist.parallel_state import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.triton.attention.kda_gating import (
    kda_gating_decode as aiter_kda_gating_decode,
)
from aiter.ops.triton.attention.kda_gating import (
    supports as aiter_kda_gating_supports,
)
from aiter.tuned_gemm import tgemm
from einops import rearrange
from torch import nn

from atom.config import Config, QuantizationConfig, get_current_atom_config

# Side-effect import: registers `torch.ops.aiter.maybe_dual_stream_forward`, the
# Dynamo-opaque custom op that dispatches the MoE between single- and dual-stream
# forwards (shared with deepseek_v2/v4). Imported for the registration only.
from atom.model_ops import module_dispatch_ops as _module_dispatch_ops  # noqa: F401
from atom.model_ops.attention_mla import MLAModules, qrep_tp_override
from atom.model_ops.attention_residual import AttnRes
from atom.model_ops.base_attention import Attention
from atom.model_ops.embed_head import ParallelLMHead, VocabParallelEmbedding
from atom.model_ops.fla_ops.kda_decode_dispatch import (
    fused_sigmoid_gating_delta_rule_update,
)
from atom.model_ops.fla_ops.replayssm import (
    replayssm_kda_conv_hip,
    replayssm_sigmoid_gating_delta_rule,
)
from atom.model_ops.fla_ops.state_checkpoint import write_state_checkpoints
from atom.model_ops.layernorm import RMSNorm
from atom.model_ops.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    MergedReplicatedLinear,
    ReplicatedLinear,
    RowParallelLinear,
    mxfp4_k_pad_align,
    use_fp4_non_shuffle_triton_gemm,
    use_mxfp4_preshuffle_triton_gemm,
    uses_mxfp4_n32k4_scale,
)
from atom.model_ops.mamba_ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from atom.model_ops.moe import FusedMoE
from atom.model_ops.rotary_embedding import NoPositionalRotaryEmbedding
from atom.model_ops.triton_fused_sigmoid_mul_quant import fused_sigmoid_mul_maybe_quant
from atom.model_ops.utils import atom_parameter
from atom.models.deepseek_v2 import (
    FusedIndexerProjection,
    Indexer,
    indexer_projection_fusable,
)
from atom.models.kimi_k3.mono.plan import kda_metadata as step_kda_metadata
from atom.models.utils import (
    IntermediateTensors,
    PPMissingLayer,
    make_layers,
    maybe_prefix,
    pp_holds_embedding,
)
from atom.plugin.prepare import is_plugin_mode
from atom.quant_spec import effective_layer_quant
from atom.utils import envs, mark_spliting_op
from atom.utils.decorators import mark_trace, support_torch_compile
from atom.utils.forward_context import get_forward_context
from atom.utils.region_graph import (
    eager_region,
    prefill_token_graph_capture,
    token_graph,
)

logger = logging.getLogger("atom")


@functools.cache
def _use_aiter_kda_gating(
    lower_bound: float | None, head_dim: int, act_dtype: torch.dtype
) -> bool:
    """Whether decode and spec verify run the KDA gating update on aiter's
    gfx1250 kernel instead of ATOM's Triton kernel.

    aiter's ``supports`` decides from what is fixed before the first call: the
    GPU, the gate, the state pool's dtype, the head size and the activation
    dtype. aiter checks the rest of its limits on every call. One cached
    decision and one log line serve every KDA layer.
    """
    state_dtype = getattr(dtypes, envs.ATOM_GDN_SSM_DTYPE, None)
    on_aiter = aiter_kda_gating_supports(
        lower_bound=lower_bound,
        state_dtype=state_dtype,
        head_k_dim=head_dim,
        head_v_dim=head_dim,
        act_dtype=act_dtype,
    )
    logger.info(
        "KDA decode and spec verify gating on %s (lower_bound %s, head_dim %d, "
        "%s activations, ATOM_GDN_SSM_DTYPE=%s)",
        "aiter's gfx1250 kernel" if on_aiter else "ATOM's Triton kernel",
        lower_bound,
        head_dim,
        act_dtype,
        envs.ATOM_GDN_SSM_DTYPE,
    )
    return on_aiter


def _kda_gating_update(
    *,
    on_aiter: bool,
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    ssm_state_indices_in: torch.Tensor | None,
    lower_bound: float | None,
    num_accepted_tokens: torch.Tensor | None = None,
) -> None:
    """KDA gating update for decode and spec verify. Writes ``o`` and updates
    ``initial_state`` in place at ``ssm_state_indices``.

    ``on_aiter`` is the layer's ``_use_aiter_kda_gating``. aiter returns None,
    without a launch, for inputs its kernel does not take, and a routed call
    that it declines raises.
    """
    args = {
        "A_log": A_log,
        "a": a,
        "b": b,
        "dt_bias": dt_bias,
        "q": q,
        "k": k,
        "v": v,
        "o": o,
        "initial_state": initial_state,
        "inplace_final_state": True,
        "cu_seqlens": cu_seqlens,
        "ssm_state_indices": ssm_state_indices,
        "ssm_state_indices_in": ssm_state_indices_in,
        "num_accepted_tokens": num_accepted_tokens,
        "use_qk_l2norm_in_kernel": True,
        "lower_bound": lower_bound,
    }
    if not on_aiter:
        fused_sigmoid_gating_delta_rule_update(**args, is_kda=True)
    elif aiter_kda_gating_decode(**args) is None:
        raise RuntimeError(
            "aiter's gfx1250 KDA gating kernel declined a call routed to it; "
            "AITER_TRITON_LOG_LEVEL=DEBUG logs the reason"
        )


def _text_config(config):
    return getattr(config, "text_config", config)


def _normalize_kimi_config(config) -> None:
    """Fill the aliases expected by shared ATOM MoE/GDN infrastructure."""

    config.n_routed_experts = getattr(config, "n_routed_experts", config.num_experts)
    config.num_experts_per_tok = getattr(
        config, "num_experts_per_tok", config.num_experts_per_token
    )
    config.n_shared_experts = getattr(
        config, "n_shared_experts", getattr(config, "num_shared_experts", 0)
    )
    config.norm_topk_prob = getattr(
        config, "norm_topk_prob", getattr(config, "moe_renormalize", True)
    )
    config.scoring_func = getattr(
        config, "scoring_func", getattr(config, "moe_router_activation_func", "sigmoid")
    )
    config.n_group = getattr(config, "n_group", getattr(config, "num_expert_group", 1))

    lin = getattr(config, "linear_attn_config", {}) or {}
    config.linear_num_key_heads = getattr(
        config, "linear_num_key_heads", lin.get("num_heads", config.num_attention_heads)
    )
    config.linear_num_value_heads = getattr(
        config,
        "linear_num_value_heads",
        lin.get("num_heads", config.num_attention_heads),
    )
    config.linear_key_head_dim = getattr(
        config, "linear_key_head_dim", lin.get("head_dim", config.qk_nope_head_dim)
    )
    config.linear_value_head_dim = getattr(
        config, "linear_value_head_dim", lin.get("head_dim", config.v_head_dim)
    )
    config.linear_conv_kernel_dim = getattr(
        config, "linear_conv_kernel_dim", lin.get("short_conv_kernel_size", 4)
    )
    config.kimi_full_attn_layers = [int(i) - 1 for i in lin.get("full_attn_layers", [])]
    config.kimi_kda_layers = [int(i) - 1 for i in lin.get("kda_layers", [])]

    # Keep the logical Q/K head width available to shared model infrastructure.
    config.head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
    if getattr(config, "rope_parameters", None) is None:
        config.rope_parameters = {
            "rope_theta": getattr(config, "rope_theta", 10000.0),
            "rope_type": "default",
        }


def _kda_packed_modules_mapping(
    kda_layer_indices: list[int],
) -> dict[str, tuple[str, int]]:
    mapping = {
        ".gate_proj": (".gate_up_proj", 0),
        ".up_proj": (".gate_up_proj", 1),
        ".q_a_proj": (".fused_qkv_a_proj", 0),
        ".kv_a_proj_with_mqa": (".fused_qkv_a_proj", 1),
    }
    projection_names = ("q_proj", "k_proj", "v_proj", "g_proj")
    for layer_idx in kda_layer_indices:
        prefix = f".layers.{layer_idx}.self_attn."
        for shard_id, projection_name in enumerate(projection_names):
            mapping[f"{prefix}{projection_name}"] = (f"{prefix}in_proj", shard_id)
    return mapping


def _kimi_packed_modules_mapping(config) -> dict[str, tuple[str, int]]:
    mapping = _kda_packed_modules_mapping(config.kimi_kda_layers)
    for layer_idx in getattr(config, "dsa_layer_indices", ()):
        prefix = f".layers.{layer_idx}.self_attn."
        mapping[f"{prefix}indexer.wk"] = (f"{prefix}fused_qkv_a_proj", 2)
        mapping[f"{prefix}indexer.weights_proj"] = (f"{prefix}fused_qkv_a_proj", 3)
    return mapping


def _extract_layer_idx(prefix: str) -> int:
    for part in reversed(prefix.split(".")):
        if part.isdigit():
            return int(part)
    return 0


# RMSNorm+quant fusion is scheme-agnostic: the aiter fused RMSNorm kernels
# (RMSNorm._aiter_rms_quant and deepseek's _fuse_rmsnorm_quant) emit any of these
# dynamic activation quant layouts, so a preceding norm can fold the quant for a
# Linear that runs one of them.
_RMS_FUSABLE_QUANT_TYPES = (
    QuantType.per_1x32,
    QuantType.per_1x128,
    QuantType.per_Token,
)

# From this many tokens an unquantized KDA in_proj runs as two GEMMs, so aiter's
# tuned asm kernel serves the tile-aligned [q | k | v | g] rows (its M=8192 row).
_KDA_IN_PROJ_SPLIT_MIN_TOKENS = 8192

# gfx1250: aiter's BF16 GEMM (no tuned rows for the fused in_proj) writes N = 6284
# output rows (12568 B, not 16-byte aligned) 1.3-2.6x slower than N = 6288 with the
# same kernel, so the fused in_proj weight gets zero rows up to a multiple of this.
_KDA_IN_PROJ_ROW_ALIGN = int(
    __import__("os").environ.get("K3_KDA_IN_PROJ_ROW_ALIGN", "8")
)
# The latent MoE's merged front GEMM (ATOM#3320) up to this many tokens: on gfx1250
# it wins up to 3072 rows (48% at 640, 11.5% at 3072) and loses from 3584 (-15% to
# -19% at 8192 / 16384) in the front-merge GEMM UT; larger batches run the three.
_MOE_FRONT_MERGE_MAX_TOKENS = int(
    __import__("os").environ.get("K3_MOE_FRONT_MERGE_MAX_TOKENS", "3072")
)
# The router gate + latent down-projection merge alone (`gate_down_proj`) up to this
# many tokens: on gfx1250 it wins 2-14 us from 1 to 1024 rows, ties at 2048 and loses
# 4.8 us at 3072 against the two GEMMs (GEMM UT in ROCm/aiter#9236).
_MOE_GATE_DOWN_MERGE_MAX_TOKENS = int(
    __import__("os").environ.get("K3_MOE_GATE_DOWN_MERGE_MAX_TOKENS", "2048")
)


def _is_e8m0_blockscale(
    quant_config: QuantizationConfig | None, quant_type: QuantType
) -> bool:
    """Whether a per_1x128 consumer runs E8M0 block scales (same test as
    LinearBase). The MLA q/kv norm then emits E8M0 scales; the FP32-scale o_proj
    producer stands down."""
    return (
        quant_config is not None
        and quant_type.value == QuantType.per_1x128.value
        and quant_config.blockscale_e8m0_scale
    )


class SituAndMul(nn.Module):
    def __init__(
        self,
        beta: float = 1.0,
        linear_beta: float | None = None,
        fused_quant: bool = False,
        e8m0_scale: bool = False,
    ):
        super().__init__()
        self.beta = beta
        self.linear_beta = linear_beta
        # Fuse down_proj's FP8 quant into the activation. The per-token (aiter)
        # kernel always applies the linear-beta tanh, so it needs linear_beta.
        self.e8m0_scale = e8m0_scale
        self.fused_quant = fused_quant and (e8m0_scale or linear_beta is not None)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        from atom.model_ops.kimi_k3 import situ_and_mul_maybe_quant

        # Always (activation, scale): (fp8, scale) when fused, else (bf16, None),
        # so KimiMLP takes the same down_proj(x_scale=) call site.
        return situ_and_mul_maybe_quant(
            x,
            self.beta,
            self.linear_beta,
            quant=self.fused_quant,
            e8m0_scale=self.e8m0_scale,
        )


class KimiRMSNormGated(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float,
        quant_type: QuantType | None = None,
        quant_dtype: torch.dtype | None = None,
        weight_dtype: torch.dtype | None = None,
        e8m0_scale: bool = False,
    ):
        super().__init__()
        self.weight = atom_parameter(torch.ones(hidden_size, dtype=weight_dtype))
        self.variance_epsilon = eps
        self.e8m0_scale = e8m0_scale
        # When ``quant_type`` names a fusable per-token scheme, the per-head
        # sigmoid-gated norm also emits (quantized, scale) so the consuming
        # o_proj skips its standalone quant; otherwise it returns a bf16 tensor.
        self.quant_type = quant_type
        self.quant_dtype = quant_dtype

    def forward(self, x: torch.Tensor, gate: torch.Tensor, *, is_prefill: bool = False):
        from atom.model_ops.kimi_k3 import rmsnorm_gated

        return rmsnorm_gated(
            x,
            self.weight,
            gate,
            self.variance_epsilon,
            quant_type=self.quant_type,
            quant_dtype=self.quant_dtype,
            is_prefill=is_prefill,
            e8m0_scale=self.e8m0_scale,
        )


def _sharded_vector_loader(tp_rank: int, tp_size: int):
    def loader(param: nn.Parameter, loaded_weight: torch.Tensor):
        shard = loaded_weight.narrow(0, tp_rank * param.numel(), param.numel())
        param.data.copy_(shard.to(param.dtype).view_as(param))

    return loader


class KimiMLP(nn.Module):
    def __init__(
        self,
        config,
        hidden_size: int | None = None,
        intermediate_size: int | None = None,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
    ):
        super().__init__()
        hidden_size = hidden_size or config.hidden_size
        intermediate_size = intermediate_size or config.intermediate_size
        # An MXFP4 down_proj's K is the per-rank intermediate (33792 / TP8 = 4224
        # on the dense layer), which the MXFP4 GEMMs cannot take unaligned. The
        # pair pads it together (gate_up zero rows, down zero columns); situ(0) *
        # 0 == 0, so the activation's padded tail is exactly zero.
        intermediate_pad = mxfp4_k_pad_align(quant_config, f"{prefix}.down_proj")
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size, intermediate_size],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
            output_pad_align=intermediate_pad,
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.down_proj",
            input_pad_align=intermediate_pad,
        )
        if config.hidden_act != "situ":
            raise ValueError(f"Unsupported Kimi-K3 activation: {config.hidden_act}")
        # Fuse SiTUv2 + activation quant when down_proj is a8w8 per-token FP8
        # (ptpc_fp8) or per-1x128 FP8 with E8M0 scales: the fused kernel emits
        # (fp8, scale) so down_proj skips its standalone quant. gate_up/down share
        # a scheme, so probe down_proj.
        down_type, down_dtype = effective_layer_quant(
            quant_config, f"{prefix}.down_proj"
        )
        down_e8m0_scale = _is_e8m0_blockscale(quant_config, down_type)
        self._fuse_act_quant = down_dtype == dtypes.fp8 and (
            down_type == QuantType.per_Token or down_e8m0_scale
        )
        self.act_fn = SituAndMul(
            beta=getattr(config, "activation_situ_beta", None) or 1.0,
            linear_beta=getattr(config, "activation_situ_linear_beta", None),
            fused_quant=self._fuse_act_quant,
            e8m0_scale=down_e8m0_scale,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # `x` arrives as a (fp8, scale) tuple when the preceding RMSNorm fused its
        # activation quant (dense-MLP layers)
        x_scale = None
        if isinstance(x, tuple):
            x, x_scale = x
        return self.act_and_down_proj(self.gate_up_proj(x, x_scale))

    def act_and_down_proj(
        self, gate_up: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        # act_fn always returns (activation, scale): (fp8, scale) when it fused the
        # down_proj activation quant, else (bf16, None) so down_proj self-quantizes.
        act, act_scale = self.act_fn(gate_up)
        return self.down_proj(act, x_scale=act_scale, out=out)


class MergedBF16Linears(nn.Module):
    """One BF16 GEMM for linears that read the same input, over their weights
    concatenated by rows; returns each linear's output as a view.

    `linears` returns them, looked up on use so that building this does not
    reach into the owner's children. The post-load hook builds the merged
    weight and points each linear's weight at its rows, so memory is unchanged
    and the linears still serve callers that run them alone. The owner
    registers this after those linears: the loader runs a module's hook before
    its children's, so a sibling registered last sees their settled layouts.
    If any of them is not a plain BF16 GEMM by then, `merged_weight` stays None
    and the owner runs them apart. `skip`, checked at the same point, leaves it
    None too: for linears another merge already holds.
    """

    def __init__(
        self,
        linears: Callable[[], tuple[nn.Module, ...]],
        skip: Callable[[], bool] = lambda: False,
    ):
        super().__init__()
        self.linears = linears
        self.skip = skip
        self.merged_weight: torch.Tensor | None = None

    def process_weights_after_loading(self) -> None:
        linears = self.linears()
        weights = [linear.weight for linear in linears]
        if (
            self.merged_weight is not None
            or self.skip()
            or not all(
                linear.quant_type.value == QuantType.No.value
                and linear.native_a8_group_rows is None
                and not linear.is_output_padded
                and linear.bias is None
                and w.dtype == torch.bfloat16
                for linear, w in zip(linears, weights)
            )
        ):
            return
        self.merged_weight = torch.cat(weights)
        rows = self.merged_weight.split([w.shape[0] for w in weights])
        for w, merged_rows in zip(weights, rows):
            w.data = merged_rows

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        y = tgemm.mm(x, self.merged_weight, otype=dtypes.bf16)
        return y.split([linear.weight.shape[0] for linear in self.linears()], dim=-1)


class MergedFP8BlockscaleLinears(nn.Module):
    """One per-1x128 FP8 GEMM for linears that read the same quantized input,
    over their preshuffled weights and E8M0 128x128 scales concatenated by rows;
    returns each linear's (unpadded) output as a view.

    As `MergedBF16Linears`: `linears` is looked up on use, the post-load hook
    builds the merged weight and scale and points each linear's at its rows (so
    memory is unchanged and the linears still serve callers that run them
    alone), and the owner registers this after those linears. Rows are joined
    at multiples of 128 (each linear's N is padded to 128 at load), so every
    weight block keeps its own scale and each output column is the GEMM the
    linear alone computes. If any linear is not such a GEMM by then,
    `merged_weight` stays None and the owner runs them apart.
    """

    def __init__(self, linears: Callable[[], tuple[nn.Module, ...]], prefix: str):
        super().__init__()
        self.linears = linears
        self.prefix = prefix
        self.merged_weight: torch.Tensor | None = None
        self.merged_scale: torch.Tensor | None = None
        self.rows: list[int] = []
        self.sizes: list[int] = []

    def process_weights_after_loading(self) -> None:
        linears = self.linears()
        if (
            self.merged_weight is not None
            or not envs.ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE
        ):
            return
        k = linears[0].weight.shape[1]
        for linear in linears:
            w, s = linear.weight, getattr(linear, "weight_scale", None)
            if not (
                linear.quant_type.value == QuantType.per_1x128.value
                and linear.native_a8_group_rows is None
                and linear.bias is None
                and w.dtype == dtypes.fp8
                and w.dim() == 2
                and w.shape[1] == k
                and w.shape[0] % 128 == 0
                and s is not None
                and s.dtype == dtypes.fp8_e8m0
                and tuple(s.shape) == (w.shape[0] // 128, k // 128)
            ):
                return
        weights = [linear.weight for linear in linears]
        scales = [linear.weight_scale for linear in linears]
        self.rows = [w.shape[0] for w in weights]
        self.sizes = [
            (
                linear._output_size_before_padding
                if getattr(linear, "is_output_padded", False)
                else w.shape[0]
            )
            for linear, w in zip(linears, weights)
        ]
        self.merged_weight = torch.cat([w.data for w in weights])
        self.merged_scale = torch.cat([s.data for s in scales])
        for w, rows in zip(weights, self.merged_weight.split(self.rows)):
            w.data = rows
        scale_rows = [r // 128 for r in self.rows]
        for s, rows in zip(scales, self.merged_scale.split(scale_rows)):
            s.data = rows

    def forward(
        self, x: torch.Tensor, x_scale: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        from atom.model_ops.linear import gemm_a8w8_blockscale_preshuffle_impl

        y = gemm_a8w8_blockscale_preshuffle_impl(
            x,
            self.merged_weight,
            x_scale,
            self.merged_scale,
            dtype=dtypes.bf16,
            prefix=self.prefix,
        )
        return tuple(
            out[..., :size] if size != rows else out
            for out, rows, size in zip(
                y.split(self.rows, dim=-1), self.rows, self.sizes
            )
        )


class KimiSparseMoeBlock(nn.Module):
    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        alt_stream: torch.cuda.Stream | None = None,
    ):
        super().__init__()
        self.config = config
        self.prefix = prefix
        self.alt_stream = alt_stream
        self.hidden_dim = config.hidden_size
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_token
        self.tp_size = get_tensor_model_parallel_world_size()
        self.use_latent_moe = (
            getattr(config, "routed_expert_hidden_size", None) is not None
        )
        self.moe_hidden_size = (
            config.routed_expert_hidden_size
            if self.use_latent_moe
            else config.hidden_size
        )

        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.num_experts,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.gate",
        )
        self.gate.e_score_correction_bias = atom_parameter(
            torch.empty(config.num_experts, dtype=torch.float32)
        )
        self.experts = FusedMoE(
            num_experts=config.num_experts,
            top_k=config.num_experts_per_token,
            hidden_size=self.moe_hidden_size,
            intermediate_size=config.moe_intermediate_size,
            reduce_results=False,
            renormalize=config.moe_renormalize,
            quant_config=quant_config,
            use_grouped_topk=getattr(config, "use_grouped_topk", True),
            num_expert_group=getattr(config, "num_expert_group", 1),
            topk_group=getattr(config, "topk_group", 1),
            scoring_func=config.moe_router_activation_func,
            e_score_correction_bias=self.gate.e_score_correction_bias,
            activation=ActivationType.Situv2,
            config=config,
            prefix=f"{prefix}.experts",
            # inter=3072/TP8=384 is a 128-multiple; pad to 128 (not the 256
            # default) to avoid padding the MXFP4 MoE intermediate up to 512.
            pad_align=128,
        )
        if getattr(config, "num_shared_experts", 0):
            self.shared_experts = KimiMLP(
                config,
                intermediate_size=config.moe_intermediate_size
                * config.num_shared_experts,
                quant_config=quant_config,
                reduce_results=False,
                prefix=f"{prefix}.shared_experts",
            )
        else:
            self.shared_experts = None

        if self.use_latent_moe:
            down_proj_prefix = f"{prefix}.routed_expert_down_proj"
            up_proj_prefix = f"{prefix}.routed_expert_up_proj"
            self.routed_expert_down_proj = ReplicatedLinear(
                config.hidden_size,
                self.moe_hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=down_proj_prefix,
            )
            self.routed_expert_up_proj = ReplicatedLinear(
                self.moe_hidden_size,
                config.hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=up_proj_prefix,
            )
            up_proj_quant_type, up_proj_quant_dtype = effective_layer_quant(
                quant_config, up_proj_prefix
            )
            latent_moe_use_norm = getattr(config, "latent_moe_use_norm", False)
            fp4_triton_active = up_proj_quant_type == QuantType.per_1x32 and (
                use_fp4_non_shuffle_triton_gemm()
                or use_mxfp4_preshuffle_triton_gemm(up_proj_quant_dtype)
            )
            # RMSNorm's generic MXFP4 fusion always emits shuffled scales. Triton
            # needs an M-dependent layout, so its routed path uses the existing
            # layout-aware fused producer explicitly in forward.
            self.fuse_routed_triton_mxfp4_quant = (
                latent_moe_use_norm
                and up_proj_quant_type == QuantType.per_1x32
                and up_proj_quant_dtype == dtypes.fp4x2
                and fp4_triton_active
            )
            self.fuse_routed_norm_quant = latent_moe_use_norm and (
                (
                    up_proj_quant_type == QuantType.per_1x32
                    and up_proj_quant_dtype == dtypes.fp4x2
                    and not fp4_triton_active
                )
                or (
                    up_proj_quant_type in (QuantType.per_1x128, QuantType.per_Token)
                    and up_proj_quant_dtype == dtypes.fp8
                )
            )
            self.routed_expert_norm = (
                RMSNorm(
                    self.moe_hidden_size,
                    eps=config.rms_norm_eps,
                    fused_quant=self.fuse_routed_norm_quant,
                    quant_config=quant_config,
                    prefix=up_proj_prefix,
                )
                if latent_moe_use_norm
                else None
            )

        # Registered last, so its hook runs after the linears it merges.
        self.front_proj = (
            MergedBF16Linears(
                lambda: (
                    self.shared_experts.gate_up_proj,
                    self.gate,
                    self.routed_expert_down_proj,
                )
            )
            if self.use_latent_moe and self.shared_experts is not None
            else None
        )
        # The router gate and the latent down-projection alone, when the front
        # merge cannot hold the shared gate_up (an FP8 shared expert): one GEMM
        # of N = experts + latent over the same input instead of two. gfx1250
        # only, where it was measured and its shape is tuned.
        self.gate_down_proj = (
            MergedBF16Linears(
                lambda: (self.gate, self.routed_expert_down_proj),
                skip=lambda: get_gfx() != "gfx1250"
                or (
                    self.front_proj is not None
                    and self.front_proj.merged_weight is not None
                ),
            )
            if self.use_latent_moe
            else None
        )

        # Dual-stream gate: overlap the shared-expert GEMMs (on alt_stream) with
        # the routed-expert path (on the main stream). Only meaningful when a
        # shared branch exists and an alt_stream was threaded in. TBO already
        # provides its own overlap, so the two are mutually exclusive.
        self._use_dual_stream = False
        self._dual_stream_token_threshold = envs.ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD
        self._dual_stream_decode_token_threshold = self._dual_stream_token_threshold
        if self.shared_experts is not None and self.alt_stream is not None:
            tbo_active = get_current_atom_config().enable_tbo
            if (
                envs.ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD > 0
                and not tbo_active
                and self.experts.allows_concurrent_shared_stream
            ):
                self._use_dual_stream = True
        if self._use_dual_stream:
            # Register self so `maybe_dual_stream_split_forward` can look this module up
            # by prefix from static_forward_context (the op is Dynamo-opaque).
            cc = get_current_atom_config().compilation_config
            cc.static_forward_context[self.prefix] = self

        # Whether the routed + shared add can be deferred past this module, i.e.
        # whether both branches are already full-rank when they are handed back.
        # Static (config only), so the dispatch below never branches on anything
        # a traced graph can see. See `split_moe_forward` for the two cases:
        # the latent path all-reduces each branch separately BEFORE the add, and
        # at tp_size 1 there is no collective at all. The remaining case --
        # non-latent with TP -- must sum before its single deferred all-reduce,
        # and deferring there would cost a second collective to save one add.
        self._defer_shared_add = self.shared_experts is not None and (
            self.use_latent_moe or self.tp_size == 1
        )
        # The fused router + latent projections of a TP 1 decode rank
        # (``mono.k2_dp.K2DpLayer``), bound after load where they serve; None
        # keeps the production GEMMs. Bound before any trace, so a traced path
        # sees it as a constant (and calls the K2-DP ops, which fall back to the
        # production modules per call).
        self.k2_dp = None
        # The DP TP-sliced MoE (``mono.dp_tpmoe``): this rank's slice planes of
        # its expert group, cut at load (``process_weights_after_loading``),
        # and the instance's section, armed after load; None keeps MegaMoE.
        self.dp_tpmoe = None
        self.dp_tpmoe_planes = None

    def process_weights_after_loading(self) -> None:
        """The DP TP-sliced MoE's slice planes, cut from the experts' raw
        planes before their own post-processing (the loader runs a parent
        before its children) lets MegaMoE release them. Collective across the
        EP group, which every rank runs in the same layer order."""
        from atom.models.kimi_k3.mono.dp_tpmoe import reslice_block

        self.dp_tpmoe_planes = reslice_block(self)

    def dp_tpmoe_experts(
        self, routed_input: torch.Tensor, router_logits: torch.Tensor, tail=None
    ) -> torch.Tensor:
        """The routed rows: on the DP TP-sliced MoE where it serves the step (a
        DP-agreed width; the layer's own routing, pad rows -1, then the
        section's pack, gather, fused MoE and scatter-reduce), else
        ``self.experts``. Decided here, per call: the op is opaque to the
        trace, and a graph capture records the side its width takes. ``tail``
        (``_dp_tail``'s, the section serving the call): the routed norm and the
        up-projection inside the section's last launch, ``[rows, HIDDEN]``
        back."""
        experts = self.experts
        if not self.dp_tpmoe.serves(routed_input.shape[0]):
            out = experts(routed_input, router_logits)
            # The op's output must not alias its input (the experts' op may
            # write the input and hand it back).
            if out.untyped_storage().data_ptr() == (
                routed_input.untyped_storage().data_ptr()
            ):
                out = out.clone()
            return out
        if self._dp_routes_in_gather() and router_logits.dtype == torch.bfloat16:
            # D's routing inside the section's gather: no top-k launch
            from atom.utils.forward_context import pass_scheduled_tokens_gpu

            return self.dp_tpmoe.forward(
                self.dp_tpmoe_planes,
                routed_input,
                logits=router_logits,
                bias=experts.e_score_correction_bias,
                valid=pass_scheduled_tokens_gpu(routed_input.shape[0]),
                tail=tail,
            )
        topk_weights, topk_ids = experts.quant_method.select_experts(
            experts, routed_input, experts._routing_logits(routed_input, router_logits)
        )
        return self.dp_tpmoe.forward(
            self.dp_tpmoe_planes, routed_input, topk_ids, topk_weights, tail=tail
        )

    def _dp_tail(self, routed_input: torch.Tensor):
        """``(norm_weight, up_weight, eps)`` where the DP TP-sliced MoE serves
        this call and may end in the routed norm and the up-projection
        (``build_scatter_norm_up``: K2-DP's up GEMV, its weights from the
        layer's K2-DP binding; a norm folding no quant), else None. Opt-in, DP
        part ``tail``: exact on 4 ranks, not yet run end to end."""
        k2_dp = getattr(self, "k2_dp", None)
        norm = self.routed_expert_norm
        if (
            self.dp_tpmoe is None
            or k2_dp is None
            or norm is None
            or getattr(self, "fuse_routed_norm_quant", False)
            or getattr(self, "fuse_routed_triton_mxfp4_quant", False)
            or "tail" not in envs.ATOM_KIMI_MONO_DP_PARTS
            or not self.dp_tpmoe.serves(routed_input.shape[0])
        ):
            return None
        weight = getattr(norm, "weight", None)
        eps = getattr(norm, "eps", None)
        if weight is None or eps is None or weight.dtype != torch.bfloat16:
            return None
        return weight, k2_dp.w_up, float(eps)

    def _dp_routes_in_gather(self) -> bool:
        """Whether the section's gather may route (``build_row_gather_routed``:
        D's production ``biased_grouped_topk`` bit for bit): one expert group,
        sigmoid scores renormalized, routed scale 1, an FP32 correction bias,
        no custom routing, no fake-EPLB logits, no fused shared expert. Opt-in,
        DP part ``rgather``: exact on 16 ranks but no faster there (each
        destination's pushers route their rows again). Decided once."""
        held = getattr(self, "_dp_route_ok", None)
        if held is None:
            e = self.experts
            bias = getattr(e, "e_score_correction_bias", None)
            held = (
                bool(getattr(e, "use_grouped_topk", False))
                and getattr(e, "num_expert_group", 1) in (1, None)
                and getattr(e, "topk_group", 1) in (1, None)
                and bool(getattr(e, "renormalize", False))
                and getattr(e, "scoring_func", None) == "sigmoid"
                and float(getattr(e, "routed_scaling_factor", 1.0) or 1.0) == 1.0
                and getattr(e, "custom_routing_function", None) is None
                and getattr(e, "balance_router_logits", None) is None
                and int(getattr(e, "num_fused_shared_experts", 0) or 0) == 0
                and bias is not None
                and bias.dtype == torch.float32
                and int(getattr(e, "top_k", 0)) == 16
                and "rgather" in envs.ATOM_KIMI_MONO_DP_PARTS
            )
            self._dp_route_ok = held
        return held

    def _routed_experts(
        self, routed_input: torch.Tensor, router_logits: torch.Tensor
    ) -> torch.Tensor:
        """``self.experts(routed_input, router_logits)``, through the DP
        TP-sliced MoE's op where the block is armed: the op picks the section
        or the experts per call. Where the block runs inside the compiled
        forward (no dual-stream op: ``_use_dual_stream`` off, e.g. MegaMoE's
        fused route), a branch here would be traced once, at the trace's
        width, and keep that side for every step."""
        if self.dp_tpmoe is not None:
            return torch.ops.aiter.k3_dp_tpmoe(routed_input, router_logits, self.prefix)
        return self.experts(routed_input, router_logits)

    def k2_dp_front(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(gate(x), routed_expert_down_proj(x))``: K2-DP's one launch where it
        serves the call, else ``_gate_and_down_proj``. Eager only: the traced
        path reaches it through ``torch.ops.aiter.k3_k2dp_front``."""
        k2_dp = self.k2_dp
        if k2_dp is not None and k2_dp.serves(hidden_states):
            return k2_dp.front(hidden_states)
        return self._gate_and_down_proj(hidden_states)

    def k2_dp_norm_up(self, routed_output: torch.Tensor) -> torch.Tensor:
        """``_apply_routed_norm_and_up_proj``, its up-projection K2-DP's launch
        where that serves the call. Eager only, like ``k2_dp_front``."""
        k2_dp = self.k2_dp
        if k2_dp is None or not k2_dp.serves_up_rows(routed_output.shape[0]):
            return self._apply_routed_norm_and_up_proj(routed_output)
        normed = self.routed_expert_norm(routed_output)
        if k2_dp.serves_up(normed):
            return k2_dp.up(normed)
        if isinstance(normed, tuple):
            # a quant-folding norm (K2-DP binds none): as the production path
            normed, normed_scale = normed
            return self.routed_expert_up_proj(normed, x_scale=normed_scale)
        return self.routed_expert_up_proj(normed)

    def _apply_routed_norm_and_up_proj(
        self, routed_output: torch.Tensor
    ) -> torch.Tensor:
        if self.routed_expert_norm is not None:
            if self.fuse_routed_triton_mxfp4_quant:
                from atom.models.deepseek_v2 import (
                    _fuse_rmsnorm_quant,
                    _mxfp4_activation_quant_layout,
                )

                shuffle, scale_shuffle_padding = _mxfp4_activation_quant_layout(
                    routed_output.shape[0]
                )
                (routed_output, routed_output_scale), _, _, _ = _fuse_rmsnorm_quant(
                    routed_output,
                    self.routed_expert_norm.weight,
                    self.routed_expert_norm.eps,
                    dtype_quant=dtypes.fp4x2,
                    shuffle=shuffle,
                    scale_shuffle_padding=scale_shuffle_padding,
                )
                return self.routed_expert_up_proj(
                    routed_output, x_scale=routed_output_scale
                )
            routed_output = self.routed_expert_norm(routed_output)
        if isinstance(routed_output, tuple):
            routed_output, routed_output_scale = routed_output
            return self.routed_expert_up_proj(
                routed_output, x_scale=routed_output_scale
            )
        return self.routed_expert_up_proj(routed_output)

    def forward(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Returns ``(first, shared)``, where ``shared`` may be None.

        When ``shared`` is a tensor the two branches are left unsummed and
        ``first`` is the routed branch alone: the caller's next apply_attn_res
        folds both into its prefix on-load, so deferring the add removes a whole
        [T, H] elementwise kernel and its HBM round-trip per MoE layer.

        When ``shared`` is None, ``first`` is the module's *complete* output --
        either because there are no shared experts, or because the two branches
        were summed inside this module (the non-latent TP path must sum before
        its single deferred all-reduce; see `split_moe_forward`). Callers must
        therefore treat ``first`` as the whole result and not as a routed
        partial that is still owed a shared add.
        """
        if self._use_dual_stream:
            if self._defer_shared_add:
                # maybe_dual_stream_split_forward hands both branches back unsummed,
                # so the deferral survives the custom-op boundary and the next
                # layer's attn_res absorbs the add. (The single-tensor op cannot:
                # torch's schema inference has no representation for the
                # optional second tensor, which is why this second op exists.)
                return torch.ops.aiter.maybe_dual_stream_split_forward(
                    hidden_states, self.prefix
                )
            # Nothing to defer -- either no shared branch, or the branches must
            # be summed before their collective. Both dispatch targets of the
            # single-tensor op sum internally.
            summed = torch.ops.aiter.maybe_dual_stream_forward(
                hidden_states, self.prefix
            )
            return summed, None
        return self.split_moe_forward(hidden_states)

    def _gate_and_down_proj(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Router logits and the latent MoE input, from one GEMM when
        `gate_down_proj` merged them (up to _MOE_GATE_DOWN_MERGE_MAX_TOKENS)."""
        if (
            self.gate_down_proj is not None
            and self.gate_down_proj.merged_weight is not None
            and hidden_states.shape[0] <= _MOE_GATE_DOWN_MERGE_MAX_TOKENS
        ):
            router_logits, routed_input = self.gate_down_proj(hidden_states)
            # aiter's fused MoE takes its tuned kernels only on contiguous input.
            return router_logits, routed_input.contiguous()
        return self.gate(hidden_states), self.routed_expert_down_proj(hidden_states)

    def routed_expert_forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
        routed_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Routed-expert path only. For the latent MoE this includes the routed
        all-reduce (required before the nonlinear routed_expert_norm); the shared
        branch is handled by the caller. A caller that already ran the gate and
        the latent down-projection passes their outputs."""
        if router_logits is None and routed_input is None and self.use_latent_moe:
            if self.k2_dp is not None:
                router_logits, routed_input = torch.ops.aiter.k3_k2dp_front(
                    hidden_states, self.prefix
                )
            else:
                router_logits, routed_input = self._gate_and_down_proj(hidden_states)
        if router_logits is None:
            router_logits = self.gate(hidden_states)
        if routed_input is None:
            routed_input = (
                self.routed_expert_down_proj(hidden_states)
                if self.use_latent_moe
                else hidden_states
            )
        routed_output = self._routed_experts(routed_input, router_logits)
        if self.use_latent_moe:
            # self.experts runs with reduce_results=False, so routed_output is a
            # TP-partial sum over the sharded expert intermediate. routed_expert_norm
            # is a (nonlinear) RMSNorm, so it must operate on the FULL sum:
            # sum_r norm(partial_r) != norm(sum_r partial_r). All-reduce here first;
            # routed_expert_norm/up_proj are replicated, so the result stays full.
            if self.tp_size > 1:
                routed_output = tensor_model_parallel_all_reduce(routed_output)
            if self.k2_dp is not None:
                routed_output = torch.ops.aiter.k3_k2dp_norm_up(
                    routed_output, self.prefix
                )
            else:
                routed_output = self._apply_routed_norm_and_up_proj(routed_output)
        return routed_output

    def single_stream_moe_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Single-tensor dispatch target for `maybe_dual_stream_forward`.

        The op's schema can't carry a tuple, so this sums what
        `split_moe_forward` hands back. Only reached via the dual-stream
        dispatcher; `forward` calls `split_moe_forward` directly otherwise.
        """
        routed, shared = self.split_moe_forward(hidden_states)
        return routed if shared is None else routed + shared

    def single_stream_split_moe_forward(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unsummed dispatch target for `maybe_dual_stream_split_forward`.

        The split op reaches this whenever dual-stream is gated OFF for a given
        call (above the token threshold, under TBO, mid token-graph recording), so
        it has to defer exactly like the dual-stream target -- otherwise the
        deferral would silently stop above the threshold, where the [T, H] add
        it saves is largest.
        """
        return self._assert_split(self.split_moe_forward(hidden_states))

    @staticmethod
    def _assert_split(
        pair: tuple[torch.Tensor, torch.Tensor | None],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Both returns of the split op must be real tensors (its schema has no
        optional). `_defer_shared_add` gates every call, so a None here means
        that flag and `split_moe_forward` have drifted apart."""
        routed, shared = pair
        assert shared is not None, (
            "maybe_dual_stream_split_forward requires an unsummed shared output, but "
            "the MoE summed it; _defer_shared_add disagrees with split_moe_forward"
        )
        return routed, shared

    def split_moe_forward(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Routed and shared branches, returned unsummed where deferring is
        legal. See `forward` for why the add is worth deferring."""
        if (
            self.front_proj is not None
            and self.front_proj.merged_weight is not None
            and hidden_states.shape[0] <= _MOE_FRONT_MERGE_MAX_TOKENS
        ):
            gate_up, router_logits, routed_input = self.front_proj(hidden_states)
            # aiter's fused MoE takes its tuned kernels only on contiguous input.
            routed_input = routed_input.contiguous()
            if self.tp_size > 1 and self.shared_experts.down_proj.supports_out():
                return self._one_reduce_split(
                    hidden_states, gate_up, router_logits, routed_input
                )
            routed_output = self.routed_expert_forward(
                hidden_states, router_logits, routed_input
            )
            shared_output = self.shared_experts.act_and_down_proj(gate_up)
            if self.tp_size > 1:
                shared_output = tensor_model_parallel_all_reduce(shared_output)
            return routed_output, shared_output
        identity = hidden_states
        routed_output = self.routed_expert_forward(hidden_states)
        if self.use_latent_moe:
            if self.shared_experts is not None:
                # Shared branch is TP-partial (down_proj is row-parallel); reduce
                # it separately. Both branches are full after their own
                # all-reduce, so the add between them is deferrable.
                shared_output = self.shared_experts(identity)
                if self.tp_size > 1:
                    shared_output = tensor_model_parallel_all_reduce(shared_output)
                return routed_output, shared_output
            return routed_output, None
        # Non-latent path: routed experts and shared experts are both TP-partial
        # and everything after them is linear, so a single deferred all-reduce
        # over their sum is correct.
        if self.shared_experts is not None:
            shared_output = self.shared_experts(identity)
            if self.tp_size == 1:
                # No collective to batch, so the add is free to defer.
                return routed_output, shared_output
            # With TP the branches must be summed BEFORE the all-reduce: both are
            # partial here, and while all_reduce is linear (so reducing them
            # separately would also be correct), that would cost two collectives
            # to save one elementwise add. Sum first, hand back a single tensor.
            routed_output = routed_output + shared_output
        if self.tp_size > 1:
            routed_output = tensor_model_parallel_all_reduce(routed_output)
        return routed_output, None

    def _one_reduce_split(
        self,
        hidden_states: torch.Tensor,
        gate_up: torch.Tensor,
        router_logits: torch.Tensor,
        routed_input: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The latent and shared partial sums reduced by one all-reduce: the
        experts and the shared down_proj write them into one buffer, the
        latent block first, each block contiguous as its writer requires."""
        latent_numel = routed_input.numel()
        partials = hidden_states.new_empty(latent_numel + hidden_states.numel())
        self.experts(
            routed_input,
            router_logits,
            out=partials[:latent_numel].view_as(routed_input),
        )
        self.shared_experts.act_and_down_proj(
            gate_up, out=partials[latent_numel:].view_as(hidden_states)
        )
        reduced = tensor_model_parallel_all_reduce(partials)
        routed_output = self._apply_routed_norm_and_up_proj(
            reduced[:latent_numel].view_as(routed_input)
        )
        return routed_output, reduced[latent_numel:].view_as(hidden_states)

    def dual_stream_moe_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Summed dual-stream dispatch target, for callers that cannot defer."""
        routed, shared = self._dual_stream_split(hidden_states)
        return routed if shared is None else routed + shared

    def dual_stream_split_moe_forward(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unsummed dual-stream dispatch target for `maybe_dual_stream_split_forward`."""
        return self._assert_split(self._dual_stream_split(hidden_states))

    def _dual_stream_split(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Dual-stream MoE, branches unsummed where deferring is legal.

        Mirrors `split_moe_forward`'s contract (and its reasoning about which
        collectives allow the add to be deferred); the difference here is only
        that the shared branch runs on `alt_stream`.
        """
        # Queue routed pre-AR work first on the current stream, then run the
        # shared-expert path on alt_stream. The latent path keeps both all-reduces
        # on their respective streams while preserving shared AR -> routed AR
        # order on the single TP communicator.
        current = torch.cuda.current_stream()
        alt = self.alt_stream
        alt.wait_stream(current)

        tail = None
        if self.use_latent_moe:
            router_logits, routed_input = self.k2_dp_front(hidden_states)
            if self.tp_size == 1:
                tail = self._dp_tail(routed_input)
            if tail is not None:
                # the section ends in the routed norm and the up-projection
                routed_output = self.dp_tpmoe_experts(
                    routed_input, router_logits, tail=tail
                )
            else:
                routed_output = self._routed_experts(routed_input, router_logits)
        else:
            routed_output = self.routed_expert_forward(hidden_states)

        with torch.cuda.stream(alt):
            shared_output = self.shared_experts(hidden_states)
            if self.use_latent_moe and self.tp_size > 1:
                shared_output = tensor_model_parallel_all_reduce(shared_output)

        if self.use_latent_moe:
            if self.tp_size > 1:
                current.wait_stream(alt)
                routed_output = tensor_model_parallel_all_reduce(routed_output)

            if tail is None:
                routed_output = self.k2_dp_norm_up(routed_output)

            if self.tp_size == 1:
                current.wait_stream(alt)
            # shared_output was produced on alt but is consumed on `current`
            # (here, or -- when the add is deferred -- by the next layer's
            # attn_res, which also runs on `current`). Either way the allocator
            # must not recycle it while that consumer is still pending.
            shared_output.record_stream(current)
            # Both branches are full-rank after their own all-reduce, so the add
            # between them is deferrable: hand them back for the next layer's
            # attn_res to fold into its on-load.
            return routed_output, shared_output

        # Non-latent: shared has no AR yet.
        current.wait_stream(alt)
        shared_output.record_stream(current)
        if self.tp_size == 1:
            # No collective to batch, so the add is free to defer.
            return routed_output, shared_output
        # With TP both branches are partial and a single deferred AR covers
        # their sum, so they must be summed BEFORE it (see split_moe_forward).
        routed_output = tensor_model_parallel_all_reduce(routed_output + shared_output)
        return routed_output, None


class KimiFullAttention(nn.Module):
    def __init__(
        self,
        atom_config: Config,
        quant_config: QuantizationConfig | None,
        prefix: str = "",
        alt_stream: torch.cuda.Stream | None = None,
    ):
        super().__init__()
        config = _text_config(atom_config.hf_config)
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.q_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.scaling = self.q_head_dim**-0.5
        self.tp_size = get_tensor_model_parallel_world_size()
        self.num_local_heads = self.num_heads // self.tp_size
        self.layer_num = _extract_layer_idx(prefix)
        # A DSA layer's indexer key and head-weight projections ride in its
        # fused q_a/kv_a projection.
        has_indexer = self.layer_num in getattr(config, "dsa_layer_indices", ())

        projection_sizes = [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim]
        self.projection_split_sizes = [
            self.q_lora_rank,
            self.kv_lora_rank,
            self.qk_rope_head_dim,
        ]
        if has_indexer:
            if not indexer_projection_fusable(quant_config, prefix):
                raise ValueError(
                    "Indexer projection fusion requires unquantized BF16 projections"
                )
            projection_sizes += [config.index_head_dim, config.index_n_heads]
            self.projection_split_sizes += [config.index_head_dim, config.index_n_heads]
            self.fused_qkv_a_proj = FusedIndexerProjection(
                self.hidden_size,
                projection_sizes,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.fused_qkv_a_proj",
                require_checkpoint_shards=not bool(
                    getattr(atom_config, "load_dummy", None)
                ),
            )
        else:
            self.fused_qkv_a_proj = MergedReplicatedLinear(
                self.hidden_size,
                projection_sizes,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.fused_qkv_a_proj",
            )
        self.q_a_layernorm = RMSNorm(
            self.q_lora_rank, eps=1e-6, prefix=f"{prefix}.q_a_layernorm"
        )
        # DCP Query Replication: {} unless QREP is on -- see qrep_tp_override.
        self.q_b_proj = ColumnParallelLinear(
            self.q_lora_rank,
            self.num_heads * self.q_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_b_proj",
            **qrep_tp_override(self.tp_size),
        )
        self.kv_a_layernorm = RMSNorm(
            self.kv_lora_rank, eps=1e-6, prefix=f"{prefix}.kv_a_layernorm"
        )
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_b_proj",
        )
        self.g_proj = ColumnParallelLinear(
            self.hidden_size,
            self.num_heads * self.v_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.g_proj",
        )
        self.o_proj = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        rope_parameters = getattr(config, "rope_parameters", None) or {}
        rope_theta = rope_parameters.get("rope_theta") or 10000.0
        # max_position_embeddings field only exists in the text config
        _text_max_pos = getattr(config, "max_position_embeddings", None)
        rope_max_position = int(
            _text_max_pos or getattr(atom_config, "max_model_len", None) or 16384
        )
        self.rotary_emb = NoPositionalRotaryEmbedding(
            head_size=self.qk_rope_head_dim,
            rotary_dim=self.qk_rope_head_dim,
            max_position_embeddings=rope_max_position,
            base=rope_theta,
        )
        self.indexer = (
            Indexer(
                atom_config,
                config,
                self.hidden_size,
                self.q_lora_rank,
                quant_config,
                atom_config.index_cache_dtype,
                prefix=f"{prefix}.indexer",
                external_k_weights=True,
            )
            if has_indexer
            else None
        )
        if self.indexer is not None:
            # A DCP prefill's top-k exchange runs there while `self.attn`
            # projects q (`sparse_attn_indexer`).
            self.indexer.exchange_stream = alt_stream
        mla_modules = MLAModules(
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            qk_head_dim=self.q_head_dim,
            v_head_dim=self.v_head_dim,
            rotary_emb=self.rotary_emb,
            q_proj=self.q_b_proj,
            kv_b_proj=self.kv_b_proj,
            o_proj=nn.Identity(),
            indexer=self.indexer,
            is_sparse=self.indexer is not None,
            topk_tokens=config.index_topk if self.indexer is not None else None,
        )
        self.attn = Attention(
            self.num_local_heads,
            self.kv_lora_rank + self.qk_rope_head_dim,
            self.scaling,
            num_kv_heads=1,
            kv_cache_dtype=atom_config.kv_cache_dtype,
            layer_num=self.layer_num,
            use_mla=True,
            mla_modules=mla_modules,
            prefix=prefix,
        )
        # Prefill token graphs record the MLA head (`forward_prefill_split`);
        # ATOM's own graphs only, a plugin's host records its own way.
        if not is_plugin_mode():
            self.attn.impl.split_prefill_recording = True

        qknorm_type, qknorm_dtype = effective_layer_quant(
            quant_config, f"{prefix}.q_b_proj"
        )
        self.qknorm_e8m0_scale = _is_e8m0_blockscale(quant_config, qknorm_type)
        self.fuse_qknorm_quant = qknorm_dtype in (dtypes.fp8, dtypes.fp4x2)
        self.qknorm_dtype = qknorm_dtype if self.fuse_qknorm_quant else torch.bfloat16
        self.qknorm_quant_type_value = (
            qknorm_type.value if self.fuse_qknorm_quant else QuantType.No.value
        )
        if self.indexer is not None:
            self.indexer.quantized_q = self.fuse_qknorm_quant
        # input_layernorm fuses its activation quant only when BOTH consumers of
        # the normed hidden state -- fused_qkv_a_proj and g_proj -- run with the
        # same fusable RMSNorm quant scheme (else a mismatched consumer mis-GEMMs).
        a_scheme = effective_layer_quant(quant_config, f"{prefix}.fused_qkv_a_proj")
        g_scheme = effective_layer_quant(quant_config, f"{prefix}.g_proj")
        self.fuse_input_norm_quant = (
            a_scheme[0] in _RMS_FUSABLE_QUANT_TYPES and a_scheme == g_scheme
        )
        self.input_quant_prefix = f"{prefix}.fused_qkv_a_proj"
        # Otherwise (attn_res emits bf16) quantize once for both consumers.
        self.share_input_quant = (
            a_scheme == g_scheme
            and a_scheme[0] in (QuantType.per_1x128, QuantType.per_Token)
            and a_scheme[1] == dtypes.fp8
        )
        # Fuse sigmoid(g_proj) * attn_out + activation quant into one triton kernel
        # when o_proj runs FP8 in a scheme the fused kernel emits: per-token
        # (ptpc_fp8) or per-1x128 block (FP32 or E8M0 scales).
        o_type, o_dtype = effective_layer_quant(quant_config, f"{prefix}.o_proj")
        self.fuse_sigmoid_mul_quant = o_dtype == dtypes.fp8 and o_type in (
            QuantType.per_Token,
            QuantType.per_1x128,
        )
        self.o_proj_e8m0_scale = _is_e8m0_blockscale(quant_config, o_type)
        # .value, like qknorm_quant_type_value above: comparing the pybind11
        # QuantType inside forward() graph-breaks Dynamo.
        self.o_proj_quant_type_value = (
            o_type.value if self.fuse_sigmoid_mul_quant else QuantType.No.value
        )
        # ATOM_KIMI_MLA_GPROJ_MERGE: fused_qkv_a_proj and g_proj as one GEMM on
        # their shared quantized input. Registered last, so its hook runs after
        # the linears' (MergedFP8BlockscaleLinears).
        self.qkv_a_g_proj = (
            MergedFP8BlockscaleLinears(
                lambda: (self.fused_qkv_a_proj, self.g_proj),
                prefix=f"{prefix}.qkv_a_g_proj",
            )
            if envs.ATOM_KIMI_MLA_GPROJ_MERGE
            and not has_indexer
            and self.share_input_quant
            else None
        )

    def _gated_core(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        quantize: bool = True,
        front: tuple | None = None,
        back=None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """sigmoid(g_proj) * attention output, i.e. ``o_proj``'s input, and its
        activation scale when ``o_proj`` runs fp8 and ``quantize`` (else None).

        ``front``: ``(q, q_scale, kv, k_rope, gate)`` already projected from
        ``hidden_states`` (the mono MLA front, ``mla_front_gfx1250``): q
        normalized (and quantized for ``q_b_proj`` where ``q_scale`` is not
        None), kv normalized, the raw rope rows and g_proj's rows. The
        projections, the q_a / kv_a norms and g_proj are then skipped. A sixth
        element, the attention's ``q_out`` (the mono MLA absorb,
        ``mla_absorb_gfx1250``, which also wrote the step's KV-cache entries),
        skips q_b_proj, the W_UK absorb and the rope + cache write too: the
        attention decodes from it (``MLAAttention.forward_decode_q_out``).

        ``back`` (with a q_out): ``(o, lse, gate) -> attention output``, the
        mono MLA back half (``mla_back_gfx1250``) -- W_UV, the DCP merge,
        this gate and ``o_proj`` with its all-reduce on the decode's
        partials. Its output is returned in the core's place."""
        # deepseek_v2 pattern: one _fuse_rmsnorm_quant kernel does q_a norm +
        # kv_a norm (+ q-activation quant), then q's scale is forwarded into the
        # MLA module (q_proj consumes it).
        from atom.models.deepseek_v2 import _fuse_rmsnorm_quant

        # hidden_states is a (fp8, scale) tuple when input_layernorm fused the
        # quant; both fused_qkv_a_proj and g_proj consume it directly.
        hidden_states_scale = None
        if isinstance(hidden_states, tuple):
            hidden_states, hidden_states_scale = hidden_states
        # The indexer keeps the bf16 hidden_states.
        proj_input = hidden_states
        if (
            front is None
            and hidden_states_scale is None
            and self.share_input_quant
            and self.fused_qkv_a_proj.native_a8_group_rows is None
            and self.g_proj.native_a8_group_rows is None
        ):
            proj_input, hidden_states_scale = self.fused_qkv_a_proj.quantize_input(
                hidden_states
            )

        q_out = None
        merged_gate = None
        if front is not None:
            if self.indexer is not None:
                raise ValueError("a DSA layer's indexer reads its own projections")
            q, q_scale, kv, k_rope, gate = front[:5]
            if len(front) > 5:
                q_out = front[5]
        else:
            if (
                self.qkv_a_g_proj is not None
                and self.qkv_a_g_proj.merged_weight is not None
                and hidden_states_scale is not None
                and proj_input.shape[0] <= envs.ATOM_KIMI_MLA_GPROJ_MERGE_MAX_TOKENS
            ):
                # One GEMM for q_a / kv_a and the gate (ATOM_KIMI_MLA_GPROJ_MERGE).
                qkv_a, merged_gate = self.qkv_a_g_proj(proj_input, hidden_states_scale)
            else:
                qkv_a = self.fused_qkv_a_proj(proj_input, hidden_states_scale)
            projected = torch.split(qkv_a, self.projection_split_sizes, dim=-1)
            q_c, kv_c, k_rope = projected[:3]
            q_shuffle = False
            q_scale_shuffle_padding = False
            if self.qknorm_dtype == dtypes.fp4x2:
                from atom.model_ops.linear import use_triton_gemm
                from atom.models.deepseek_v2 import _mxfp4_activation_quant_layout

                if not use_triton_gemm() or uses_mxfp4_n32k4_scale(self.q_b_proj):
                    q_shuffle, q_scale_shuffle_padding = _mxfp4_activation_quant_layout(
                        q_c.shape[0]
                    )
            (q, q_scale), _, kv, _ = _fuse_rmsnorm_quant(
                q_c,
                self.q_a_layernorm.weight,
                self.q_a_layernorm.eps,
                kv_c,
                self.kv_a_layernorm.weight,
                self.kv_a_layernorm.eps,
                None,
                dtype_quant=self.qknorm_dtype,
                shuffle=q_shuffle,
                scale_shuffle_padding=q_scale_shuffle_padding,
                group_size=128,
                quant_type=self.qknorm_quant_type_value,
                output_unquantized_inp1=False,
                transpose_scale=True,
                e8m0_scale=self.qknorm_e8m0_scale,
            )
        if self.indexer is not None:
            # Projection weights retain checkpoint precision; the indexer owns
            # the FP8 MQA/cache representation.
            self.indexer(
                hidden_states,
                q,
                q_scale,
                positions,
                projected_k_weights=(projected[3], projected[4]),
            )
        if q_out is None:
            if back is not None:
                raise ValueError("the MLA back half follows the absorb's q_out")
            attn_out = self.attn(q, kv, k_rope, positions, q_scale=q_scale)
        elif back is not None:
            return (
                self.attn.impl.forward_decode_q_out(
                    q_out, back=lambda o, lse: back(o, lse, gate)
                ),
                None,
            )
        else:
            attn_out = self.attn.impl.forward_decode_q_out(q_out)
        if front is None:
            gate = (
                merged_gate
                if merged_gate is not None
                else self.g_proj(proj_input, hidden_states_scale)
            )
        # BF16 output gating uses the shared fused sigmoid/mul. When o_proj
        # runs FP8, the same helper also folds in its activation quantization.
        attn_out, attn_scale = fused_sigmoid_mul_maybe_quant(
            attn_out,
            gate,
            quant=self.fuse_sigmoid_mul_quant and quantize,
            quant_type_value=self.o_proj_quant_type_value,
            e8m0_scale=self.o_proj_e8m0_scale,
        )
        return attn_out, attn_scale

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        attn_out, attn_scale = self._gated_core(positions, hidden_states)
        return self.o_proj(attn_out, x_scale=attn_scale)

    def forward_pre_o(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        front: tuple | None = None,
    ) -> torch.Tensor:
        """``forward`` without ``o_proj``: the bf16 gated core, for a mono K2
        that applies ``o_proj`` itself (and quantizes its input there, if at
        all). ``front``: ``_gated_core``'s."""
        attn_out, _ = self._gated_core(
            positions, hidden_states, quantize=False, front=front
        )
        return attn_out

    def forward_mono_back(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        front: tuple,
        back,
    ) -> torch.Tensor:
        """``forward`` on the mono MLA path end to end: ``front`` with the
        absorb's q_out (``_gated_core``'s), the attention decoding from it,
        and ``back(o, lse, gate)`` taking its partials to the attention
        output -- ``o_proj``'s, all-reduced -- which is returned."""
        attn_out, _ = self._gated_core(
            positions, hidden_states, quantize=False, front=front, back=back
        )
        return attn_out


def _kda_attention_with_output_fake(
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor | None,
    layer_name: str,
) -> torch.Tensor:
    # The mixer output (o_proj) is always bf16 even when the input activation is
    # fp8 (fused input_layernorm+quant), so pin the dtype rather than empty_like.
    return torch.empty(
        hidden_states.shape, dtype=torch.bfloat16, device=hidden_states.device
    )


@mark_spliting_op(
    is_custom=True,
    gen_fake=_kda_attention_with_output_fake,
    mutates_args=[],
)
def kda_attention_with_output(
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor | None,
    layer_name: str,
) -> torch.Tensor:
    """Opaque splitting-op boundary for the KDA mixer.

    The KDA recurrence reads the forward context, calls fla causal-conv/kda
    kernels and mutates the per-request conv/ssm cache in place. torch.compile
    (level 3) mis-compiles that stateful path into garbage if it is allowed to
    trace through it, so the whole mixer is wrapped in a custom op — inductor
    treats it as opaque and the piecewise backend splits the graph here,
    exactly as the GDN path does via aiter.linear_attention_with_output_base.

    A prefill token-graph recording breaks only around the recurrence
    (`_kda_recurrence`): the projections, the gated norm and ``o_proj`` with
    its all-reduce are sized by the bucket alone, so they land in the graph.
    The capture's warmup forward runs the same split, as an MLA layer's does
    (`prefill_token_graph_capture`), so they first run at the bucket's shape
    outside the capture. Otherwise the mixer is one region (`_kda_mixer`) on a
    recording or inside a graph capture, and a plain call when nothing
    records, a drafter's eager step under a replay included.
    """
    fwd_ctx = get_forward_context()
    if fwd_ctx.tr_graph != "record" and not fwd_ctx.in_hipgraph:
        return _kda(hidden_states, hidden_states_scale, layer_name)
    if prefill_token_graph_capture():
        self = get_current_atom_config().compilation_config.static_forward_context[
            layer_name
        ]
        return self._forward_prefill_split(hidden_states, hidden_states_scale)
    return _kda_mixer(hidden_states, hidden_states_scale, layer_name)


def _kda(
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor | None,
    layer_name: str,
) -> torch.Tensor:
    self = get_current_atom_config().compilation_config.static_forward_context[
        layer_name
    ]
    return self._forward_impl(hidden_states, hidden_states_scale)


# The whole KDA mixer as one TR-graph break.
_kda_mixer = eager_region()(_kda)


@eager_region()
def _kda_recurrence(
    mixed_qkv: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    out: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    """A prefill's causal conv and KDA recurrence, ``[T, heads, head_dim]``:
    the TR-graph break of a split KDA layer, whose launches follow each
    request's rows and state slots. It runs every row of the bucket: the KDA
    metadata names the requests' rows and slots alone, so the kernels skip the
    pad rows past them, and the output rows there are don't-care.

    The result is ``out`` itself, one of the region's inputs, so a replay
    copies nothing out of it: the paged FlashKDA path writes it in place and
    only the gather fallback copies its fresh result in."""
    self = get_current_atom_config().compilation_config.static_forward_context[
        layer_name
    ]
    return self._live_prefill_recurrence(mixed_qkv, gate, beta, out)


def _kda_dense_state_pool(pool: torch.Tensor, H: int, V: int, K: int) -> bool:
    """fp32 ``[slots, H, V, K]`` with dense slots (``stride(0)`` may pad): the
    layout FlashKDA's paged state cache addresses."""
    return (
        pool.dtype == torch.float32
        and pool.dim() == 4
        and tuple(pool.shape[1:]) == (H, V, K)
        and pool.stride(-1) == 1
        and pool.stride(-2) == K
        and pool.stride(-3) == V * K
        and pool.stride(0) >= H * V * K
    )


def _flash_kda_serves(
    q: torch.Tensor, v: torch.Tensor, A_log: torch.Tensor, lower_bound: float | None
) -> bool:
    """Whether aiter routes the prefill call ``_run_kda`` makes to FlashKDA,
    the only path with a paged state cache."""
    try:
        from aiter.ops.triton._triton_kernels.kimi_delta_attn.flash_kda import (
            AITER_FDA_ENABLE,
            FLASH_KDA_CHUNK,
            flash_kda_supported,
        )
    except ImportError:
        return False
    return AITER_FDA_ENABLE and flash_kda_supported(
        q=q,
        v=v,
        chunk_size=FLASH_KDA_CHUNK,
        safe_gate=lower_bound is not None,
        use_gate_in_kernel=True,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        lower_bound=lower_bound,
        A_log=A_log,
    )


def _x_scale_rows(x_scale: torch.Tensor, rows: int, linear: nn.Module) -> torch.Tensor:
    """The first ``rows`` rows of ``linear``'s activation scale ``x_scale``.

    A per-1x128 scale for the preshuffle GEMM is a transposed ``[groups, T]``
    buffer viewed as ``[T, groups]`` (``per_1x128_e8m0_quant``, the fused
    RMSNorm and AttnRes quants), so its rows are columns of that buffer: a
    plain row slice would hand the GEMM the wrong bytes. Only a step padded
    past its tokens (an eager DP-padded decode) slices at all."""
    if x_scale.shape[0] == rows:
        return x_scale
    if (
        x_scale.dim() == 2
        and getattr(linear, "quant_type", None) is not None
        and linear.quant_type.value == QuantType.per_1x128.value
        and envs.ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE
    ):
        tokens, groups = x_scale.shape
        # E8M0 bytes moved as uint8 (a copy kernel for every scale dtype)
        raw = x_scale.view(torch.uint8) if x_scale.element_size() == 1 else x_scale
        rows_of = raw.view(groups, tokens)[:, :rows].contiguous().view(rows, groups)
        return rows_of.view(x_scale.dtype)
    return x_scale[:rows]


class KimiKDAAttention(nn.Module):
    # K1-DP (``mono.k2_dp.install_k1_dp_gate``): f_b_proj's weight as plain
    # bf16 ``[heads * head_dim, head_dim]`` where a TP 1 decode rank runs the
    # gate inside the fused conv + ReplaySSM verify kernel, set per instance;
    # None keeps the f_a quant and the f_b_proj GEMM. Read only inside the KDA
    # custom op.
    k1_dp_f_b = None
    k1_dp_gate_stub = None
    # ATOM_KIMI_KDA_ONORM_FUSION, read at construction: a speculative verify on
    # aiter's Gluon conv + ReplaySSM kernel applies o_norm and o_proj's
    # per-1x128 E8M0 quant to its output rows itself
    # (`_spec_conv_replayssm_onorm`). A class default, as tests build modules
    # with __new__.
    onorm_fusion = False

    @property
    def mamba_type(self) -> str:
        return "kimi_kda"

    def __init__(
        self,
        atom_config: Config,
        quant_config: QuantizationConfig | None,
        prefix: str = "",
    ):
        super().__init__()
        config = _text_config(atom_config.hf_config)
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.linear_num_key_heads
        # The recurrence controls, short convolutions and output norm are small
        # and run in FP32, whatever the large projections are stored in.
        control_dtype = torch.float32
        self.head_dim = config.linear_key_head_dim
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        self.num_local_heads = self.num_heads // self.tp_size
        self.proj_size = self.num_heads * self.head_dim
        self.local_proj_size = self.num_local_heads * self.head_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.prefix = prefix
        self.layer_num = _extract_layer_idx(prefix)
        self.activation = "silu"
        self.base_linear_attention = True

        # Register under a stable name so the kda_attention_with_output custom op
        # can recover this module from the forward context. The op is the
        # graph-split boundary that keeps torch.compile from tracing (and
        # mis-compiling) the stateful KDA recurrence.
        self.layer_name = prefix
        compilation_config = atom_config.compilation_config
        if self.layer_name in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer: {self.layer_name}")
        compilation_config.static_forward_context[self.layer_name] = self

        # The top-level model maps four separate checkpoint projections
        # directly into this fused [q | k | v | g] parameter. Mapping keys
        # include the KDA layer index so KimiFullAttention.g_proj is untouched.
        self.in_proj = MergedColumnParallelLinear(
            self.hidden_size,
            [
                self.proj_size,
                self.proj_size,
                self.proj_size,
                self.proj_size,
            ],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.in_proj",
        )
        # Keep beta separate so the fused in-proj output width remains the
        # tile-aligned 4 * local_proj_size. Beta is widened to fp32 in _run_kda.
        self.b_proj = ColumnParallelLinear(
            self.hidden_size,
            self.num_heads,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.b_proj",
        )

        self.q_conv1d = ColumnParallelLinear(
            self.conv_kernel_size,
            self.proj_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_conv1d",
        )
        self.k_conv1d = ColumnParallelLinear(
            self.conv_kernel_size,
            self.proj_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.k_conv1d",
        )
        self.v_conv1d = ColumnParallelLinear(
            self.conv_kernel_size,
            self.proj_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.v_conv1d",
        )
        for conv in (self.q_conv1d, self.k_conv1d, self.v_conv1d):
            conv.weight.data = conv.weight.data.unsqueeze(1).to(control_dtype)

        self.A_log = atom_parameter(
            torch.empty(self.num_local_heads, dtype=control_dtype)
        )
        self.dt_bias = atom_parameter(
            torch.empty(self.local_proj_size, dtype=control_dtype)
        )
        # Lower bound of the KDA forget gate (Kimi uses -5.0). Consumed by both
        # the fla prefill path (_run_kda) and the fused decode kernel.
        self._kda_gate_lower_bound = (
            getattr(config, "linear_attn_config", {}) or {}
        ).get("gate_lower_bound", None)
        self._kda_gating_on_aiter = _use_aiter_kda_gating(
            self._kda_gate_lower_bound, self.head_dim, atom_config.torch_dtype
        )
        loader = _sharded_vector_loader(self.tp_rank, self.tp_size)
        self.A_log.weight_loader = loader
        self.dt_bias.weight_loader = loader

        self.f_a_proj = ReplicatedLinear(
            self.hidden_size,
            self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.f_a_proj",
        )
        self.f_b_proj = ColumnParallelLinear(
            self.head_dim,
            self.proj_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.f_b_proj",
        )
        # rmsnorm_gated fuses per-token FP8, and E8M0 per-1x128 FP8 when a head is
        # one 128-wide group; otherwise o_proj quantizes itself.
        o_type, o_dtype = effective_layer_quant(quant_config, f"{prefix}.o_proj")
        o_e8m0 = _is_e8m0_blockscale(quant_config, o_type) and self.head_dim == 128
        o_norm_fuses_quant = o_dtype == dtypes.fp8 and (
            o_type == QuantType.per_Token or o_e8m0
        )
        self.o_norm = KimiRMSNormGated(
            self.head_dim,
            eps=config.rms_norm_eps,
            quant_type=o_type if o_norm_fuses_quant else None,
            quant_dtype=o_dtype if o_norm_fuses_quant else None,
            weight_dtype=control_dtype,
            e8m0_scale=o_e8m0,
        )
        self.o_proj = RowParallelLinear(
            self.proj_size,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.onorm_fusion = (
            envs.ATOM_KIMI_KDA_ONORM_FUSION and o_norm_fuses_quant and o_e8m0
        )

        # The decoder's input_layernorm can fuse its activation quant into the
        # single fused in_proj GEMM (q|k|v|g|b|f_a) that consumes the normed hidden
        # state; the (fp8, scale) rides the splitting custom op into _forward_impl.
        # Enabled for any fusable RMSNorm quant scheme (fp8 / fp4x2).
        in_proj_type, _ = effective_layer_quant(quant_config, f"{prefix}.in_proj")
        self.fuse_input_norm_quant = in_proj_type in _RMS_FUSABLE_QUANT_TYPES
        self.input_quant_prefix = f"{prefix}.in_proj"

        # f_a is a column slice of the fused in_proj output, so it needs a
        # row-contiguous copy before f_b_proj's GEMM. When f_b_proj runs
        # per-token FP8 it would then ALSO quantize that copy -- two [T, head_dim]
        # round-trips. Decided by f_b_proj's own resolved scheme (the consuming
        # GEMM is what dictates the activation layout): under ptpc the slice is
        # gathered and quantized by one kernel instead, and under any other
        # scheme this stays False and the plain .contiguous() path runs.
        f_b_type, f_b_dtype = effective_layer_quant(quant_config, f"{prefix}.f_b_proj")
        self.fuse_f_a_quant = (
            f_b_type == QuantType.per_Token and f_b_dtype == dtypes.fp8
        )
        # Under 128x128 block FP8 with E8M0 scales (checked at forward: online quant
        # sets f_b_proj's scale dtype after loading) the per-group quant kernel reads
        # the slice's row stride itself, so the gather folds into f_b_proj's
        # activation quant: one kernel instead of a copy and a quant, and only the
        # quantized result is written.
        self.quant_f_a_strided = (
            not self.fuse_f_a_quant
            and f_b_type == QuantType.per_1x128
            and f_b_dtype == dtypes.fp8
        )

    def get_streaming_deferred_modules(self) -> tuple[nn.Module, ...]:
        """Children that must remain unquantized until KDA fuses their weights."""
        return self.in_proj, self.f_a_proj

    def process_weights_after_loading(self) -> None:
        """Fuse all hidden-input projections into the single in-proj (one GEMM).

        Upstream already loads q/k/v/g into a single ``in_proj``
        (``MergedColumnParallelLinear``) via ``packed_modules_mapping``. Here we
        extend that fused weight in place with the two remaining projections that
        also consume ``hidden_states`` -- ``b_proj`` (beta) and ``f_a_proj`` --
        so ``forward`` runs one ``self.in_proj(...)`` producing
        ``[q | k | v | g | b | f_a]`` instead of three separate launches. The
        tail storage is then released (the modules stay as empty shells; their
        bf16 post-load hooks are no-ops and never re-run). Runs once; idempotent.

        f_b_proj is NOT fused: it consumes ``f_a_proj``'s output, not
        ``hidden_states``, so it is a data-dependent second GEMM and cannot ride
        the same launch.

        Fused output width is ``4*local_proj + num_local_heads + head_dim``. The
        two small tails (``b`` = num_local_heads, ``f_a`` = head_dim) make N a
        non-multiple of the GEMM tile, so the fused shape may fall back to an
        untuned tgemm config until one is tuned for it; the saved launches
        dominate on the launch-bound decode path.

        Assumes bf16 (unquantized) attention weights, which the Kimi-K3
        checkpoint guarantees (``re:.*self_attn.*`` is in the quant ignore
        list). A quantized-attention checkpoint would need per-shard scale
        handling and is rejected loudly rather than silently mis-fused.
        """
        if getattr(self, "_in_proj_fused", False):
            return
        # Order defines the forward-time slice boundaries below; keep in sync.
        # in_proj already holds the fused [q | k | v | g] (4 * local_proj_size);
        # b_proj and f_a_proj are appended as the two tails.
        tails = (self.b_proj, self.f_a_proj)
        assert all(m.quant_type == QuantType.No for m in (self.in_proj, *tails)), (
            "KDA in-proj fusion assumes unquantized (bf16) attention weights; "
            "this checkpoint quantizes self_attn projections."
        )
        fused = torch.cat(
            [self.in_proj.weight.data, *[m.weight.data for m in tails]], dim=0
        )
        # Zero rows past f_a pad N to a multiple of _KDA_IN_PROJ_ROW_ALIGN (16-byte
        # output rows); their output columns are never read -- every consumer
        # slices columns ([q | k | v | g], b, f_a).
        if _KDA_IN_PROJ_ROW_ALIGN > 1:
            pad = -fused.shape[0] % _KDA_IN_PROJ_ROW_ALIGN
            if pad:
                fused = torch.cat([fused, fused.new_zeros(pad, fused.shape[1])])
        fused = fused.contiguous()
        # Grow in_proj's weight in place so the existing module (and its
        # unquantized tgemm.mm path) produces the wide fused output directly.
        self.in_proj.weight = nn.Parameter(fused, requires_grad=False)
        # Release the tail weight storage. The modules stay as empty shells;
        # their bf16 post-load hooks are no-ops and are never re-run.
        for m in tails:
            m.weight.data = m.weight.data.new_empty(0)

        # Pre-concatenate the static q/k/v causal-conv weights once here instead
        # of rebuilding the [3*local_proj_size, K] tensor on every forward.
        self.conv_weight = torch.cat(
            [
                self.q_conv1d.weight.view(self.local_proj_size, self.conv_kernel_size),
                self.k_conv1d.weight.view(self.local_proj_size, self.conv_kernel_size),
                self.v_conv1d.weight.view(self.local_proj_size, self.conv_kernel_size),
            ],
            dim=0,
        ).contiguous()
        self._in_proj_fused = True

    def _spec_conv_replayssm_hip(
        self,
        kda_metadata,
        mixed_qkv,
        conv_state,
        gate,
        beta,
        ssm_state,
        cache,
        out,
        f_a=None,
        onorm=None,
    ) -> bool:
        """Speculative verify under ReplaySSM with ATOM_REPLAYSSM_KDA_HIP=1: the
        short convolution and the recurrence as one aiter kernel, so q, k and v
        never go through memory.  False when that does not apply; the caller
        then runs causal_conv1d_update + replayssm_sigmoid_gating_delta_rule.
        ``onorm``: ``replayssm_kda_conv_hip``'s (the output norm folded in).
        """
        if not getattr(kda_metadata, "replayssm", False):
            return False
        nsd = kda_metadata.num_spec_decodes
        state_indices_in = kda_metadata.spec_state_indices_in_tensor
        # ``f_a`` (K1-DP): the kernel makes the gate of f_a and the bf16 f_b_proj
        # weight; ``gate`` is then a stub of the gate's head shape, which only
        # the kernel's support check reads.
        fused_gate = {}
        if f_a is not None:
            gate = self.k1_dp_gate_stub
            fused_gate = {"f_a": f_a, "f_b_weight": self.k1_dp_f_b}
        return replayssm_kda_conv_hip(
            mixed_qkv,
            conv_state,
            self.conv_weight,
            kda_metadata.spec_state_indices_tensor[:nsd, 0],
            None if state_indices_in is None else state_indices_in[:nsd, 0],
            kda_metadata.num_accepted_tokens,
            gate,
            beta,
            self.A_log,
            self.dt_bias,
            ckpt=ssm_state,
            buf_k=cache.replay_buf_k,
            buf_u=cache.replay_buf_u,
            buf_g=cache.replay_buf_g,
            write_pos=kda_metadata.write_pos,
            slot_idx=kda_metadata.slot_idx[:nsd],
            cu_seqlens=kda_metadata.spec_query_start_loc[: nsd + 1],
            max_query_len=kda_metadata.replayssm_max_query_len,
            o=out,
            use_qk_l2norm_in_kernel=True,
            lower_bound=self._kda_gate_lower_bound,
            fork_slots=kda_metadata.replayssm_fork_slots,
            onorm=onorm,
            **fused_gate,
        )

    def _spec_conv_replayssm_onorm(
        self,
        kda_metadata,
        mixed_qkv,
        conv_state,
        gate,
        beta,
        ssm_state,
        cache,
        out,
        f_a,
        out_gate,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """``_spec_conv_replayssm_hip`` with o_norm and o_proj's per-1x128 E8M0
        quant applied by the kernel to its output rows
        (``ATOM_KIMI_KDA_ONORM_FUSION``): ``o_norm``'s ``(fp8 [t, heads * 128],
        E8M0 scale [t, heads])``, the same bytes, without ``out`` or the o_norm
        launch. None where the kernel does not take the call (nothing ran)."""
        if not self.onorm_fusion or not getattr(kda_metadata, "replayssm", False):
            return None
        t, heads, hd = out.shape
        col_major = envs.ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE
        o_fp8 = torch.empty(
            (t, heads * hd), dtype=self.o_norm.quant_dtype, device=out.device
        )
        o_scale = torch.empty(
            (heads, t) if col_major else (t, heads),
            dtype=torch.uint8,
            device=out.device,
        )
        onorm = (
            self.o_norm.weight,
            out_gate,
            self.o_norm.variance_epsilon,
            o_fp8,
            o_scale,
            col_major,
        )
        if not self._spec_conv_replayssm_hip(
            kda_metadata,
            mixed_qkv,
            conv_state,
            gate,
            beta,
            ssm_state,
            cache,
            out,
            f_a,
            onorm=onorm,
        ):
            return None
        return o_fp8, o_scale.view(t, heads).view(dtypes.fp8_e8m0)

    def _run_kda(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None,
        cu_seqlens: torch.Tensor | None,
        output_final_state: bool,
        **paged,
    ):
        from aiter.ops.triton.kimi_delta_attn import chunk_kimi_delta_attn

        return chunk_kimi_delta_attn(
            q=q,
            k=k,
            v=v,
            g=g,
            # Keep beta in fp32: the sigmoid b = sigmoid(beta) is applied
            # in-kernel with use_beta_sigmoid_in_kernel, and triton's sigmoid
            # follows the input dtype -- a bf16 beta yields a bf16 write
            # strength, which erodes the delta-rule state update across the 71
            # KDA layers (measured gsm8k regression). b_proj stays bf16; only
            # this reduction is widened.
            beta=beta.float(),
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=self._kda_gate_lower_bound is not None,
            lower_bound=self._kda_gate_lower_bound,
            cu_seqlens=cu_seqlens,
            # V-first state, matching the layout mamba_v_cache holds and the
            # fused decode kernel writes. Without it the state comes back
            # K-first and decode reads it transposed.
            state_v_first=True,
            # state_cache / state_indices / has_initial_state / out from
            # _run_kda_paged
            **paged,
        )

    def _prefill_kda(self, q, k, v, gate, beta, initial, ckpt):
        """Run prefill with the interior checkpoint heads described by ``ckpt``.

        A head rides the same call as one more sequence: the kernel keeps only
        final states, and one `cu_seqlens` a step is what its host-side cache
        holds. Returns the rows' output and final states, then the heads'.
        """
        num_rows, num_tokens = initial.shape[0], q.shape[1]
        tokens, cu = ckpt["kda_tokens"], ckpt["kda_cu"]
        q, k, v, gate, beta = (x.index_select(1, tokens) for x in (q, k, v, gate, beta))
        initial = initial.index_select(0, ckpt["kda_rows"])
        out, state = self._run_kda(q, k, v, gate, beta, initial, cu, True)
        return out[:, :num_tokens], state[:num_rows], state[num_rows:]

    def _run_kda_paged(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        ssm_state: torch.Tensor,
        state_indices: torch.Tensor,
        cu_seqlens: torch.Tensor,
        kda_metadata,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Prefill on the state pool in place (aiter FlashKDA's paged state
        cache): each sequence's initial state is read from its slot (zeros
        where ``has_initial_state`` is false) and its final state is written
        back there, so the gather, the V-first transpose of the gathered
        states and the scatter of the final states all go away -- same
        kernels, same results.  None when that does not apply:
        ATOM_KDA_PAGED_PREFILL=0, a state fork (read slot != write slot), a
        pool that is not dense fp32 ``[slots, H, V, K]``, or a call FlashKDA
        does not serve; the caller then gathers.  ``out``, when given, is a
        contiguous buffer shaped like ``v`` that FlashKDA writes directly
        (the caller's destination rows), saving the copy out of a fresh one.
        """
        if (
            not envs.ATOM_KDA_PAGED_PREFILL
            or getattr(kda_metadata, "has_state_fork", True)
            or kda_metadata.has_initial_state is None
            or state_indices.numel() != cu_seqlens.numel() - 1
            or not _kda_dense_state_pool(
                ssm_state, v.shape[-2], v.shape[-1], q.shape[-1]
            )
            or not _flash_kda_serves(q, v, self.A_log, self._kda_gate_lower_bound)
        ):
            return None
        if (
            out is None
            or out.shape != v.shape
            or out.dtype != v.dtype
            or not out.is_contiguous()
        ):
            out = torch.empty(v.shape, dtype=v.dtype, device=v.device)
        self._run_kda(
            q,
            k,
            v,
            g,
            beta,
            None,
            cu_seqlens,
            False,
            out=out,
            state_cache=ssm_state,
            state_indices=state_indices,
            has_initial_state=kda_metadata.has_initial_state,
        )
        return out

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # hidden_states is a (fp8, scale) tuple when input_layernorm fused the
        # per-token quant; carry the scale through the opaque splitting custom op
        # so in_proj consumes it in _forward_impl.
        hidden_states_scale = None
        if isinstance(hidden_states, tuple):
            hidden_states, hidden_states_scale = hidden_states
        # Route through the opaque custom op so torch.compile splits the graph
        # here instead of tracing the stateful recurrence in _forward_impl.
        return torch.ops.aiter.kda_attention_with_output(
            hidden_states, hidden_states_scale, self.layer_name
        )

    @mark_trace
    def _forward_impl(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        fwd_ctx = get_forward_context()
        kda_metadata = getattr(fwd_ctx.attn_metadata, "kda_metadata", None)
        if kda_metadata is None:
            # Native ATOM/SGLang integrations still expose the shared legacy
            # field. vLLM 0.26+ uses the dedicated KDA metadata adapter.
            kda_metadata = getattr(fwd_ctx.attn_metadata, "gdn_metadata", None)
        if kda_metadata is None:
            # Output is bf16 even when the input activation is fp8 (fused quant).
            return torch.zeros(
                hidden_states.shape, dtype=torch.bfloat16, device=hidden_states.device
            )

        cache = fwd_ctx.kv_cache_data[f"layer_{self.layer_num}"]
        conv_state = cache.k_cache
        ssm_state = cache.v_cache
        if conv_state.size(1) != self.local_proj_size * 3:
            conv_state = conv_state.transpose(-1, -2)

        num_actual_tokens = kda_metadata.num_actual_tokens
        hidden_states = hidden_states[:num_actual_tokens]
        if hidden_states_scale is not None:
            hidden_states_scale = _x_scale_rows(
                hidden_states_scale, num_actual_tokens, self.in_proj
            )
        # Single fused in-proj GEMM producing [q | k | v | g]; slice out each
        # part. `out_gate` is the KDA output gate consumed at o_norm below
        # (computed here so it rides the same GEMM instead of a separate one
        # after the recurrence). in_proj's weight was grown in
        # process_weights_after_loading to the fused [q | k | v | g | b | f_a],
        # so in_proj emits all six (in two GEMMs on a long prefill, as
        # `_project_in`); f_b_proj stays a separate GEMM because it consumes
        # f_a's output, not hidden_states.
        lp = self.local_proj_size
        nlh = self.num_local_heads
        hd = self.head_dim
        if (
            hidden_states.shape[0] >= _KDA_IN_PROJ_SPLIT_MIN_TOKENS
            and self.in_proj.quant_type == QuantType.No
        ):
            w = self.in_proj.weight
            qkvg = tgemm.mm(hidden_states, w[: 4 * lp])
            tail = tgemm.mm(hidden_states, w[4 * lp :])
        else:
            fused_in = self.in_proj(hidden_states, x_scale=hidden_states_scale)
            qkvg, tail = fused_in[..., : 4 * lp], fused_in[..., 4 * lp :]
        # No .contiguous() needed: mixed_qkv is a column slice (feature stride 1,
        # row stride N). Both causal-conv consumers read the token stride
        # from the tensor itself — causal_conv1d_fn uses x.stride(1) after
        # transpose (channel-last: stride(0)==1), and causal_conv1d_update only
        # requires x.stride(1)==1 (feature-contiguous, which the slice preserves).
        mixed_qkv = qkvg[..., : 3 * lp]
        out_gate = qkvg[..., 3 * lp :]
        # beta is widened to fp32 inside _run_kda (see the note there): the KDA
        # delta-rule write strength must stay fp32 for accuracy.
        beta = tail[..., :nlh].unsqueeze(0)
        # f_a feeds a second GEMM (f_b_proj) and is a column slice of the fused
        # output, so it needs a unit row stride rather than the output's N.
        # Under a per-token FP8 f_b_proj that copy would be followed by a quant
        # of the same [T, head_dim]; strided_per_token_quant does the gather AND the
        # quant in one kernel, so only the quantized result is ever written.
        # Otherwise the plain contiguous copy runs and f_b_proj quantizes (or
        # not) exactly as before.
        f_a_view = tail[..., nlh : nlh + hd]
        # K1-DP: a ReplaySSM verify computes the gate inside its fused conv
        # kernel (f_b_proj of f_a, in bf16), skipping f_a's quant and the GEMM;
        # where that kernel does not take the call the gate is made below.
        gate_f_a = None
        if (
            self.k1_dp_f_b is not None
            and kda_metadata.num_prefills <= 0
            and kda_metadata.num_decodes <= 0
            and kda_metadata.num_spec_decodes > 0
            and getattr(kda_metadata, "replayssm", False)
        ):
            gate_f_a, gate = f_a_view, None
        elif self.fuse_f_a_quant:
            from atom.model_ops.kimi_k3 import strided_per_token_quant

            f_a, f_a_scale = strided_per_token_quant(f_a_view, dtypes.fp8)
            gate = self.f_b_proj(f_a, x_scale=f_a_scale)
        elif self.quant_f_a_strided and self.f_b_proj.blockscale_e8m0_scale:
            # As `_project_in`: the per_1x128 quant reads the slice's row
            # stride itself, one kernel in place of a copy and a quant.
            from atom.model_ops.linear import per_1x128_e8m0_quant

            f_a, f_a_scale = per_1x128_e8m0_quant(
                f_a_view,
                quant_dtype=self.f_b_proj.params_dtype,
                transpose_scale=envs.ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE,
                scale=getattr(self.f_b_proj, "input_scale", None),
            )
            gate = self.f_b_proj(f_a, x_scale=f_a_scale)
        else:
            # Not .contiguous(): it returns a one-row view as is (size-1 dims
            # ignore strides), handing the GEMM the fused row stride, which
            # the gfx950 FlyDSL bf16 path rejects. A fresh buffer is aligned.
            f_a = torch.empty(
                f_a_view.shape, dtype=f_a_view.dtype, device=f_a_view.device
            )
            gate = self.f_b_proj(f_a.copy_(f_a_view))
        if gate is not None:
            gate = rearrange(gate, "t (h d) -> 1 t h d", d=self.head_dim)
        # Prefill returns its own contiguous output. Allocate this buffer only
        # for decode/spec-decode, where the recurrence writes into it directly.
        if kda_metadata.num_prefills <= 0:
            out = qkvg.new_empty(
                (num_actual_tokens, self.num_local_heads, self.head_dim)
            )

        conv_weights = self.conv_weight
        state_indices = kda_metadata.non_spec_state_indices_tensor
        # Slot the incoming state is READ from. It differs from the write slot
        # for exactly one forward: the prefix-cache hit that forks off a
        # checkpoint (BlockManager._attach_state_group reads `state_fork_src`
        # and writes a freshly popped group). Reading the write slot there
        # resumes from whatever the recycled group still held. Under pp=1 only
        # prefill carries a fork, since the checkpoint is taken between prompt
        # chunks; under pp>1 it lands after the prompt, so the decode and
        # spec-decode branches below read it too.
        # Falling back to the write slot leaves every non-fork forward
        # bit-identical. Mirrors attention_gdn.py.
        state_indices_in = kda_metadata.non_spec_state_indices_in_tensor
        if state_indices_in is None:
            state_indices_in = state_indices
        query_start_loc = kda_metadata.non_spec_query_start_loc

        # o_norm's (quantized, scale) where the verify kernel applied it
        onormed = None
        if kda_metadata.num_prefills > 0:
            q, k, v = causal_conv1d_fn(
                mixed_qkv.transpose(0, 1),
                conv_weights,
                None,
                activation=self.activation,
                conv_states=conv_state,
                has_initial_state=kda_metadata.has_initial_state,
                cache_indices=state_indices,
                cache_indices_in=state_indices_in,
                query_start_loc=query_start_loc,
                k_dim_size=self.local_proj_size,
                v_dim_size=self.local_proj_size,
                metadata=kda_metadata,
            )
            q = rearrange(q, "t (h d) -> 1 t h d", d=self.head_dim)
            k = rearrange(k, "t (h d) -> 1 t h d", d=self.head_dim)
            v = rearrange(v, "t (h d) -> 1 t h d", d=self.head_dim)
            ckpt = getattr(kda_metadata, "ssm_checkpoints", None)
            # The recurrence on the state pool in place when it can (FlashKDA's
            # paged state cache; `_run_kda_paged`). A step that writes state
            # checkpoints needs the final states (and head re-runs) in hand,
            # so it gathers.
            kda_out = (
                None
                if ckpt is not None
                else self._run_kda_paged(
                    q,
                    k,
                    v,
                    gate,
                    beta,
                    ssm_state,
                    state_indices,
                    query_start_loc,
                    kda_metadata,
                )
            )
            if kda_out is None:
                # Fused masked gather: ssm_state[state_indices] with fresh
                # sequences (~has_initial_state) written as zeros in one pass,
                # replacing the gather + separate zero-write.
                from atom.model_ops.kimi_k3 import gather_kda_initial_state

                initial = gather_kda_initial_state(
                    ssm_state, state_indices_in, kda_metadata.has_initial_state
                )
                if ckpt is not None and "kda_tokens" in ckpt:
                    kda_out, last_state, head_states = self._prefill_kda(
                        q, k, v, gate, beta, initial, ckpt
                    )
                else:
                    kda_out, last_state = self._run_kda(
                        q, k, v, gate, beta, initial, query_start_loc, True
                    )
                    head_states = last_state
                # last_state already has ssm_state's dtype (fla preserves the
                # initial_state dtype; the gathered initial is allocated as
                # such), so no .to() cast is needed.
                ssm_state[state_indices] = last_state
            if ckpt is not None:
                write_state_checkpoints(
                    head_states,
                    ssm_state,
                    mixed_qkv,
                    conv_state,
                    ckpt["rows"],
                    ckpt["slots"],
                    ckpt["offs"],
                    ckpt["is_end"],
                    ckpt["runtime"],
                    query_start_loc,
                    query_start_loc,
                    chunk_size=1,
                    conv_state_len=kda_metadata.ssm_conv_state_len,
                    h_rows=ckpt["h_rows"],
                )
            # o_norm only reads this tensor, so keep the contiguous KDA output
            # instead of materializing an identical copy into `out`.
            assert kda_out.dtype == qkvg.dtype, (
                "KDA output dtype must match the former fused_in-backed output "
                f"buffer: got {kda_out.dtype} vs {qkvg.dtype}"
            )
            assert kda_out.is_contiguous(), "KDA output must be contiguous for o_norm"
            out = kda_out.squeeze(0)
        elif kda_metadata.num_decodes > 0:
            # Slice the per-token cache-slot indices once (used for both the
            # conv update and the fused recurrence below).
            decode_state_indices = state_indices[:num_actual_tokens]
            decode_state_indices_in = state_indices_in[:num_actual_tokens]
            q, k, v = causal_conv1d_update(
                mixed_qkv,
                conv_state,
                conv_weights,
                self.local_proj_size,
                self.local_proj_size,
                None,
                self.activation,
                conv_state_indices=decode_state_indices,
                conv_state_indices_in=decode_state_indices_in,
                validate_data=False,
            )
            q = rearrange(q, "t (h d) -> 1 t h d", d=self.head_dim)
            k = rearrange(k, "t (h d) -> 1 t h d", d=self.head_dim)
            v = rearrange(v, "t (h d) -> 1 t h d", d=self.head_dim)
            # Fused KDA decode: the kernel gathers the initial state from
            # ssm_state[decode_state_indices], writes the final state back to
            # the same slots inplace (inplace_final_state), and writes the
            # recurrence output straight into `out`. This folds the manual
            # gather / scatter-back / out.copy_ that the fla path required into
            # one kernel. is_kda + lower_bound select the per-K-channel,
            # lower-bounded sigmoid gate that Kimi-KDA uses (beta stays raw
            # logits; the kernel applies sigmoid in fp32 internally).
            if getattr(kda_metadata, "replayssm", False):
                # ReplaySSM: one checkpoint per request; the per-token state
                # snapshots this pool used to hold are rebuilt from the
                # (k, u, g) records on demand.
                nd = kda_metadata.num_decodes
                replayssm_sigmoid_gating_delta_rule(
                    q,
                    k,
                    v,
                    gate,
                    beta,
                    self.A_log,
                    self.dt_bias,
                    ckpt=ssm_state,
                    buf_k=cache.replay_buf_k,
                    buf_u=cache.replay_buf_u,
                    buf_g=cache.replay_buf_g,
                    flush_arrivals=cache.replay_flush_arrivals,
                    flush_wait=cache.replay_flush_wait,
                    write_pos=kda_metadata.write_pos,
                    slot_idx=kda_metadata.slot_idx[:nd],
                    cu_seqlens=query_start_loc[: nd + 1],
                    max_query_len=kda_metadata.replayssm_max_query_len,
                    o=out,
                    use_qk_l2norm_in_kernel=True,
                    lower_bound=self._kda_gate_lower_bound,
                    fork_slots=kda_metadata.replayssm_fork_slots,
                )
            else:
                _kda_gating_update(
                    on_aiter=self._kda_gating_on_aiter,
                    A_log=self.A_log,
                    a=gate,
                    b=beta,
                    dt_bias=self.dt_bias,
                    q=q,
                    k=k,
                    v=v,
                    o=out,
                    initial_state=ssm_state,
                    cu_seqlens=query_start_loc[: kda_metadata.num_decodes + 1],
                    ssm_state_indices=decode_state_indices,
                    ssm_state_indices_in=decode_state_indices_in,
                    lower_bound=self._kda_gate_lower_bound,
                )
        elif kda_metadata.num_spec_decodes > 0 and (
            onormed := self._spec_conv_replayssm_onorm(
                kda_metadata,
                mixed_qkv,
                conv_state,
                gate,
                beta,
                ssm_state,
                cache,
                out,
                gate_f_a,
                out_gate,
            )
        ):
            # Speculative verify and o_norm done by one aiter kernel
            # (ATOM_KIMI_KDA_ONORM_FUSION): `out` is not written.
            pass
        elif kda_metadata.num_spec_decodes > 0 and self._spec_conv_replayssm_hip(
            kda_metadata,
            mixed_qkv,
            conv_state,
            gate,
            beta,
            ssm_state,
            cache,
            out,
            gate_f_a,
        ):
            # Speculative verify done: conv + ReplaySSM ran as one aiter kernel
            # (ATOM_REPLAYSSM_KDA_HIP=1) and wrote `out` in place.
            pass
        elif kda_metadata.num_spec_decodes > 0:
            if gate is None:
                # the fused gate's kernel did not take the call: make it here
                gate = rearrange(
                    self._gate_from_f_a(gate_f_a), "t (h d) -> 1 t h d", d=self.head_dim
                )
            # Speculative-decode pass
            spec_state_indices = kda_metadata.spec_state_indices_tensor
            spec_query_start_loc = kda_metadata.spec_query_start_loc
            num_accepted_tokens = kda_metadata.num_accepted_tokens
            # Under pp>1 the first verify after the prompt can fork off a
            # checkpoint: the builder then ships the source as the read side.
            spec_state_indices_in = kda_metadata.spec_state_indices_in_tensor
            nsd = kda_metadata.num_spec_decodes
            q, k, v = causal_conv1d_update(
                mixed_qkv,
                conv_state,
                conv_weights,
                self.local_proj_size,
                self.local_proj_size,
                None,
                self.activation,
                # First reserved slot per seq holds the resume state; the kernel
                # walks forward via num_accepted_tokens + query_start_loc.
                conv_state_indices=spec_state_indices[:nsd, 0],
                conv_state_indices_in=(
                    None
                    if spec_state_indices_in is None
                    else spec_state_indices_in[:nsd, 0]
                ),
                num_accepted_tokens=num_accepted_tokens,
                query_start_loc=spec_query_start_loc,
                # Verify window: sizes the conv rollback window and hence the
                # kernel's NP2_STATELEN tile. Under ReplaySSM the slot table
                # keeps its [bs, mtp_k+1] shape but only column 0 is live, so
                # read the window off the metadata instead of the table width.
                max_query_len=(
                    kda_metadata.replayssm_max_query_len
                    if getattr(kda_metadata, "replayssm", False)
                    else spec_state_indices.size(-1)
                ),
                validate_data=False,
            )
            q = rearrange(q, "t (h d) -> 1 t h d", d=self.head_dim)
            k = rearrange(k, "t (h d) -> 1 t h d", d=self.head_dim)
            v = rearrange(v, "t (h d) -> 1 t h d", d=self.head_dim)
            if getattr(kda_metadata, "replayssm", False):
                replayssm_sigmoid_gating_delta_rule(
                    q,
                    k,
                    v,
                    gate,
                    beta,
                    self.A_log,
                    self.dt_bias,
                    ckpt=ssm_state,
                    buf_k=cache.replay_buf_k,
                    buf_u=cache.replay_buf_u,
                    buf_g=cache.replay_buf_g,
                    flush_arrivals=cache.replay_flush_arrivals,
                    flush_wait=cache.replay_flush_wait,
                    write_pos=kda_metadata.write_pos,
                    slot_idx=kda_metadata.slot_idx[:nsd],
                    cu_seqlens=spec_query_start_loc[: nsd + 1],
                    max_query_len=kda_metadata.replayssm_max_query_len,
                    o=out,
                    use_qk_l2norm_in_kernel=True,
                    lower_bound=self._kda_gate_lower_bound,
                    fork_slots=kda_metadata.replayssm_fork_slots,
                )
            else:
                _kda_gating_update(
                    on_aiter=self._kda_gating_on_aiter,
                    A_log=self.A_log,
                    a=gate,
                    b=beta,
                    dt_bias=self.dt_bias,
                    q=q,
                    k=k,
                    v=v,
                    o=out,
                    initial_state=ssm_state,
                    cu_seqlens=spec_query_start_loc[
                        : kda_metadata.num_spec_decodes + 1
                    ],
                    # 2D [bs, 1+num_spec]: per-token snapshot slots. Paired with
                    # num_accepted_tokens the kernel reads the resume state from
                    # slot[num_accepted-1] and writes a snapshot after each token.
                    ssm_state_indices=spec_state_indices,
                    ssm_state_indices_in=spec_state_indices_in,
                    num_accepted_tokens=num_accepted_tokens,
                    lower_bound=self._kda_gate_lower_bound,
                )
        else:
            out.zero_()

        if onormed is not None:
            normed = onormed
        else:
            normed = self.o_norm(
                out,
                rearrange(out_gate, "t (h d) -> t h d", d=self.head_dim),
                is_prefill=kda_metadata.num_prefills > 0,
            )
        # A fused per-token quant makes o_norm return (quantized, scale); feed it
        # straight to o_proj's x_scale path. Otherwise it is a bf16 tensor.
        if isinstance(normed, tuple):
            o_fp8, o_scale = normed
            return self.o_proj(o_fp8, x_scale=o_scale)
        return self.o_proj(rearrange(normed, "t h d -> t (h d)"))

    # ---- The prefill split's steps (`_forward_prefill_split`): those of
    # `_forward_impl`'s prefill, apart so a token-graph recording can break
    # around the recurrence. `_forward_impl` keeps them inline: the plugins call
    # it directly, outside the op, and would pay for every call.

    def _state(self, fwd_ctx):
        """This layer's conv and SSM state, the conv state channel-major as the
        causal conv reads it."""
        cache = fwd_ctx.kv_cache_data[f"layer_{self.layer_num}"]
        conv_state = cache.k_cache
        if conv_state.size(1) != self.local_proj_size * 3:
            conv_state = conv_state.transpose(-1, -2)
        return conv_state, cache.v_cache

    def _recurrence_gate_beta(self, gate: torch.Tensor, beta: torch.Tensor):
        """``gate`` [T, heads * head_dim] and ``beta`` [T, heads] as the
        recurrence takes them: [1, T, heads, head_dim] and [1, T, heads]."""
        return (
            rearrange(gate, "t (h d) -> 1 t h d", d=self.head_dim),
            beta.unsqueeze(0),
        )

    def _project_in(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The mixer's input projections, ``[T, ...]`` each and sized by the
        rows alone: ``(mixed_qkv, out_gate, beta, gate)``."""
        # Single fused in-proj GEMM producing [q | k | v | g]; slice out each
        # part. `out_gate` is the KDA output gate `_project_out`'s o_norm
        # consumes (computed here so it rides the same GEMM instead of a
        # separate one after the recurrence). in_proj's weight was grown in
        # process_weights_after_loading to the fused [q | k | v | g | b | f_a],
        # so in_proj emits all six (in two GEMMs on a long prefill); f_b_proj stays a
        # separate GEMM because it consumes f_a's output, not hidden_states.
        lp = self.local_proj_size
        nlh = self.num_local_heads
        hd = self.head_dim
        if (
            hidden_states.shape[0] >= _KDA_IN_PROJ_SPLIT_MIN_TOKENS
            and self.in_proj.quant_type == QuantType.No
        ):
            w = self.in_proj.weight
            qkvg = tgemm.mm(hidden_states, w[: 4 * lp])
            tail = tgemm.mm(hidden_states, w[4 * lp :])
        else:
            fused_in = self.in_proj(hidden_states, x_scale=hidden_states_scale)
            qkvg, tail = fused_in[..., : 4 * lp], fused_in[..., 4 * lp :]
        # No .contiguous() needed: mixed_qkv is a column slice (feature stride 1,
        # row stride N). Both causal-conv consumers read the token stride
        # from the tensor itself — causal_conv1d_fn uses x.stride(1) after
        # transpose (channel-last: stride(0)==1), and causal_conv1d_update only
        # requires x.stride(1)==1 (feature-contiguous, which the slice preserves).
        mixed_qkv = qkvg[..., : 3 * lp]
        out_gate = qkvg[..., 3 * lp :]
        # beta is widened to fp32 inside _run_kda (see the note there): the KDA
        # delta-rule write strength must stay fp32 for accuracy.
        beta = tail[..., :nlh]
        # f_a feeds a second GEMM (f_b_proj) and is a column slice of the fused
        # output, so it needs a unit row stride rather than the output's N.
        # Under a per-token FP8 f_b_proj that copy would be followed by a quant
        # of the same [T, head_dim]; strided_per_token_quant does the gather AND the
        # quant in one kernel, so only the quantized result is ever written.
        # Otherwise the plain contiguous copy runs and f_b_proj quantizes (or
        # not) exactly as before.
        f_a_view = tail[..., nlh : nlh + hd]
        return mixed_qkv, out_gate, beta, self._gate_from_f_a(f_a_view)

    def _gate_from_f_a(self, f_a_view: torch.Tensor) -> torch.Tensor:
        """f_b_proj of f_a (a column view of the fused projection): the gate
        ``[T, heads * head_dim]``."""
        if self.fuse_f_a_quant:
            from atom.model_ops.kimi_k3 import strided_per_token_quant

            f_a, f_a_scale = strided_per_token_quant(f_a_view, dtypes.fp8)
            gate = self.f_b_proj(f_a, x_scale=f_a_scale)
        elif self.quant_f_a_strided and self.f_b_proj.blockscale_e8m0_scale:
            from atom.model_ops.linear import per_1x128_e8m0_quant

            f_a, f_a_scale = per_1x128_e8m0_quant(
                f_a_view,
                quant_dtype=self.f_b_proj.params_dtype,
                transpose_scale=envs.ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE,
                scale=getattr(self.f_b_proj, "input_scale", None),
            )
            gate = self.f_b_proj(f_a, x_scale=f_a_scale)
        else:
            # Not .contiguous(): it returns a one-row view as is (size-1 dims
            # ignore strides), handing the GEMM the fused row stride, which
            # the gfx950 FlyDSL bf16 path rejects. A fresh buffer is aligned.
            f_a = torch.empty(
                f_a_view.shape, dtype=f_a_view.dtype, device=f_a_view.device
            )
            gate = self.f_b_proj(f_a.copy_(f_a_view))
        return gate

    def _prefill_recurrence(
        self, mixed_qkv, gate, beta, kda_metadata, conv_state, ssm_state, out=None
    ) -> torch.Tensor:
        """A prefill's causal conv and chunked recurrence, reading and writing
        each request's conv/ssm state slots: ``[T, heads, head_dim]``.
        ``gate`` is ``[1, T, heads, head_dim]``, ``beta`` ``[1, T, heads]``.
        ``out`` (optional, ``[T, heads, head_dim]`` contiguous) is where the
        paged FlashKDA path writes; the result is then a view of it."""
        conv_weights = self.conv_weight
        state_indices = kda_metadata.non_spec_state_indices_tensor
        state_indices_in = kda_metadata.non_spec_state_indices_in_tensor
        if state_indices_in is None:
            state_indices_in = state_indices
        query_start_loc = kda_metadata.non_spec_query_start_loc
        q, k, v = causal_conv1d_fn(
            mixed_qkv.transpose(0, 1),
            conv_weights,
            None,
            activation=self.activation,
            conv_states=conv_state,
            has_initial_state=kda_metadata.has_initial_state,
            cache_indices=state_indices,
            cache_indices_in=state_indices_in,
            query_start_loc=query_start_loc,
            k_dim_size=self.local_proj_size,
            v_dim_size=self.local_proj_size,
            metadata=kda_metadata,
        )
        q = rearrange(q, "t (h d) -> 1 t h d", d=self.head_dim)
        k = rearrange(k, "t (h d) -> 1 t h d", d=self.head_dim)
        v = rearrange(v, "t (h d) -> 1 t h d", d=self.head_dim)
        # The recurrence on the state pool in place when it can: FlashKDA
        # reads each sequence's initial state from its slot and writes the
        # final state back (no gather, no transpose, no scatter).
        kda_out = self._run_kda_paged(
            q,
            k,
            v,
            gate,
            beta,
            ssm_state,
            state_indices,
            query_start_loc,
            kda_metadata,
            out=None if out is None else out.unsqueeze(0),
        )
        if kda_out is None:
            # Fused masked gather: ssm_state[state_indices] with fresh
            # sequences (~has_initial_state) written as zeros in one pass,
            # replacing the gather + separate zero-write.
            from atom.model_ops.kimi_k3 import gather_kda_initial_state

            initial = gather_kda_initial_state(
                ssm_state, state_indices_in, kda_metadata.has_initial_state
            )
            kda_out, last_state = self._run_kda(
                q,
                k,
                v,
                gate,
                beta,
                initial,
                query_start_loc,
                True,
            )
            # last_state already has ssm_state's dtype (fla preserves the
            # initial_state dtype; the gathered initial is allocated as
            # such), so no .to() cast is needed.
            ssm_state[state_indices] = last_state
        # `_kda_recurrence` returns this tensor itself, and `_project_out`'s
        # o_norm reads it (on a replay, the copy the region's step makes).
        assert kda_out.dtype == mixed_qkv.dtype, (
            "o_norm reads the KDA output in the projections' dtype: got "
            f"{kda_out.dtype} vs {mixed_qkv.dtype}"
        )
        assert kda_out.is_contiguous(), "KDA output must be contiguous for o_norm"
        return kda_out.squeeze(0)

    def _project_out(self, out: torch.Tensor, out_gate: torch.Tensor) -> torch.Tensor:
        """A prefill's gated output norm and ``o_proj`` (its all-reduce
        included)."""
        normed = self.o_norm(
            out,
            rearrange(out_gate, "t (h d) -> t h d", d=self.head_dim),
            is_prefill=True,
        )
        # A fused per-token quant makes o_norm return (quantized, scale); feed it
        # straight to o_proj's x_scale path. Otherwise it is a bf16 tensor.
        if isinstance(normed, tuple):
            o_fp8, o_scale = normed
            return self.o_proj(o_fp8, x_scale=o_scale)
        return self.o_proj(rearrange(normed, "t h d -> t (h d)"))

    def _forward_prefill_split(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        """A prefill token-graph recording of the mixer: everything but the
        recurrence (`_kda_recurrence`) is recorded at the bucket's rows."""
        mixed_qkv, out_gate, beta, gate = self._project_in(
            hidden_states, hidden_states_scale
        )
        out = mixed_qkv.new_empty(
            (mixed_qkv.shape[0], self.num_local_heads, self.head_dim)
        )
        out = _kda_recurrence(mixed_qkv, gate, beta, out, self.layer_name)
        return self._project_out(out, out_gate)

    def _live_prefill_recurrence(
        self,
        mixed_qkv: torch.Tensor,
        gate: torch.Tensor,
        beta: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`_prefill_recurrence` for `_kda_recurrence`, on the live step's
        metadata and state: ``[T, heads, head_dim]``, written into ``out`` when
        given. The recording's dummy prefill touches no state and hands back
        zeros, as `MLAAttention._prefill_attend` does; a live step without KDA
        metadata is a bug, not a step to skip."""
        fwd_ctx = get_forward_context()
        if fwd_ctx.context.is_dummy_run:
            if out is not None:
                return out.zero_()
            return mixed_qkv.new_zeros(
                (mixed_qkv.shape[0], self.num_local_heads, self.head_dim)
            )
        kda_metadata = step_kda_metadata(fwd_ctx)
        assert (
            kda_metadata is not None
        ), f"{self.layer_name}: a live KDA prefill replay has no KDA metadata"
        conv_state, ssm_state = self._state(fwd_ctx)
        gate, beta = self._recurrence_gate_beta(gate, beta)
        res = self._prefill_recurrence(
            mixed_qkv, gate, beta, kda_metadata, conv_state, ssm_state, out=out
        )
        if out is None or res.data_ptr() == out.data_ptr():
            return res
        # Only the gather fallback returns a fresh tensor; the paged FlashKDA
        # path wrote `out` itself (no per-layer DtoD copy).
        return out.copy_(res)


class KimiDecoderLayer(nn.Module):
    def __init__(
        self,
        atom_config: Config,
        prefix: str,
        layer_num: int = 0,
        alt_stream: torch.cuda.Stream | None = None,
    ):
        super().__init__()
        config = _text_config(atom_config.hf_config)
        quant_config = atom_config.quant_config
        self.config = config
        self.layer_idx = layer_num
        self.hidden_size = config.hidden_size
        if layer_num in config.kimi_kda_layers:
            self.self_attn = KimiKDAAttention(
                atom_config, quant_config, prefix=f"{prefix}.self_attn"
            )
            self.is_linear_attn = True
        else:
            self.self_attn = KimiFullAttention(
                atom_config,
                quant_config,
                prefix=f"{prefix}.self_attn",
                alt_stream=alt_stream,
            )
            self.is_linear_attn = False

        if (
            config.num_experts is not None
            and layer_num >= config.first_k_dense_replace
            and layer_num % getattr(config, "moe_layer_freq", 1) == 0
        ):
            self.block_sparse_moe = KimiSparseMoeBlock(
                config,
                quant_config=quant_config,
                prefix=f"{prefix}.block_sparse_moe",
                alt_stream=alt_stream,
            )
        else:
            self.mlp = KimiMLP(
                config, quant_config=quant_config, prefix=f"{prefix}.mlp"
            )
        # Fuse the activation quant into input_layernorm when the attention input
        # projection(s) run with a fusable quant scheme (self_attn decides and
        # exposes the flag + representative prefix). The normed output then flows
        # to the attention as a (fp8, scale) tuple instead of a bf16 tensor + a
        # standalone quant op.
        self.input_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            fused_quant=self.self_attn.fuse_input_norm_quant,
            quant_config=(
                quant_config if self.self_attn.fuse_input_norm_quant else None
            ),
            prefix=self.self_attn.input_quant_prefix,
        )
        # Fuse post_attention_layernorm's quant into the dense-MLP gate_up_proj.
        # MoE layers are skipped: their router gate is unquantized and the routed
        # experts are excluded, so the normed output has mixed-precision consumers.
        if hasattr(self, "mlp"):
            ffn_type, _ = effective_layer_quant(
                quant_config, f"{prefix}.mlp.gate_up_proj"
            )
            self.fuse_ffn_norm_quant = ffn_type in _RMS_FUSABLE_QUANT_TYPES
        else:
            self.fuse_ffn_norm_quant = False
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            fused_quant=self.fuse_ffn_norm_quant,
            quant_config=quant_config if self.fuse_ffn_norm_quant else None,
            prefix=f"{prefix}.mlp.gate_up_proj",
        )

        self.use_attn_residuals = (
            getattr(config, "attn_res_block_size", None) is not None
        )
        if self.use_attn_residuals:
            self.self_attention_res_norm = RMSNorm(
                config.hidden_size,
                eps=config.rms_norm_eps,
                prefix=f"{prefix}.self_attention_res_norm",
            )
            self.mlp_res_norm = RMSNorm(
                config.hidden_size,
                eps=config.rms_norm_eps,
                prefix=f"{prefix}.mlp_res_norm",
            )
            self.self_attention_res_proj = ReplicatedLinear(
                config.hidden_size,
                1,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.self_attention_res_proj",
            )
            self.mlp_res_proj = ReplicatedLinear(
                config.hidden_size,
                1,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.mlp_res_proj",
            )
        # Built in both modes: a disabled AttnRes is the ordinary pre-norm
        # residual step, which is exactly what this layer used to open-code.
        # Both sites feed a rmsnorm, so both fold it into the kernel's store.
        # The projs/norms above stay the parameter owners; these only alias
        # them (see AttnRes).
        self.self_attention_attn_res = AttnRes(
            getattr(self, "self_attention_res_proj", None),
            getattr(self, "self_attention_res_norm", None),
            out_norm=self.input_layernorm,
            enabled=self.use_attn_residuals,
            # Only this site closes blocks to bank the running prefix.
            block_size=getattr(config, "attn_res_block_size", None),
            layer_idx=layer_num,
        )
        self.mlp_attn_res = AttnRes(
            getattr(self, "mlp_res_proj", None),
            getattr(self, "mlp_res_norm", None),
            out_norm=self.post_attention_layernorm,
            enabled=self.use_attn_residuals,
            # Shift the read bound to include this layer's block close.
            block_size=getattr(config, "attn_res_block_size", None),
            layer_idx=layer_num + 1,
        )

    def _ffn(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run the FFN, leaving the MoE's routed/shared add to the caller.

        The second tensor (when not None) is folded into the next
        apply_attn_res's prefix as ``add_hidden2``, skipping a [T, H]
        elementwise kernel. A dense mlp has nothing to defer.
        """
        if hasattr(self, "block_sparse_moe"):
            return self.block_sparse_moe(hidden_states)
        return self.mlp(hidden_states), None

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        block_residual: torch.Tensor | None = None,
        pending_add: torch.Tensor | None = None,
        pending_add2: torch.Tensor | None = None,
    ):
        # Both sites go through AttnRes in either mode: with residuals enabled
        # it mixes the block candidates, and without it degenerates to the
        # ordinary pre-norm residual step. input_layernorm and
        # post_attention_layernorm are its out_norms, so hidden_states comes
        # back already normed at both.
        hidden_states, prefix_sum = self.self_attention_attn_res(
            hidden_states, block_residual, pending_add, pending_add2, close_block=True
        )

        if self.is_linear_attn:
            hidden_states = self.self_attn(hidden_states)
        else:
            hidden_states = self.self_attn(positions, hidden_states)

        hidden_states, prefix_sum = self.mlp_attn_res(
            prefix_sum, block_residual, hidden_states
        )
        # Routed and shared expert outputs come back unsummed: the next layer's
        # attn_res kernel folds both into its prefix on-load, so the [T, H]
        # elementwise add that would combine them here never runs.
        hidden_states, shared = self._ffn(hidden_states)
        return prefix_sum, hidden_states, shared, block_residual

    @staticmethod
    def aux_hidden_state(output: tuple) -> torch.Tensor | None:
        """Reconstruct this layer's post-layer hidden state from ``forward``'s
        return, for a drafter tapping it as an aux hidden state.

        This is the HF reference's ``output.hidden_states[layer_idx + 1]`` --
        the plain residual stream after this layer, which the reference forms as
        ``prefix_sum = prefix_sum + hidden_states`` before returning. It is
        what a draft trained on that stream reads (the MLA DSpark draft); a
        draft trained on the attn-residual mixture over the bank (the DSpark GQA
        draft) reads ``aggregate_hidden_state`` instead. forward()
        deliberately does not: it hands the FFN output back unapplied so the
        NEXT layer's attn_res kernel can fold it into its on-load, and an MoE
        layer defers its routed and shared outputs separately so that same fold
        absorbs their sum too. So add the pendings back here. Each is None on
        the layers that already folded it in.

        This lives on the layer rather than in the drafter because it is a
        property of THIS layer's return protocol -- it has to change in lockstep
        with forward().
        """
        prefix_sum, *pendings, _block_residual = output
        if prefix_sum is None:
            return None
        for pending in pendings:
            if pending is not None:
                prefix_sum = prefix_sum + pending
        return prefix_sum

    def check_aggregate_source(self, next_layer: "KimiDecoderLayer") -> None:
        """Refuse a ``next_layer`` that cannot score ``aggregate_hidden_state``,
        and fold its score weight now, outside the traced forward the
        aggregate runs in."""
        own, res = self.self_attention_attn_res, next_layer.self_attention_attn_res
        for layer, site in ((self, own), (next_layer, res)):
            if not site.enabled or not site.block_size:
                raise ValueError(
                    f"aggregate of target layer {self.layer_idx}: target layer "
                    f"{layer.layer_idx} has no enabled attn-residual"
                )
        if res.score_weight is None:
            res.process_weights_after_loading()
        if res.score_weight is None:
            raise RuntimeError(
                f"aggregate of target layer {self.layer_idx}: target layer "
                f"{next_layer.layer_idx}'s attn-residual has no score weight"
            )

    def aggregate_hidden_state(
        self, output: tuple, next_layer: "KimiDecoderLayer"
    ) -> torch.Tensor | None:
        """The attn-residual mixture ``next_layer`` forms over ``forward``'s
        return, un-normed.

        This is ``next_layer.self_attention_attn_res`` without its out_norm:
        the same bank, the same prefix and pendings folded on-load, the same
        score weight. ``check_aggregate_source`` must have accepted
        ``next_layer`` first.

        The bank holds one snapshot per block closed at or below this
        layer. Only those are read: a caller may hand a fixed-size bank whose
        later slots are not yet written this step.
        """
        prefix_sum, pending_add, pending_add2, block_residual = output
        if prefix_sum is None:
            return None
        res = next_layer.self_attention_attn_res
        if block_residual is None:
            raise RuntimeError("aggregate expected a bank")
        from atom.model_ops.kimi_k3 import apply_attn_res

        mixed, _ = apply_attn_res(
            prefix_sum,
            res.window(block_residual),
            res.score_weight,
            res.eps,
            pending_add,
            None,
            res.out_eps,
            pending_add2,
        )
        return mixed


# Per phase: a prefill recording splits the MLA and KDA layers around their
# regions, a decode one (TR_HYBRID) runs each as one region, and a decode
# bucket is recorded first at the shapes a prefill bucket of its rows has.
@token_graph(per_phase=True)
@support_torch_compile
class KimiLinearModel(nn.Module):
    def __init__(self, atom_config: Config, prefix: str = ""):
        super().__init__()
        config = _text_config(atom_config.hf_config)
        _normalize_kimi_config(config)
        self.config = config
        self.vocab_size = config.vocab_size

        if pp_holds_embedding(atom_config):
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size, config.hidden_size
            )
        else:
            self.embed_tokens = PPMissingLayer()

        # Shared second stream for dual-stream MoE (shared-expert GEMMs overlap the
        # routed path) and a DSA layer's top-k exchange (overlaps its q path).
        # Created once and threaded into every decoder layer; only created when
        # the model has shared experts or DSA layers.
        self.alt_stream = None
        if getattr(config, "num_shared_experts", 0) or getattr(
            config, "dsa_layer_indices", ()
        ):
            self.alt_stream = torch.cuda.Stream()
        _alt_stream = self.alt_stream

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix, layer_num=None: KimiDecoderLayer(
                atom_config,
                prefix=prefix,
                layer_num=layer_num or 0,
                alt_stream=_alt_stream,
            ),
            prefix=f"{prefix}.layers",
            layer_num_offset=0,
        )
        use_attn_residuals = getattr(config, "attn_res_block_size", None) is not None
        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps, prefix=f"{prefix}.norm"
            )
            if use_attn_residuals:
                self.output_attn_res_norm = RMSNorm(
                    config.hidden_size,
                    eps=config.rms_norm_eps,
                    prefix=f"{prefix}.output_attn_res_norm",
                )
                self.output_attn_res_proj = ReplicatedLinear(
                    config.hidden_size,
                    1,
                    bias=False,
                    quant_config=None,
                    prefix=f"{prefix}.output_attn_res_proj",
                )
            # self.norm folds into the kernel's store, so the mix it returns is
            # the model's final hidden state. Disabled, this is just self.norm
            # applied to the pending adds -- the old non-residual tail.
            self.output_attn_res = AttnRes(
                getattr(self, "output_attn_res_proj", None),
                getattr(self, "output_attn_res_norm", None),
                out_norm=self.norm,
                enabled=use_attn_residuals,
            )
        else:
            self.norm = PPMissingLayer()

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        hidden_states = torch.zeros(
            (batch_size, self.config.hidden_size), dtype=dtype, device=device
        )
        block_size = getattr(self.config, "attn_res_block_size", None)
        blocks = 0 if block_size is None else -(-self.start_layer // block_size)
        block_residual = hidden_states.new_zeros(
            batch_size, blocks, self.config.hidden_size
        )
        return IntermediateTensors(
            {"hidden_states": hidden_states, "block_residual": block_residual}
        )

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def block_bank(
        self, hidden_states: torch.Tensor, received_blocks: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        """Allocate writable capacity, restoring a preceding PP stage's prefix.

        ``received_blocks`` holds at least the ``ceil(start_layer /
        block_size)`` blocks the earlier stages closed, in its leading slots.
        The plain NCCL hop delivers exactly those (`block_bank_prefix`); the PP
        mailbox and an NCCL hop under ``ATOM_PP_TRIM_BANK``
        (`atom/distributed/pp_mailbox.py`) restore the full bank themselves,
        into a tensor of this step's own, which becomes the bank as is: this
        stage writes its blocks there, with no second copy."""
        block_size = getattr(self.config, "attn_res_block_size", None)
        if block_size is None:
            return None
        if self.start_layer > 0 and received_blocks is None:
            raise ValueError("received block prefix is missing for this PP stage")
        tokens, hidden = hidden_states.shape
        blocks = -(-self.config.num_hidden_layers // block_size)
        if received_blocks is None:
            return hidden_states.new_empty(tokens, blocks, hidden)
        written = -(-self.start_layer // block_size)
        if (
            received_blocks.dim() != 3
            or received_blocks.shape[0] != tokens
            or received_blocks.shape[2] != hidden
            or not written <= received_blocks.shape[1] <= blocks
        ):
            raise ValueError(
                "received block prefix does not match this PP stage: got "
                f"{tuple(received_blocks.shape)}, expected ({tokens}, {written}"
                f"..{blocks}, {hidden})"
            )
        if received_blocks.shape[1] == blocks:
            return received_blocks
        bank = hidden_states.new_empty(tokens, blocks, hidden)
        bank[:, :written].copy_(received_blocks[:, :written])
        return bank

    def block_bank_prefix(self, bank: torch.Tensor | None) -> torch.Tensor | None:
        """Only initialized slots cross PP; keep the wire tensor contiguous."""
        if bank is None:
            return None
        block_size = self.config.attn_res_block_size
        return bank[:, : -(-self.end_layer // block_size)].contiguous()

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            hidden_states = (
                inputs_embeds
                if inputs_embeds is not None
                else self.embed_tokens(input_ids)
            )
            block_residual = self.block_bank(hidden_states)
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            block_residual = self.block_bank(
                hidden_states, intermediate_tensors["block_residual"]
            )

        # Each layer hands its FFN output back unapplied (pending_add), and an MoE
        # layer hands its shared-expert output back separately (pending_add2); the
        # next layer's attn_res kernel folds both into its prefix on-load.
        pending_add = pending_add2 = None
        for layer in self.layers[self.start_layer : self.end_layer]:
            hidden_states, pending_add, pending_add2, block_residual = layer(
                positions,
                hidden_states,
                block_residual,
                pending_add=pending_add,
                pending_add2=pending_add2,
            )

        if not get_pp_group().is_last_rank:
            if pending_add is not None:
                hidden_states = hidden_states + pending_add
            if pending_add2 is not None:
                hidden_states = hidden_states + pending_add2
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                    "block_residual": self.block_bank_prefix(block_residual),
                }
            )
        hidden_states, _ = self.output_attn_res(
            hidden_states, block_residual, pending_add, pending_add2
        )
        return hidden_states

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=self.config.num_experts + (self.config.num_shared_experts or 0),
        )


class KimiLinearForCausalLM(nn.Module):
    packed_modules_mapping = _kda_packed_modules_mapping([])
    weights_mapping: ClassVar[dict[str, str]] = {
        "weight_packed": "weight",
    }

    def __init__(self, atom_config: Config, prefix: str = ""):
        super().__init__()
        config = _text_config(atom_config.hf_config)
        _normalize_kimi_config(config)
        self.config = config
        self.quant_config = atom_config.quant_config
        self.packed_modules_mapping = _kimi_packed_modules_mapping(config)
        self.model = KimiLinearModel(atom_config, prefix=maybe_prefix(prefix, "model"))
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                org_num_embeddings=config.vocab_size,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.get_input_embeddings(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.lm_head(hidden_states)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.model.get_expert_mapping()


class KimiK3ForCausalLM(nn.Module):
    skip_weight_prefixes: ClassVar[list[str]] = ["vision_tower.", "mm_projector."]
    quant_exclude_name_mapping: ClassVar[dict[str, str]] = {
        "language_model.model.": "language_model.model.",
        "language_model.lm_head": "language_model.lm_head",
    }
    packed_modules_mapping = KimiLinearForCausalLM.packed_modules_mapping
    weights_mapping = KimiLinearForCausalLM.weights_mapping

    def __init__(self, atom_config: Config, prefix: str = ""):
        super().__init__()
        root_config = atom_config.hf_config
        rebuilt_quant_config = False
        if (
            hasattr(root_config, "text_config")
            and root_config.text_config is not root_config
        ):
            _normalize_kimi_config(root_config.text_config)
            if (
                getattr(root_config, "quantization_config", None) is None
                and getattr(root_config.text_config, "quantization_config", None)
                is not None
            ):
                atom_config.quant_config = QuantizationConfig(
                    root_config.text_config,
                    atom_config.online_quant_config,
                )
                rebuilt_quant_config = True
        else:
            _normalize_kimi_config(root_config)
        self.config = _text_config(root_config)
        self.quant_config = atom_config.quant_config
        self.packed_modules_mapping = _kimi_packed_modules_mapping(self.config)
        if rebuilt_quant_config:
            self.quant_config.remap_layer_name(
                self.config,
                packed_modules_mapping=self.packed_modules_mapping,
                quant_exclude_name_mapping=self.quant_exclude_name_mapping,
            )
        self.language_model = KimiLinearForCausalLM(
            atom_config=atom_config,
            prefix=maybe_prefix(prefix, "language_model"),
        )
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.language_model.get_input_embeddings(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.language_model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        # The loader matches expert entries as substrings of full checkpoint
        # names, so keep these generic enough to match each layer's
        # `block_sparse_moe.experts.{id}.w*.weight` entries.
        return self.language_model.get_expert_mapping()


def _vision_config(atom_config: Config):
    vision_config = getattr(
        getattr(atom_config, "multimodal_config", None), "vision_config", None
    )
    if vision_config is None:
        raise ValueError(
            "Kimi-K3 needs the full HF config (with `vision_config`) to "
            "build its vision tower. Start the server with "
            "--trust-remote-code."
        )
    return vision_config


class KimiK3ForConditionalGeneration(KimiK3ForCausalLM):
    """Kimi-K3 with the MoonViT3d vision tower attached.

    Adds `vision_tower` / `mm_projector` next to the language stack, matching
    the checkpoint layout so no weight renaming is needed. Image embeddings are
    produced once per prefill by `ModelRunner.run_model` and scattered over the
    `<|media_pad|>` positions that the input processor expanded.
    """

    # Vision weights belong to this model, so nothing is skipped by default.
    # `__init__` re-adds the skips on pipeline ranks that hold no tower.
    skip_weight_prefixes: ClassVar[list[str]] = []
    vision_weight_prefixes: ClassVar[tuple[str, ...]] = (
        "vision_tower.",
        "mm_projector.",
    )

    @classmethod
    def encoder_only_modules(cls, atom_config: Config) -> dict[str, nn.Module]:
        """The vision modules alone, by attribute name, for ``--encoder-only``
        (``atom.model_engine.encoder_only``)."""
        from atom.models.kimi_k3_vl import build_vision_modules

        names = ("vision_tower", "mm_projector")
        return dict(zip(names, build_vision_modules(_vision_config(atom_config))))

    def __init__(self, atom_config: Config, prefix: str = ""):
        super().__init__(atom_config, prefix=prefix)

        vision_config = _vision_config(atom_config)

        # The tower only runs where the token embeddings are produced.
        self.has_vision_tower = get_pp_group().is_first_rank
        if not self.has_vision_tower:
            self.vision_tower = PPMissingLayer()
            self.mm_projector = PPMissingLayer()
            self.skip_weight_prefixes = list(self.vision_weight_prefixes)
            self.media_placeholder_token_id = None
            return

        from atom.models.kimi_k3_vl import build_vision_modules

        self.vision_tower, self.mm_projector = build_vision_modules(vision_config)
        self.media_placeholder_token_id = getattr(
            atom_config.multimodal_config, "media_placeholder_token_id", 163605
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.language_model.get_input_embeddings(input_ids)

    def get_vision_embeddings(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        if not self.has_vision_tower:
            raise RuntimeError(
                "Kimi-K3 image embeddings were requested on a pipeline rank "
                "that holds no vision tower; they belong on the first rank."
            )
        return self.mm_projector(self.vision_tower(pixel_values, grid_thw))

    def merge_multimodal_embeddings(
        self,
        input_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
        vision_embeds: torch.Tensor,
    ) -> torch.Tensor:
        mask = input_ids == self.media_placeholder_token_id
        num_placeholders = int(mask.sum())
        if num_placeholders != vision_embeds.shape[0]:
            raise ValueError(
                f"Kimi-K3 got {vision_embeds.shape[0]} image embeddings for "
                f"{num_placeholders} placeholder tokens. The prompt's "
                "`<|media_pad|>` runs must be expanded to (h//2)*(w//2) tokens "
                "per image, and an image prefill without embedding spans must "
                "not be chunked."
            )
        inputs_embeds[mask] = vision_embeds.to(inputs_embeds.dtype)
        return inputs_embeds

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        # Stay on the inputs_embeds path once vision embeddings exist; the
        # language model would otherwise re-embed input_ids and drop them.
        if inputs_embeds is None and get_pp_group().is_first_rank:
            inputs_embeds = self.embed_input_ids(input_ids)
        return self.language_model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )
