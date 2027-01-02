# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2025 ATOM Project Contributors

"""Inference-only MiniMax-M3 model support for ATOM."""

import itertools
import logging
import weakref
from typing import ClassVar

import torch
from aiter import ActivationType, QuantType, dtypes
from aiter.dist.communication_op import tensor_model_parallel_all_reduce
from aiter.dist.parallel_state import (
    get_pp_group,
    get_tensor_model_parallel_world_size,
)
from aiter.ops.triton.gluon.pa_decode_gluon import pa_decode_gluon_supports_arch
from aiter.rotary_embedding import get_rope
from torch import nn
from transformers import PretrainedConfig

from atom.config import Config, QuantizationConfig, get_current_atom_config
from atom.distributed.indexer_cp import indexer_cp_enabled
from atom.distributed.ulysses_sp import local_num_kv_heads
from atom.model_ops import module_dispatch_ops as _module_dispatch_ops  # noqa: F401
from atom.model_ops.attention_mha import (
    MiniMaxM3DenseAttentionImpl,
    SparseMHAPagedAttentionImpl,
)
from atom.model_ops.base_attention import (
    Attention,
    _flydsl_arch_supported,
    _flydsl_plan_max_batch,
)
from atom.model_ops.embed_head import ParallelLMHead, VocabParallelEmbedding
from atom.model_ops.fused_moe.sp_mega_moe import tp_mega_moe_selected
from atom.model_ops.layernorm import (
    GemmaRMSNorm,
    fused_allreduce_gemma_rms_norm,
    fused_allreduce_gemma_rms_norm_mxfp8_served,
    fused_allreduce_gemma_rms_norm_mxfp8_supported,
    fused_allreduce_gemma_rms_norm_quant,
)
from atom.model_ops.linear import (
    MergedColumnParallelLinear,
    MinimaxM3QKVParallelLinearWithIndexer,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    mxfp4_k_pad_align,
)
from atom.model_ops.minimax_m3 import tp1_prefill
from atom.model_ops.minimax_m3.sparse_attn import (
    SPARSE_BLOCK_SIZE,
    QkvChainCodes,
    qkv_chain_step,
)
from atom.model_ops.module_dispatch_ops import (
    tp_mega_moe_forward_op,
    tp_mega_next_norm_mxfp8_op,
    tp_mega_next_norm_op,
)
from atom.model_ops.moe import FusedMoE, Mxfp4MoEMethod
from atom.model_ops.swiglu_oai import (
    swiglu_oai_mxfp8_fusable,
    swiglu_oai_mxfp8_supported,
    swiglu_oai_split,
    swiglu_oai_split_mxfp8,
)
from atom.model_ops.utils import atom_parameter
from atom.models.minimax_m3 import sp_prefill
from atom.models.minimax_m3.config import every_attention_layer_sparse
from atom.models.minimax_m3.mono.dispatch import MonoDecode
from atom.models.utils import (
    IntermediateTensors,
    PPMissingLayer,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
    pp_holds_embedding,
)
from atom.quant_spec import effective_layer_quant
from atom.utils import envs
from atom.utils.custom_register import direct_register_custom_op
from atom.utils.decorators import support_torch_compile
from atom.utils.forward_context import get_forward_context
from atom.utils.region_graph import token_graph
from atom.utils.tbo import ubatching

logger = logging.getLogger("atom")


def _get_text_config(config: PretrainedConfig) -> PretrainedConfig:
    return config.text_config if hasattr(config, "text_config") else config


def _sparse_attention_layer_ids(config: PretrainedConfig) -> set[int]:
    cfg = getattr(config, "sparse_attention_config", None)
    if not cfg:
        return set()
    freq = cfg.get("sparse_attention_freq")
    if freq is None:
        return set()
    return {i for i, enabled in enumerate(freq) if enabled != 0}


def _sparse_attention_layer_ordinals(config: PretrainedConfig) -> dict[int, int]:
    return {
        layer_id: ordinal
        for ordinal, layer_id in enumerate(sorted(_sparse_attention_layer_ids(config)))
    }


def _validate_sparse_flydsl_config(
    atom_config: Config, config: PretrainedConfig
) -> None:
    """Reject gfx1250 M3 sparse PA configurations that cannot be served."""
    if not _sparse_attention_layer_ids(config) or pa_decode_gluon_supports_arch():
        return
    if not envs.ATOM_PA_FLYDSL:
        raise ValueError(
            "MiniMax-M3 sparse paged attention on this GPU requires "
            "ATOM_PA_FLYDSL=1 because there is no gluon fallback"
        )
    if not _flydsl_arch_supported():
        raise ValueError(
            "MiniMax-M3 sparse paged attention requires a GPU supported by "
            "aiter's FlyDSL paged decode because there is no gluon fallback"
        )
    local_kv_heads = local_num_kv_heads(int(config.num_key_value_heads))
    max_tokens = int(atom_config.max_num_batched_tokens)
    max_rows = max_tokens * local_kv_heads
    plan_limit = _flydsl_plan_max_batch()
    if max_rows > plan_limit:
        raise ValueError(
            "MiniMax-M3 sparse paged attention can schedule at most "
            f"{plan_limit} FlyDSL rows, but max_num_batched_tokens "
            f"({max_tokens}) * local num_kv_heads ({local_kv_heads}) "
            f"= {max_rows}; lower --max-num-batched-tokens to at most "
            f"{plan_limit // local_kv_heads}"
        )


def _should_skip_minimax_m3_index_topk(
    config: PretrainedConfig, layer_id: int
) -> tuple[bool, int]:
    sparse_ordinals = _sparse_attention_layer_ordinals(config)
    sparse_ordinal = sparse_ordinals.get(layer_id, -1)
    if sparse_ordinal < 0:
        return False, sparse_ordinal
    if not getattr(config, "use_index_cache", False):
        return False, sparse_ordinal

    index_topk_freq = int(getattr(config, "index_topk_freq", 1) or 1)
    index_topk_pattern = getattr(config, "index_topk_pattern", None)
    if index_topk_pattern is not None:
        if 0 <= sparse_ordinal < len(index_topk_pattern):
            return index_topk_pattern[sparse_ordinal] == "S", sparse_ordinal
        return False, sparse_ordinal

    if index_topk_freq <= 0:
        raise ValueError("index_topk_freq must be a positive integer")
    if index_topk_freq == 1:
        return False, sparse_ordinal

    # MiniMax-M3 schedules sharing by sparse-layer ordinal, not absolute layer id.
    offset = int(getattr(config, "index_skip_topk_offset", 0))
    return max(sparse_ordinal - offset, 0) % index_topk_freq != 0, sparse_ordinal


def _is_moe_layer(config: PretrainedConfig, layer_id: int) -> bool:
    moe_layer_freq = getattr(config, "moe_layer_freq", None)
    if moe_layer_freq is None:
        return True
    return moe_layer_freq[layer_id] != 0


def _register_tp_mega_block(block: nn.Module, prefix: str) -> None:
    """Registers ``block`` for `tp_mega_moe_forward_op`, as attention layers do."""
    block.layer_name = prefix
    context = get_current_atom_config().compilation_config.static_forward_context
    if prefix in context:
        raise ValueError(f"Duplicate layer name: {prefix}")
    context[prefix] = block


def _tp_mega_layer(config: PretrainedConfig, layer_id: int) -> bool:
    """Whether layer ``layer_id``'s MoE runs TP MegaMoE, whose output is
    already all-reduced: whatever reads it next skips its all-reduce."""
    return (
        tp_mega_moe_selected(get_current_atom_config())
        and layer_id >= 0
        and _is_moe_layer(config, layer_id)
        and get_tensor_model_parallel_world_size() > 1
    )


# AITER's MegaMoeTP applies SwiGLU-OAI with these fixed constants to the routed
# and the shared expert alike (`aiter/ops/flydsl/kernels/act.py`).
TP_MEGA_SWIGLU_ALPHA, TP_MEGA_SWIGLU_BETA = 1.702, 1.0


def _check_tp_mega_activation(config: PretrainedConfig) -> None:
    """Refuse TP MegaMoE for a SwiGLU alpha / beta its kernels do not apply:
    the shared MLP would honour the override and MegaMoE would not."""
    alpha = getattr(config, "swiglu_alpha", TP_MEGA_SWIGLU_ALPHA)
    beta = getattr(config, "swiglu_beta", TP_MEGA_SWIGLU_BETA)
    if (alpha, beta) != (TP_MEGA_SWIGLU_ALPHA, TP_MEGA_SWIGLU_BETA):
        raise ValueError(
            f"--moe-backend mega on pure TP applies SwiGLU alpha="
            f"{TP_MEGA_SWIGLU_ALPHA}, beta={TP_MEGA_SWIGLU_BETA}; this config sets "
            f"alpha={alpha}, beta={beta} (use --moe-backend standard)"
        )


# The row count probed at load for MegaMoeTP's decode-size chain (`post_load`).
TP_SMALL_PROBE_ROWS = 8
# The SwiGLU clamp that chain's kernels are built with (the checkpoint's).
TP_SMALL_SWIGLU_LIMIT = 7.0
# Its router's fixed shape: sigmoid scores, top-4 of 128 experts.
TP_SMALL_TOP_K, TP_SMALL_EXPERTS = 4, 128


def _tp_group_any(flag: bool) -> bool:
    """Whether any rank of the TP group passed a true ``flag`` (one collective
    on its CPU group; every rank must call it)."""
    from aiter.dist.parallel_state import get_tp_group

    from atom.distributed.group_agreement import group_max

    return bool(group_max(int(flag), get_tp_group().cpu_group))


def _mega_moe_tp():
    """aiter's `MegaMoeTP`, whose small-M entries serve the decode-size steps
    (`MiniMaxM3MoE.tp_small_rows`)."""
    from aiter.ops.flydsl.mega_moe_tp import MegaMoeTP

    return MegaMoeTP


def _rope_theta(config: PretrainedConfig) -> float:
    return getattr(config, "rope_theta", 1000000.0)


def _linear_consumes_per_token_fp8(linear: nn.Module) -> bool:
    quant_type = getattr(linear, "quant_type", None)
    quant_type_value = getattr(quant_type, "value", quant_type)
    return (
        quant_type_value == QuantType.per_Token.value
        and getattr(linear, "params_dtype", None) == dtypes.fp8
    )


_MXFP8_QUANT = ("per_1x32", torch.float8_e4m3fn)


def _fused_ar_rms_quant(linear: nn.Module, mxfp8: bool):
    """``fused_allreduce_gemma_rms_norm_quant``'s ``(quant_type, quant_dtype)``
    for ``linear``, or None for a bf16 input: per-token FP8 for a per-token FP8
    linear, else MXFP8 where ``mxfp8`` (decided at construction)."""
    if _linear_consumes_per_token_fp8(linear):
        return "per_token", None
    if mxfp8:
        return _MXFP8_QUANT
    return None


def _tp_small_norm_ok(layer: nn.Module) -> bool:
    """Whether ``layer``'s input norm can all-reduce a TP-partial MoE output
    per step (`MiniMaxM3MoE.tp_small_rows`): the bf16 add + norm and the one
    that also quantizes to MXFP8; not the per-token FP8 one."""
    quant = _fused_ar_rms_quant(layer.self_attn.qkv_proj, layer.input_ar_mxfp8)
    return quant is None or quant == _MXFP8_QUANT


def _fire_paired_tap(block: nn.Module, positions: torch.Tensor, residual) -> None:
    """The post-layer residual stream of the layer of TP MegaMoE ``block``,
    delivered by the norm paired with it (`MiniMaxM3MoE.tp_small_layers`) from
    that norm's residual out: the layer's all-reduced output plus its residual,
    on a decode-size step as on a MegaMoE one, so a tap neither all-reduces nor
    adds, and needs no MegaMoE step.

    Only to the layer's output hooks marked ``takes_summed_output`` (a DSpark
    tap, `install_aux_taps`; TorchSpec's hidden-state export), which read
    ``(sum, None)`` (`sp_prefill.GatheredLayerOutput`); a marked hook takes
    ``(module, inputs, output)``. On the layer's own
    output such a hook kept nothing (`MiniMaxM3DecoderLayer.aux_hidden_state`
    is None) or a value this call overwrites. Every other hook (the debug
    dump) runs once, on the layer's own output."""
    layer = block.tp_small_layers[0]
    hooks = [
        hook
        for hook in layer._forward_hooks.values()
        if getattr(hook, "takes_summed_output", False)
    ]
    if hooks:
        out = sp_prefill.GatheredLayerOutput((residual, None))
        for hook in hooks:
            hook(layer, (positions,), out)


def _minimax_m3_cos_sin_cache(
    rotary_emb: nn.Module,
    query: torch.Tensor,
) -> torch.Tensor:
    cache_name = "_minimax_m3_cos_sin_cache"
    cos_cache = rotary_emb.cos_cache.squeeze(-2).squeeze(-2)
    cached = getattr(rotary_emb, cache_name, None)
    expected_shape = (*cos_cache.shape[:-1], cos_cache.shape[-1] * 2)
    if (
        cached is not None
        and cached.dtype == query.dtype
        and cached.device == query.device
        and tuple(cached.shape) == expected_shape
    ):
        return cached

    sin_cache = rotary_emb.sin_cache.squeeze(-2).squeeze(-2)
    if cos_cache.dtype != query.dtype or cos_cache.device != query.device:
        cos_cache = cos_cache.to(device=query.device, dtype=query.dtype)
        sin_cache = sin_cache.to(device=query.device, dtype=query.dtype)
    cos_sin_cache = torch.cat([cos_cache, sin_cache], dim=-1).contiguous()

    if torch.compiler.is_compiling():
        return cos_sin_cache

    if cache_name in rotary_emb._buffers:
        rotary_emb._buffers[cache_name] = cos_sin_cache
    else:
        rotary_emb.register_buffer(cache_name, cos_sin_cache, persistent=False)
    return cos_sin_cache


def make_minimax_m3_expert_params_mapping(
    num_experts: int,
) -> list[tuple[str, str, int, str]]:
    """Return loader mapping for MiniMax-M3 split expert checkpoint weights."""
    mapping: list[tuple[str, str, int, str]] = []
    for expert_id in range(num_experts):
        for shard_id, weight_names in (
            ("w1", ("w1", "gate_proj")),
            ("w2", ("w2", "down_proj")),
            ("w3", ("w3", "up_proj")),
        ):
            # weight_scale_2 can be easily replaced using the mapping provided here.
            if shard_id in ("w1", "w3"):
                param_prefix = "experts.w13_"
                scale_param = "experts.w13_weight_scale"
            else:
                param_prefix = "experts.w2_"
                scale_param = "experts.w2_weight_scale"
            for weight_name in weight_names:
                for scale_name in ("scale", "weight_scale"):
                    mapping.append(
                        (
                            scale_param,
                            f"experts.{expert_id}.{weight_name}.{scale_name}",
                            expert_id,
                            shard_id,
                        )
                    )
                mapping.append(
                    (
                        param_prefix,
                        f"experts.{expert_id}.{weight_name}.",
                        expert_id,
                        shard_id,
                    )
                )
    return mapping


class MiniMaxM3MLP(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        intermediate_size: int,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
        hidden_act: str | None = None,
    ) -> None:
        super().__init__()
        # An MXFP4 down_proj cannot take an unaligned K (its per-rank
        # intermediate); the pair pads it together. See mxfp4_k_pad_align.
        intermediate_pad = mxfp4_k_pad_align(quant_config, f"{prefix}.down_proj")
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
            output_pad_align=intermediate_pad,
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.down_proj",
            input_pad_align=intermediate_pad,
        )
        hidden_act = hidden_act or config.hidden_act
        if hidden_act != "swigluoai":
            raise ValueError(
                f"Unsupported MiniMax-M3 activation {hidden_act!r}; "
                "expected 'swigluoai'."
            )
        self.swiglu_alpha = getattr(config, "swiglu_alpha", 1.702)
        self.swiglu_beta = getattr(config, "swiglu_beta", 1.0)
        self.swiglu_limit = getattr(config, "swiglu_limit", 7.0)
        # Resolved once here: the arch probe stays out of the graph, and
        # LinearBase.__init__ fixes every down_proj attribute the gate reads.
        self.fuse_swiglu_mxfp8 = swiglu_oai_mxfp8_fusable(self.down_proj)

    # `tp1_prefill.mlp_forward` mirrors this on TP1 layers: change both.
    def forward(
        self, x: torch.Tensor, x_scale: torch.Tensor | None = None
    ) -> torch.Tensor:
        gate_up = self.gate_up_proj(x, x_scale=x_scale)
        if self.fuse_swiglu_mxfp8 and swiglu_oai_mxfp8_supported(gate_up):
            activated, activated_scale = swiglu_oai_split_mxfp8(
                gate_up,
                alpha=self.swiglu_alpha,
                beta=self.swiglu_beta,
                limit=self.swiglu_limit,
            )
            return self.down_proj(activated, x_scale=activated_scale)
        x = swiglu_oai_split(
            gate_up,
            alpha=self.swiglu_alpha,
            beta=self.swiglu_beta,
            limit=self.swiglu_limit,
        )
        return self.down_proj(x)


def _register_ep_combine_tail() -> None:
    """EP (aiter MegaMoE fused-scatter combine): the combine barrier + reduce +
    the routed scale + the shared add in one launch
    (mono/gfx1250/ep_combine_tail)."""
    from atom.models.minimax_m3.mono.gfx1250.ep_combine_tail import (
        register_ep_combine_tail,
    )

    register_ep_combine_tail()


class MiniMaxM3MoE(nn.Module):
    """MiniMax-M3 routed MoE for MXFP4 checkpoints."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        params_dtype: torch.dtype | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        if tp_size > config.num_local_experts:
            raise ValueError(
                f"Tensor parallel size {tp_size} is greater than "
                f"the number of experts {config.num_local_experts}."
            )

        if getattr(config, "use_routing_bias", False):
            self.e_score_correction_bias = atom_parameter(
                torch.empty(config.num_local_experts, dtype=torch.float32)
            )
        else:
            self.register_parameter("e_score_correction_bias", None)

        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.num_local_experts,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.gate",
        )
        # The checkpoint stores router weights as fp32, but routing tolerates bf16
        # logits. Let the weight loader cast once instead of casting every forward.

        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)
        self.experts = FusedMoE(
            num_experts=config.num_local_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            params_dtype=params_dtype,
            reduce_results=False,
            renormalize=True,
            activation=ActivationType.Swiglu,
            scoring_func=getattr(config, "scoring_func", "sigmoid"),
            e_score_correction_bias=self.e_score_correction_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            config=config,
            shared_expert_prefix=f"{prefix}.shared_experts",
            swiglu_limit=getattr(config, "swiglu_limit", 7.0),
        )
        if hasattr(self.experts.quant_method, "intermediate_pad"):
            # MiniMax-M3 pads expert weights at load time; computing the full
            # padded intermediate avoids backend pad-skip precision issues.
            self.experts.quant_method.intermediate_pad = 0
        # Under moe_backend=mega: combine in bf16.
        self.experts.mega_combine_wire = "bf16"
        self.fuse_shared_experts = (
            getattr(self.experts, "num_fused_shared_experts", 0) > 0
        )
        # Whether routing already folded routed_scaling_factor; `combine` then
        # skips it. Read from where the layer decided it for its routing.
        self.routing_folds_routed_scale = self.experts.routing_folds_routed_scale
        # TP MegaMoE: the shared expert in AITER's layout, and the backend
        # `initialize_sp_mega_moe` attaches.
        self.tp_mega = _tp_mega_layer(config, layer_id)
        self.tp_mega_shared: dict[str, torch.Tensor] | None = None
        self.tp_mega_backend = None
        # TP MegaMoE's decode-size steps (`tp_small_rows`) run aiter's chain of
        # ordinary launches (`MegaMoeTP.forward_small`), TP-partial: its
        # operands (`MegaMoeTP.small_weights`; None: the kernel on every step)
        # and (this block's layer, the next one or None before the final norm,
        # the norm that all-reduces this block's output) -- a tuple, so none
        # registers as a submodule -- wired by the model where that norm can.
        self.tp_small: dict[str, torch.Tensor] | None = None
        self.tp_small_layers: tuple[nn.Module, nn.Module | None, nn.Module] | None = (
            None
        )
        if self.tp_mega:
            if self.fuse_shared_experts or not getattr(config, "n_shared_experts", 0):
                raise ValueError(
                    "--moe-backend mega on pure TP needs MiniMax-M3's MXFP8 shared "
                    "expert kept apart (unset ATOM_FUSE_MXFP8_SHARED_INTO_MXFP4)"
                )
            _check_tp_mega_activation(config)
            _register_tp_mega_block(self, prefix)

        self.shared_experts: MiniMaxM3MLP | None = None
        if getattr(config, "n_shared_experts", 0) and not self.fuse_shared_experts:
            self.shared_experts = MiniMaxM3MLP(
                config=config,
                intermediate_size=config.intermediate_size * config.n_shared_experts,
                quant_config=quant_config,
                reduce_results=False,
                prefix=f"{prefix}.shared_experts",
            )
        # Whether the routed experts' last launch also does what `combine` does
        # (`post_load`).
        self.reduce_adds_shared = False
        # ATOM_MINIMAX_M3_EP_TAIL_NORM: set by the model when the next layer's input
        # norm can take this layer's EP combine tail (`_defer_ep_tail_now`), and the
        # fewest rows it defers at (None: the kernel module's TAIL_NORM_MIN_ROWS)
        self._ep_tail_next = False
        # ... and the pair itself (weak: the model owns the layers), and the name
        # `minimax_m3_moe_ep_tail` finds this block under (`_bind_ep_tail_norm`)
        self._ep_tail_owner = None
        self._ep_tail_nxt = None
        self._ep_tail_name: str | None = None
        self._ep_tail_min_rows: int | None = None

    def process_weights_after_loading(self) -> None:
        """TP MegaMoE's copy of the shared expert. The loader processes a
        parent before its children, so the MLP still holds checkpoint bytes."""
        if not self.tp_mega:
            return
        from atom.model_ops.fused_moe.sp_mega_moe import tp_shared_expert_weights

        gate_up, down = self.shared_experts.gate_up_proj, self.shared_experts.down_proj
        shared = tp_shared_expert_weights(
            gate_up.weight.data,
            gate_up.weight_scale.data,
            down.weight.data,
            down.weight_scale.data,
        )
        # Buffers, so `named_buffers()` (weight manifest, IPC transfer) sees them.
        for kwarg, tensor in shared.items():
            self.register_buffer(f"tp_mega_{kwarg}", tensor, persistent=False)
        self.tp_mega_shared = shared
        self.tp_small = self._tp_small_weights(gate_up, down)

    def _tp_small_weights(self, gate_up, down) -> dict[str, torch.Tensor] | None:
        """`MegaMoeTP.small_weights` of this block: what its decode-size chain
        keeps of the shared expert and the router. None: switched off, an
        unpaired block, or a GPU without the chain."""
        bias = getattr(self, "e_score_correction_bias", None)
        if (
            not envs.ATOM_M3_TP_SMALL_MOE
            or bias is None
            or self.tp_small_layers is None
            # (an overridden clamp, top-k or expert count: only the MegaMoE
            # kernel takes them)
            or self.experts.swiglu_limit != TP_SMALL_SWIGLU_LIMIT
            or self.experts.top_k != TP_SMALL_TOP_K
            or self.experts.global_num_experts != TP_SMALL_EXPERTS
            or self.experts.scoring_func != "sigmoid"
        ):
            return None
        small = _mega_moe_tp().small_weights(
            gate_up.weight.data,
            gate_up.weight_scale.data,
            down.weight.data,
            down.weight_scale.data,
            self.gate.weight.detach(),
            bias.detach(),
        )
        for name, tensor in (small or {}).items():
            self.register_buffer(f"tp_small_{name}", tensor, persistent=False)
        return small

    def _check_tp_mega_ready(self) -> None:
        if self.tp_mega_shared is None or self.tp_mega_backend is None:
            raise RuntimeError(
                f"{self.layer_name}: TP MegaMoE ran before its setup "
                "(process_weights_after_loading, initialize_sp_mega_moe)"
            )

    def tp_mega_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The block's all-reduced output; behind `tp_mega_moe_forward_op`."""
        self._check_tp_mega_ready()
        if self.tp_small_rows(hidden_states.shape[0]):
            return self._tp_small_forward(hidden_states)
        router_logits = self.gate(hidden_states)
        return self.tp_mega_backend.forward(
            self.experts, hidden_states, router_logits, self.tp_mega_shared
        )

    def tp_small_rows(self, rows: int) -> bool:
        """Whether a ``rows``-row step runs `MegaMoeTP.forward_small` instead
        of the MegaMoE kernel, its output then TP-partial: a row count aiter
        serves that way (`MegaMoeTP.small_ok`), outside TBO (the two
        micro-batches would share the chain's buffers). A pure function of the
        step, so `tp_mega_forward` and `tp_mega_next_norm` agree without any
        state. (A DSpark tap on this layer reads the next norm's residual,
        all-reduced either way: `MiniMaxM3DecoderLayer.aux_hidden_state`.)

        Unsupported: a forward pre-hook on the paired next layer, which would
        read this block's TP-partial output on a step taken here. No M3
        producer registers one: M3's DSpark taps layer outputs (only
        DeepSeek-V4.1's taps layer inputs)."""
        if self.tp_small is None:
            return False
        return _mega_moe_tp().small_ok(rows) and not ubatching.tbo_active()

    def _tp_small_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The block's TP-partial output of a decode-size step. A graph
        bucket's pad rows are masked inside the launches (``num_valid_rows``)."""
        from atom.utils.forward_context import pass_scheduled_tokens_gpu

        experts = self.experts
        return _mega_moe_tp().forward_small(
            hidden_states,
            experts.w13_weight,
            experts.w13_weight_scale,
            experts.w2_weight,
            experts.w2_weight_scale,
            self.tp_small,
            float(self.routed_scaling_factor),
            num_valid_rows=pass_scheduled_tokens_gpu(hidden_states.shape[0]),
        )

    def post_load(self) -> None:
        """Once every weight is final (`run_post_load_hooks`): keep the
        decode-size chain only where it is still wanted and aiter takes this
        block's weights (one eager step, outside any graph capture); else
        MegaMoE on every step. And ask whether the routed experts take the
        scale and the shared expert's output, now that their transport is
        bound (a TP MegaMoE block has kernels of its own)."""
        self.reduce_adds_shared = (
            not self.tp_mega
            and self.shared_experts is not None
            and self.experts.reduce_adds_shared()
        )
        if (
            self.reduce_adds_shared
            and getattr(self.experts, "use_ep", False)
            and envs.ATOM_MINIMAX_M3_EP_COMBINE_TAIL
        ):
            # register_combine_tail keeps the last launcher: every layer may call it
            _register_ep_combine_tail()
        # (Decided afresh on every load: a weight-cache hit restores the
        # exporting process's buffers. And the pairing was made at
        # construction: an online quant recipe (ptpc FP8) can turn the next
        # layer's input norm into the quantizing one, which reads this block's
        # output as all-reduced.)
        paired = envs.ATOM_M3_TP_SMALL_MOE and self.tp_small_layers is not None
        nxt = self.tp_small_layers[1] if paired else None
        why = None
        if not paired:
            why = "switched off"
        elif self.tp_small is None:
            why = "no chain weights on this rank"
        elif nxt is not None and not _tp_small_norm_ok(nxt):
            why = "the next layer's input norm quantizes per token"
        else:
            gate = self.gate.weight
            hidden = torch.zeros(
                (TP_SMALL_PROBE_ROWS, gate.shape[1]),
                dtype=torch.bfloat16,
                device=gate.device,
            )
            try:
                self._tp_small_forward(hidden)
            except (
                ValueError,
                RuntimeError,
            ) as error:  # refused operands, a kernel build
                why = f"{type(error).__name__}: {error}"
        # One verdict for the TP group (every rank of a paired block asks, in
        # the same order): a rank that dropped the chain alone would enter the
        # MegaMoE collective while its peers run the chain and the next norm's
        # all-reduce.
        if paired and _tp_group_any(why is not None) and why is None:
            why = "another TP rank does not serve them"
        if why is not None and self.tp_small is not None:
            for name in self.tp_small:
                delattr(self, f"tp_small_{name}")
            self.tp_small = None
            logger.warning(
                "%s: decode-size steps stay on MegaMoE (%s)", self.layer_name, why
            )

    def tp_mega_next_norm(
        self, hidden_states: torch.Tensor, residual: torch.Tensor, mxfp8: bool = False
    ) -> tuple[torch.Tensor, ...]:
        """The next layer's input add + norm of this block's output (or the final
        norm's, after the last layer; behind the
        custom ops `tp_mega_next_norm` / `tp_mega_next_norm_mxfp8`): with the
        all-reduce fused in on a step `tp_small_rows` left TP-partial, without
        it on a MegaMoE step. ``mxfp8``: the norm that also quantizes to MXFP8
        -> (codes, scales, residual)."""
        norm = self.tp_small_layers[2]
        reduced = not self.tp_small_rows(hidden_states.shape[0])
        if mxfp8:
            return fused_allreduce_gemma_rms_norm_quant(
                hidden_states, residual, norm, *_MXFP8_QUANT, reduced=reduced
            )
        return fused_allreduce_gemma_rms_norm(
            hidden_states, residual, norm, reduced=reduced
        )

    # `sp_prefill` mirrors `_forward` on the FlyDSL chain path (`_route`,
    # `_moe_chain`: router, experts, shared expert, `combine`), and
    # `tp1_prefill.moe_ffn` on TP1 layers: change all three. (Neither runs on
    # gfx1250, where alone `reduce_adds_shared` can hold.)
    def sp_mega_forward(
        self, hidden_states: torch.Tensor, real_rows: int
    ) -> torch.Tensor:
        """SP prefill: this rank's rows -> their reduced output; rows from
        ``real_rows`` on are pad."""
        self._check_tp_mega_ready()
        router_logits = self.gate(hidden_states)
        return self.tp_mega_backend.sp.forward(
            self.experts,
            hidden_states,
            router_logits,
            self.tp_mega_shared,
            real_rows,
        )

    def _forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        router_logits = self.gate(hidden_states)

        if self.reduce_adds_shared:
            if self._ep_tail_next:
                # decided per call, inside an op (ATOM_MINIMAX_M3_EP_TAIL_NORM)
                return minimax_m3_moe_ep_tail_op(
                    hidden_states,
                    router_logits,
                    self.shared_experts(hidden_states),
                    float(self.routed_scaling_factor),
                    self._ep_tail_name,
                )
            return self.experts.forward_add_shared(
                hidden_states,
                router_logits,
                self.shared_experts(hidden_states),
                self.routed_scaling_factor,
            )
        routed_output = self.experts(
            hidden_states=hidden_states,
            router_logits=router_logits,
        )
        shared_output = None
        if self.shared_experts is not None:
            shared_output = self.shared_experts(hidden_states)
        return self.combine(routed_output, shared_output)

    def combine(
        self, routed_output: torch.Tensor, shared_output: torch.Tensor | None
    ) -> torch.Tensor:
        """The routed experts' output scaled, plus the shared expert's, in place on
        ``routed_output`` (SP prefill's FlyDSL chain output too)."""
        if not self.routing_folds_routed_scale and self.routed_scaling_factor != 1.0:
            routed_output.mul_(self.routed_scaling_factor)
        if shared_output is not None:
            routed_output.add_(shared_output)
        return routed_output

    def _defer_ep_tail_now(self, hidden_states: torch.Tensor) -> bool:
        """Whether this call's EP combine tail may run in the next layer's input norm
        (ATOM_MINIMAX_M3_EP_TAIL_NORM): that norm is the output's only reader -- a
        decode-sized call of TAIL_NORM_MIN_ROWS to TAIL_NORM_MAX_ROWS rows (fewer ran
        faster as the plain tail + norm on DP4 / EP4; ATOM_MINIMAX_M3_EP_TAIL_NORM_MIN_ROWS
        moves the lower bound), a next layer that takes it, no hook on this layer (a DSpark tap reads
        the layer's output) or on the next one, no global module hook."""
        if not getattr(self, "_ep_tail_next", False):
            return False
        from torch.nn.modules import module as _nn_module

        from atom.models.minimax_m3.mono.gfx1250.ep_combine_tail import (
            TAIL_NORM_MAX_ROWS,
            TAIL_NORM_MIN_ROWS,
        )

        min_rows = getattr(self, "_ep_tail_min_rows", None) or TAIL_NORM_MIN_ROWS
        if not min_rows <= hidden_states.shape[0] <= TAIL_NORM_MAX_ROWS:
            return False
        if _nn_module._global_forward_hooks or _nn_module._global_forward_pre_hooks:
            return False
        owner = self._ep_tail_owner() if self._ep_tail_owner is not None else None
        if owner is None or owner._forward_hooks:
            return False
        nxt = self._ep_tail_nxt() if self._ep_tail_nxt is not None else None
        return (
            nxt is not None
            and getattr(nxt, "_ep_tail_norm", False)
            and not nxt._forward_pre_hooks
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        hidden_states = hidden_states.view(-1, orig_shape[-1])
        if self.tp_mega:
            output = tp_mega_moe_forward_op(hidden_states, self.layer_name)
        else:
            output = self._forward(hidden_states)
        return output.view(orig_shape)


def _enable_tbo() -> bool:
    """Whether this engine runs two-batch overlap (fixed at construction)."""
    return bool(getattr(get_current_atom_config(), "enable_tbo", False))


def _attn_qout_kernel_served() -> bool:
    """`attn_qout.kernel_served` (imported here: the module needs aiter)."""
    from atom.model_ops.minimax_m3 import attn_qout

    return attn_qout.kernel_served()


def _uses_tr_hybrid_graph() -> bool:
    """True when the running config records TR_HYBRID token graphs (absent config or mode: False)."""
    try:
        mode = get_current_atom_config().compilation_config.cudagraph_mode
    except (AssertionError, AttributeError):
        return False
    return bool(mode) and mode.uses_tr_hybrid()


class MiniMaxM3Attention(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        cache_config: str = "bf16",
        index_cache_config: str = "auto",
    ) -> None:
        super().__init__()
        self.layer_num = layer_id
        self.hidden_size = config.hidden_size
        self.tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = config.num_attention_heads
        self.num_heads = self.total_num_heads // self.tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        self.num_kv_heads = max(1, self.total_num_kv_heads // self.tp_size)
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            reduce_results=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        rotary_dim = int(self.head_dim * getattr(config, "partial_rotary_factor", 1.0))
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=rotary_dim,
            max_position=config.max_position_embeddings,
            base=_rope_theta(config),
            rope_scaling=getattr(config, "rope_scaling", None),
        )
        _minimax_m3_cos_sin_cache(self.rotary_emb, self.q_norm.weight)
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
            kv_cache_dtype=cache_config,
            layer_num=layer_id,
            use_mla=False,
            rotary_emb=self.rotary_emb,
            q_norm=self.q_norm,
            k_norm=self.k_norm,
            prefix=f"{prefix}.attn",
            per_token_fp8_out=effective_layer_quant(quant_config, f"{prefix}.o_proj")
            == (QuantType.per_Token, dtypes.fp8),
            impl_cls=MiniMaxM3DenseAttentionImpl,
        )

    def attend(self, positions: torch.Tensor, qkv: torch.Tensor):
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        return self.attn(q, k, v, positions=positions, qkv=qkv)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states, x_scale=hidden_states_scale)
        attn_output = self.attend(positions, qkv)
        if isinstance(attn_output, tuple):
            return self.o_proj(*attn_output)
        return self.o_proj(attn_output)


class MiniMaxM3SparseAttention(nn.Module):
    """Native ATOM MiniMax-M3 lightning-indexer sparse attention."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        cache_config: str = "bf16",
        index_cache_config: str = "auto",
    ) -> None:
        super().__init__()
        self.is_indexed_sparse_attention = True
        self.hidden_size = config.hidden_size
        self.layer_num = layer_id
        self.layer_name = f"{prefix}.attn"
        self.tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = config.num_attention_heads
        if self.total_num_heads % self.tp_size != 0:
            raise ValueError("num_attention_heads must be divisible by TP size.")
        self.num_heads = self.total_num_heads // self.tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_kv_heads >= self.tp_size:
            if self.total_num_kv_heads % self.tp_size != 0:
                raise ValueError("num_key_value_heads must divide TP size.")
        elif self.tp_size % self.total_num_kv_heads != 0:
            raise ValueError("TP size must divide num_key_value_heads replication.")
        self.num_kv_heads = max(1, self.total_num_kv_heads // self.tp_size)
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.kv_cache_dtype = cache_config

        sparse_cfg = config.sparse_attention_config
        sparse_block_size = sparse_cfg["sparse_block_size"]
        if sparse_block_size != SPARSE_BLOCK_SIZE:
            raise ValueError(
                "MiniMax-M3 native sparse attention requires sparse_block_size "
                f"{SPARSE_BLOCK_SIZE}, got {sparse_block_size}."
            )
        self.total_idx_heads = sparse_cfg["sparse_num_index_heads"]
        # Indexer-only CP projects EVERY index head on every rank and shards the
        # context instead, so the width is the full head count rather than this
        # rank's kv-head share. `index_q_size` and the fused-qkv split in
        # `forward` are both derived from this, so they follow with no edit --
        # and they must: `aiter.fused_qknorm_idxrqknorm` finds index_q by offset
        # inside `qkv`, so the wide tensor has to reach it intact.
        #
        # This is an __init__-time value, not a traced branch: `forward` closes
        # over the resulting int exactly as it already does for TP2 vs TP4.
        self.num_idx_heads = (
            self.total_idx_heads if indexer_cp_enabled() else self.num_kv_heads
        )
        self.idx_head_dim = sparse_cfg["sparse_index_dim"]
        self.index_q_size = self.num_idx_heads * self.idx_head_dim
        self.topk_blocks = sparse_cfg["sparse_topk_blocks"]
        self.init_blocks = sparse_cfg.get("sparse_init_block", 0)
        self.local_blocks = sparse_cfg.get("sparse_local_block", 0)
        self.skip_index_topk, self.sparse_layer_ordinal = (
            _should_skip_minimax_m3_index_topk(config, layer_id)
        )
        score_type = sparse_cfg.get("sparse_score_type", "max")
        if score_type != "max":
            raise ValueError(
                "MiniMax-M3 native sparse attention only supports "
                f"sparse_score_type='max', got {score_type!r}."
            )

        self.qkv_proj = MinimaxM3QKVParallelLinearWithIndexer(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            self.total_idx_heads,
            self.idx_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            reduce_results=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        rotary_dim = int(self.head_dim * getattr(config, "partial_rotary_factor", 1.0))
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=rotary_dim,
            max_position=config.max_position_embeddings,
            base=_rope_theta(config),
            rope_scaling=getattr(config, "rope_scaling", None),
        )
        _minimax_m3_cos_sin_cache(self.rotary_emb, self.q_norm.weight)
        self.index_q_norm = GemmaRMSNorm(self.idx_head_dim, eps=config.rms_norm_eps)
        self.index_k_norm = GemmaRMSNorm(self.idx_head_dim, eps=config.rms_norm_eps)
        self.index_rotary_emb = self.rotary_emb

        # First-class atom attention: plug in the MiniMax-M3 sparse impl, which
        # owns all sparse/fp8/gluon behavior (fused qk/index norm+rope+SHUFFLE KV
        # insert in rope_cache; index top-k -> page-16 sparse block table -> gluon
        # PA in dispatch_backend). The standard AiterAttentionMetadataBuilder binds
        # the page-16 SHUFFLE KV cache + scales (KVCacheTensor) and the page-128
        # index cache (onto the impl). All indexer state lives on the impl.
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
            kv_cache_dtype=cache_config,
            layer_num=layer_id,
            use_mla=False,
            rotary_emb=self.rotary_emb,
            q_norm=self.q_norm,
            k_norm=self.k_norm,
            prefix=f"{prefix}.attn",
            impl_cls=SparseMHAPagedAttentionImpl,
            # --- MiniMax-M3 sparse-attention indexer kwargs (impl-local) ---
            index_q_norm=self.index_q_norm,
            index_k_norm=self.index_k_norm,
            index_rotary_emb=self.index_rotary_emb,
            index_head_dim=self.idx_head_dim,
            topk=self.topk_blocks,
            init_blocks=self.init_blocks,
            local_blocks=self.local_blocks,
            skip_index_topk=self.skip_index_topk,
            sparse_layer_ordinal=self.sparse_layer_ordinal,
            index_cache_dtype=index_cache_config,
            per_token_fp8_out=effective_layer_quant(quant_config, f"{prefix}.o_proj")
            == (QuantType.per_Token, dtypes.fp8),
        )
        # QKV front chain (`minimax_m3/qkv_chain.py`): decode steps run this layer's qkv
        # projection + norm / RoPE / NVFP4 inserts as aiter's fused chain. Set up after
        # load (`post_load`); `qkv_chain` stays False wherever that never runs.
        self.qkv_chain = False
        # Attention -> o_proj MXFP8 hand-off (`_attn_qout`), decided in `post_load`:
        # outside the traced forward, whose aiter probes would break the graph.
        self.attn_qout = False
        # The qkv projection `forward` calls, bound per layer: the qkv linear (main's
        # call, nothing added per step), or `qkv_front` where `post_load` enables the
        # chain. A plain attribute (a bound method), not a submodule: no second name
        # for the weights, and no nn.Module.__getattr__ lookup per call.
        self.project_qkv = self.qkv_proj.__call__
        self.qkv_chain_scale: torch.Tensor | None = None
        self.qkv_width = (
            self.q_size + 2 * self.kv_size + self.index_q_size + self.idx_head_dim
        )
        self.qkv_front_name = prefix
        # NVFP4 caches exist on gfx950 only (`config.py`), the arch the chain serves.
        self.qkv_chain_eligible = False
        if cache_config == "nvfp4":
            from atom.model_ops.minimax_m3 import qkv_chain

            self.qkv_chain_eligible = qkv_chain.layer_ok(
                self.num_heads,
                self.num_kv_heads,
                self.num_idx_heads,
                rotary_dim,
                cache_config,
                index_cache_config,
                self.skip_index_topk,
                effective_layer_quant(quant_config, f"{prefix}.o_proj")
                == (QuantType.per_Token, dtypes.fp8),
            ) and qkv_chain.linear_ok(self.qkv_proj)

    def post_load(self) -> None:
        """Once every weight is final, on either load path (`run_post_load_hooks`):
        the chain's weight scale and its warm-up (outside any graph capture).
        Decided afresh on every load: a weight-cache hit restores the exporting
        process's `qkv_chain` / `project_qkv`, which this layer may not be eligible
        for."""
        self._attn_qout()
        self.qkv_chain = False
        self.project_qkv = self.qkv_proj.__call__
        if not self.qkv_chain_eligible:
            return
        from atom.model_ops.minimax_m3 import qkv_chain

        weight = self.qkv_proj.weight
        if not getattr(weight, "is_shuffled", False):
            # the chain's GEMM reads the (16, 16)-preshuffled weight only
            logger.warning(
                "%s: the M3 QKV chain needs a preshuffled MXFP8 qkv weight "
                "(ATOM_GROUP32_WEIGHT_PRESHUFFLE); chain off for this layer",
                self.qkv_front_name,
            )
            return
        self.qkv_chain_scale = qkv_chain.chain_weight_scale(
            self.qkv_proj.weight_scale.data
        )
        qkv_chain.warm(weight, self.qkv_chain_scale)
        # bound once here: no import on the per-layer path (the module imports
        # FlyDSL, which a deployment without an NVFP4 cache must not need)
        self._takes_chain = qkv_chain.takes_chain
        self._quant_activation = qkv_chain.quant_activation
        # the linear as a plain attribute too: a step that does not take the chain
        # skips nn.Module.__getattr__ (a submodule lookup) on its way to it
        self._qkv_linear = self.qkv_proj.__call__
        self.qkv_chain = True
        self.project_qkv = self.qkv_front

    def release_weight_memory(self) -> None:
        """Rollout sleep that discards the weights (`MemoryManagerMixin`): drop the
        chain's weight scale (GPU memory outside the parameters) and go back to the
        qkv linear. The chain stays off after the wake: the scale is derived from
        the weights, so only a load (`post_load`) builds it again."""
        self.qkv_chain = False
        self.qkv_chain_scale = None
        self.project_qkv = self.qkv_proj.__call__

    def resume_weight_memory(self) -> None:
        """Nothing to restore: the parameters are placeholders until a load."""

    def qkv_front(
        self, hidden_states: torch.Tensor, x_scale: torch.Tensor | None = None
    ) -> torch.Tensor:
        """The qkv projection of a chain layer (`project_qkv`). Eagerly, on a step
        whose sparse metadata allows the chain and whose rows aiter serves
        (`takes_chain`): only the activation's quant, the codes parked on this
        layer's attention impl, whose rope_cache runs the chain; the returned qkv
        is then not computed (nothing reads it). A pre-quantized input (the fused
        AR + RMSNorm's MXFP8: row-major E4M3 codes and 1x32 E8M0 scales, the
        bytes `quant_activation` writes) is parked as it is. In compiled code
        (traced once, it serves every step: it holds no chain), or on any other
        step: the qkv linear."""
        if not torch.compiler.is_compiling():
            m = hidden_states.shape[0]
            if self._takes_chain(m):
                if x_scale is None:
                    codes, scales = self._quant_activation(hidden_states)
                else:
                    codes, scales = hidden_states, x_scale
                self.attn.impl.park_qkv_chain_codes(
                    QkvChainCodes(
                        codes, scales, self.qkv_proj.weight, self.qkv_chain_scale
                    )
                )
                return hidden_states.new_empty(
                    (m, self.qkv_width), dtype=torch.bfloat16
                )
        return self._qkv_linear(hidden_states, x_scale=x_scale)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Keep index Q/K packed with main QKV. Layers that reuse cached top-k skip
        # the indexer norm/rope/top-k path, but still compute the packed GEMM.
        # `project_qkv`: the qkv linear, or `qkv_front` on a chain layer (post_load).
        qkv = self.project_qkv(hidden_states, x_scale=hidden_states_scale)
        attn_output = self.attend(positions, qkv)
        if isinstance(attn_output, tuple):
            return self.o_proj(*attn_output)
        if self.attn_qout:
            from atom.model_ops.minimax_m3 import attn_qout

            x, x_scale = attn_qout.oproj_input(attn_output, self.attn.layer_name)
            return self.o_proj(x, x_scale=x_scale)
        return self.o_proj(attn_output)

    def attend(self, positions: torch.Tensor, qkv: torch.Tensor):
        """The attention on the packed qkv projection, before o_proj."""
        q, k, v, _, _ = qkv.split(
            [
                self.q_size,
                self.kv_size,
                self.kv_size,
                self.index_q_size,
                self.idx_head_dim,
            ],
            dim=-1,
        )
        return self.attn(q, k, v, positions, qkv=qkv)

    def _attn_qout(self) -> bool:
        """Whether the attention writes o_proj's MXFP8 input: only where it was measured (gfx950, TP4) and
        with a native E4M3FN MXFP8 o_proj that does not run BF16, an NVFP4 KV cache, no indexer CP, no
        TR_HYBRID token graphs and no Ulysses SP. Sets ``attn_qout``; called by ``post_load``, never in the
        traced forward.
        """
        ok = bool(
            get_tensor_model_parallel_world_size() == 4
            and _attn_qout_kernel_served()
            and getattr(self.o_proj, "native_a8_group_rows", None) is not None
            # E4M3FN weights (not W4A8 FP4): the path the codes were validated on
            and getattr(self.o_proj, "params_dtype", None) == torch.float8_e4m3fn
            # A BF16-fallback o_proj asserts ``x_scale is None``.
            and not getattr(self.o_proj, "runs_bf16", False)
            # TR_HYBRID replays the captured o_proj while attention re-runs as
            # an eager region: the codes/scales handed over in Python would
            # be stale at replay, so keep the ordinary BF16 hand-off there.
            and not _uses_tr_hybrid_graph()
            and self.attn.impl.kv_cache_dtype == "nvfp4"
            and self.attn.impl.indexer_cp_group is None
            # Ulysses SP: gather_heads consumes the BF16 output after the head
            # exchange, which the parked codes/scales do not take part in.
            and getattr(self.attn, "sp_columns", None) is None
        )
        self.attn_qout = ok
        self.attn.impl.writes_oproj_input = ok
        return ok


class MiniMaxM3DecoderLayer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        prefix: str,
        cache_config: str = "bf16",
        index_cache_config: str = "auto",
        quant_config: QuantizationConfig | None = None,
        params_dtype: torch.dtype | None = None,
        layer_num: int = 0,
    ) -> None:
        super().__init__()
        # ATOM_MINIMAX_M3_EP_TAIL_NORM: the input norm takes the previous MoE layer's
        # deferred EP combine tail (`minimax_m3_ep_tail_input_norm`); set by the model
        self._ep_tail_norm = False
        attn_cls = (
            MiniMaxM3SparseAttention
            if layer_num in _sparse_attention_layer_ids(config)
            else MiniMaxM3Attention
        )
        self.self_attn = attn_cls(
            config=config,
            layer_id=layer_num,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
            cache_config=cache_config,
            index_cache_config=index_cache_config,
        )

        self.is_moe_layer = _is_moe_layer(config, layer_num)
        if self.is_moe_layer:
            self.block_sparse_moe = MiniMaxM3MoE(
                config=config,
                layer_id=layer_num,
                quant_config=quant_config,
                params_dtype=params_dtype,
                prefix=f"{prefix}.block_sparse_moe",
            )
        else:
            self.mlp = MiniMaxM3MLP(
                config=config,
                intermediate_size=config.dense_intermediate_size,
                quant_config=quant_config,
                reduce_results=False,
                prefix=f"{prefix}.mlp",
            )

        self.input_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        # Set by MiniMaxM3Model: this layer runs on tp1_prefill's fused ops, and a
        # MoE layer with tp1_defer hands the next layer (routed, shared), unfolded.
        self.tp1 = False
        self.tp1_defer = False
        self.tp1_ffn_name = ""

        # A TP MegaMoE layer before this one all-reduced its output already.
        self.input_reduced = _tp_mega_layer(config, layer_num - 1)
        # (The previous layer's TP MegaMoE block,) where that block may leave a
        # decode-size step TP-partial for this layer's input norm to reduce
        # (`MiniMaxM3Model._wire_tp_small_moe`); a tuple: not a submodule.
        self.prev_tp_small_block: tuple[nn.Module] | None = None
        # Fixed at construction, so the arch probe stays out of the graph.
        self.input_ar_mxfp8, self.post_attention_ar_mxfp8 = self._fused_ar_mxfp8()

    def enable_tp1(self, prefix: str) -> None:
        """Run this layer on tp1_prefill's fused ops if its parts allow it: the
        sparse attention, native MXFP8 1x32 linears and, in a MoE layer, MXFP4
        routed experts (top-4) with an unfused MXFP8 shared expert scaled by 2.
        Registers the FFN for the op that runs it."""
        attn = self.self_attn
        if not isinstance(attn, MiniMaxM3SparseAttention):
            return
        if self.is_moe_layer:
            ffn = self.block_sparse_moe
            if (
                ffn.fuse_shared_experts
                or ffn.shared_experts is None
                or ffn.routed_scaling_factor != 2.0
                or ffn.experts.top_k != 4
                or not isinstance(ffn.experts.quant_method, Mxfp4MoEMethod)
            ):
                return
            mlp = ffn.shared_experts
        else:
            ffn = mlp = self.mlp
        linears = (attn.qkv_proj, attn.o_proj, mlp.gate_up_proj, mlp.down_proj)
        if not all(tp1_prefill.linear_supported(linear) for linear in linears):
            return
        from atom.config import get_current_atom_config

        context = get_current_atom_config().compilation_config.static_forward_context
        self.tp1_ffn_name = f"{prefix}.tp1_ffn"
        if self.tp1_ffn_name in context:
            raise ValueError(f"Duplicate layer: {self.tp1_ffn_name}")
        context[self.tp1_ffn_name] = ffn
        self.tp1 = True

    def _forward_tp1(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        residual: torch.Tensor | None,
        capture_aux: bool,
    ) -> tuple:
        """`forward` on tp1_prefill's fused ops, same bits. ``hidden_states`` may
        be the previous MoE layer's (routed, shared) pair; this layer returns its
        own pair when ``tp1_defer``."""
        attn = self.self_attn
        qkv_proj, o_proj = attn.qkv_proj, attn.o_proj
        norm = self.input_layernorm
        if residual is None:
            residual = hidden_states
            qkv = tp1_prefill.linear_bf16(
                norm(hidden_states), qkv_proj.weight, qkv_proj.weight_scale
            )
        else:
            routed, shared = (
                hidden_states
                if isinstance(hidden_states, tuple)
                else (hidden_states, None)
            )
            residual, xq, xs = tp1_prefill.norm_mxfp8(
                routed, shared, residual, norm.weight, norm.variance_epsilon
            )
            qkv = tp1_prefill.linear_q(xq, xs, qkv_proj.weight, qkv_proj.weight_scale)
        aux_hidden_state = residual.clone() if capture_aux else None
        attn_out = tp1_prefill.linear_bf16(
            attn.attend(positions, qkv).view(-1, attn.q_size),
            o_proj.weight,
            o_proj.weight_scale,
        )
        norm = self.post_attention_layernorm
        if self.is_moe_layer:
            moe = self.block_sparse_moe
            normed, residual, q8, s8 = tp1_prefill.norm_moe_input(
                attn_out, residual, norm.weight, norm.variance_epsilon
            )
            out = tp1_prefill.moe_ffn(
                normed, q8, s8, moe.gate(normed), self.tp1_ffn_name
            )
            if not self.tp1_defer:
                out = tp1_prefill.materialize(*out)
        else:
            residual, q8, s8 = tp1_prefill.norm_mxfp8(
                attn_out, None, residual, norm.weight, norm.variance_epsilon
            )
            out = tp1_prefill.mlp(q8, s8, self.tp1_ffn_name)
        if aux_hidden_state is not None:
            return out, residual, aux_hidden_state
        return out, residual

    def _fused_ar_mxfp8(self) -> tuple[bool, bool]:
        """Whether the input and the post-attention AR + RMSNorm emit MXFP8 for
        the linear each feeds: the QKV projection, and the dense MLP's gate/up.
        An MoE layer's post-attention norm stays bf16, and so do both under TBO:
        a split step routes the TP all-reduce through its own op
        (`tensor_model_parallel_fused_allreduce_rmsnorm_quant`), which serves
        the per-token and per-group FP8 quants only."""
        if _enable_tbo():
            return False, False
        return (
            # gfx950 TP4's pull AR serves the QKV fold only (the one measured)
            fused_allreduce_gemma_rms_norm_mxfp8_supported(self.self_attn.qkv_proj)
            or fused_allreduce_gemma_rms_norm_mxfp8_served(self.self_attn.qkv_proj),
            not self.is_moe_layer
            and fused_allreduce_gemma_rms_norm_mxfp8_supported(self.mlp.gate_up_proj),
        )

    # `sp_prefill.forward` mirrors this layer's norms, attention and FFN on SP
    # steps (its tests compare against a hand-written TP loop), and
    # `_forward_tp1` on TP1 layers (`tp1_prefill`): change all three.
    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        capture_aux: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ):
        if self.tp1:
            return self._forward_tp1(positions, hidden_states, residual, capture_aux)
        hidden_states_scale = None
        input_ar_quant = _fused_ar_rms_quant(
            self.self_attn.qkv_proj, self.input_ar_mxfp8
        )
        post_attention_ar_quant = (
            None
            if self.is_moe_layer
            else _fused_ar_rms_quant(
                self.mlp.gate_up_proj, self.post_attention_ar_mxfp8
            )
        )
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        elif input_ar_quant == _MXFP8_QUANT and self.prev_tp_small_block is not None:
            # After a TP MegaMoE block whose decode-size steps are TP-partial:
            # the same add + norm + MXFP8, its all-reduce decided per step.
            hidden_states, hidden_states_scale, residual = tp_mega_next_norm_mxfp8_op(
                hidden_states, residual, self.prev_tp_small_block[0].layer_name
            )
        elif self._ep_tail_norm:
            # the previous MoE layer's combine tail, if deferred, runs in this launch
            hidden_states, hidden_states_scale, residual = (
                torch.ops.aiter.minimax_m3_ep_tail_input_norm(
                    hidden_states,
                    residual,
                    self.input_layernorm.weight,
                    self.input_layernorm.variance_epsilon,
                )
            )
        elif input_ar_quant is not None:
            hidden_states, hidden_states_scale, residual = (
                fused_allreduce_gemma_rms_norm_quant(
                    hidden_states,
                    residual,
                    self.input_layernorm,
                    *input_ar_quant,
                    reduced=self.input_reduced,
                )
            )
        elif self.prev_tp_small_block is not None:
            # After a TP MegaMoE block whose decode-size steps are TP-partial:
            # the same add + norm, its all-reduce decided per step.
            hidden_states, residual = tp_mega_next_norm_op(
                hidden_states, residual, self.prev_tp_small_block[0].layer_name
            )
        else:
            hidden_states, residual = fused_allreduce_gemma_rms_norm(
                hidden_states,
                residual,
                self.input_layernorm,
                reduced=self.input_reduced,
            )
        if self.prev_tp_small_block is not None:
            _fire_paired_tap(self.prev_tp_small_block[0], positions, residual)

        # Eagle3 aux hidden state = the all-reduced residual stream entering this
        # layer (post input-norm). Captured here, not as `hidden_states + residual`
        # in the model loop, because M3's fused all-reduce RMSNorm leaves that sum
        # TP-partial / NaN-prone under CUDAGraph.
        aux_hidden_state = residual.clone() if capture_aux else None

        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            hidden_states_scale=hidden_states_scale,
        )
        ffn = self.block_sparse_moe if self.is_moe_layer else self.mlp
        if post_attention_ar_quant is not None:
            hidden_states, hidden_states_scale, residual = (
                fused_allreduce_gemma_rms_norm_quant(
                    hidden_states,
                    residual,
                    self.post_attention_layernorm,
                    *post_attention_ar_quant,
                )
            )
            hidden_states = ffn(hidden_states, x_scale=hidden_states_scale)
        else:
            hidden_states, residual = fused_allreduce_gemma_rms_norm(
                hidden_states, residual, self.post_attention_layernorm
            )
            hidden_states = ffn(hidden_states)
        if aux_hidden_state is not None:
            return hidden_states, residual, aux_hidden_state
        return hidden_states, residual

    def aux_hidden_state(self, output: tuple) -> torch.Tensor | None:
        """This layer's output as a DSpark draft reads it: the residual stream
        after the layer, ``hidden + residual``.

        ``hidden`` is TP-partial -- o_proj and the FFN skip their all-reduce,
        which the next layer's fused all-reduce RMSNorm performs -- so it is
        reduced here first. That costs one all-reduce per tapped layer per
        target forward, only when a DSpark drafter taps this layer (and not
        for a TP MegaMoE layer, whose output is all-reduced on a MegaMoE step).
        A TP MegaMoE block paired with the next norm (`tp_small_layers`) records
        nothing here (None): that norm's residual out is the sum, all-reduced on
        either kind of step, and `_fire_paired_tap` hands it to the hooks.
        """
        if isinstance(output, sp_prefill.GatheredLayerOutput):
            return output[0]
        if self.is_moe_layer and self.block_sparse_moe.tp_small_layers is not None:
            return None
        hidden_states, residual = output[0], output[1]
        if isinstance(hidden_states, tuple):  # a tp1_prefill MoE layer's pair
            hidden_states = tp1_prefill.materialize(*hidden_states)
        reduced = self.is_moe_layer and self.block_sparse_moe.tp_mega
        if get_tensor_model_parallel_world_size() > 1 and not reduced:
            hidden_states = tensor_model_parallel_all_reduce(hidden_states)
        return hidden_states + residual


def minimax_m3_ep_tail_input_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A TP 1 input norm (residual add + Gemma RMSNorm + group-32 MXFP8: E4M3, E8M0
    scale, residual) after a MoE layer, decided per call (ATOM_MINIMAX_M3_EP_TAIL_NORM):
    when that layer deferred its EP combine tail into this norm, one launch runs both
    (``ep_tail_input_norm``); otherwise the norm alone (``gemma_rmsnorm_mxfp8``, main's TP 1 input norm).
    A custom op, opaque to torch.compile: whether the tail was deferred is known only
    when the call runs (a CUDA graph keeps the choice of its capture)."""
    from atom.models.minimax_m3.mono.gfx1250.ep_combine_tail import ep_tail_input_norm

    shape = hidden_states.shape
    flat = hidden_states.view(-1, shape[-1])
    res = residual.view(-1, shape[-1])
    fused = ep_tail_input_norm(flat, res, weight, eps)
    if fused is None:
        # the TP 1 MXFP8 input norm `fused_allreduce_gemma_rms_norm_quant` runs
        from atom.model_ops.gemma_rmsnorm_mxfp8 import gemma_rmsnorm_mxfp8

        fused = gemma_rmsnorm_mxfp8(flat.contiguous(), weight, eps, res)
    q, qs, res = fused
    return q.view(shape), qs.view(*shape[:-1], shape[-1] // 32), res.view(shape)


def _minimax_m3_ep_tail_input_norm_fake(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from atom.model_ops.blockscale_kernels.quantization import FP8_DTYPE

    shape = hidden_states.shape
    return (
        hidden_states.new_empty(shape, dtype=FP8_DTYPE),
        hidden_states.new_empty(
            (*shape[:-1], shape[-1] // 32), dtype=torch.float8_e8m0fnu
        ),
        torch.empty_like(hidden_states),
    )


direct_register_custom_op(
    op_name="minimax_m3_ep_tail_input_norm",
    op_func=minimax_m3_ep_tail_input_norm,
    mutates_args=(),
    fake_impl=_minimax_m3_ep_tail_input_norm_fake,
    # takes the MoE op's output tensor itself (a deferred tail is found by its storage)
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def minimax_m3_moe_ep_tail(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    shared_output: torch.Tensor,
    routed_scale: float,
    layer_name: str,
) -> torch.Tensor:
    """`MiniMaxM3MoE._forward`'s `forward_add_shared` on a block paired with the next
    layer's input norm (ATOM_MINIMAX_M3_EP_TAIL_NORM), decided per call. When
    `_defer_ep_tail_now` holds, the routed pass runs inside `defer_to_next_norm()`: its
    combine tail is recorded and `minimax_m3_ep_tail_input_norm` runs it with the
    residual add and the norm. Otherwise the tail launches here. An op, because the
    compiled forward is traced once: a row-count test there would be fixed at trace
    time."""
    block = get_current_atom_config().compilation_config.static_forward_context[
        layer_name
    ]
    if block._defer_ep_tail_now(hidden_states):
        from atom.models.minimax_m3.mono.gfx1250.ep_combine_tail import (
            defer_to_next_norm,
        )

        with defer_to_next_norm():
            return block.experts.forward_add_shared(
                hidden_states, router_logits, shared_output, routed_scale
            )
    return block.experts.forward_add_shared(
        hidden_states, router_logits, shared_output, routed_scale
    )


def _minimax_m3_moe_ep_tail_fake(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    shared_output: torch.Tensor,
    routed_scale: float,
    layer_name: str,
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


minimax_m3_moe_ep_tail_op = direct_register_custom_op(
    op_name="minimax_m3_moe_ep_tail",
    op_func=minimax_m3_moe_ep_tail,
    mutates_args=(),
    fake_impl=_minimax_m3_moe_ep_tail_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


@token_graph(per_phase=True)
@support_torch_compile
class MiniMaxM3Model(nn.Module):
    def __init__(
        self,
        atom_config: Config,
        prefix: str = "",
        layer_type: type[nn.Module] = MiniMaxM3DecoderLayer,
    ) -> None:
        super().__init__()
        config = _get_text_config(atom_config.hf_config)
        _validate_sparse_flydsl_config(atom_config, config)
        self.config = config
        cache_config = atom_config.kv_cache_dtype
        index_cache_config = atom_config.index_cache_dtype
        quant_config = atom_config.quant_config

        if pp_holds_embedding(atom_config):
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix, layer_num=None: layer_type(
                config,
                prefix,
                cache_config=cache_config,
                index_cache_config=index_cache_config,
                quant_config=quant_config,
                layer_num=layer_num,
                params_dtype=atom_config.torch_dtype,
            ),
            prefix=f"{prefix}.layers",
            layer_num_offset=0,
        )
        sp_prefill.attach_sp(self, quant_config)

        if get_pp_group().is_last_rank:
            self.norm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()
        # (The last layer's TP MegaMoE block,) where the final norm all-reduces
        # its decode-size steps (`_wire_tp_small_moe`); a tuple: not a submodule.
        self.norm_tp_small_block: tuple[nn.Module] | None = None
        self._wire_tp_small_moe()
        if tp1_prefill.model_enabled(atom_config, config.hidden_size):
            self._enable_tp1(f"{prefix}.layers")

        # aiter's chain row predicate, bound by `post_load` when a layer enabled the
        # QKV chain; None: no step asks the chain anything (`runs_eager`)
        self._qkv_chain_rows = None

        # Eagle3 aux hidden-state capture layer ids. Empty unless an Eagle3 drafter
        # registers them via MiniMaxM3SparseForCausalLM.set_aux_hidden_state_layers.
        self.aux_hidden_state_layers: tuple[int, ...] = ()
        self.norm_input_reduced = _tp_mega_layer(config, config.num_hidden_layers - 1)

        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )

    def _enable_tp1(self, prefix: str) -> None:
        """tp1_prefill's fused ops on this stage's layers that allow them. A MoE
        layer leaves its fold to the next layer when that one runs them too; the
        stage's last layer always hands on h."""
        for idx in range(self.start_layer, self.end_layer):
            self.layers[idx].enable_tp1(f"{prefix}.{idx}")
        for idx in range(self.start_layer, self.end_layer - 1):
            layer, nxt = self.layers[idx], self.layers[idx + 1]
            layer.tp1_defer = layer.tp1 and layer.is_moe_layer and nxt.tp1

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def _bind_ep_tail_norm(self) -> None:
        """ATOM_MINIMAX_M3_EP_TAIL_NORM: pair every EP MoE layer whose combine tail
        is ATOM's one-launch tail (MegaMoE's combine with the routed scale and the shared
        add, `reduce_adds_shared`) with the next layer's
        TP 1 MXFP8 input norm, which then takes that tail when the MoE defers it
        (`MiniMaxM3MoE._defer_ep_tail_now`). TP 1 (DP attention) only: a TP > 1 norm
        all-reduces first. Re-run on every `post_load` (a weight-cache hit runs it
        again): each run starts from no pair."""
        for idx in range(self.start_layer, self.end_layer):
            layer = self.layers[idx]
            if isinstance(layer, MiniMaxM3DecoderLayer):
                layer._ep_tail_norm = False
                if layer.is_moe_layer:
                    layer.block_sparse_moe._ep_tail_next = False
        if not (
            envs.ATOM_MINIMAX_M3_EP_TAIL_NORM
            and get_tensor_model_parallel_world_size() == 1
        ):
            return
        from atom.models.minimax_m3.mono.gfx1250.ep_combine_tail import (
            TAIL_NORM_MAX_ROWS,
            TAIL_NORM_MIN_ROWS,
        )

        # read once: the per-call check runs on every MoE layer of an eager step
        min_rows = envs.ATOM_MINIMAX_M3_EP_TAIL_NORM_MIN_ROWS
        if (min_rows or TAIL_NORM_MIN_ROWS) > TAIL_NORM_MAX_ROWS:
            raise ValueError(
                f"ATOM_MINIMAX_M3_EP_TAIL_NORM_MIN_ROWS={min_rows} is above the "
                f"{TAIL_NORM_MAX_ROWS} rows the tail norm serves: no step would defer"
            )
        pairs = 0
        for idx in range(self.start_layer, self.end_layer - 1):
            layer, nxt = self.layers[idx], self.layers[idx + 1]
            if not (
                isinstance(layer, MiniMaxM3DecoderLayer)
                and isinstance(nxt, MiniMaxM3DecoderLayer)
                and layer.is_moe_layer
                # the next layer's input norm is the TP 1 MXFP8 one (its forward's
                # `fused_allreduce_gemma_rms_norm_quant` branch)
                and not nxt.tp1
                and nxt.prev_tp_small_block is None
                and _fused_ar_rms_quant(nxt.self_attn.qkv_proj, nxt.input_ar_mxfp8)
                == _MXFP8_QUANT
            ):
                continue
            moe = layer.block_sparse_moe
            # the routed experts end in MegaMoE's combine (scale + shared add) and
            # ATOM's one-launch tail runs it (ATOM_MINIMAX_M3_EP_COMBINE_TAIL)
            if not (
                moe.reduce_adds_shared
                and getattr(moe.experts, "use_ep", False)
                and envs.ATOM_MINIMAX_M3_EP_COMBINE_TAIL
            ):
                continue
            moe._ep_tail_owner = weakref.ref(layer)
            moe._ep_tail_nxt = weakref.ref(nxt)
            # the compiled graph carries this name and the compile cache outlives the
            # process: a name fixed by the layer's prefix, not by an object id
            moe._ep_tail_name = f"{moe.experts.prefix}.ep_tail"
            context = (
                get_current_atom_config().compilation_config.static_forward_context
            )
            context[moe._ep_tail_name] = moe
            moe._ep_tail_next = True
            moe._ep_tail_min_rows = min_rows
            nxt._ep_tail_norm = True
            pairs += 1
        logger.info(
            f"MiniMax-M3: {pairs} EP MoE layer(s) hand their combine tail to the next "
            "layer's input norm (ATOM_MINIMAX_M3_EP_TAIL_NORM) on steps of "
            f"{min_rows or TAIL_NORM_MIN_ROWS} to {TAIL_NORM_MAX_ROWS} rows",
        )

    def post_load(self) -> None:
        """Bind aiter's chain row predicate when some layer did enable the QKV chain
        (`run_post_load_hooks`, after the layers' own hooks: an eligible layer whose
        weight is not preshuffled stays off, and alone it must not make a capture
        run the eager forward, `runs_eager`)."""
        self._qkv_chain_rows = None
        if any(
            getattr(self.layers[i].self_attn, "qkv_chain", False)
            for i in range(self.start_layer, self.end_layer)
        ):
            from atom.model_ops.minimax_m3 import qkv_chain

            self._qkv_chain_rows = qkv_chain.chain_supported
        # the MoE blocks' `post_load` ran first: `reduce_adds_shared` is final
        self._bind_ep_tail_norm()

    def _wire_tp_small_moe(self) -> None:
        """TP MegaMoE's decode-size steps (`MiniMaxM3MoE.tp_small_rows`): pair
        each TP MegaMoE block with the next layer where that layer's input
        norm is the bf16 add + norm or the one that also quantizes to MXFP8
        (not the per-token FP8 one), or, after the last layer, with the final
        norm; that norm then takes the block's TP-partial output. A block
        without a pair (the last one of an earlier PP stage, or before a
        per-token FP8 input norm) stays on MegaMoE on every step."""
        layers = list(self.layers[self.start_layer : self.end_layer])
        pairs = list(itertools.pairwise(layers))
        if get_pp_group().is_last_rank and layers:
            pairs.append((layers[-1], None))
        for layer, nxt in pairs:
            block = layer.block_sparse_moe if layer.is_moe_layer else None
            if block is None or not block.tp_mega:
                continue
            if not envs.ATOM_M3_TP_SMALL_MOE:
                return  # (nothing changes: no pair, every step on MegaMoE)
            if nxt is None:
                block.tp_small_layers = (layer, None, self.norm)
                self.norm_tp_small_block = (block,)
                continue
            if not nxt.input_reduced or not _tp_small_norm_ok(nxt):
                continue
            block.tp_small_layers = (layer, nxt, nxt.input_layernorm)
            nxt.prev_tp_small_block = (block,)

    def release_weight_memory(self) -> None:
        """Weight-discarding sleep: every layer drops its chain (see
        `MiniMaxM3SparseAttention.release_weight_memory`), so no capture runs the
        eager forward for it."""
        self._qkv_chain_rows = None

    def resume_weight_memory(self) -> None:
        """Nothing to restore: only a load (`post_load`) enables the chain again."""

    def runs_eager(self, input_ids, positions, *args, **kwargs) -> bool:
        """`support_torch_compile` (asked outside compilation only): a CUDA-graph
        capture of a decode step the QKV chain takes -- the step's sparse-metadata
        flag and aiter's row window -- records the eager forward (the chain is not
        in the compiled code); every other compiled step runs the compiled code."""
        chain_rows = self._qkv_chain_rows
        if chain_rows is None or not get_forward_context().in_hipgraph:
            return False
        return qkv_chain_step() and chain_rows(positions.shape[-1])

    # `sp_prefill.forward` mirrors this loop (aux taps, final norm) on SP
    # steps: change both.
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if get_pp_group().is_first_rank:
            hidden_states = (
                inputs_embeds
                if inputs_embeds is not None
                else self.get_input_embeddings(input_ids)
            )
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        aux_hidden_states: list[torch.Tensor] = []
        for idx in range(self.start_layer, self.end_layer):
            if idx in self.aux_hidden_state_layers:
                hidden_states, residual, aux_hidden_state = self.layers[idx](
                    positions, hidden_states, residual, capture_aux=True
                )
                aux_hidden_states.append(aux_hidden_state)
            else:
                hidden_states, residual = self.layers[idx](
                    positions, hidden_states, residual
                )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )

        if self.norm_tp_small_block is not None:
            block = self.norm_tp_small_block[0]
            hidden_states, residual = tp_mega_next_norm_op(
                hidden_states, residual, block.layer_name
            )
            _fire_paired_tap(block, positions, residual)
        else:
            hidden_states, _ = fused_allreduce_gemma_rms_norm(
                hidden_states, residual, self.norm, reduced=self.norm_input_reduced
            )
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        num_fused_shared = getattr(self.config, "n_shared_experts", 0) or 0
        return make_minimax_m3_expert_params_mapping(
            self.config.num_local_experts + num_fused_shared
        )


class MiniMaxM3SparseForCausalLM(nn.Module):
    packed_modules_mapping: ClassVar[dict[str, tuple[str, str | int]]] = {
        ".index_q_proj": (".qkv_proj", "index_q"),
        ".index_k_proj": (".qkv_proj", "index_k"),
        ".q_proj": (".qkv_proj", "q"),
        ".k_proj": (".qkv_proj", "k"),
        ".v_proj": (".qkv_proj", "v"),
        ".gate_proj": (".gate_up_proj", 0),
        ".up_proj": (".gate_up_proj", 1),
    }

    def __init__(
        self,
        atom_config: Config,
        prefix: str = "",
        layer_type: type[nn.Module] = MiniMaxM3DecoderLayer,
    ) -> None:
        super().__init__()
        config = _get_text_config(atom_config.hf_config)
        self.config = config
        self.model = MiniMaxM3Model(
            atom_config=atom_config,
            prefix=maybe_prefix(prefix, "model"),
            layer_type=layer_type,
        )

        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                org_num_embeddings=config.vocab_size,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()

        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight = self.model.embed_tokens.weight

        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        # A sparse layer's decode reads neither the dense `kv_indices` nor the
        # FlyDSL work plan: its pages come from the indexer's top-k and its plans
        # are its own. A dense layer (M3's original checkpoints) reads both.
        self.reads_dense_decode_metadata = not every_attention_layer_sparse(config)
        self._mono = MonoDecode(self, atom_config)
        # Set by a VL model with a vision tower: its compiled MiniMaxM3Model is
        # captured once, so it must always see inputs_embeds -- a text-only
        # capture would replay without them and drop the image embeddings.
        self.embed_before_model = False

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.get_input_embeddings(input_ids)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.get_input_embeddings(input_ids)

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.model.aux_hidden_state_layers = layers

    def bind_mono_drafter(self, drafter) -> None:
        self._mono.bind_drafter(drafter)

    def get_eagle3_aux_hidden_state_layers(self) -> tuple[int, ...]:
        """Default Eagle3 aux hidden-state layer ids: early / middle / late of
        the target model (early=2, mid=n//2, late=n-3), matching vLLM's default.
        """
        num_layers = len(self.model.layers)
        return (2, num_layers // 2, num_layers - 3)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **_: object,
    ) -> torch.Tensor | IntermediateTensors:
        # Outside the compiled MiniMaxM3Model on purpose: a supported decode step of
        # up to MONO_MAX_ROWS tokens runs the mono kernels, everything else the
        # original model.
        if self._mono.supports(
            input_ids, positions, intermediate_tensors, inputs_embeds
        ):
            return self._mono.forward(input_ids, positions)
        if self.embed_before_model and inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        if intermediate_tensors is None:
            sp = sp_prefill.plan_model(
                self.model,
                input_ids.numel() if inputs_embeds is None else inputs_embeds.shape[0],
            )
            if sp is not None:
                if inputs_embeds is None:
                    inputs_embeds = self.model.get_input_embeddings(input_ids)
                return sp_prefill.forward(self.model, positions, inputs_embeds, sp)
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.lm_head(hidden_states)

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        return IntermediateTensors(
            {
                "hidden_states": torch.zeros(
                    (batch_size, self.config.hidden_size), dtype=dtype, device=device
                ),
                "residual": torch.zeros(
                    (batch_size, self.config.hidden_size), dtype=dtype, device=device
                ),
            }
        )

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.model.get_expert_mapping()


class MiniMaxM3SparseForConditionalGenerationTextOnly(nn.Module):
    """Native ATOM text-only view of a MiniMax-M3 VL checkpoint."""

    packed_modules_mapping = MiniMaxM3SparseForCausalLM.packed_modules_mapping
    quant_exclude_name_mapping: ClassVar[dict[str, str]] = {
        "language_model.model.": "model.",
        "language_model.lm_head": "lm_head",
    }
    weights_mapping: ClassVar[dict[str, str]] = {
        "model.language_model.": "language_model.",
    }
    skip_weight_prefixes: ClassVar[list[str]] = [
        "vision_tower.",
        "multi_modal_projector.",
        "patch_merge_mlp.",
    ]

    def __init__(self, atom_config: Config, prefix: str = "") -> None:
        super().__init__()
        self.config = atom_config.hf_config
        self.language_model = MiniMaxM3SparseForCausalLM(
            atom_config=atom_config,
            prefix=prefix,
        )
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )
        self.reads_dense_decode_metadata = (
            self.language_model.reads_dense_decode_metadata
        )

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.language_model.get_input_embeddings(input_ids)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.language_model.embed_input_ids(input_ids)

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.language_model.set_aux_hidden_state_layers(layers)

    def bind_mono_drafter(self, drafter) -> None:
        self.language_model.bind_mono_drafter(drafter)

    def get_eagle3_aux_hidden_state_layers(self) -> tuple[int, ...]:
        return self.language_model.get_eagle3_aux_hidden_state_layers()

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        return self.language_model(
            input_ids,
            positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.language_model.get_expert_mapping()


# The plugin entry points (vLLM/SGLang) bring their own vision stacks and keep
# the text-only view; native ATOM serving selects the VL class directly.
MiniMaxM3SparseForConditionalGeneration = (
    MiniMaxM3SparseForConditionalGenerationTextOnly
)
