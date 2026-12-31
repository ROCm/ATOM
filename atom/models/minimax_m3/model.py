# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""Inference-only MiniMax-M3 model support for ATOM."""

import contextlib
import itertools
import logging
import os
import weakref
from typing import ClassVar

import torch
from aiter import ActivationType, QuantType, dtypes
from aiter.dist.communication_op import tensor_model_parallel_all_reduce
from aiter.dist.parallel_state import (
    get_pp_group,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)

# the grouped MoE output epilogue (routed scale + shared add), and the routed
# MoE tail deferred into the next all-reduce
from aiter.ops.flydsl.grouped_moe_gfx1250 import (
    moe_output_epilogue as _moe_output_epilogue,
)

try:
    from aiter.ops.flydsl.moe_deferred_tail import moe_defer_tail as _moe_defer_tail
except ImportError:  # not in this aiter; an extension provides it (take_aiter below)
    pass
from aiter.ops.triton.gluon.pa_decode_gluon import pa_decode_gluon_supports_arch
from aiter.rotary_embedding import get_rope
from torch import nn
from transformers import PretrainedConfig

from atom.config import Config, QuantizationConfig, get_current_atom_config
from atom.distributed.indexer_cp import indexer_cp_enabled
from atom.model_ops import ext_kernels
from atom.model_ops import module_dispatch_ops as _module_dispatch_ops
from atom.model_ops.attention_mha import (
    MiniMaxM3DenseAttentionImpl,
    SparseMHAPagedAttentionImpl,
)
from atom.model_ops.base_attention import (
    Attention,
    _flydsl_arch_supported,
)
from atom.model_ops.embed_head import ParallelLMHead, VocabParallelEmbedding
from atom.model_ops.fused_moe.sp_mega_moe import tp_mega_moe_selected
from atom.model_ops.layernorm import (
    GemmaRMSNorm,
    fused_allreduce_gemma_rms_norm,
    fused_allreduce_gemma_rms_norm_mxfp8_served,
    fused_allreduce_gemma_rms_norm_mxfp8_supported,
    fused_allreduce_gemma_rms_norm_quant,
    gemma_rms_norm_bf16_and_mxfp8,
    gemma_rms_norm_bf16_and_mxfp8_into,
    sp_allreduce_add_residual,
    sp_fused_allreduce_gemma_rms_norm,
    sp_fused_allreduce_gemma_rms_norm_mxfp8_quant,
)
from atom.model_ops.linear import (
    MergedColumnParallelLinear,
    MinimaxM3QKVParallelLinearWithIndexer,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    mxfp4_k_pad_align,
    splitk_consumer_reduce_supported,
)
from atom.model_ops.minimax_m3 import gate_up as fused_gate_up_ops
from atom.model_ops.minimax_m3 import last_rows, tp1_prefill
from atom.model_ops.minimax_m3.sparse_attn import (
    SPARSE_BLOCK_SIZE,
    QkvChainCodes,
    qkv_chain_step,
)
from atom.model_ops.minimax_m3.sparse_attn_nvfp4 import (
    reads_page_table as nvfp4_reads_page_table,
)
from atom.model_ops.module_dispatch_ops import (
    tp_mega_moe_forward_op,
    tp_mega_next_norm_mxfp8_op,
    tp_mega_next_norm_op,
)
from atom.model_ops.moe import (
    FusedMoE,
    Mxfp4MoEMethod,
    RouterNorm,
    moe_after_router_hook,
    moe_router_norm,
)
from atom.model_ops.swiglu_oai import (
    swiglu_oai_mxfp8_fusable,
    swiglu_oai_mxfp8_supported,
    swiglu_oai_quant_supported,
    swiglu_oai_split,
    swiglu_oai_split_mxfp8,
    swiglu_oai_split_quant,
    swiglu_oai_split_reducing,
    swiglu_oai_split_reducing_quant,
)
from atom.model_ops.utils import atom_parameter
from atom.models.minimax_m3 import launch_a, sp_prefill
from atom.models.minimax_m3.config import every_attention_layer_sparse
from atom.models.minimax_m3.index_schedule import (
    should_skip_index_topk as _should_skip_minimax_m3_index_topk,
)
from atom.models.minimax_m3.index_schedule import (
    sparse_attention_layer_ids as _sparse_attention_layer_ids,
)
from atom.models.minimax_m3 import dense_mf
from atom.models.minimax_m3.mono.dispatch import MonoDecode
from atom.models.minimax_m3.mono.gfx1250 import gemma_norm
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
from atom.utils.residual_taps import keeping_taps, tap_sink
from atom.utils.tbo import ubatching

# names an extension's aiter modules provide (ext_kernels.take_aiter)
ext_kernels.take_aiter(
    globals(),
    "dist.communication_op",
    "tensor_model_parallel_all_reduce",
)
ext_kernels.take_aiter(globals(), "dist.parallel_state", "get_tp_group")
ext_kernels.take_aiter(
    globals(),
    "ops.flydsl.grouped_moe_gfx1250",
    "moe_output_epilogue:_moe_output_epilogue",
)
ext_kernels.take_aiter(
    globals(),
    "ops.flydsl.moe_deferred_tail",
    "moe_defer_tail:_moe_defer_tail",
)

logger = logging.getLogger("atom")


# ATOM_MINIMAX_M3_MOE_TAIL_IN_AR: the largest MoE call whose tail is deferred into the
# next all-reduce (the k5 one-shot kernel's default row cap; larger calls would only
# run the deferred launch in front of another AR path).
_TAIL_IN_AR_MAX_ROWS = 256
# DSpark taps through the next all-reduce's residual output up to this many rows: the Gluon
# one-shot / k5 Gluon-order range, whose residual output rounds the rank sum to bf16 first, and far
# below the sequence-parallel AR range (ATOM_M3_PREFILL_SP_AR, > 32 MiB), where the residual is whole
# on every rank (aiter sp_allreduce_add_residual: "the residual_out the next replicated AR + norm
# would write")
_TAP_VIA_AR_MAX_ROWS = 128
_logged_once: set[str] = set()
# Diagnostic: join the shared-expert stream before the routed MoE (see dual_stream_moe_forward).
_EARLY_JOIN = os.environ.get("ATOM_MINIMAX_M3_MOE_EARLY_JOIN", "0") == "1"


def _log_once(key: str, msg: str, warn: bool = False) -> None:
    if key not in _logged_once:
        _logged_once.add(key)
        log = logging.getLogger("atom")
        (log.warning if warn else log.info)(msg)


def _get_text_config(config: PretrainedConfig) -> PretrainedConfig:
    return config.text_config if hasattr(config, "text_config") else config


def _validate_sparse_flydsl_config(
    atom_config: Config, config: PretrainedConfig
) -> None:
    """Reject gfx1250 M3 sparse PA configurations that cannot be served.

    Any ``max_num_batched_tokens`` is: the sparse attention runs rows past one
    FlyDSL plan (tokens x local KV heads, e.g. PP x TP1) in chunks
    (``flydsl_row_chunks``)."""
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
    get_tp_group = ext_kernels.aiter("dist.parallel_state").get_tp_group

    from atom.distributed.group_agreement import group_max

    return bool(group_max(int(flag), get_tp_group().cpu_group))


def _mega_moe_tp():
    """aiter's `MegaMoeTP` where it has the small-M entries that serve the
    decode-size steps (`MiniMaxM3MoE.tp_small_rows`); None on an aiter
    without them, where every step stays on the MegaMoE kernel. The check is
    `atom.config._aiter_has_tp_small_moe`, which also keys the compile cache."""
    from atom.config import _aiter_has_tp_small_moe

    if not _aiter_has_tp_small_moe():
        return None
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


def _sparse_pa_mxfp8_conditions(attn: nn.Module, o_proj: nn.Module) -> dict:
    """What the sparse attention needs to write o_proj's MXFP8 input
    (ATOM_MINIMAX_M3_PA_MXFP8_OUT): NVFP4 K/V, which gfx1250 attends through
    aiter's paged decode, and an o_proj that is a native group-32 A8 GEMM, whose
    own input quant (``quantize_fp8``) the attention's epilogue replaces bit for
    bit.

    All of it is known at construction, and has to be: torch.compile traces the
    forward once, in the warmup run, before the KV cache is bound, and the
    compiled graph keeps the branch it saw. The K/V format is the one the layer
    declares (``SparseMHAPagedAttentionImpl.kv_format``, which sizes and binds
    its pool), not ``impl.kv_nvfp4``: that is only set when the cache is bound,
    so a forward that asked it traced the BF16 output and o_proj's own quant
    into every phase."""
    return {
        "ATOM_MINIMAX_M3_PA_MXFP8_OUT": bool(envs.ATOM_MINIMAX_M3_PA_MXFP8_OUT),
        "gfx1250 paged decode": nvfp4_reads_page_table(),
        "NVFP4 K/V (declared)": getattr(attn.impl, "kv_format", "") == "nvfp4",
        "native group-32 o_proj": getattr(o_proj, "native_a8_group_rows", None)
        is not None,
    }


_logged_once: set[str] = set()


def _log_conditions_once(what: str, conditions: dict, prefix: str) -> None:
    """Log each condition of a fused path once per process: the first layer's,
    and any later layer whose verdict differs from it."""
    verdict = all(conditions.values())
    key = f"{what}:{verdict}"
    if key in _logged_once:
        return
    first = not any(k.startswith(f"{what}:") for k in _logged_once)
    _logged_once.add(key)
    text = ", ".join(f"{name}={value}" for name, value in conditions.items())
    logging.getLogger("atom").log(
        logging.INFO if first else logging.WARNING,
        f"MiniMax-M3 {what} {'ON' if verdict else 'OFF'} ({prefix}): {text}",
    )


def _rope_cache_claims_splitk_partials(attn: nn.Module) -> bool:
    """Whether ``attn``'s impl claims a deferred QKV's split-K partials in its
    rope_cache (`PagedAttentionImpl.claims_splitk_partials`)."""
    return getattr(type(getattr(attn, "impl", None)), "claims_splitk_partials", False)


def _defer_splitk_reduce(linear: nn.Module, consumer_claims: bool) -> None:
    """Let ``linear``'s per-token FP8 GEMM leave its split-K reduction to the one
    kernel that reads its output, which sums the partials as it reads them (the
    result is bit-identical), when that consumer claims them. The GEMM decides per
    call whether it splits K (aiter.gemm_a8w8_bpreshuffle_splitk_deferred)."""
    if consumer_claims and splitk_consumer_reduce_supported():
        linear.splitk_consumer_max_m = envs.ATOM_SPLITK_CONSUMER_REDUCE_MAX_M


def _fused_qkv_chain_supported(attn: nn.Module) -> bool:
    """Whether ``attn`` (a MiniMaxM3SparseAttention) may route its MXFP8 QKV input
    into rope_cache's fused chain (ATOM_M3_FUSED_QKV_CHAIN): a rank head shape
    (q, kv and index-q heads, hidden size) aiter's chain serves on gfx1250 -- TP4,
    or TP1 under DP attention where aiter has rows for it -- a layer that runs the
    indexer, no sequence parallelism and no plugin bridge. The per-call conditions
    (the token count among them) are rope_cache's."""
    if not envs.ATOM_M3_FUSED_QKV_CHAIN or attn.skip_index_topk:
        return False
    mxfp8_qkv_chain_supported = ext_kernels.aiter(
        "ops.flydsl.mxfp8_qkv_rope_nvfp4_gfx1250"
    ).mxfp8_qkv_chain_supported

    from atom.distributed.ulysses_sp import get_sp_world_size
    from atom.plugin.prepare import is_plugin_mode

    served = mxfp8_qkv_chain_supported(
        1,
        attn.num_heads,
        attn.num_kv_heads,
        attn.head_dim,
        attn.rotary_emb.rotary_dim,
        attn.hidden_size,
        num_index_heads=attn.num_idx_heads,
    )
    # Once per verdict: which head shape the rank asked aiter for, and its answer
    # (a DP-attention rank's rows are aiter's opt-in, AITER_QKV_CHAIN_TP1).
    _log_once(
        f"qkv_chain_heads:{served}",
        "MiniMax-M3 QKV chain (ATOM_M3_FUSED_QKV_CHAIN): aiter "
        f"{'serves' if served else 'does not serve'} this rank's head shape "
        f"(q {attn.num_heads} / kv {attn.num_kv_heads} / index-q "
        f"{attn.num_idx_heads})",
    )
    return (
        not is_plugin_mode()
        and get_sp_world_size() == 1
        and attn.idx_head_dim == attn.head_dim
        and served
        and isinstance(getattr(attn.attn, "impl", None), SparseMHAPagedAttentionImpl)
        # sp_attention_fp8 (per-token FP8 o_proj input) has no q_scale to carry
        # the activation scales.
        and not getattr(attn.attn, "per_token_fp8_out", False)
    )


def _fast_oproj_conditions(o_proj: nn.Module) -> dict:
    """What aiter's gfx1250 decode GEMM (ATOM_M3_FAST_OPROJ) needs of o_proj: a
    bias-free E4M3 weight with native 1x32 scales, preshuffled, its scales in
    ``shuffle_mxfp8_bpreshuffle_scale``'s ``[N, K / 32]`` layout, an (N, K) in
    the kernel's table, and no all-reduce of its own. The weight's layout is
    settled by its ``process_weights_after_loading`` (after the attention's own,
    parents run first), so this is asked at the first call, not at
    construction."""
    mxfp8_decode_gemm_supported = ext_kernels.aiter(
        "ops.flydsl.mxfp8_decode_gemm_gfx1250"
    ).mxfp8_decode_gemm_supported

    weight = getattr(o_proj, "weight", None)
    scale = getattr(o_proj, "weight_scale", None)
    n, k = tuple(weight.shape) if weight is not None and weight.dim() == 2 else (0, 0)
    return {
        "gfx1250 and (N, K) served": n > 0 and mxfp8_decode_gemm_supported(1, n, k),
        "no bias": getattr(o_proj, "bias", None) is None,
        "native 1x32 scales": getattr(o_proj, "native_a8_group_rows", None) == 1,
        "E4M3 weight": weight is not None and weight.dtype == torch.float8_e4m3fn,
        "preshuffled weight": bool(getattr(weight, "is_shuffled", False)),
        "contiguous weight": weight is not None and weight.is_contiguous(),
        "scale [N, K/32]": scale is not None
        and tuple(scale.shape) == (n, k // 32)
        and scale.is_contiguous(),
        "no own all-reduce": not getattr(o_proj, "reduce_results", False),
    }


def _fast_oproj_resolved(o_proj: nn.Module) -> bool:
    """``_fast_oproj_conditions``, evaluated (and logged) once per o_proj."""
    fast = o_proj.__dict__.get("_fast_oproj")
    if fast is None:
        conditions = _fast_oproj_conditions(o_proj)
        fast = all(conditions.values())
        o_proj.__dict__["_fast_oproj"] = fast
        _log_conditions_once(
            "fast o_proj (ATOM_M3_FAST_OPROJ)",
            conditions,
            getattr(o_proj, "prefix", ""),
        )
    return fast


def _o_proj_mxfp8(o_proj: nn.Module, x: torch.Tensor, x_scale: torch.Tensor):
    """o_proj on the PA epilogue's MXFP8 output: aiter's decode GEMM where it serves
    the token count (ATOM_M3_FAST_OPROJ), the linear otherwise. Same bytes up to
    the GEMM's FP32 K order. Runs per call, inside ``minimax_m3_o_proj_mxfp8``."""
    if (
        _fast_oproj_resolved(o_proj)
        and x.dtype == torch.float8_e4m3fn
        and x_scale is not None
    ):
        mxfp8_decode_gemm = ext_kernels.aiter(
            "ops.flydsl.mxfp8_decode_gemm_gfx1250"
        ).mxfp8_decode_gemm
        mxfp8_decode_gemm_supported = ext_kernels.aiter(
            "ops.flydsl.mxfp8_decode_gemm_gfx1250"
        ).mxfp8_decode_gemm_supported

        k = x.shape[-1]
        x2 = x.reshape(-1, k)
        s2 = x_scale.reshape(x2.shape[0], -1)
        n = o_proj.weight.shape[0]
        if (
            mxfp8_decode_gemm_supported(x2.shape[0], n, k)
            and x2.stride(1) == 1
            and x2.stride(0) % 16 == 0
            and s2.shape[1] == k // 32
            and s2.is_contiguous()
        ):
            y = mxfp8_decode_gemm(
                x2, s2.view(torch.float8_e8m0fnu), o_proj.weight, o_proj.weight_scale
            )
            return y.view(*x.shape[:-1], n)
    return o_proj(x, x_scale=x_scale)


def minimax_m3_o_proj_mxfp8(
    x: torch.Tensor, x_scale: torch.Tensor, layer_name: str
) -> torch.Tensor:
    """The o_proj registered as ``layer_name`` on the sparse attention's MXFP8
    output (``_o_proj_mxfp8``). A custom op, opaque to torch.compile: the decode
    GEMM is a FlyDSL launch Dynamo cannot trace, its weight conditions hold only
    after the weights are processed, and which kernel serves a call depends on
    its token count, which the compiled graph keeps symbolic. Inside the op both
    are decided per call (a CUDA graph keeps the capture's choice)."""
    o_proj = get_current_atom_config().compilation_config.static_forward_context[
        layer_name
    ]
    return _o_proj_mxfp8(o_proj, x, x_scale)


def _minimax_m3_o_proj_mxfp8_fake(
    x: torch.Tensor, x_scale: torch.Tensor, layer_name: str
) -> torch.Tensor:
    o_proj = get_current_atom_config().compilation_config.static_forward_context[
        layer_name
    ]
    return x.new_empty((*x.shape[:-1], o_proj.weight.shape[0]), dtype=torch.bfloat16)


direct_register_custom_op(
    op_name="minimax_m3_o_proj_mxfp8",
    op_func=minimax_m3_o_proj_mxfp8,
    mutates_args=(),
    fake_impl=_minimax_m3_o_proj_mxfp8_fake,
    # The decode GEMM reads row-major E4M3 rows and contiguous E8M0 scales.
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def _shared_mlp(
    shared_experts: nn.Module,
    hidden_states: torch.Tensor,
    shared_in: tuple[torch.Tensor, torch.Tensor] | None,
) -> torch.Tensor:
    """The shared MLP of `hidden_states`, from its MXFP8 rows when given."""
    if shared_in is None:
        return shared_experts(hidden_states)
    return shared_experts(shared_in[0], x_scale=shared_in[1])


def _fused_shared_serves(moe, hidden_states: torch.Tensor) -> bool:
    """ATOM_M3_MEGA_FUSED_SHARED serves this MoE call: prepared weights, a
    MegaMoE that takes them, and rows to run. A module-level function so the
    stream paths keep working on stand-ins without the attributes."""
    return (
        getattr(moe, "_fsh", None) is not None
        and hidden_states.shape[0] > 0
        and MiniMaxM3MoE._fused_shared_ready(moe)
    )


def _shared_inside_serves(moe, hidden_states: torch.Tensor) -> bool:
    """ATOM_M3_MEGA_SHARED_INSIDE serves this MoE call: the switch, prepared
    weights, a MegaMoE that takes the shared expert with the routed scale, and
    rows to run. Stand-ins without the attributes: False."""
    return (
        getattr(moe, "_shared_inside", False)
        and getattr(moe, "_fsh", None) is not None
        and hidden_states.shape[0] > 0
        and MiniMaxM3MoE._shared_inside_ready(moe)
    )


def _linear_consumes_mxfp8(linear: nn.Module) -> bool:
    """Whether a linear consumes native E4M3 plus row-major group-32 E8M0."""
    quant_type = getattr(linear, "quant_type", None)
    quant_type_value = getattr(quant_type, "value", quant_type)
    params_dtype = getattr(linear, "params_dtype", None)
    return (
        quant_type_value == QuantType.per_1x32.value
        and params_dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
        and getattr(linear, "native_a8_group_rows", None) is not None
        and not getattr(linear, "runs_bf16", False)
    )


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
        fuse_gate_up: bool = True,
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
        # gate_up's only reader is the activation (its op takes a set limit).
        _defer_splitk_reduce(self.gate_up_proj, self.swiglu_limit is not None)
        # The activation kernel can also quantize per token for a per-token FP8
        # down_proj (bitwise its own quant). Whether down_proj takes per-token FP8
        # is only known after online quantization re-quantizes it at load time,
        # so forward checks that part.
        self.swiglu_quant_supported = swiglu_oai_quant_supported(
            intermediate_size // get_tensor_model_parallel_world_size(), dtypes.fp8
        )
        # ATOM_MINIMAX_M3_FUSED_GATE_UP: set by `post_load`, with the weight it reads,
        # where the MLP gets steps long enough for it (`fuse_gate_up`).
        self.fuse_gate_up, self.fused_gate_up = fuse_gate_up, False

    def post_load(self) -> None:
        """Once the weights are final (`run_post_load_hooks`): the gate/up weight of the
        GEMM that applies the activation too, where that serves this MLP."""
        fused = fused_gate_up_ops.fused_weights(self) if self.fuse_gate_up else None
        self.fused_gate_up = fused is not None
        if self.fused_gate_up:
            # Buffers, so `named_buffers()` (weight manifest, IPC transfer) sees them.
            for name, tensor in zip(("weight", "scale"), fused):
                self.register_buffer(f"fused_gate_up_{name}", tensor, persistent=False)

    # `tp1_prefill.mlp_forward` mirrors this on TP1 layers: change both.
    def forward(
        self, x: torch.Tensor, x_scale: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.fused_gate_up and x_scale is not None:
            activated, activated_scale = torch.ops.aiter.minimax_m3_gate_up_swiglu(
                x,
                x_scale,
                self.gate_up_proj.weight,
                self.gate_up_proj.weight_scale,
                self.fused_gate_up_weight,
                self.fused_gate_up_scale,
                self.swiglu_limit,
            )
            return self.down_proj(activated, x_scale=activated_scale)
        gate_up = self.gate_up_proj(x, x_scale=x_scale)
        reduces_partials = self.gate_up_proj.splitk_consumer_max_m > 0 and (
            _linear_consumes_per_token_fp8(self.gate_up_proj)
        )
        if self.swiglu_quant_supported and _linear_consumes_per_token_fp8(
            self.down_proj
        ):
            swiglu_quant = (
                swiglu_oai_split_reducing_quant
                if reduces_partials
                else swiglu_oai_split_quant
            )
            act, act_scale = swiglu_quant(
                gate_up, self.swiglu_alpha, self.swiglu_beta, self.swiglu_limit
            )
            return self.down_proj(act, x_scale=act_scale)
        if reduces_partials:
            x = swiglu_oai_split_reducing(
                gate_up, self.swiglu_alpha, self.swiglu_beta, self.swiglu_limit
            )
            return self.down_proj(x)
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



@contextlib.contextmanager
def _tail_route_ids(topk_ids: torch.Tensor):
    """Name the routed call's top-k ids to the MoE tail launch (`moe_tail_ar.route_ids`),
    where that launch is registered; nothing otherwise."""
    try:
        moe_tail_ar = ext_kernels.load("minimax_m3.gfx1250.moe_tail_ar")
    except ImportError:
        moe_tail_ar = None
    if moe_tail_ar is None or not moe_tail_ar.LAUNCH_REGISTERED:
        yield
        return
    with moe_tail_ar.route_ids(topk_ids):
        yield


def _register_deferred_tail_launch() -> None:
    """gfx1250: GEMM2 + the deferred tail + the all-reduce in one launch (an extension's ``moe_tail_ar``,
    ``ext_kernels``); elsewhere, or without its kernels, the tail stays in the all-reduce as before (logged
    once)."""
    if not envs.ATOM_M3_MOE_TAIL_LAUNCH:
        _log_once(
            "moe_tail_launch",
            "MiniMax-M3: the one-launch MoE tail is switched off (ATOM_M3_MOE_TAIL_LAUNCH=0)",
        )
        return
    try:
        moe_tail_ar = ext_kernels.load("minimax_m3.gfx1250.moe_tail_ar")
        register_deferred_tail_launch = moe_tail_ar.register_deferred_tail_launch
        # the launch is built on aiter's grouped GEMM2 builder: an aiter whose
        # builder it was not written for must decline here, not at the first call
        ext_kernels.load("minimax_m3.gfx1250.kernels.moe_tail_ar")
    except (ImportError, AttributeError) as e:
        _log_once(
            "moe_tail_launch",
            f"MiniMax-M3: the one-launch MoE tail is not available ({e}); "
            "GEMM2 and the tail all-reduce run as separate launches",
            warn=True,
        )
        return
    if register_deferred_tail_launch():
        from atom.model_ops import moe as _moe_ops

        # where the launch stands against the shared expert's side stream
        join = envs.ATOM_M3_MOE_TAIL_JOIN
        if join not in ("ar", "first", "none"):
            raise ValueError(
                f"ATOM_M3_MOE_TAIL_JOIN={join!r}: expected 'ar', 'first' or 'none'"
            )
        moe_tail_ar.JOIN_FIRST_OK = join == "first"
        moe_tail_ar.ADDEND_POLL = join == "none"
        if join != "ar":
            # the fused-router path names its top-k ids to the launch (an aiter, or a
            # step, whose GEMM1 hands no route over): only where a tail behind the shared
            # expert's stream can take the held-back GEMM2 at all ('ar': it cannot,
            # and a GEMM2 held back for nothing is only issued later, from the
            # all-reduce call)
            _moe_ops.set_routed_ids_scope(_tail_route_ids)
        if join != "ar":
            _log_once(
                "moe_tail_join",
                "MiniMax-M3: the one-launch MoE tail "
                + (
                    "runs behind the shared expert's stream join"
                    if join == "first"
                    else "polls the shared expert's rows itself in recorded "
                    "decode graphs (no stream join in front of it)"
                )
                + f" (ATOM_M3_MOE_TAIL_JOIN={join})",
            )
        if join == "none":
            # Measured: at 16 users one decode step (1 request x 8 rows) sat in the
            # launch's wait until its bound ran out (257.6 s), in 2 of 2 runs at the
            # same point of the benchmark; a 1-user run of 48,627 steps had none. The
            # launch waits inside its kernel for rows that another stream of the same
            # GPU writes, and nothing orders that writer in front of it. The trigger
            # is not isolated.
            logger.warning(
                "ATOM_M3_MOE_TAIL_JOIN=none is for 1-user experiments only: the MoE "
                "tail launch waits in its kernel for the shared expert's rows from "
                "another stream of the same GPU, and at 16 users one decode step "
                "stalled for the wait's whole bound (257.6 s) in 2 of 2 runs. Use "
                "the default ('ar') for anything else."
            )

class MiniMaxM3MoE(nn.Module):
    """MiniMax-M3 routed MoE for MXFP4 checkpoints."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        params_dtype: torch.dtype | None = None,
        prefix: str = "",
        alt_stream: torch.cuda.Stream | None = None,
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
            layer_id=layer_id,
        )
        if hasattr(self.experts.quant_method, "intermediate_pad"):
            # MiniMax-M3 pads expert weights at load time; computing the full
            # padded intermediate avoids backend pad-skip precision issues.
            self.experts.quant_method.intermediate_pad = 0
        self.experts.swiglu_limit = getattr(config, "swiglu_limit", 7.0)
        self.fuse_shared_experts = (
            getattr(self.experts, "num_fused_shared_experts", 0) > 0
        )
        # TP MegaMoE: the shared expert in AITER's layout, and the backend
        # `initialize_sp_mega_moe` attaches.
        self.tp_mega = _tp_mega_layer(config, layer_id)
        self.tp_mega_shared: dict[str, torch.Tensor] | None = None
        self.tp_mega_backend = None
        # TP MegaMoE's decode-size steps (`tp_small_rows`) run aiter's chain of
        # ordinary launches (`MegaMoeTP.forward_small`), TP-partial: its
        # operands (`MegaMoeTP.small_weights`; None: the kernel on every step)
        # and (this block's layer, the next one) -- a tuple, so neither
        # registers as a submodule -- wired by the model where the next
        # layer's input norm can all-reduce this block's output.
        self.tp_small: dict[str, torch.Tensor] | None = None
        self.tp_small_layers: tuple[nn.Module, nn.Module] | None = None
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

        # Router GEMM + biased top-k in one aiter launch (bitwise the same
        # routing); FusedMoE says whether its routing and experts take it.
        self._front_fusion = bool(
            envs.ATOM_MINIMAX_M3_MOE_FRONT_FUSION
            and not self.tp_mega
            and hasattr(self.experts, "supports_fused_router")
            and self.experts.supports_fused_router(self.gate.weight)
        )

        # The routed scale and the shared add folded into the routed MoE's
        # gather-reduce. Python-side state, so only the paths that run eagerly
        # inside the dual-stream custom op take it (`_use_dual_stream`).
        self._glue_epilogue = (
            _moe_output_epilogue
            if (
                envs.ATOM_MINIMAX_M3_MOE_GLUE_FUSION
                and self.shared_experts is not None
                and isinstance(self.experts.quant_method, Mxfp4MoEMethod)
            )
            else None
        )
        # ATOM_MINIMAX_M3_MOE_TAIL_IN_AR: with the glue epilogue,
        # the gather-reduce (+ routed scale + shared add) is left to the all-reduce that reads this
        # layer's output (aiter `moe_defer_tail`); `_owner_layer` (set by the
        # decoder layer) tells whether anything else reads it (forward hooks).
        self._tail_in_ar = bool(
            envs.ATOM_MINIMAX_M3_MOE_TAIL_IN_AR
            and self._glue_epilogue is not None
            and tp_size > 1
            and get_pp_group().world_size == 1
        )
        if self._glue_epilogue is not None and getattr(self.experts, "use_ep", False):
            # EP decode: the glue epilogue's scale + add go into MegaMoE's combine launch
            _register_ep_combine_tail()
        if self._tail_in_ar:
            # gfx1250 TP4 decode: GEMM2 + this tail + the all-reduce in one launch (an extension's ``moe_tail_ar``)
            _register_deferred_tail_launch()
        self._owner_layer = None
        # ATOM_MINIMAX_M3_EP_TAIL_NORM: set by the model when the next layer's input
        # norm can take this layer's EP combine tail (`_defer_ep_tail_now`), and the
        # fewest rows it defers at (None: the kernel module's TAIL_NORM_MIN_ROWS)
        self._ep_tail_next = False
        self._ep_tail_min_rows: int | None = None
        # ATOM_MINIMAX_M3_MOE_TAIL_IN_NORM: set by the model when the next layer's
        # input norm can run this layer's gather-reduce (`_defer_norm_tail_now`)
        self._norm_tail_next = False
        # ATOM_MINIMAX_M3_NORM_FP4_ROWS: the post-attention norm writes the routed
        # experts' MXFP4 rows (mono/gfx1250/gemma_norm.py); set by the model
        self._norm_fp4_rows = False
        # ATOM_MINIMAX_M3_MOE_ROUTED_FIRST: the router launches before the shared
        # MLP's kernels (dual stream + glue epilogue + fused router only).
        self._routed_first = bool(
            envs.ATOM_MINIMAX_M3_MOE_ROUTED_FIRST
            and self._glue_epilogue is not None
            and self._front_fusion
        )
        # The shared MLP is independent of the routed branch: overlap the two
        # on ``alt_stream`` (`maybe_dual_stream_forward`'s contract). Not under
        # TP MegaMoE (its op takes the shared expert itself) nor TBO.
        self.alt_stream = alt_stream
        self.prefix = prefix
        self._use_dual_stream = False
        self._dual_stream_token_threshold = envs.ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD
        self._dual_stream_decode_token_threshold = self._dual_stream_token_threshold
        if (
            self.shared_experts is not None
            and alt_stream is not None
            and not self.tp_mega
            and self._dual_stream_token_threshold > 0
            and not _enable_tbo()
        ):
            self._use_dual_stream = True
            context = get_current_atom_config().compilation_config
            context.static_forward_context[prefix] = self
        # ATOM_M3_NORM_ROUTER_FUSION: the post-attention norm runs in the router's
        # launch (`norm_moe_forward`); the routed-first dual stream with the glue
        # epilogue and the fused router is the path it is written for.
        self.norm_router_fusion = bool(
            envs.ATOM_M3_NORM_ROUTER_FUSION
            and envs.ATOM_M3_TP1_NORM_MXFP8
            and self._use_dual_stream
            and self._routed_first
            and self._front_fusion
            and self._glue_epilogue is not None
        )
        # ATOM_M3_SP_MOE_FRONT (1 or 2): the MoE front on the rows this rank owns after the
        # post-attention reduce-scatter, see sp_front_forward. The layer takes it on its
        # sequence-parallel path only (_forward_sp_ar); whether a call is in the
        # sequence-parallel range is decided per call, from shapes.
        experts = self.experts
        self.sp_front = 0
        if (
            envs.ATOM_M3_SP_MOE_FRONT in (1, 2)
            and not self.tp_mega
            and self.shared_experts is not None
            and not self.fuse_shared_experts
            and isinstance(experts.quant_method, Mxfp4MoEMethod)
            and experts.scoring_func == "sigmoid"
            and not experts.use_grouped_topk
            and experts.custom_routing_function is None
            and experts.num_fused_shared_experts == 0
            and experts.balance_router_logits is None
            and experts.dp_size == 1
        ):
            self.sp_front = int(envs.ATOM_M3_SP_MOE_FRONT)
            get_current_atom_config().compilation_config.static_forward_context[
                prefix
            ] = self
        self._sp_front_quant = None  # mode 2's consumers, checked once loaded
        # ATOM_M3_MEGA_FUSED_SHARED: the MXFP8 shared expert runs inside aiter's
        # EP MegaMoE (gate/up in its stage-1 kernel, down beside GEMM2) instead of
        # on ``alt_stream``; the glue epilogue still adds its output in the combine
        # tail. Its weights are laid out at load (`_prepare_fused_shared`), the
        # transport checked on the first call (`_fused_shared_ready`); either
        # refusing leaves the layer on the second stream.
        self._fused_shared = bool(
            envs.ATOM_M3_MEGA_FUSED_SHARED
            and self._use_dual_stream
            and self._glue_epilogue is not None
            and getattr(self.experts, "use_ep", False)
            and not self.fuse_shared_experts
        )
        self._fsh: dict[str, torch.Tensor] | None = None
        self._fsh_ready: bool | None = None
        # ATOM_M3_MEGA_SHARED_INSIDE: the MXFP8 shared expert, the routed scale and
        # the add all run inside aiter's EP MegaMoE (forward(shared_experts=,
        # routed_scale=)), which returns routed_scale * routed + shared: no
        # ``alt_stream`` MLP, no scale or add launch of the block's, no glue
        # epilogue needed. The same prepared weights as ATOM_M3_MEGA_FUSED_SHARED
        # (which wins when both are set and is unchanged); a refusal at load or on
        # the first call leaves the layer on its usual path.
        self._shared_inside = bool(
            envs.ATOM_M3_MEGA_SHARED_INSIDE
            and not self._fused_shared
            and self._use_dual_stream
            and getattr(self.experts, "use_ep", False)
            and not self.fuse_shared_experts
        )
        self._shared_inside_ok: bool | None = None

    def process_weights_after_loading(self) -> None:
        """TP MegaMoE's copy of the shared expert, or (ATOM_M3_MEGA_FUSED_SHARED)
        EP MegaMoE's. The loader processes a parent before its children, so the
        MLP still holds checkpoint bytes."""
        if getattr(self, "_fused_shared", False) or getattr(
            self, "_shared_inside", False
        ):
            # (a refusal leaves `_fsh` None, which keeps either switch off the layer)
            self._prepare_fused_shared()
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

    def _prepare_fused_shared(self) -> None:
        """ATOM_M3_MEGA_FUSED_SHARED: the shared expert's weights as aiter's
        ``SharedExperts`` takes them -- gate/up rows interleaved, preshuffled,
        1x32 scales in the n32k4 layout; a layout of the checkpoint bytes, no
        requantization (`mega_shared_experts.prepare_shared_expert`). A second
        copy beside the MLP's own (~58 MB a layer), which keeps serving any call
        MegaMoE does not take."""
        from atom.model_ops.fused_moe.mega_shared_experts import (
            FusedSharedRefused,
            prepare_shared_expert,
        )

        gate_up, down = self.shared_experts.gate_up_proj, self.shared_experts.down_proj
        try:
            if not (
                _linear_consumes_mxfp8(gate_up) and _linear_consumes_mxfp8(down)
            ):
                raise FusedSharedRefused("the shared expert is not a native MXFP8 MLP")
            fsh = prepare_shared_expert(
                gate_up.weight.data,
                gate_up.weight_scale.data,
                down.weight.data,
                down.weight_scale.data,
            )
        except FusedSharedRefused as why:
            _log_once(
                f"fsh_refused_{why}",
                "MiniMax-M3 MoE: the shared expert stays on the second stream "
                f"(ATOM_M3_MEGA_FUSED_SHARED refused: {why})",
                warn=True,
            )
            self._fused_shared = False
            return
        # Buffers, so `named_buffers()` (weight manifest, IPC transfer) sees them.
        for name, tensor in fsh.items():
            self.register_buffer(f"fsh_{name}", tensor, persistent=False)
        self._fsh = fsh

    def _fused_shared_ready(self) -> bool:
        """Whether this layer's routed MoE is the EP MegaMoE that takes the
        shared expert (decided on the first call, before any capture)."""
        if self._fsh_ready is None:
            from atom.model_ops.fused_moe.mori_v2_prepare_finalize import (
                MoriV2ModularKernel,
                mega_takes_fused_shared,
            )

            kernel = getattr(self.experts.quant_method, "fused_experts", None)
            why = (
                "the routed experts are not MoriV2's MegaMoE"
                if not isinstance(kernel, MoriV2ModularKernel)
                else mega_takes_fused_shared(
                    getattr(kernel.prepare_finalize, "mega", None)
                )
            )
            self._fsh_ready = why is None
            _log_once(
                f"fsh_{why}",
                "MiniMax-M3 MoE: the MXFP8 shared expert runs inside MegaMoE "
                "(ATOM_M3_MEGA_FUSED_SHARED)"
                if why is None
                else f"MiniMax-M3 MoE: the shared expert stays on the second stream ({why})",
                warn=why is not None,
            )
        return self._fsh_ready

    def _shared_inside_ready(self) -> bool:
        """Whether this layer's routed MoE is an EP MegaMoE that runs the shared
        expert, the routed scale and the add itself (decided on the first call,
        before any capture)."""
        if self._shared_inside_ok is None:
            from atom.model_ops.fused_moe.mori_v2_prepare_finalize import (
                MoriV2ModularKernel,
                mega_runs_shared_inside,
            )

            kernel = getattr(self.experts.quant_method, "fused_experts", None)
            why = (
                "the routed experts are not MoriV2's MegaMoE"
                if not isinstance(kernel, MoriV2ModularKernel)
                else mega_runs_shared_inside(
                    getattr(kernel.prepare_finalize, "mega", None)
                )
            )
            self._shared_inside_ok = why is None
            _log_once(
                f"shared_inside_{why}",
                (
                    "MiniMax-M3 MoE: MegaMoE runs the MXFP8 shared expert, the routed "
                    "scale and the add (ATOM_M3_MEGA_SHARED_INSIDE)"
                    if why is None
                    else "MiniMax-M3 MoE: ATOM_M3_MEGA_SHARED_INSIDE is not used "
                    f"({why}); the shared expert stays where it was"
                ),
                warn=why is not None,
            )
        return self._shared_inside_ok

    def _shared_inside_forward(
        self,
        hidden_states: torch.Tensor,
        shared_in: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        """The block as one MegaMoE call (ATOM_M3_MEGA_SHARED_INSIDE): the shared
        expert's prepared ``SharedExperts`` and the routed scale handed to it, its
        return ``routed_scale * routed + shared``. The router's top-k weights go
        in as they are (not pre-multiplied by the scale); nothing is scaled or
        added here and no second stream is touched."""
        SharedExperts = ext_kernels.aiter("ops.flydsl.shared_expert").SharedExperts

        from atom.model_ops.fused_moe.mega_shared_experts import mega_shared_inside

        if shared_in is None:
            from atom.model_ops.blockscale import quantize_fp8

            # the group-32 E8M0 quant the norm's MXFP8 output and gate_up's own make
            shared_in = quantize_fp8(hidden_states.contiguous())
        x, x_scale = shared_in
        fsh = self._fsh
        shared = SharedExperts(
            x.contiguous(),
            x_scale.contiguous().view(torch.uint8),
            fsh["w1"],
            fsh["w1_scale"],
            fsh["w2"],
            fsh["w2_scale"],
        )
        with mega_shared_inside(shared, self._routed_scale()) as pending:
            output = self._route_and_experts(hidden_states)
        if not pending.consumed:
            raise RuntimeError(
                "ATOM_M3_MEGA_SHARED_INSIDE: the routed MoE did not take the shared "
                "expert, so the block's output has neither it nor the routed scale"
            )
        return output

    def _fused_shared_forward(
        self,
        hidden_states: torch.Tensor,
        shared_in: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        """The block on one stream: the shared expert's prepared ``SharedExperts``
        handed to MegaMoE, its output (written by MegaMoE before the combine) the
        glue epilogue's addend, so the combine tail adds it after the routed scale
        as it added the second stream's."""
        SharedExperts = ext_kernels.aiter("ops.flydsl.shared_expert").SharedExperts

        from atom.model_ops.fused_moe.mega_shared_experts import mega_fused_shared

        if shared_in is None:
            from atom.model_ops.blockscale import quantize_fp8

            # the group-32 E8M0 quant the norm's MXFP8 output and gate_up's own make
            shared_in = quantize_fp8(hidden_states.contiguous())
        x, x_scale = shared_in
        fsh = self._fsh
        shared = SharedExperts(
            x.contiguous(),
            x_scale.contiguous().view(torch.uint8),
            fsh["w1"],
            fsh["w1_scale"],
            fsh["w2"],
            fsh["w2_scale"],
        )
        with mega_fused_shared(shared) as pending:
            output = self._routed_plus_shared(hidden_states, shared.output[0])
        if not pending.consumed:
            raise RuntimeError(
                "ATOM_M3_MEGA_FUSED_SHARED: the routed MoE did not take the shared "
                "expert, so its output was never written"
            )
        return output

    def _tp_small_weights(self, gate_up, down) -> dict[str, torch.Tensor] | None:
        """`MegaMoeTP.small_weights` of this block: what its decode-size chain
        keeps of the shared expert and the router. None: switched off, an
        unpaired block, or an aiter / GPU without the chain."""
        bias = getattr(self, "e_score_correction_bias", None)
        aiter = _mega_moe_tp()
        if (
            not envs.ATOM_M3_TP_SMALL_MOE
            or bias is None
            or aiter is None
            or self.tp_small_layers is None
            # (an overridden clamp, top-k or expert count: only the MegaMoE
            # kernel takes them)
            or self.experts.swiglu_limit != TP_SMALL_SWIGLU_LIMIT
            or self.experts.top_k != TP_SMALL_TOP_K
            or self.experts.global_num_experts != TP_SMALL_EXPERTS
            or self.experts.scoring_func != "sigmoid"
        ):
            return None
        small = aiter.small_weights(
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
        micro-batches would share the chain's buffers) and not where a hook
        reads this block's output as all-reduced (a DSpark tap on this layer,
        a pre-hook on the next). A pure function of the step, so
        `tp_mega_forward` and `tp_mega_next_norm` agree without any state."""
        if self.tp_small is None:
            return False
        layer, nxt = self.tp_small_layers
        hooked = layer._forward_hooks or nxt._forward_pre_hooks
        return (
            _mega_moe_tp().small_ok(rows) and not ubatching.tbo_active() and not hooked
        )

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
        MegaMoE on every step."""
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
        elif not _tp_small_norm_ok(nxt):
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
        """The next layer's input add + norm of this block's output (behind the
        custom ops `tp_mega_next_norm` / `tp_mega_next_norm_mxfp8`): with the
        all-reduce fused in on a step `tp_small_rows` left TP-partial, without
        it on a MegaMoE step. ``mxfp8``: the norm that also quantizes to MXFP8
        -> (codes, scales, residual)."""
        norm = self.tp_small_layers[1].input_layernorm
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
    # `tp1_prefill.moe_ffn` on TP1 layers: change all three.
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

    def _forward(
        self,
        hidden_states: torch.Tensor,
        shared_in: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        routed_output = self._route_and_experts(hidden_states)
        shared_output = None
        if self.shared_experts is not None:
            shared_output = _shared_mlp(self.shared_experts, hidden_states, shared_in)
        return self.combine(routed_output, shared_output)

    def combine(
        self, routed_output: torch.Tensor, shared_output: torch.Tensor | None
    ) -> torch.Tensor:
        """The routed experts' output scaled, plus the shared expert's, in place on
        ``routed_output`` (SP prefill's FlyDSL chain output too)."""
        if not self.fuse_shared_experts and self.routed_scaling_factor != 1.0:
            routed_output.mul_(self.routed_scaling_factor)
        if shared_output is not None:
            routed_output.add_(shared_output)
        return routed_output

    def _routed_scale(self) -> float:
        if not self.fuse_shared_experts and self.routed_scaling_factor != 1.0:
            return float(self.routed_scaling_factor)
        return 1.0

    def _scale_routed(self, routed_output: torch.Tensor) -> torch.Tensor:
        scale = self._routed_scale()
        if scale != 1.0:
            routed_output = routed_output * scale
        return routed_output

    def _route_and_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The routed experts' TP-partial output, before the routed scale."""
        # the MXFP4 rows this layer's post-attention norm wrote, where it does
        rows = (
            gemma_norm.fp4_rows_for(hidden_states)
            if self._norm_fp4_rows
            else contextlib.nullcontext()
        )
        with rows:
            if self._front_fusion:
                return self.experts.forward_fused_router(
                    hidden_states, self.gate.weight
                )
            router_logits = self.gate(hidden_states)
            return self.experts(
                hidden_states=hidden_states, router_logits=router_logits
            )

    def _defer_tail_now(self, hidden_states: torch.Tensor) -> bool:
        """Whether this call's routed tail may go to the next all-reduce: the flag,
        a decode-sized call, and nothing but the next layer's input AR (or the
        final norm's) reading this layer's output: no forward hook on this layer,
        no forward pre-hook on the next one (DSpark / Eagle3 taps), no global
        module hook."""
        if not self._tail_in_ar or hidden_states.shape[0] > _TAIL_IN_AR_MAX_ROWS:
            return False
        from torch.nn.modules import module as _nn_module

        if _nn_module._global_forward_hooks or _nn_module._global_forward_pre_hooks:
            return False
        owner = self._owner_layer() if self._owner_layer is not None else None
        if owner is None:
            return False
        if owner._forward_hooks and not (
            len(owner._forward_hooks) == 1 and owner.tap_via_next_ar(hidden_states.shape[0])
        ):
            # a reader of this layer's output besides the next all-reduce; the layer's own DSpark
            # tap is not one when the next all-reduce writes it (tap_via_next_ar)
            return False
        nxt = getattr(owner, "_next_layer", None)
        nxt = nxt() if nxt is not None else None
        return nxt is None or not nxt._forward_pre_hooks

    def _defer_ep_tail_now(self, hidden_states: torch.Tensor) -> bool:
        """Whether this call's EP combine tail may run in the next layer's input norm
        (ATOM_MINIMAX_M3_EP_TAIL_NORM): that norm is the output's only reader -- a
        call of tail_max_tokens() rows at most and TAIL_NORM_MIN_ROWS at least (fewer
        ran faster as the plain tail + norm on DP4 / EP4;
        ATOM_MINIMAX_M3_EP_TAIL_NORM_MIN_ROWS moves the bound), a next layer that takes
        it, no hook on this layer (a DSpark tap reads the layer's output) or on the next
        one, no global module hook."""
        if not getattr(self, "_ep_tail_next", False):
            return False
        from torch.nn.modules import module as _nn_module

        from atom.models.minimax_m3.mono.gfx1250.ep_combine_tail import (
            TAIL_NORM_MIN_ROWS,
            tail_max_tokens,
        )

        min_rows = getattr(self, "_ep_tail_min_rows", None) or TAIL_NORM_MIN_ROWS
        if not min_rows <= hidden_states.shape[0] <= tail_max_tokens():
            return False
        if _nn_module._global_forward_hooks or _nn_module._global_forward_pre_hooks:
            return False
        owner = self._owner_layer() if self._owner_layer is not None else None
        if owner is None or owner._forward_hooks:
            return False
        nxt = getattr(owner, "_next_layer", None)
        nxt = nxt() if nxt is not None else None
        return (
            nxt is not None
            and getattr(nxt, "_ep_tail_norm", False)
            and not nxt._forward_pre_hooks
        )

    def _defer_norm_tail_now(self, hidden_states: torch.Tensor) -> bool:
        """Whether this call's gather-reduce may run in the next layer's input norm
        (ATOM_MINIMAX_M3_MOE_TAIL_IN_NORM): that norm is the output's only reader --
        no hook on this layer (a DSpark tap reads its output) or on the next one, no
        global module hook -- and the step is no longer than its kernel takes."""
        from torch.nn.modules import module as _nn_module

        if hidden_states.shape[0] > gemma_norm.MAX_ROWS:
            return False
        if _nn_module._global_forward_hooks or _nn_module._global_forward_pre_hooks:
            return False
        owner = self._owner_layer() if self._owner_layer is not None else None
        if owner is None or owner._forward_hooks:
            return False
        nxt = getattr(owner, "_next_layer", None)
        nxt = nxt() if nxt is not None else None
        return nxt is not None and not nxt._forward_pre_hooks

    def _routed_plus_shared(
        self,
        hidden_states: torch.Tensor,
        shared_output: torch.Tensor | None,
        before_add=None,
        launch_shared=None,
        route_and_experts=None,
    ) -> torch.Tensor:
        """`_scale_routed(routed) + shared_output` with the scale and the add in
        the routed MoE's gather-reduce when aiter takes the epilogue; `before_add`
        (the wait for the stream producing `shared_output`) runs right before
        that launch, or before the separate add when it did not.

        `launch_shared` (ATOM_MINIMAX_M3_MOE_ROUTED_FIRST, `shared_output` None):
        launches the shared MLP and returns its output; it runs right after the
        router launch (or after the routed MoE when no router hook ran).
        ATOM_MINIMAX_M3_MOE_TAIL_IN_AR: the gather-reduce may be deferred into
        the all-reduce that reads the returned (then unwritten) tensor.
        `route_and_experts`: the routed branch in place of `_route_and_experts`."""
        if route_and_experts is None:
            route_and_experts = self._route_and_experts
        defer = getattr(self, "_tail_in_ar", False) and self._defer_tail_now(
            hidden_states
        )
        defer_ep = getattr(self, "_ep_tail_next", False) and self._defer_ep_tail_now(
            hidden_states
        )
        # one deferral at a time: the EP tail's (next input norm) over the TP4 all-reduce's
        defer = defer and not defer_ep
        # TP 1, one rank a MoE: the same deferral, taken by the next input norm
        defer = defer or (
            self._norm_tail_next and self._defer_norm_tail_now(hidden_states)
        )
        with self._glue_epilogue(
            shared_output, self._routed_scale(), before=before_add
        ) as epilogue:
            with contextlib.ExitStack() as stack:
                if defer_ep:
                    from atom.models.minimax_m3.mono.gfx1250.ep_combine_tail import (
                        defer_to_next_norm,
                    )

                    stack.enter_context(defer_to_next_norm())
                if launch_shared is not None:

                    def _after_router():
                        epilogue.addend = launch_shared()
                        _log_once(
                            "routed_first",
                            "MiniMax-M3 MoE: the shared MLP is launched after the router "
                            "(ATOM_MINIMAX_M3_MOE_ROUTED_FIRST)",
                        )

                    stack.enter_context(moe_after_router_hook(_after_router))
                scope = stack.enter_context(_moe_defer_tail()) if defer else None
                routed_output = route_and_experts(hidden_states)
            if scope is not None and scope.deferred is None:
                _log_once(
                    f"nodefer_{hidden_states.shape[0]}",
                    f"MiniMax-M3 MoE: tail not deferred at {hidden_states.shape[0]} rows "
                    f"(epilogue consumed {epilogue.consumed}, addend "
                    f"{None if epilogue.addend is None else tuple(epilogue.addend.shape)})",
                    warn=True,
                )
            if scope is not None and scope.deferred is not None:
                _log_once(
                    "tail_in_ar",
                    "MiniMax-M3 MoE: the gather-reduce (+ routed scale + shared add) is "
                    + (
                        "deferred into the next input norm (ATOM_MINIMAX_M3_MOE_TAIL_IN_NORM, "
                        if self._norm_tail_next
                        else "deferred into the next all-reduce (ATOM_MINIMAX_M3_MOE_TAIL_IN_AR, "
                    )
                    + f"first at {hidden_states.shape[0]} rows)",
                )
            if launch_shared is not None and epilogue.addend is None:
                # No router launch ran the hook: the shared MLP after the routed one.
                epilogue.addend = launch_shared()
        if epilogue.consumed:
            return routed_output
        if before_add is not None:
            before_add()
        if launch_shared is not None:
            shared_output = epilogue.addend
        return self._scale_routed(routed_output) + shared_output

    def routed_expert_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run the routed E128/top-4 branch and keep its TP-partial output."""
        return self._scale_routed(self._route_and_experts(hidden_states))

    def takes_shared_mxfp8_input(self) -> bool:
        """Whether `forward` can take the shared expert's MXFP8 input from the
        caller (`shared_x`, `shared_x_scale`): a separate shared MLP whose gate_up
        is a native MXFP8 linear, not fused into the routed experts or served by
        TP MegaMoE."""
        return (
            self.shared_experts is not None
            and not self.fuse_shared_experts
            and not self.tp_mega
            and _linear_consumes_mxfp8(self.shared_experts.gate_up_proj)
        )

    def single_stream_moe_forward(
        self,
        hidden_states: torch.Tensor,
        shared_in: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        out = self._single_stream_moe_forward(hidden_states, shared_in)
        if getattr(self, "_use_dual_stream", False):
            # reached through the dual-stream op only (eager): its DSpark tap as there
            out = self._tap_to_next_ar(out)
        return out

    def _single_stream_moe_forward(
        self,
        hidden_states: torch.Tensor,
        shared_in: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        hidden_states = hidden_states.view(-1, orig_shape[-1])
        if _shared_inside_serves(self, hidden_states):
            # ATOM_M3_MEGA_SHARED_INSIDE: MegaMoE returns the block's output
            return self._shared_inside_forward(hidden_states, shared_in).view(
                orig_shape
            )
        if _fused_shared_serves(self, hidden_states):
            return self._fused_shared_forward(hidden_states, shared_in).view(orig_shape)
        if getattr(self, "_glue_epilogue", None) is not None and self._use_dual_stream:
            # Reached only from the dual-stream op (eager), see `_glue_epilogue`.
            shared_output = _shared_mlp(self.shared_experts, hidden_states, shared_in)
            return self._routed_plus_shared(hidden_states, shared_output).view(
                orig_shape
            )
        return self._forward(hidden_states, shared_in).view(orig_shape)

    def _front_moe_forward(self, hidden_states: torch.Tensor, front) -> torch.Tensor:
        """One stream, after the layer's MoE-front launch (launch A ``mf``): it routed
        `hidden_states` (its own output), wrote their MXFP4 rows and ran the shared
        expert. The routed experts take its routes and rows; its shared output is the
        gather's addend with no join, so the deferred tail may run in the next
        all-reduce's launch (aiter ``moe_tail_ar``). Production's bits."""
        MoeRouterQuantRows = ext_kernels.aiter(
            "ops.flydsl.grouped_moe_gfx1250"
        ).MoeRouterQuantRows
        moe_router_quant_rows = ext_kernels.aiter(
            "ops.flydsl.grouped_moe_gfx1250"
        ).moe_router_quant_rows

        rows = MoeRouterQuantRows(front.xq, front.xs)
        routing = (front.topk_weights, front.topk_ids)

        def route_and_experts(x: torch.Tensor) -> torch.Tensor:
            with moe_router_quant_rows(front.topk_ids, rows), _tail_route_ids(
                front.topk_ids
            ):
                return self.experts.forward_impl(x, None, routing=routing)

        # reached only after the extension's MF launch ran this layer's front
        shared_down_registry = ext_kernels.load("minimax_m3.launch_a.mf").shared_down_registry

        before_add = None
        if front.shared.data_ptr() in shared_down_registry():
            # The launch ran router + gate_up only; the shared down runs in P6's tail
            # launch, which drops this `before` unrun. Every other reader of the addend
            # runs it first: production's down into the addend (same bytes).
            down = self.shared_experts.down_proj

            def before_add():
                front.shared.copy_(
                    down(
                        front.h.view(down.weight.dtype),
                        x_scale=front.hs.view(torch.float8_e8m0fnu),
                    )
                )

        if envs.ATOM_M3_MF_CHECK:
            self._mf_check(hidden_states, front, before_add, route_and_experts)
        return self._routed_plus_shared(
            hidden_states,
            front.shared,
            before_add=before_add,
            route_and_experts=route_and_experts,
        )

    def _mf_check(
        self, hidden_states: torch.Tensor, front, before_add, route_and_experts
    ) -> None:
        """ATOM_M3_MF_CHECK (diagnostic, eager calls only, twice a layer): the front
        launch's routes and shared output against production's kernels on the same
        rows (the router GEMM + `select_experts`; the shared MLP), then the whole
        MoE output of the front's routed path against production's (its fused
        router and experts), both with the tail written at once; logged."""
        if torch.cuda.is_current_stream_capturing() or getattr(self, "_mf_checks", 0) >= 2:
            return
        self._mf_checks = getattr(self, "_mf_checks", 0) + 1
        rows = hidden_states.shape[0]
        w_ref, ids_ref = self.experts.quant_method.select_experts(
            self.experts, hidden_states, self.gate(hidden_states)
        )
        ids = front.topk_ids[:rows].to(torch.int64)
        ids_ref = ids_ref[:rows].to(torch.int64)
        o1, o2 = ids.argsort(dim=1), ids_ref.argsort(dim=1)
        w = front.topk_weights[:rows].float().gather(1, o1).contiguous()
        w_ref32 = w_ref[:rows].float().gather(1, o2).contiguous()
        id_diff = int((ids.gather(1, o1) != ids_ref.gather(1, o2)).sum())
        order_diff = int((ids != ids_ref).sum())
        w_bits = int((w.view(torch.int32) != w_ref32.view(torch.int32)).sum())
        w_max = float((w - w_ref32).abs().max())
        if before_add is not None:
            before_add()  # router + gate_up only: production's down on the launch's h
        ref = _shared_mlp(self.shared_experts, hidden_states, None)
        mine = front.shared[:rows].contiguous()
        s_bits = int((mine.view(torch.int16) != ref.contiguous().view(torch.int16)).sum())
        s_max = float((mine.float() - ref.float()).abs().max())
        # production's fused router launch on the same rows: its routes in ITS order
        # (the gather sums a row's routes in route order)
        try:
            from atom.model_ops import moe as _moe_ops

            split_k = _moe_ops._router_split_k(
                rows,
                self.gate.weight.shape[0],
                hidden_states.shape[1],
                str(torch.bfloat16),
                str(torch.bfloat16),
            )
            fr = _moe_ops._flydsl_moe_router_topk(
                hidden_states,
                self.gate.weight,
                self.experts.e_score_correction_bias,
                self.experts.top_k,
                split_k,
                need_renorm=self.experts.renormalize,
                routed_scaling_factor=1.0,
                num_valid_rows=_moe_ops.pass_scheduled_tokens_gpu(rows),
            )
            f_ids = fr[1][:rows].to(torch.int64)
            f_w = fr[0][:rows].float().contiguous()
            m_w = front.topk_weights[:rows].float().contiguous()
            fused = (
                f"fused router: ids differing in order {int((ids != f_ids).sum())} of "
                f"{ids.numel()}, weights in order differing "
                f"{int((m_w.view(torch.int32) != f_w.view(torch.int32)).sum())}, "
                f"row 0 ids mine {front.topk_ids[0].tolist()} fused {fr[1][0].tolist()}"
            )
        except Exception as e:  # noqa: BLE001 - diagnostic only
            fused = f"fused router: not compared ({type(e).__name__}: {e})"
        # the whole MoE output, the tail written at once on both paths
        tail_in_ar, self._tail_in_ar = self._tail_in_ar, False
        try:
            out_mine = self._routed_plus_shared(
                hidden_states, front.shared, route_and_experts=route_and_experts
            ).clone()
            out_ref = self._routed_plus_shared(hidden_states, ref).clone()
        finally:
            self._tail_in_ar = tail_in_ar
        o_bits = int(
            (out_mine.contiguous().view(torch.int16) != out_ref.contiguous().view(torch.int16)).sum()
        )
        o_max = float((out_mine.float() - out_ref.float()).abs().max())
        o_rows = int(
            (out_mine.contiguous().view(torch.int16) != out_ref.contiguous().view(torch.int16))
            .any(dim=-1)
            .sum()
        )
        logging.getLogger("atom").warning(
            f"MiniMax-M3 MoE front check ({getattr(self, 'prefix', '?')}, {rows} rows, "
            f"down {'production' if before_add is not None else 'in launch'}): "
            f"route ids differing {id_diff} of {ids.numel()} (in order {order_diff}), "
            f"route weights differing {w_bits} (max abs {w_max:.3e}, ref dtype {w_ref.dtype}); "
            f"shared output words differing {s_bits} of {mine.numel()} (max abs {s_max:.3e}); "
            f"MoE output words differing {o_bits} of {out_mine.numel()} in {o_rows} rows "
            f"(max abs {o_max:.3e}); {fused}"
        )

    def _tap_to_next_ar(self, output: torch.Tensor) -> torch.Tensor:
        """DSpark tap on this layer (``MiniMaxM3DecoderLayer.tap_via_next_ar``): the tap is
        the residual stream after the layer, which the all-reduce consuming ``output`` (the
        next layer's input AR + norm, or the final norm's) computes as its residual output.
        Hand it the tap buffer rows the drafter's hook would have written (inside
        ``keep_taps``: their stand-in, which keeps that output instead of a copy)."""
        owner = self._owner_layer() if self._owner_layer is not None else None
        if owner is None or not owner.tap_via_next_ar(output.shape[0]):
            return output
        register_residual_tap = ext_kernels.aiter(
            "ops.flydsl.moe_deferred_tail"
        ).register_residual_tap
        from atom.utils.forward_context import get_forward_context

        ctx = get_forward_context().context
        tokens = ctx.ubatch_token_order
        if tokens is None:
            offset = ctx.ubatch_token_offset
            tokens = slice(offset, offset + output.shape[0])
        register_residual_tap(output, tap_sink(owner._tap_buf), tokens)
        _log_once(
            "tap_via_ar",
            "MiniMax-M3: DSpark taps written by the next all-reduce's residual output "
            f"(first at {output.shape[0]} rows)",
        )
        return output

    def dual_stream_moe_forward(
        self,
        hidden_states: torch.Tensor,
        shared_in: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """``_dual_stream_moe_forward``, then this layer's DSpark tap handed to the next
        all-reduce (``_tap_to_next_ar``) on every path."""
        return self._tap_to_next_ar(
            self._dual_stream_moe_forward(hidden_states, shared_in)
        )

    def _dual_stream_moe_forward(
        self,
        hidden_states: torch.Tensor,
        shared_in: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Overlap the independent shared MLP with the routed MoE branch (or,
        with the shared fold, run it inside the routed MoE's launches; or, after
        the layer's MoE-front launch, on one stream)."""
        orig_shape = hidden_states.shape
        hidden_states = hidden_states.view(-1, orig_shape[-1])
        front = launch_a.take_moe_front(self, hidden_states)
        if front is not None:
            return self._front_moe_forward(hidden_states, front).view(orig_shape)
        if _shared_inside_serves(self, hidden_states):
            # ATOM_M3_MEGA_SHARED_INSIDE: no second stream, no scale or add here
            return self._shared_inside_forward(hidden_states, shared_in).view(
                orig_shape
            )
        if _fused_shared_serves(self, hidden_states):
            # ATOM_M3_MEGA_FUSED_SHARED: no second stream, the shared expert is MegaMoE's
            return self._fused_shared_forward(hidden_states, shared_in).view(orig_shape)
        current_stream = torch.cuda.current_stream()
        alt_stream = self.alt_stream

        if (
            getattr(self, "_routed_first", False)
            and getattr(self, "_glue_epilogue", None) is not None
        ):
            # The shared MLP forks here as before but is launched after the router,
            # so the router is the fork's first dependent launch (a captured graph
            # keeps it on this stream).
            fork = torch.cuda.Event()
            fork.record(current_stream)
            launched = []

            def launch_shared() -> torch.Tensor:
                alt_stream.wait_event(fork)
                with torch.cuda.stream(alt_stream):
                    launched.append(
                        _shared_mlp(self.shared_experts, hidden_states, shared_in)
                    )
                return launched[0]

            output = self._routed_plus_shared(
                hidden_states,
                None,
                before_add=lambda: current_stream.wait_stream(alt_stream),
                launch_shared=launch_shared,
            )
            launched[0].record_stream(current_stream)
            return output.view(orig_shape)

        alt_stream.wait_stream(current_stream)
        with torch.cuda.stream(alt_stream):
            shared_output = _shared_mlp(self.shared_experts, hidden_states, shared_in)

        if getattr(self, "_glue_epilogue", None) is not None:
            # The join moves to right before the gather-reduce that adds it.
            # ATOM_MINIMAX_M3_MOE_EARLY_JOIN=1 (diagnostic): join right here instead,
            # before any routed launch (the routed path then waits for the shared MLP).
            if _EARLY_JOIN:
                current_stream.wait_stream(alt_stream)
            output = self._routed_plus_shared(
                hidden_states,
                shared_output,
                before_add=(
                    None
                    if _EARLY_JOIN
                    else (lambda: current_stream.wait_stream(alt_stream))
                ),
            )
            shared_output.record_stream(current_stream)
            return output.view(orig_shape)

        routed_output = self.routed_expert_forward(hidden_states)
        current_stream.wait_stream(alt_stream)
        shared_output.record_stream(current_stream)
        return (routed_output + shared_output).view(orig_shape)

    def norm_moe_forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(MoE output, residual out) of the post-attention norm (TP 1: residual
        add + Gemma RMSNorm, ``weight`` / ``eps``) followed by this block, with
        the norm in the router's launch (ATOM_M3_NORM_ROUTER_FUSION). The
        decoder layer's ``gemma_rms_norm_bf16_and_mxfp8`` + ``forward(normed,
        shared_x=...)``, same bytes:

        * the shared expert's stream forks before the norm and runs the norm
          kernel itself for the shared expert's MXFP8 input (its other outputs
          discarded), then the shared MLP, as early as before;
        * the main stream's router launch writes the normalized rows (the
          routed MoE's input) and the residual out, then routes them (aiter
          ``flydsl_moe_norm_router_topk``), or, where aiter does not take the
          launch, runs the norm kernel first (`RouterNorm.run_plain`).

        Steps the routed-first dual stream does not serve run the two-launch
        path.

        With ATOM_M3_MEGA_FUSED_SHARED serving the call there is no second
        stream to run the norm kernel for the shared expert's MXFP8 input: the
        router launch writes that copy too (`_fused_shared_norm_moe`)."""
        shape = hidden_states.shape
        x = hidden_states.view(-1, shape[-1])
        res = residual.view(-1, shape[-1])
        weight = weight.detach()  # the layer norm's Parameter (as its `.data`)
        if _fused_shared_serves(self, x):
            out, residual_out = self._fused_shared_norm_moe(x, res, weight, eps)
            return out.view(shape), residual_out.view(shape)
        if not _module_dispatch_ops._dual_stream_is_active(self, x.shape[0]):
            q8 = torch.empty(x.shape, dtype=dtypes.fp8, device=x.device)
            s8 = torch.empty(
                (x.shape[0], shape[-1] // 32),
                dtype=torch.float8_e8m0fnu,
                device=x.device,
            )
            normed, residual_out = torch.empty_like(x), torch.empty_like(x)
            gemma_rms_norm_bf16_and_mxfp8_into(
                x, res, weight, eps, q8, s8, normed, residual_out
            )
            out = self.single_stream_moe_forward(normed, (q8, s8))
            return out.view(shape), residual_out.view(shape)
        current_stream = torch.cuda.current_stream()
        alt_stream = self.alt_stream
        normed, residual_out = torch.empty_like(x), torch.empty_like(x)
        fork = torch.cuda.Event()
        fork.record(current_stream)
        launched = []

        def launch_shared() -> torch.Tensor:
            alt_stream.wait_event(fork)
            with torch.cuda.stream(alt_stream):
                q8 = torch.empty(x.shape, dtype=dtypes.fp8, device=x.device)
                s8 = torch.empty(
                    (x.shape[0], shape[-1] // 32),
                    dtype=torch.float8_e8m0fnu,
                    device=x.device,
                )
                gemma_rms_norm_bf16_and_mxfp8_into(
                    x,
                    res,
                    weight,
                    eps,
                    q8,
                    s8,
                    torch.empty_like(x),
                    torch.empty_like(x),
                )
                launched.append(_shared_mlp(self.shared_experts, None, (q8, s8)))
            # x and res are read on the side stream too
            x.record_stream(alt_stream)
            res.record_stream(alt_stream)
            return launched[0]

        router_norm = RouterNorm(x, res, weight, eps, normed, residual_out)
        with moe_router_norm(router_norm):
            output = self._routed_plus_shared(
                normed,
                None,
                before_add=lambda: current_stream.wait_stream(alt_stream),
                launch_shared=launch_shared,
            )
        if not router_norm.done:
            raise RuntimeError(
                f"{self.prefix}: the post-attention norm left to the router launch "
                "was not run (no router launch took it)"
            )
        _log_once(
            f"norm_router_{router_norm.fused}",
            "MiniMax-M3 MoE: the post-attention norm runs "
            + (
                "in the router's launch (ATOM_M3_NORM_ROUTER_FUSION)"
                if router_norm.fused
                else "as its own launch before the router (ATOM_M3_NORM_ROUTER_FUSION: "
                f"aiter does not take {x.shape[0]} rows)"
            ),
        )
        launched[0].record_stream(current_stream)
        return output.view(shape), residual_out.view(shape)

    def _fused_shared_norm_moe(
        self,
        x: torch.Tensor,
        res: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`norm_moe_forward` with the shared expert inside MegaMoE
        (ATOM_M3_NORM_ROUTER_FUSION + ATOM_M3_MEGA_FUSED_SHARED), one stream:
        the router launch runs the post-attention norm and writes, besides the
        MoE input and the residual out, the norm kernel's MXFP8 copy of the
        normalized rows (`RouterNorm.mxfp8`), which MegaMoE's stage-1 kernel
        reads as the shared expert's input; where aiter does not take the
        norm in that launch, the norm kernel runs first and writes all of them
        (`RouterNorm.run_plain`). The same bytes as the norm kernel followed by
        `_fused_shared_forward` on its outputs, one launch fewer."""
        normed, residual_out = torch.empty_like(x), torch.empty_like(x)
        q8 = torch.empty(x.shape, dtype=dtypes.fp8, device=x.device)
        s8 = torch.empty(
            (x.shape[0], x.shape[1] // 32),
            dtype=torch.float8_e8m0fnu,
            device=x.device,
        )
        router_norm = RouterNorm(
            x, res, weight, eps, normed, residual_out, mxfp8=(q8, s8)
        )
        with moe_router_norm(router_norm):
            output = self._fused_shared_forward(normed, (q8, s8))
        if not router_norm.done:
            raise RuntimeError(
                f"{self.prefix}: the post-attention norm left to the router launch "
                "was not run (no router launch took it)"
            )
        _log_once(
            f"norm_router_fsh_{router_norm.fused}",
            "MiniMax-M3 MoE: with the shared expert inside MegaMoE, the post-attention "
            "norm and its MXFP8 copy (the shared expert's input) run "
            + (
                "in the router's launch (ATOM_M3_NORM_ROUTER_FUSION)"
                if router_norm.fused
                else f"as their own launch before the router ({x.shape[0]} rows)"
            ),
        )
        return output, residual_out

    def forward(
        self,
        hidden_states: torch.Tensor,
        shared_x: torch.Tensor | None = None,
        shared_x_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`shared_x`, `shared_x_scale`: the shared expert's MXFP8 input, the
        quant of `hidden_states` its gate_up would make (see
        `takes_shared_mxfp8_input`)."""
        if self.tp_mega:
            orig_shape = hidden_states.shape
            hidden_states = hidden_states.view(-1, orig_shape[-1])
            output = tp_mega_moe_forward_op(hidden_states, self.layer_name)
            return output.view(orig_shape)
        if self._use_dual_stream:
            if shared_x is not None:
                return torch.ops.aiter.minimax_m3_moe_shared_in(
                    hidden_states, shared_x, shared_x_scale, self.prefix
                )
            return torch.ops.aiter.maybe_dual_stream_forward(hidden_states, self.prefix)
        shared_in = None if shared_x is None else (shared_x, shared_x_scale)
        return self.single_stream_moe_forward(hidden_states, shared_in)

    # ---- ATOM_M3_SP_MOE_FRONT: the MoE front on the sequence-parallel owner rows ----
    def _sp_front_quant_ok(self) -> bool:
        """Mode 2's consumers take the AR's quantized rows: the shared gate_up a native
        MXFP8 (row-major E8M0) linear, the routed experts aiter's grouped fused_moe."""
        if self._sp_front_quant is None:
            qm = self.experts.quant_method
            self._sp_front_quant = bool(
                _linear_consumes_mxfp8(self.shared_experts.gate_up_proj)
                and getattr(qm, "fused_experts", None) is None
                and not getattr(qm, "use_triton", False)
                and not getattr(qm, "use_triton_ep", False)
            )
        return self._sp_front_quant

    def _sp_route(
        self, own_rows: list[torch.Tensor], rows: int, hidden: int, ca
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`select_experts(x, gate(x))` of every row, (topk_weights fp32, topk_ids int32)
        [rows, top_k] on every rank, from `own_rows[i]`: this rank's normalized rows of ar2s
        launch i (`ar2s_sp_own_rows`). Each rank routes its own rows -- the router GEMM with
        the kernel the tuned table picks for the whole `rows` (aiter
        `gemm_a16w16_rows_of`), so the logits are the replicated GEMM's -- and one all-gather
        a launch hands every rank the routes."""
        from aiter import topk_gating

        gemm_a16w16_rows_of = ext_kernels.aiter("tuned_gemm").gemm_a16w16_rows_of

        from atom.utils.forward_context import pass_scheduled_tokens_gpu

        experts = self.experts
        top_k = experts.top_k
        world = ca.world_size
        launches = ca.ar2s_launch_rows(rows, hidden)
        # rows past the pass's real count route to -1 (as select_experts' topk_gating does)
        num_valid = pass_scheduled_tokens_gpu(rows)
        fused = envs.ATOM_M3_SP_MOE_ROUTER == "fused"
        parts = []
        for (s, e), x in zip(launches, own_rows):
            chunk = -(-(e - s) // world)
            first = s + ca.rank * chunk
            m = x.shape[0]
            # ids then weights a row: one gather moves both
            send = torch.empty((chunk, 2 * top_k), dtype=torch.int32, device=x.device)
            if m:
                nv = (
                    None
                    if num_valid is None
                    else (num_valid.reshape(-1)[:1] - first)
                    .clamp_(0, m)
                    .to(torch.int32)
                )
                if fused:
                    from atom.model_ops.moe import _flydsl_moe_router_topk

                    w, ids = _flydsl_moe_router_topk(
                        x,
                        self.gate.weight,
                        experts.e_score_correction_bias,
                        top_k,
                        1,
                        need_renorm=experts.renormalize,
                        routed_scaling_factor=1.0,
                        num_valid_rows=nv,
                    )
                    send[:m, :top_k].copy_(ids)
                    send[:m, top_k:].copy_(w.view(torch.int32))
                else:
                    logits = gemm_a16w16_rows_of(
                        x, self.gate.weight, rows, otype=dtypes.bf16
                    )
                    topk_gating(
                        send[:m, top_k:].view(torch.float32),
                        send[:m, :top_k],
                        logits,
                        experts.e_score_correction_bias,
                        experts.renormalize,
                        1.0,
                        score_func=experts.scoring_func,
                        num_valid_rows=nv,
                    )
            parts.append(send)
        gathered = ca.ar2s_sp_gather_rows(parts, rows, hidden)
        both = gathered.view(rows, 2, top_k).transpose(0, 1).contiguous()
        return both[1].view(torch.float32), both[0]

    def sp_front_forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The layer's post-attention AR + Gemma RMSNorm and this MoE, on a sequence-parallel
        residual: (MoE output, residual_out) from the TP-partial attention output, the bytes
        of `sp_fused_allreduce_gemma_rms_norm` followed by `forward`.

        In the sequence-parallel range each rank routes only the rows it owns after the
        reduce-scatter (`_sp_route`), and with ATOM_M3_SP_MOE_FRONT=2 the AR's owners also
        quantize their rows to the shared expert's MXFP8 and the routed experts' MXFP4 A1
        (aiter `sp_fused_allreduce_rmsnorm_moe_front`), which the all-gather carries in place
        of the bf16 rows; the experts then skip both quants. Below it, the replicated path.
        """
        comm = get_tp_group().device_communicator
        rows, hidden = hidden_states.shape
        mode = self.sp_front
        if mode == 2 and not self._sp_front_quant_ok():
            mode = 1
        if not comm.sp_moe_front_eligible(hidden_states, norm_weight):
            normed, residual = comm.sp_fused_allreduce_rmsnorm(
                hidden_states, residual, norm_weight, eps, True
            )
            return self.forward(normed), residual
        ca = comm.ca_comm
        if mode == 2:
            x_own, residual, q8, s8, q4, s4 = comm.sp_fused_allreduce_rmsnorm_moe_front(
                hidden_states, residual, norm_weight, eps, True
            )
            own_rows, off = [], 0
            for s, e in ca.ar2s_launch_rows(rows, hidden):
                chunk = -(-(e - s) // ca.world_size)
                first = s + ca.rank * chunk
                m = max(0, min(e, first + chunk) - first)
                own_rows.append(x_own[off : off + m])
                off += m
        else:
            normed, residual = comm.sp_fused_allreduce_rmsnorm(
                hidden_states, residual, norm_weight, eps, True
            )
            own_rows = []
            for s, e in ca.ar2s_launch_rows(rows, hidden):
                chunk = -(-(e - s) // ca.world_size)
                first = s + ca.rank * chunk
                own_rows.append(normed[first : max(first, min(e, first + chunk))])
        routing = self._sp_route(own_rows, rows, hidden, ca)
        if mode == 2:
            shared_output = self.shared_experts(q8, x_scale=s8)
            x, x_scale = q4.view(dtypes.fp4x2), s4
        else:
            shared_output = self.shared_experts(normed)
            x, x_scale = normed, None
        if self._glue_epilogue is not None:
            with self._glue_epilogue(shared_output, self._routed_scale()) as epilogue:
                routed_output = self.experts.forward_impl(
                    x, None, routing=routing, x_scale=x_scale
                )
            if epilogue.consumed:
                return routed_output, residual
        else:
            routed_output = self.experts.forward_impl(
                x, None, routing=routing, x_scale=x_scale
            )
        return self._scale_routed(routed_output) + shared_output, residual


def minimax_m3_sp_moe_front(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`MiniMaxM3MoE.sp_front_forward` of the MoE `layer_name`, eager (ATOM_M3_SP_MOE_FRONT)."""
    moe = get_current_atom_config().compilation_config.static_forward_context[
        layer_name
    ]
    return moe.sp_front_forward(hidden_states, residual, norm_weight, eps)


def _minimax_m3_sp_moe_front_fake(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(hidden_states), torch.empty_like(residual)


direct_register_custom_op(
    op_name="minimax_m3_sp_moe_front",
    op_func=minimax_m3_sp_moe_front,
    mutates_args=(),
    fake_impl=_minimax_m3_sp_moe_front_fake,
)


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


def minimax_m3_moe_shared_in(
    hidden_states: torch.Tensor,
    shared_x: torch.Tensor,
    shared_x_scale: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    """`maybe_dual_stream_forward` of the MoE `layer_name` with the shared
    expert's MXFP8 input given (`MiniMaxM3MoE.forward`'s `shared_x`)."""
    moe = get_current_atom_config().compilation_config.static_forward_context[
        layer_name
    ]
    shared_in = (shared_x, shared_x_scale)
    if _module_dispatch_ops._dual_stream_is_active(moe, hidden_states.shape[0]):
        return moe.dual_stream_moe_forward(hidden_states, shared_in)
    return moe.single_stream_moe_forward(hidden_states, shared_in)


def _minimax_m3_moe_shared_in_fake(
    hidden_states: torch.Tensor,
    shared_x: torch.Tensor,
    shared_x_scale: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="minimax_m3_moe_shared_in",
    op_func=minimax_m3_moe_shared_in,
    mutates_args=(),
    fake_impl=_minimax_m3_moe_shared_in_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def minimax_m3_norm_moe(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The post-attention norm and the MoE `layer_name`, the norm in the
    router's launch (`MiniMaxM3MoE.norm_moe_forward`, ATOM_M3_NORM_ROUTER_FUSION):
    (MoE output, residual out)."""
    moe = get_current_atom_config().compilation_config.static_forward_context[
        layer_name
    ]
    return moe.norm_moe_forward(hidden_states, residual, weight, eps)


def _minimax_m3_norm_moe_fake(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(hidden_states), torch.empty_like(residual)


direct_register_custom_op(
    op_name="minimax_m3_norm_moe",
    op_func=minimax_m3_norm_moe,
    mutates_args=(),
    fake_impl=_minimax_m3_norm_moe_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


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
        # qkv's only reader is attn's rope_cache (q/k/v below are views for shapes).
        _defer_splitk_reduce(
            self.qkv_proj,
            _rope_cache_claims_splitk_partials(self.attn),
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
        # A layer reusing cached top-k never reads the index columns, so its
        # rope_cache would reduce the partials with the standalone kernel anyway.
        _defer_splitk_reduce(
            self.qkv_proj,
            not self.skip_index_topk and _rope_cache_claims_splitk_partials(self.attn),
        )
        # Opt-in: the NVFP4 sparse attention writes o_proj's MXFP8 input. Only
        # gfx1250's NVFP4 attention (aiter's paged decode) has that output.
        # Decided here, never in forward (see _sparse_pa_mxfp8_conditions).
        mxfp8_conditions = _sparse_pa_mxfp8_conditions(self.attn, self.o_proj)
        self.sparse_pa_mxfp8_out = all(mxfp8_conditions.values())
        if envs.ATOM_MINIMAX_M3_PA_MXFP8_OUT:
            _log_conditions_once(
                "sparse PA -> o_proj MXFP8 input (ATOM_MINIMAX_M3_PA_MXFP8_OUT)",
                mxfp8_conditions,
                prefix,
            )
        # Opt-in: the QKV GEMM moves into rope_cache, which fuses it with the
        # norm / RoPE / NVFP4 inserts where aiter's chain kernel takes the call
        # and runs the GEMM itself otherwise (SparseMHAPagedAttentionImpl).
        self.fused_qkv_chain = _fused_qkv_chain_supported(self)
        # Opt-in: o_proj's MXFP8 GEMM through aiter's gfx1250 decode GEMM, by
        # the custom op that looks the linear up by name; whether its weight
        # qualifies is asked at the op's first call (_fast_oproj_resolved).
        self.fast_oproj = bool(envs.ATOM_M3_FAST_OPROJ) and self.sparse_pa_mxfp8_out
        self.o_proj_name = f"{prefix}.o_proj"
        if self.fast_oproj:
            compilation_config = get_current_atom_config().compilation_config
            if self.o_proj_name in compilation_config.static_forward_context:
                raise ValueError(f"Duplicate layer name: {self.o_proj_name}")
            compilation_config.static_forward_context[self.o_proj_name] = self.o_proj
        if self.fused_qkv_chain:
            # A tuple: the impl reads the linear, it does not own it.
            self.attn.impl.fused_qkv_linear = (self.qkv_proj,)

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
        return self.project_output(
            self._attention(positions, hidden_states, hidden_states_scale)
        )

    def project_output(self, attn_output) -> torch.Tensor:
        """o_proj of `_attention`'s output."""
        if isinstance(attn_output, tuple):
            if self.sparse_pa_mxfp8_out and self.fast_oproj:
                return torch.ops.aiter.minimax_m3_o_proj_mxfp8(
                    *attn_output, self.o_proj_name
                )
            return self.o_proj(*attn_output)
        if self.attn_qout:
            from atom.model_ops.minimax_m3 import attn_qout

            x, x_scale = attn_qout.oproj_input(attn_output, self.attn.layer_name)
            return self.o_proj(x, x_scale=x_scale)
        return self.o_proj(attn_output)

    def _attention(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor | None,
    ):
        """The attention up to o_proj: its input, as ``(codes, scales)`` where
        the gfx1250 NVFP4 attention writes o_proj's MXFP8 input
        (``sparse_pa_mxfp8_out``)."""
        q, k, v, qkv, q_scale = self._qkv_inputs(hidden_states, hidden_states_scale)
        return self._attend_qkv(q, k, v, positions, qkv, q_scale)

    def _qkv_inputs(self, hidden_states, hidden_states_scale):
        """``(q, k, v, qkv, q_scale)`` as the attention takes them."""
        if self._chain_takes(hidden_states, hidden_states_scale):
            # ATOM_M3_FUSED_QKV_CHAIN: the MXFP8 activation rides to rope_cache
            # as `qkv` with its E8M0 scales as `q_scale`; q/k/v only size the
            # attention's outputs.
            rows = hidden_states.new_empty(
                (hidden_states.shape[0], self.q_size + 2 * self.kv_size),
                dtype=torch.bfloat16,
            )
            q, k, v = rows.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            return q, k, v, hidden_states, hidden_states_scale
        # Keep index Q/K packed with main QKV. Layers that reuse cached top-k
        # skip the indexer norm/rope/top-k path, but still compute the packed
        # GEMM. `project_qkv`: the qkv linear, or `qkv_front` on a chain
        # layer (post_load).
        qkv = self.project_qkv(hidden_states, x_scale=hidden_states_scale)
        q, k, v = self._split_qkv(qkv)
        return q, k, v, qkv, None

    def attend_rows(self, positions, hidden_states, hidden_states_scale, rows):
        """`_attention` of a prefill whose output only ``rows`` read
        (`last_rows.LayerRows`; None: nobody): the K, V and index keys of every row
        written, those rows attended."""
        q, k, v, qkv, q_scale = self._qkv_inputs(hidden_states, hidden_states_scale)
        return self.attn.impl.forward_rows(
            q, k, v, positions, qkv, q_scale, rows, mxfp8_out=self.sparse_pa_mxfp8_out
        )

    def attend_mxfp8(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The attention up to o_proj's MXFP8 input on a layer whose sparse
        attention writes it (``sparse_pa_mxfp8_out``): (E4M3 rows, row-major
        E8M0 scales). ``forward`` runs o_proj on them; a decoder layer with a
        Stage O seam (`launch_a`) hands them to its post-attention op."""
        assert self.sparse_pa_mxfp8_out
        return self._attention(positions, hidden_states, hidden_states_scale)

    def _chain_takes(self, hidden_states, hidden_states_scale) -> bool:
        """Whether this call hands the MXFP8 QKV input to rope_cache's fused
        chain (ATOM_M3_FUSED_QKV_CHAIN) instead of running the QKV GEMM."""
        return (
            self.fused_qkv_chain
            and hidden_states_scale is not None
            and hidden_states.dtype == torch.float8_e4m3fn
            and _linear_consumes_mxfp8(self.qkv_proj)
        )

    def _attend_qkv(self, q, k, v, positions, qkv, q_scale=None):
        """The attention on split q / k / v: o_proj's MXFP8 input as
        ``(codes, scales)`` where the gfx1250 NVFP4 attention writes it
        (ATOM_MINIMAX_M3_PA_MXFP8_OUT), else the attention's own output."""
        if self.sparse_pa_mxfp8_out:
            return self.attn.forward_mxfp8(q, k, v, positions, q_scale=q_scale, qkv=qkv)
        return self.attn(q, k, v, positions, q_scale=q_scale, qkv=qkv)

    def attend(self, positions: torch.Tensor, qkv: torch.Tensor):
        """The attention on the packed qkv projection, before o_proj."""
        return self._attend_qkv(*self._split_qkv(qkv), positions, qkv)

    def _split_qkv(self, qkv: torch.Tensor):
        """The packed qkv projection's (q, k, v)."""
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
        return q, k, v

    def _attn_qout(self) -> bool:
        """Whether the attention writes o_proj's MXFP8 input: only where it was measured (gfx950 with
        aiter's ``quant_out``, TP4) and with a native E4M3FN MXFP8 o_proj that does not run BF16, an NVFP4 KV
        cache, no indexer CP, no TR_HYBRID token graphs and no Ulysses SP. Sets ``attn_qout``; called by
        ``post_load``, never in the traced forward (the aiter probes there are not traceable).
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
    # Stage O's seam name (`launch_a.bind`, set in `__init__`); None: the
    # production post-attention path (also for a layer built without it).
    launch_a_seam: str | None = None
    # The model's last layer, where the LM head and a draft's rings alone read its
    # rows: the name its op finds it by (`MiniMaxM3Model._bind_last_rows`).
    last_rows: str | None = None

    def __init__(
        self,
        config: PretrainedConfig,
        prefix: str,
        cache_config: str = "bf16",
        index_cache_config: str = "auto",
        quant_config: QuantizationConfig | None = None,
        params_dtype: torch.dtype | None = None,
        layer_num: int = 0,
        alt_stream: torch.cuda.Stream | None = None,
    ) -> None:
        super().__init__()
        # ATOM_MINIMAX_M3_EP_TAIL_NORM: the input norm takes the previous MoE layer's
        # deferred EP combine tail (`minimax_m3_ep_tail_input_norm`); set by the model
        self._ep_tail_norm = False
        # DSpark tap buffer of this layer (MiniMaxM3Model.set_aux_hidden_state_rows), or None
        self._tap_buf = None
        self._tap_idx = -1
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
                alt_stream=alt_stream,
            )
            # ATOM_MINIMAX_M3_MOE_TAIL_IN_AR asks this layer whether anything
            # (forward hooks) reads its output besides the next all-reduce.
            if hasattr(self.block_sparse_moe, "_owner_layer"):
                self.block_sparse_moe._owner_layer = weakref.ref(self)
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
        # ATOM_MINIMAX_M3_FLY_NORM: both TP 1 norms on one kernel (mono/gfx1250/gemma_norm).
        self.fly_norm = gemma_norm.served(self.input_layernorm.weight)
        # Stage O (C4 decode, gfx1250 TP4): the name of this layer's
        # post-attention op (`launch_a.minimax_m3_attn_tail`), or None. Fixed at
        # construction, so the traced forward keeps one branch; the op picks the
        # fused launch or the production calls per step.
        self.launch_a_seam = launch_a.bind(self, prefix)
        # DMF (C4 decode, gfx1250 TP4): a dense layer's post-attention op
        # (`dense_mf.minimax_m3_dense_tail`: o_proj + AR + norm + MLP as one launch), or None.
        self.dense_seam = None if self.is_moe_layer else dense_mf.bind(self, prefix)
        # ATOM_M3_L0_AQ: the first layer's QKV input is quantized here, so its decode step
        # takes the AQ launch the later layers take, in the plain GEMM's K order.
        self.first_norm_mxfp8 = (
            envs.ATOM_M3_L0_AQ
            and layer_num == 0
            and not _enable_tbo()
            and bool(getattr(self.self_attn, "fused_qkv_chain", False))
            and _linear_consumes_mxfp8(self.self_attn.qkv_proj)
        )
        if self.first_norm_mxfp8:
            self.self_attn.attn.impl.aq_split8 = True
        # ATOM_M3_EMBED_NORM: MiniMaxM3Model.forward runs the lookup, this norm and the quantize in one launch and
        # hands the layer ``(values, scales)`` with the embedding as the residual.
        self.embed_norm = self.first_norm_mxfp8 and envs.ATOM_M3_EMBED_NORM == 2

    def _attn_tail(
        self,
        positions,
        hidden_states,
        hidden_states_scale,
        residual,
        mode=launch_a.TAIL_AR_NORM,
    ):
        """The Stage O seam: the attention up to o_proj's MXFP8 input, then o_proj
        + the post-attention all-reduce + residual + Gemma RMSNorm (+ the MoE in
        ``launch_a.TAIL_SP_MOE_FRONT``) as one op opaque to torch.compile
        (`launch_a.minimax_m3_attn_tail`), production's calls on any step its
        launch does not serve."""
        attn_output, attn_scale = self.self_attn.attend_mxfp8(
            positions, hidden_states, hidden_states_scale
        )
        return torch.ops.aiter.minimax_m3_attn_tail(
            attn_output,
            attn_scale,
            residual,
            self.post_attention_layernorm.weight,
            self.post_attention_layernorm.variance_epsilon,
            self.launch_a_seam,
            mode,
        )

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

    def sp_ar_capable(self) -> bool:
        """Whether both of this layer's all-reduce + norms take the sequence-parallel residual ops
        (ATOM_M3_PREFILL_SP_AR): bf16 or native-MXFP8 outputs, not the per-token FP8 one.
        """
        return not (
            _linear_consumes_per_token_fp8(self.self_attn.qkv_proj)
            or (
                not self.is_moe_layer
                and _linear_consumes_per_token_fp8(self.mlp.gate_up_proj)
            )
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        capture_aux: bool = False,
        sp_ar: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ):
        if self.tp1:
            return self._forward_tp1(positions, hidden_states, residual, capture_aux)
        """``sp_ar``: the residual stream is sequence-parallel at prefill sizes (see
        ATOM_M3_PREFILL_SP_AR); the model sets it for every layer of a forward or for none."""
        if sp_ar:
            return self._forward_sp_ar(positions, hidden_states, residual)
        hidden_states_scale = None
        input_ar_quant = _fused_ar_rms_quant(
            self.self_attn.qkv_proj, self.input_ar_mxfp8
        )
        if isinstance(hidden_states, tuple):  # ATOM_M3_EMBED_NORM (layer 0)
            hidden_states, hidden_states_scale = hidden_states
        elif residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
            if self.first_norm_mxfp8:
                from atom.model_ops.blockscale import quantize_fp8

                hidden_states, hidden_states_scale = quantize_fp8(hidden_states)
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
        elif self.fly_norm and input_ar_quant == _MXFP8_QUANT:
            hidden_states, hidden_states_scale, residual = (
                torch.ops.aiter.minimax_m3_norm_mxfp8(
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

        # Eagle3 aux hidden state = the all-reduced residual stream entering this
        # layer (post input-norm). Captured here, not as `hidden_states + residual`
        # in the model loop, because M3's fused all-reduce RMSNorm leaves that sum
        # TP-partial / NaN-prone under CUDAGraph.
        aux_hidden_state = residual.clone() if capture_aux else None

        if self.launch_a_seam is not None:
            # A TP4 MoE layer: the attention's o_proj and the post-attention
            # AR + norm below (the `else` branch: an MoE layer's norm is bf16
            # at TP > 1), inside the seam's op.
            hidden_states, residual = self._attn_tail(
                positions, hidden_states, hidden_states_scale, residual
            )
            hidden_states = self.block_sparse_moe(hidden_states)
            if aux_hidden_state is not None:
                return hidden_states, residual, aux_hidden_state
            return hidden_states, residual
        if self.dense_seam is not None:
            # a dense layer: o_proj, the AR + norm and the MLP below, here inside the seam's op
            attn_output, attn_scale = self.self_attn.attend_mxfp8(
                positions, hidden_states, hidden_states_scale
            )
            hidden_states, residual = torch.ops.aiter.minimax_m3_dense_tail(
                attn_output,
                attn_scale,
                residual,
                self.post_attention_layernorm.weight,
                self.post_attention_layernorm.variance_epsilon,
                self.dense_seam,
                dense_mf.TAIL_AR_NORM,
            )
            if aux_hidden_state is not None:
                return hidden_states, residual, aux_hidden_state
            return hidden_states, residual
        if self.last_rows is not None:
            # The LM head and a draft's rings alone read this layer: the two calls below
            # and the model's final norm in one op, on a prefill for the rows they take.
            hidden_states = torch.ops.aiter.minimax_m3_last_layer(
                positions, hidden_states, hidden_states_scale, residual, self.last_rows
            )
            return hidden_states, residual
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            hidden_states_scale=hidden_states_scale,
        )
        hidden_states, residual = self.feed_forward(hidden_states, residual)
        if aux_hidden_state is not None:
            return hidden_states, residual, aux_hidden_state
        return hidden_states, residual

    def feed_forward(
        self, hidden_states: torch.Tensor, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The layer behind its attention: the post-attention add + norm, then the
        MoE or the MLP. (Its output, the residual.)"""
        post_attention_ar_quant = (
            None
            if self.is_moe_layer
            else _fused_ar_rms_quant(
                self.mlp.gate_up_proj, self.post_attention_ar_mxfp8
            )
        )
        # TP 1: the MoE's post-attention norm also writes the shared expert's
        # MXFP8 input (its gate_up's own quant of the same row, bit for bit).
        post_attention_norm_shared_mxfp8 = (
            envs.ATOM_M3_TP1_NORM_MXFP8
            and not _enable_tbo()
            and self.is_moe_layer
            and get_tensor_model_parallel_world_size() == 1
            and self.block_sparse_moe.takes_shared_mxfp8_input()
        )
        ffn = self.block_sparse_moe if self.is_moe_layer else self.mlp
        if self.fly_norm and post_attention_ar_quant == _MXFP8_QUANT:
            hidden_states, hidden_states_scale, residual = (
                torch.ops.aiter.minimax_m3_norm_mxfp8(
                    hidden_states,
                    residual,
                    self.post_attention_layernorm.weight,
                    self.post_attention_layernorm.variance_epsilon,
                )
            )
            hidden_states = ffn(hidden_states, x_scale=hidden_states_scale)
        elif post_attention_ar_quant is not None:
            hidden_states, hidden_states_scale, residual = (
                fused_allreduce_gemma_rms_norm_quant(
                    hidden_states,
                    residual,
                    self.post_attention_layernorm,
                    *post_attention_ar_quant,
                )
            )
            hidden_states = ffn(hidden_states, x_scale=hidden_states_scale)
        elif post_attention_norm_shared_mxfp8 and ffn.norm_router_fusion:
            # ATOM_M3_NORM_ROUTER_FUSION: the norm runs in the router's launch
            hidden_states, residual = torch.ops.aiter.minimax_m3_norm_moe(
                hidden_states,
                residual,
                self.post_attention_layernorm.weight,
                self.post_attention_layernorm.variance_epsilon,
                ffn.prefix,
            )
        elif post_attention_norm_shared_mxfp8:
            norm = self.post_attention_layernorm
            shared_x, shared_x_scale, hidden_states, residual = (
                torch.ops.aiter.minimax_m3_norm_bf16_mxfp8(
                    hidden_states, residual, norm.weight, norm.variance_epsilon
                )
                if self.fly_norm
                else gemma_rms_norm_bf16_and_mxfp8(hidden_states, residual, norm)
            )
            hidden_states = ffn(
                hidden_states, shared_x=shared_x, shared_x_scale=shared_x_scale
            )
        else:
            hidden_states, residual = fused_allreduce_gemma_rms_norm(
                hidden_states, residual, self.post_attention_layernorm
            )
            hidden_states = ffn(hidden_states)
        return hidden_states, residual

    def _forward_sp_ar(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """forward with the sequence-parallel residual ops (bit-identical normed outputs)."""
        hidden_states_scale = None
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        elif self.input_ar_mxfp8:
            hidden_states, hidden_states_scale, residual = (
                sp_fused_allreduce_gemma_rms_norm_mxfp8_quant(
                    hidden_states, residual, self.input_layernorm
                )
            )
        else:
            hidden_states, residual = sp_fused_allreduce_gemma_rms_norm(
                hidden_states, residual, self.input_layernorm
            )
        if self.launch_a_seam is not None:
            # as `forward`: o_proj and the post-attention AR + norm (and, with
            # ATOM_M3_SP_MOE_FRONT, the MoE) inside the seam's op
            if self.block_sparse_moe.sp_front:
                return self._attn_tail(
                    positions,
                    hidden_states,
                    hidden_states_scale,
                    residual,
                    launch_a.TAIL_SP_MOE_FRONT,
                )
            hidden_states, residual = self._attn_tail(
                positions,
                hidden_states,
                hidden_states_scale,
                residual,
                launch_a.TAIL_SP_AR_NORM,
            )
            return self.block_sparse_moe(hidden_states), residual
        if self.dense_seam is not None:
            # a dense layer: o_proj, the (sequence-parallel) AR + norm and the MLP below, in the seam's op
            attn_output, attn_scale = self.self_attn.attend_mxfp8(
                positions, hidden_states, hidden_states_scale
            )
            return torch.ops.aiter.minimax_m3_dense_tail(
                attn_output,
                attn_scale,
                residual,
                self.post_attention_layernorm.weight,
                self.post_attention_layernorm.variance_epsilon,
                self.dense_seam,
                dense_mf.TAIL_SP_AR_NORM,
            )
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            hidden_states_scale=hidden_states_scale,
        )
        if self.post_attention_ar_mxfp8:
            hidden_states, hidden_states_scale, residual = (
                sp_fused_allreduce_gemma_rms_norm_mxfp8_quant(
                    hidden_states, residual, self.post_attention_layernorm
                )
            )
            return self.mlp(hidden_states, x_scale=hidden_states_scale), residual
        if self.is_moe_layer and self.block_sparse_moe.sp_front:
            # ATOM_M3_SP_MOE_FRONT: the AR + norm and the MoE in one op, whose front runs on
            # the rows this rank owns (MiniMaxM3MoE.sp_front_forward)
            return torch.ops.aiter.minimax_m3_sp_moe_front(
                hidden_states.contiguous(),
                residual,
                self.post_attention_layernorm.weight,
                self.post_attention_layernorm.variance_epsilon,
                self.block_sparse_moe.prefix,
            )
        hidden_states, residual = sp_fused_allreduce_gemma_rms_norm(
            hidden_states, residual, self.post_attention_layernorm
        )
        ffn = self.block_sparse_moe if self.is_moe_layer else self.mlp
        return ffn(hidden_states), residual

    def tap_via_next_ar(self, rows: int) -> bool:
        """Whether this layer's DSpark tap is written by the all-reduce that consumes its
        output, not by the drafter's hook: a MoE layer on the one-stream MoE path whose
        routed tail may go to that all-reduce (decode sizes). The tap is the residual
        stream after the layer, i.e. that all-reduce's residual output: the same bits
        (the all-reduce's bf16 rank-order sum, then the fp32 residual add, as the hook's
        all-reduce + add), so the layer's tail can be deferred into it (P6)."""
        moe = self.block_sparse_moe if self.is_moe_layer else None
        return bool(
            self._tap_buf is not None
            and moe is not None
            and getattr(moe, "_tail_in_ar", False)
            and getattr(moe, "_use_dual_stream", False)
            and rows <= _TAP_VIA_AR_MAX_ROWS
        )

    def aux_hidden_state(self, output: tuple) -> torch.Tensor | None:
        """This layer's output as a DSpark draft reads it: the residual stream
        after the layer, ``hidden + residual``; None where nothing is left for the
        drafter's hook to write.

        ``hidden`` is TP-partial -- o_proj and the FFN skip their all-reduce,
        which the next layer's fused all-reduce RMSNorm performs -- so it is
        reduced here first. That costs one all-reduce per tapped layer per
        target forward, only when a DSpark drafter taps this layer (and not
        for a TP MegaMoE layer: a tapped layer's block runs no TP-partial
        step, `MiniMaxM3MoE.tp_small_rows`).

        A layer bound to a tap buffer (``set_aux_hidden_state_rows``) decides per call,
        inside an op (``minimax_m3_dspark_tap_value``): the compiled forward traces the
        drafter's hook once (at a prefill size) and then runs without guards, so a
        size test here would be fixed at trace time. At decode sizes
        (``tap_via_next_ar``) the all-reduce that consumes this layer's output writes
        the tap rows after the hook, and the layer's tail stays deferred into it. The
        eager forward a decode graph records while its taps are kept (``keep_taps``,
        ``MiniMaxM3Model.runs_eager``) knows its size here: the hook writes nothing.
        Nor behind the last layer's op, which writes the tap itself.
        """
        if self.last_rows is not None:
            return None
        if isinstance(output, sp_prefill.GatheredLayerOutput):
            return output[0]
        hidden_states, residual = output[0], output[1]
        if isinstance(hidden_states, tuple):  # a tp1_prefill MoE layer's pair
            hidden_states = tp1_prefill.materialize(*hidden_states)
        reduced = bool(self.is_moe_layer and self.block_sparse_moe.tp_mega)
        if self._tap_buf is not None and not reduced:
            if (
                not torch.compiler.is_compiling()
                and keeping_taps()
                and self.tap_via_next_ar(hidden_states.shape[0])
            ):
                return None
            return torch.ops.aiter.minimax_m3_dspark_tap_value(
                hidden_states, residual, self._tap_idx
            )
        return self._aux_value(hidden_states, residual, reduced)

    @staticmethod
    def _aux_value(
        hidden_states: torch.Tensor, residual: torch.Tensor, reduced: bool = False
    ) -> torch.Tensor:
        """``hidden + residual`` with ``hidden`` all-reduced (``aux_hidden_state``);
        ``reduced``: ``hidden`` is already the whole sum (a TP MegaMoE layer)."""
        if get_tensor_model_parallel_world_size() > 1 and not reduced:
            if MiniMaxM3Model.sp_ar_enabled:
                # The residual may be sequence-parallel (prefill sizes): the op
                # gathers it.
                return sp_allreduce_add_residual(hidden_states, residual)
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
    if fused is None and gemma_norm.served(weight):
        fused = gemma_norm.minimax_m3_norm_mxfp8(flat, res, weight, eps)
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


# Decoder layers bound to a DSpark tap buffer, by layer index (MiniMaxM3Model.set_aux_hidden_state_rows)
_TAP_LAYERS: dict = {}


def minimax_m3_dspark_tap_value(
    hidden_states: torch.Tensor, residual: torch.Tensor, layer_idx: int
) -> torch.Tensor:
    """The value the drafter's hook writes for tapped layer ``layer_idx``, decided per call.

    At decode sizes (``tap_via_next_ar``), the all-reduce that consumes ``hidden_states`` writes
    the tap rows itself (``MiniMaxM3MoE._tap_to_next_ar``). That all-reduce runs after the hook,
    in stream order, so the hook's copy of this placeholder is overwritten. ``hidden_states``
    (possibly a deferred MoE tail, written by that all-reduce) is not read. Otherwise this is
    ``MiniMaxM3DecoderLayer._aux_value``, as the hook computed it before."""
    ref = _TAP_LAYERS.get(layer_idx)
    layer = ref() if ref is not None else None
    if layer is not None and layer.tap_via_next_ar(hidden_states.shape[0]):
        return torch.empty_like(hidden_states)
    return MiniMaxM3DecoderLayer._aux_value(hidden_states, residual)


def _minimax_m3_dspark_tap_value_fake(
    hidden_states: torch.Tensor, residual: torch.Tensor, layer_idx: int
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="minimax_m3_dspark_tap_value",
    op_func=minimax_m3_dspark_tap_value,
    mutates_args=(),
    fake_impl=_minimax_m3_dspark_tap_value_fake,
)


@token_graph(per_phase=True)
@support_torch_compile
class MiniMaxM3Model(nn.Module):
    # ATOM_M3_PREFILL_SP_AR in effect (decided at construction; read by the DSpark taps, whose
    # extract is a static method of the layer).
    sp_ar_enabled: ClassVar[bool] = False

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

        # The shared / routed MoE overlap's side stream (`MiniMaxM3MoE`).
        self.alt_stream = (
            torch.cuda.Stream()
            if torch.cuda.is_available() and getattr(config, "n_shared_experts", 0)
            else None
        )
        alt_stream = self.alt_stream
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
                alt_stream=alt_stream,
            ),
            prefix=f"{prefix}.layers",
            layer_num_offset=0,
        )
        sp_prefill.attach_sp(self, quant_config)
        self._wire_tp_small_moe()
        # ATOM_MINIMAX_M3_MOE_TAIL_IN_AR: a layer's output is the next layer's input
        # (its forward pre-hooks read it too).
        for idx in range(self.start_layer, self.end_layer - 1):
            if isinstance(self.layers[idx], MiniMaxM3DecoderLayer):
                self.layers[idx]._next_layer = weakref.ref(self.layers[idx + 1])

        if get_pp_group().is_last_rank:
            self.norm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()
        if tp1_prefill.model_enabled(atom_config, config.hidden_size):
            self._enable_tp1(f"{prefix}.layers")
        self._bind_ep_tail_norm()
        self._bind_moe_tail_norm()
        self._bind_norm_fp4_rows()
        self._bind_last_rows(atom_config, f"{prefix}.layers.{self.end_layer - 1}")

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
        # Sequence-parallel residual at prefill sizes (ATOM_M3_PREFILL_SP_AR): TP only, one PP stage
        # (the residual crosses no stage boundary), every layer on the bf16 / MXFP8 AR + norm ops,
        # and no TBO (its micro-batches would interleave the owner-row split).
        self.sp_ar = bool(
            envs.ATOM_M3_PREFILL_SP_AR
            and get_tensor_model_parallel_world_size() > 1
            and get_pp_group().world_size == 1
            and not getattr(atom_config, "enable_tbo", False)
            # main's SP prefill (ATOM_M3_SP_PREFILL) shards the same steps its
            # own way; TP MegaMoE layers reduce in their own op
            and not envs.ATOM_M3_SP_PREFILL
            and all(
                isinstance(layer, MiniMaxM3DecoderLayer)
                and layer.sp_ar_capable()
                and not (layer.is_moe_layer and layer.block_sparse_moe.tp_mega)
                for layer in self.layers[self.start_layer : self.end_layer]
            )
        )
        MiniMaxM3Model.sp_ar_enabled = self.sp_ar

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

    def set_aux_hidden_state_rows(self, layer_ids, buffers) -> None:
        """The drafter's tap buffers (spec decode ``arm_aux_capture``): a MoE layer's tap
        then goes through the next all-reduce at decode sizes
        (``MiniMaxM3DecoderLayer.tap_via_next_ar``), the last layer's through its op
        where that takes it (`last_rows.LastLayer.take_tap`)."""
        op = self._last_rows_op()
        tap = dict(zip(layer_ids, buffers)).get(self.end_layer - 1)
        if op is not None and op.tapped and tap is not None:
            op.take_tap(tap)
        else:
            self.compute_every_row()
        for lid, buf in zip(layer_ids, buffers):
            if 0 <= lid < len(self.layers):
                layer = self.layers[lid]
                if isinstance(layer, MiniMaxM3DecoderLayer) and layer.is_moe_layer and buf.numel():
                    layer._tap_buf = buf
                    layer._tap_idx = lid
                    _TAP_LAYERS[lid] = weakref.ref(layer)

    def _bind_norm_fp4_rows(self) -> None:
        """ATOM_MINIMAX_M3_NORM_FP4_ROWS: MoE layers whose post-attention norm is the
        one-kernel one (ATOM_MINIMAX_M3_FLY_NORM) and whose routed experts are MXFP4
        on one rank: that norm also writes the rows the experts read."""
        layers = 0
        if (
            envs.ATOM_MINIMAX_M3_NORM_FP4_ROWS
            and get_tensor_model_parallel_world_size() == 1
        ):
            for idx in range(self.start_layer, self.end_layer):
                layer = self.layers[idx]
                if not (
                    isinstance(layer, MiniMaxM3DecoderLayer)
                    and layer.is_moe_layer
                    and layer.fly_norm
                ):
                    continue
                moe = layer.block_sparse_moe
                if moe._glue_epilogue is None or getattr(moe.experts, "use_ep", False):
                    continue
                moe._norm_fp4_rows = True
                layers += 1
        gemma_norm.enable_fp4_rows(layers > 0)

    def _bind_moe_tail_norm(self) -> None:
        """ATOM_MINIMAX_M3_MOE_TAIL_IN_NORM: pair every MoE layer that ends in aiter's
        gather-reduce (the glue epilogue, no EP) with a next layer whose input norm is
        the one-kernel MXFP8 norm (ATOM_MINIMAX_M3_FLY_NORM): the gather-reduce then
        runs in that norm's launch (`MiniMaxM3MoE._defer_norm_tail_now`)."""
        if not (
            envs.ATOM_MINIMAX_M3_MOE_TAIL_IN_NORM
            and get_tensor_model_parallel_world_size() == 1
        ):
            return
        pairs = 0
        for idx in range(self.start_layer, self.end_layer - 1):
            layer, nxt = self.layers[idx], self.layers[idx + 1]
            if not (
                isinstance(layer, MiniMaxM3DecoderLayer)
                and isinstance(nxt, MiniMaxM3DecoderLayer)
                and layer.is_moe_layer
                and not nxt.tp1
                and nxt.prev_tp_small_block is None
                and nxt.fly_norm
                and _fused_ar_rms_quant(nxt.self_attn.qkv_proj, nxt.input_ar_mxfp8)
                == _MXFP8_QUANT
            ):
                continue
            moe = layer.block_sparse_moe
            if moe._glue_epilogue is None or getattr(moe.experts, "use_ep", False):
                continue
            moe._norm_tail_next = True
            pairs += 1
        _log_once(
            "moe_tail_norm",
            f"MiniMax-M3: {pairs} MoE layer(s) leave their gather-reduce to the next "
            "layer's input norm (ATOM_MINIMAX_M3_MOE_TAIL_IN_NORM)",
        )

    def _bind_ep_tail_norm(self) -> None:
        """ATOM_MINIMAX_M3_EP_TAIL_NORM: pair every EP MoE layer whose combine tail
        is ATOM's one-launch tail (the glue epilogue on MegaMoE) with the next layer's
        TP 1 MXFP8 input norm, which then takes that tail when the MoE defers it
        (`MiniMaxM3MoE._defer_ep_tail_now`). TP 1 (DP attention) only: a TP > 1 norm
        all-reduces first."""
        if not (
            envs.ATOM_MINIMAX_M3_EP_TAIL_NORM
            and get_tensor_model_parallel_world_size() == 1
        ):
            return
        from atom.models.minimax_m3.mono.gfx1250.ep_combine_tail import (
            TAIL_NORM_MIN_ROWS,
        )

        # read once: the per-call check runs on every MoE layer of an eager step
        min_rows = envs.ATOM_MINIMAX_M3_EP_TAIL_NORM_MIN_ROWS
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
            if moe._glue_epilogue is None or not getattr(moe.experts, "use_ep", False):
                continue
            moe._ep_tail_next = True
            moe._ep_tail_min_rows = min_rows
            nxt._ep_tail_norm = True
            pairs += 1
        _log_once(
            "ep_tail_norm",
            f"MiniMax-M3: {pairs} EP MoE layer(s) hand their combine tail to the next "
            "layer's input norm (ATOM_MINIMAX_M3_EP_TAIL_NORM) on steps of at least "
            f"{min_rows or TAIL_NORM_MIN_ROWS} rows",
        )

    def _bind_last_rows(self, atom_config: Config, name: str) -> None:
        """Give the last layer (``name``) its op, which on a prefill runs the rows that
        are read (`last_rows`): those of the LM head (LOGIT_ROWS), or also those a
        draft's rings keep (RING_ROWS), where nothing else reads that layer
        (`last_rows.conditions`). No deployment meets the conditions of both."""
        layer = self.layers[self.end_layer - 1]
        if not isinstance(layer, MiniMaxM3DecoderLayer):
            return
        op_name = f"{name}.last_rows"
        for tapped, on, what in (
            (
                False,
                envs.ATOM_MINIMAX_M3_LAST_LAYER_LOGIT_ROWS,
                "last layer on its logit rows (ATOM_MINIMAX_M3_LAST_LAYER_LOGIT_ROWS)",
            ),
            (
                True,
                envs.ATOM_MINIMAX_M3_LAST_LAYER_RING_ROWS,
                "last layer on the ring rows (ATOM_MINIMAX_M3_LAST_LAYER_RING_ROWS)",
            ),
        ):
            if not on:
                continue
            conditions = last_rows.conditions(
                atom_config, layer, self.end_layer - 1, tapped
            )
            _log_conditions_once(what, conditions, name)
            if not all(conditions.values()):
                continue
            static_context = atom_config.compilation_config.static_forward_context
            if op_name in static_context:
                raise ValueError(f"Duplicate layer name: {op_name}")
            static_context[op_name] = last_rows.LastLayer(
                layer, self._final_norm, atom_config.max_model_len, tapped
            )
            layer.last_rows = op_name

    def _last_rows_op(self) -> "last_rows.LastLayer | None":
        """What the last layer's op runs, None where the layer has none."""
        name = getattr(self.layers[self.end_layer - 1], "last_rows", None)
        if name is None:
            return None
        config = get_current_atom_config().compilation_config
        return config.static_forward_context[name]

    def compute_every_row(self) -> None:
        """Back to every row on a prefill, for a reader of the last layer or of the
        model's output besides the LM head and the draft's rings (another tap, a
        hidden-state export)."""
        op = self._last_rows_op()
        if op is None:
            return
        self.layers[self.end_layer - 1].last_rows = None
        # Code compiled before this call keeps the op, which then runs every row.
        op.every_row = True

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

    def _wire_tp_small_moe(self) -> None:
        """TP MegaMoE's decode-size steps (`MiniMaxM3MoE.tp_small_rows`): pair
        each TP MegaMoE block with the next layer where that layer's input
        norm is the bf16 add + norm (no fused quant), which can then take the
        block's TP-partial output. A block without a pair (the last layer's,
        or before a quantizing input norm) stays on MegaMoE on every step."""
        layers = list(self.layers[self.start_layer : self.end_layer])
        for layer, nxt in itertools.pairwise(layers):
            if not (layer.is_moe_layer and layer.block_sparse_moe.tp_mega):
                continue
            if not envs.ATOM_M3_TP_SMALL_MOE or _mega_moe_tp() is None:
                return  # (nothing changes: no pair, every step on MegaMoE)
            if not nxt.input_reduced:
                continue
            if not _tp_small_norm_ok(nxt):
                continue
            layer.block_sparse_moe.tp_small_layers = (layer, nxt)
            nxt.prev_tp_small_block = (layer.block_sparse_moe,)

    def release_weight_memory(self) -> None:
        """Weight-discarding sleep: every layer drops its chain (see
        `MiniMaxM3SparseAttention.release_weight_memory`), so no capture runs the
        eager forward for it."""
        self._qkv_chain_rows = None

    def resume_weight_memory(self) -> None:
        """Nothing to restore: only a load (`post_load`) enables the chain again."""

    def _taps_via_next_ar(self, rows: int) -> bool:
        """Whether every layer bound to a tap buffer leaves its tap to the next
        all-reduce at ``rows`` rows (``MiniMaxM3DecoderLayer.tap_via_next_ar``)."""
        bound = [
            layer
            for layer in self.layers[self.start_layer : self.end_layer]
            if getattr(layer, "_tap_buf", None) is not None
        ]
        return bool(bound) and all(layer.tap_via_next_ar(rows) for layer in bound)

    def runs_eager(self, input_ids, positions, *args, **kwargs) -> bool:
        """`support_torch_compile` (asked outside compilation only): a CUDA-graph
        capture of a decode step the QKV chain takes -- the step's sparse-metadata
        flag and aiter's row window -- records the eager forward (the chain is not
        in the compiled code), and so does one whose taps are kept (`keep_taps`)
        and all written by the next all-reduces: the compiled code, traced once at
        a prefill size, holds the hooks' copies into the capture buffers. Every
        other compiled step runs the compiled code."""
        if keeping_taps() and self._taps_via_next_ar(positions.shape[-1]):
            return True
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
        first = self.layers[0] if self.start_layer == 0 else None
        if (
            inputs_embeds is None
            and first is not None
            and getattr(first, "embed_norm", False)
            and self.embed_tokens.full_weight is not None
            and not (self.sp_ar and not self.aux_hidden_state_layers)
        ):
            from atom.model_ops.embed_norm_mxfp8 import embed_norm_mxfp8

            norm = first.input_layernorm
            xq, xs, residual = embed_norm_mxfp8(
                input_ids,
                self.embed_tokens.full_weight,
                norm.weight,
                norm.variance_epsilon,
            )
            hidden_states = (xq, xs)
        elif get_pp_group().is_first_rank:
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
        # Eagle3's capture clones the residual stream, which the sequence-parallel one is not.
        sp_ar = self.sp_ar and not self.aux_hidden_state_layers
        for idx in range(self.start_layer, self.end_layer):
            if idx in self.aux_hidden_state_layers:
                hidden_states, residual, aux_hidden_state = self.layers[idx](
                    positions, hidden_states, residual, capture_aux=True
                )
                aux_hidden_states.append(aux_hidden_state)
            elif sp_ar:
                hidden_states, residual = self.layers[idx](
                    positions, hidden_states, residual, sp_ar=True
                )
            else:
                hidden_states, residual = self.layers[idx](
                    positions, hidden_states, residual
                )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )

        if sp_ar:
            hidden_states, _ = sp_fused_allreduce_gemma_rms_norm(
                hidden_states, residual, self.norm
            )
        elif getattr(self.layers[self.end_layer - 1], "last_rows", None) is None:
            hidden_states, _ = self._final_norm(hidden_states, residual)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    def _final_norm(
        self, hidden_states: torch.Tensor, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The norm behind the last layer (run by its op where it has one), and the
        residual stream it normed."""
        return fused_allreduce_gemma_rms_norm(
            hidden_states, residual, self.norm, reduced=self.norm_input_reduced
        )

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
        # are its own. A dense layer (M3's original checkpoints) reads both. So with
        # a prefill's `batch_id_per_k_token`: a sparse layer reads a cached prefix off
        # its pages, a dense one gathers it into dense K/V.
        self.reads_dense_decode_metadata = not every_attention_layer_sparse(config)
        self.reads_dense_prefill_metadata = self.reads_dense_decode_metadata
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
        self.model.compute_every_row()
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
        # up to MAX_TOKENS tokens runs the mono kernels, everything else the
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
        self.reads_dense_prefill_metadata = (
            self.language_model.reads_dense_prefill_metadata
        )

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.language_model.get_input_embeddings(input_ids)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.language_model.embed_input_ids(input_ids)

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.language_model.set_aux_hidden_state_layers(layers)

    def compute_every_row(self) -> None:
        self.language_model.model.compute_every_row()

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
