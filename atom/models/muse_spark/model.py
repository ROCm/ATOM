# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""Muse Spark Open, served text-only (``MuseSparkForConditionalGeneration``).

The text stack differs from a plain MoE decoder in five places, all written
out below:

* The residual stream is fp32, and each sub-block joins it through a
  norm-preserving gated residual (``alpha * stream + beta * branch``) after a
  post-norm of its output.
* Attention projects an extra query-sized output gate; q and k get a
  weightless per-head RMSNorm (q then times ``qk_scale_factor``), the output a
  weightless per-head RMSNorm times ``sigmoid(gate)``. Layers whose
  ``layer_rope_theta`` is 0 are NoPE; ``layer_types`` marks the
  sliding-window layers.
* The MoE runs in a 4096-wide space between a replicated ``pre_expert_proj``
  and ``post_expert_proj``, routes with a scaled sigmoid plus a selection-only
  bias, and RMS-normalizes every expert's output *before* the weighted top-k
  sum. The experts therefore run as a top-1 FusedMoE over tokens repeated
  ``top_k`` times, which returns one row per (token, slot).
* Every norm weight is zero-centred: the effective weight is ``w + 1`` (the
  final norm: ``w + 0``), rounded to the weight dtype (bf16).
* Logits are an fp32 lm_head times ``output_multiplier``, then a tanh softcap.
"""

import logging
from functools import cache
from typing import ClassVar

import torch
import torch.nn.functional as F
from aiter import QuantType
from aiter.dist.communication_op import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from aiter.dist.parallel_state import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.rotary_embedding import get_rope
from aiter.tuned_gemm import tgemm
from torch import nn

from atom.config import Config
from atom.model_ops.base_attention import Attention
from atom.model_ops.embed_head import ParallelLMHead, VocabParallelEmbedding
from atom.model_ops.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from atom.model_ops.moe import FusedMoE, Mxfp4MoEMethod, UnquantizedFusedMoEMethod
from atom.model_ops.topK import rocm_aiter_grouped_topk
from atom.model_ops.utils import atom_parameter
from atom.models.muse_spark import (
    ep_place,
    g1_router,
    k2_ops,
    moe_prep,
    sp_prefill,
)
from atom.models.muse_spark.k1_ops import k1_decision
from atom.models.muse_spark.math_ops import (
    muse_logits,
    muse_rms,
    muse_route,
    post_expert_combine,
    residual_gate_coeffs,
)
from atom.models.muse_spark.router_preproj import (
    MERGED_MAX_ROWS,
    muse_router_preproj_op,
)
from atom.models.muse_spark.slots import (
    has_bf16_slots_ep,
    has_native_slot_rows_ep,
    has_native_slots,
    has_native_slots_ep,
    muse_native_slots,
    muse_native_slots_ep,
    muse_native_slots_ep_combine,
)
from atom.models.utils import IntermediateTensors, make_layers, maybe_prefix
from atom.plugin.prepare import is_plugin_mode
from atom.utils import envs
from atom.utils.decorators import support_torch_compile
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")


def _slot_routing(hidden_states, gating_output, topk, renormalize):
    """FusedMoE routing for pre-expanded slots: the ``[rows, 1]`` "logits" are
    the expert ids themselves, each slot taken with weight 1."""
    del hidden_states, topk, renormalize
    rows = gating_output.shape[0]
    if gating_output.dtype == torch.int32 and rows <= k2_ops.MAX_ROWS * k2_ops.TOP_K:
        # The ids are already int32 (muse_k2_route) and the weights are a view of one
        # persistent all-ones buffer: neither ``to(int32)`` nor ``ones_like`` launches a kernel.
        return k2_ops.slot_ones(rows, gating_output.device), gating_output
    ids = gating_output.to(torch.int32)
    return torch.ones_like(gating_output, dtype=torch.float32), ids


def _slot_moe_unsupported(experts, atom_config) -> str | None:
    """Why ``experts`` cannot run the pre-expanded top-1 slots, or None.

    These FusedMoE paths cannot take ``[tokens * top_k]`` slot rows
    with preselected expert ids:
    - the Triton TP path routes from ``router_logits`` and ignores
      ``custom_routing_function`` (moe.py ``Mxfp4MoEMethod.apply``), so it would
      read the expert ids as logits and pick expert 0 for every slot; the
      Triton EP path clamps the SiLU gate at ``swiglu_limit`` (default 10);
    - with DP attention the MoE gathers rows across DP ranks against the
      forward context's token count, which the slots exceed ``top_k`` times
      (the gather/scatter path asserts; the all2all path is not validated with
      expanded slots);
    - DP > 1 with EP selects the all2all dispatch/combine, which is sized for
      one row per token;
    - ``--moe-backend mega`` is sized for one row per token and does its own
      weighted combine;
    - ``--fake-eplb`` replaces the router logits (here the expert ids) with a
      balance table;
    - prefill context parallel shards the experts over the TP x PCP ranks but
      the slots are reduced over the TP group only, and decode context parallel
      reaches MHA metadata that indexes the DCP-local block tables by global
      positions.
    """
    if getattr(experts.quant_method, "use_triton", False) or getattr(
        experts.quant_method, "use_triton_ep", False
    ):
        return (
            "Muse Spark routes preselected experts over top_k-expanded slots, "
            "which the Triton MoE paths do not support (TP routes from logits, "
            "EP clamps the SiLU gate). Set ATOM_USE_TRITON_MOE=0."
        )
    if atom_config.enable_dp_attention and experts.dp_size > 1:
        return (
            "Muse Spark does not support DP attention yet: its MoE runs "
            "top_k-expanded slots, and the DP MoE communication expects one row "
            "per token. Run without DP attention (TP or TP + EP)."
        )
    if experts.dp_size > 1 and experts.use_ep:
        return (
            "Muse Spark does not support DP with expert parallel yet: the "
            "all2all MoE dispatch expects one row per token. Run TP + EP "
            "without DP, or DP without expert parallel."
        )
    if atom_config.moe_backend == "mega":
        return (
            "Muse Spark does not support --moe-backend mega: it expects one row "
            "per token and combines the experts itself. Use --moe-backend "
            "standard."
        )
    if atom_config.fake_eplb:
        return (
            "Muse Spark does not support --fake-eplb: it replaces the "
            "preselected expert ids with a balance table. Run without it."
        )
    if (
        atom_config.prefill_context_parallel_size > 1
        or atom_config.decode_context_parallel_size > 1
    ):
        return (
            "Muse Spark does not support prefill or decode context parallel "
            "yet: its expert slots are reduced over the TP group only, and its "
            "MHA path does not index DCP-local block tables. Set -pcp 1 and "
            "-dcp 1."
        )
    return None


# ── modules ────────────────────────────────────────────────────────────────


@cache
def _muse_fused_ops():
    """Resolve the optional AITER operators once, before tracing any layer."""
    try:
        from aiter.ops.flydsl.muse_post_expert_combine import (
            flydsl_muse_post_expert_combine,
        )
        from aiter.ops.flydsl.muse_residual_gate import (
            flydsl_muse_residual_gate_rmsnorm,
        )
        from aiter.ops.topk import biased_grouped_topk_split
    except ImportError as exc:
        logger.warning("Using unfused Muse operators: %s", exc)
        return None
    return (
        flydsl_muse_post_expert_combine,
        flydsl_muse_residual_gate_rmsnorm,
        biased_grouped_topk_split,
    )


def _use_muse_flydsl(atom_config: Config) -> bool:
    """gfx1250's fused Muse operators (AITER's FlyDSL residual gate and expert
    combine, the split-router top-k); ``ATOM_MUSE_FLYDSL=0`` keeps the
    unfused ops."""
    return (
        envs.ATOM_MUSE_FLYDSL
        and get_gfx_runtime() == "gfx1250"
        and atom_config.torch_dtype == torch.bfloat16
        and atom_config.hf_config.hidden_size == 8192
        and _muse_fused_ops() is not None
    )


class MuseRMSNorm(nn.Module):
    """Zero-centred RMSNorm: effective weight ``bf16(w + gain_center)``.

    ``input_scale`` selects the post-norm variant, which scales the input by the
    weight and then normalizes without one.
    """

    def __init__(
        self,
        dim: int,
        eps: float,
        gain_center: float = 1.0,
        input_scale: bool = False,
    ):
        super().__init__()
        self.eps = eps
        self.gain_center = gain_center
        self.input_scale = input_scale
        self.weight = atom_parameter(torch.zeros(dim, dtype=torch.bfloat16))

    def process_weights_after_loading(self) -> None:
        # The weight is constant after loading: fold the gain centre in once.
        effective = (self.weight.float() + self.gain_center).to(self.weight.dtype)
        self.register_buffer("effective_weight", effective, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns fp32; callers cast to the dtype the next op wants."""
        if self.input_scale:
            return muse_rms(
                self.effective_weight * x.to(self.weight.dtype), None, self.eps
            )
        return muse_rms(x, self.effective_weight, self.eps)


class MuseResidualGate(nn.Module):
    def __init__(self, dim: int, temperature: float):
        super().__init__()
        self.temperature = temperature
        self.gate = atom_parameter(torch.zeros(dim, dtype=torch.bfloat16))

    def process_weights_after_loading(self) -> None:
        # The gate is constant after loading: compute alpha and beta once.
        alpha, beta = residual_gate_coeffs(self.gate, self.temperature)
        self.register_buffer("alpha", alpha, persistent=False)
        self.register_buffer("beta", beta, persistent=False)

    def forward(self, stream: torch.Tensor, branch: torch.Tensor) -> torch.Tensor:
        return self.alpha * stream + self.beta * branch.float()


class MuseRouter(nn.Module):
    """fp32 router weight ``[experts, hidden]`` plus the selection bias."""

    def __init__(self, hidden_size: int, num_experts: int):
        super().__init__()
        self.weight = atom_parameter(
            torch.empty(num_experts, hidden_size, dtype=torch.float32)
        )
        self.e_score_correction_bias = atom_parameter(
            torch.zeros(num_experts, dtype=torch.float32)
        )

        self.register_buffer("split_weight", None, persistent=False)
        # hi/lo bf16 split of the fp32 weight for the decode/verify router GEMM (g1_router); built after loading on gfx950
        self.g1_w2 = None

    def process_weights_after_loading(self) -> None:
        ep_place.permute_router(self)
        if (
            self.weight.is_cuda
            and self.weight.dtype == torch.float32
            and tuple(self.weight.shape) == (g1_router.EXPERTS, g1_router.HIDDEN)
            and get_gfx_runtime() == "gfx950"
        ):
            self.g1_w2 = g1_router.split_weight(self.weight.data)
        if (
            self.weight.is_cuda
            and self.weight.shape == (256, 8192)
            and get_gfx_runtime() == "gfx1250"
        ):
            # The activation is already BF16. Split the FP32 weight so one
            # BF16 GEMM produces the high and residual dot products in FP32.
            high = self.weight.to(torch.bfloat16)
            low = (self.weight - high.float()).to(torch.bfloat16)
            self.split_weight = torch.cat((high, low), dim=0)

    def forward(self, x: torch.Tensor, return_split: bool = False) -> torch.Tensor:
        """fp32 router logits; with ``return_split`` the ``[rows, 2 * experts]``
        high and residual parts of the split GEMM, which AITER's split top-k
        adds itself."""
        if self.split_weight is not None and x.dtype == torch.bfloat16:
            parts = tgemm.mm(x, self.split_weight, otype=torch.float32)
            if return_split:
                return parts
            high, low = parts.chunk(2, dim=-1)
            return high + low
        return F.linear(x.float(), self.weight)


def _qk_prep(q, k, scale, eps, head_dim, dtype):
    """Per-head weightless RMSNorm of q (times the q scale) and k."""

    def rms(x):
        return muse_rms(x.reshape(-1, head_dim), None, eps).reshape(x.shape)

    return (rms(q).to(dtype) * scale).contiguous(), rms(k).to(dtype).contiguous()


def _out_prep(o, gate, eps, head_dim, dtype):
    """Per-head weightless RMSNorm of the attention output times ``sigmoid(gate)``."""
    o = muse_rms(o.reshape(-1, head_dim), None, eps).reshape(o.shape)
    return o.to(dtype) * torch.sigmoid(gate)


class MuseSparkAttention(nn.Module):
    def __init__(self, atom_config: Config, layer_num: int, prefix: str):
        super().__init__()
        config = atom_config.hf_config
        tp_size = get_tensor_model_parallel_world_size()
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads // tp_size
        self.num_kv_heads = max(1, config.num_key_value_heads // tp_size)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.norm_eps = config.rms_norm_eps
        self.qk_scale = config.qk_scale_factor

        self.register_buffer("qkvg_weight", None, persistent=False)
        self.register_buffer("qkvg_fp8", None, persistent=False)
        self.register_buffer("qkvg_channels", None, persistent=False)
        self.register_buffer("qkvg_fp8_shuffled", None, persistent=False)
        self.qkv_proj = QKVParallelLinear(
            hidden_size=config.hidden_size,
            head_size=self.head_dim,
            total_num_heads=config.num_attention_heads,
            total_num_kv_heads=config.num_key_value_heads,
            bias=False,
            quant_config=atom_config.quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.gate_proj = ColumnParallelLinear(
            config.hidden_size,
            config.num_attention_heads * self.head_dim,
            bias=False,
            quant_config=atom_config.quant_config,
            prefix=f"{prefix}.gate_proj",
        )
        self.o_proj = RowParallelLinear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=atom_config.quant_config,
            reduce_results=True,
            prefix=f"{prefix}.o_proj",
        )
        # Row-sharded prefill (sp_prefill) applies the whole o_proj to each
        # rank's rows. The whole weight is built by MuseSparkTextModel.process_weights_after_loading,
        # all layers or none, and only when the row-sharded path can really run.
        self.o_proj_full = None

        self.k1 = False  # set by MuseSparkTextModel when the fused kernels apply
        theta = config.layer_rope_theta[layer_num]
        self.rotary_emb = (
            get_rope(
                self.head_dim,
                rotary_dim=self.head_dim,
                max_position=atom_config.max_model_len,
                base=theta,
                is_neox_style=True,
            )
            if theta
            else None
        )
        sliding = config.layer_types[layer_num] == "sliding_attention"
        self.use_fused_rope_cache = (
            self.rotary_emb is not None
            and hasattr(self.rotary_emb, "cos_cache")
            and hasattr(self.rotary_emb, "sin_cache")
            and self.rotary_emb.cos_cache.dtype == torch.bfloat16
            and get_gfx_runtime() == "gfx1250"
            and self.head_dim == 64
            and atom_config.kv_cache_dtype == "bf16"
            and atom_config.torch_dtype == torch.bfloat16
            and atom_config.sequence_parallel_size == 1
            and not envs.ATOM_USE_UNIFIED_ATTN
            and not is_plugin_mode()
        )
        attention_kwargs = {}
        if get_gfx_runtime() == "gfx950" and atom_config.kv_cache_dtype == "fp8":
            from atom.models.muse_spark.fixed_fp8 import MuseFixedFp8Attention

            # The attention implementation runs the fused prologue itself (in the verify graph, one kernel with the cache store).
            attention_kwargs = {
                "impl_cls": MuseFixedFp8Attention,
                "rotary_emb": self.rotary_emb,
                "muse_q_scale": self.qk_scale,
                "muse_norm_eps": self.norm_eps,
                "muse_attn_backend": getattr(atom_config, "muse_attn_backend", None),
            }
        if self.use_fused_rope_cache:
            from atom.models.muse_spark.attention import MuseSparkPagedAttention

            attention_kwargs = {
                "impl_cls": MuseSparkPagedAttention,
                "rotary_emb": self.rotary_emb,
                "muse_q_scale": self.qk_scale,
                "muse_norm_eps": self.norm_eps,
            }
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            kv_cache_dtype=atom_config.kv_cache_dtype,
            layer_num=layer_num,
            per_layer_sliding_window=config.sliding_window if sliding else None,
            prefix=f"{prefix}.attn",
            **attention_kwargs,
        )

    def process_weights_after_loading(self) -> None:
        qkv, gate = self.qkv_proj, self.gate_proj
        if (
            get_gfx_runtime() == "gfx950"
            and qkv.weight.dtype == gate.weight.dtype == torch.bfloat16
        ):
            from atom.models.muse_spark.fixed_fp8 import encode_rows

            self.qkvg_fp8, self.qkvg_channels = encode_rows(
                torch.cat((qkv.weight, gate.weight))
            )
            # FlyDSL preshuffle a8w8 path for the same fp8 weight:
            # the public gemm_a8w8_bpreshuffle consumes the muse_spark_open
            # tuned rows through the active strict scope.  The Triton
            # gemm_a8w8 development arm is kept only outside strict scope.
            from atom.models.muse_spark.qkvg_flydsl import (
                flydsl_scope_active,
                preshuffle_qkvg_weight,
                qkvg_flydsl_decision,
            )

            enabled, reason = qkvg_flydsl_decision(*self.qkvg_fp8.shape)
            if not enabled and flydsl_scope_active():
                raise RuntimeError(
                    "Muse qkvg FlyDSL strict scope is active but the qkvg path "
                    f"is unavailable: {reason}"
                )
            self.qkvg_fp8_shuffled = (
                preshuffle_qkvg_weight(self.qkvg_fp8) if enabled else None
            )
        if not (
            get_gfx_runtime()
            in (
                "gfx1250",
                "gfx950",
            )  # one qkv+gate projection on gfx950 too (the fused-weight views below, no extra memory)
            and qkv.weight.is_cuda
            and qkv.weight.dtype == gate.weight.dtype == torch.bfloat16
            and qkv.quant_type.value == gate.quant_type.value == QuantType.No.value
            and not (qkv.quant_config and qkv.quant_config.online_quant)
            and (self.q_size + 2 * self.kv_size) % 128 == self.q_size % 128 == 0
        ):
            return
        # Keep the original checkpoint shard loaders. Both parameters now view
        # their own rows of the one allocation used by the fused projection.
        if self.qkvg_weight is None:
            self.qkvg_weight = torch.cat((qkv.weight.data, gate.weight.data))
        else:
            self.qkvg_weight[: qkv.weight.size(0)].copy_(qkv.weight)
            self.qkvg_weight[qkv.weight.size(0) :].copy_(gate.weight)
        qkv.weight.data, gate.weight.data = self.qkvg_weight.split(
            [qkv.weight.size(0), gate.weight.size(0)]
        )

    def _head_rms(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        return muse_rms(x.reshape(-1, self.head_dim), None, self.norm_eps).reshape(
            shape
        )

    def forward(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(self.forward_heads(positions, x))

    def forward_heads(
        self, positions: torch.Tensor, x: torch.Tensor, fuse=None, k1: bool = True
    ) -> torch.Tensor:
        """Everything up to the output projection: this rank's heads' gated output.
        ``fuse`` (the row-sharded eager path) wraps the two per-head chains in
        compiled graphs; under the compiled TP path they are traced inline.
        ``k1=False`` (row-sharded eager path only) skips the fused kernels."""
        fuse = fuse or (lambda f: f)
        use_k1 = self.k1 and k1
        from atom.models.muse_spark.fixed_fp8 import (
            Fp8Rows,
            qkvg_rows_gemm,
        )

        if isinstance(x, Fp8Rows):
            # row-sharded prefill: the layer input arrived as E4M3 rows + scales (sp_prefill), the projection is the verify step's fp8 one
            projected = qkvg_rows_gemm(x, self.qkvg_fp8, self.qkvg_channels)
            qkv, gate = projected.split(
                [self.q_size + 2 * self.kv_size, self.q_size], -1
            )
        elif self.qkvg_fp8 is not None and self.qkvg_weight is not None:
            # The FP8 (33..128 decode / verify rows) or BF16 choice is made inside the op body, per captured graph size.
            from atom.models.muse_spark.qkvg import muse_qkvg_project

            projected = muse_qkvg_project(
                x,
                self.qkvg_weight,
                self.qkvg_fp8,
                self.qkvg_channels,
                self.qkvg_fp8_shuffled,
            )
            qkv, gate = projected.split(
                [self.q_size + 2 * self.kv_size, self.q_size], -1
            )
        elif self.qkvg_weight is not None:
            projected = tgemm.mm(x, self.qkvg_weight, otype=x.dtype)
            qkv, gate = projected.split(
                [self.q_size + 2 * self.kv_size, self.q_size], -1
            )
        else:
            qkv = self.qkv_proj(x)
            gate = self.gate_proj(x)
        q, k, v = torch.split(qkv, [self.q_size, self.kv_size, self.kv_size], dim=-1)
        dtype = x.dtype
        gated = False
        if self.use_fused_rope_cache:
            o = self.attn(q, k, v, positions, qkv=qkv)
        elif (
            use_k1
            and qkv.stride(-1) == 1
            and getattr(self.attn.impl, "fused_prologue", False)
        ):
            # The attention op runs the fused prologue itself (in the verify graph: one kernel with the cache store) and
            # applies the output gate itself (passed in q_scale): result = head RMSNorm(o) x sigmoid(gate).
            gated = gate.stride(-1) == 1 and gate.dtype == x.dtype
            o = self.attn(q, k, v, positions, q_scale=gate if gated else None, qkv=qkv)
        elif use_k1 and qkv.stride(-1) == 1:
            # Fused prologue: qk-norm, q_scale, RoPE (when the layer has it) and the v copy in one kernel.
            cos = sin = None
            if self.rotary_emb is not None:
                cos = self.rotary_emb.cos_cache.view(
                    self.rotary_emb.cos_cache.shape[0], -1
                )
                sin = self.rotary_emb.sin_cache.view(
                    self.rotary_emb.sin_cache.shape[0], -1
                )
            q, k, v = torch.ops.muse_k1.attn_prologue(
                qkv, positions, cos, sin, self.qk_scale, self.norm_eps
            )
            o = self.attn(q, k, v, positions)
        else:
            q, k = fuse(_qk_prep)(
                q, k, self.qk_scale, self.norm_eps, self.head_dim, dtype
            )
            if self.rotary_emb is not None:
                q, k = self.rotary_emb(positions, q, k)
            o = self.attn(q, k, v.contiguous(), positions)
        if use_k1:
            if gated:
                return o
            # Per-head weightless RMSNorm of the attention output times sigmoid(gate)
            return torch.ops.muse_k1.attn_out_gate(o, gate, self.norm_eps)
        return fuse(_out_prep)(o, gate, self.norm_eps, self.head_dim, dtype)


class MuseSparkMoE(nn.Module):
    def __init__(self, atom_config: Config, prefix: str):
        super().__init__()
        config = atom_config.hf_config
        if config.num_shared_experts:
            raise ValueError("Muse Spark has routed experts only")
        self.top_k = config.num_experts_per_tok
        self.use_aiter_routing = (
            get_gfx_runtime() == "gfx1250"
            and config.num_local_experts == 256
            and self.top_k == 8
        )
        self.multiplier = config.output_multiplier
        self.route_scale = config.routed_scaling_factor
        # FlyDSL fused routing (gfx950, 256 experts, top-8) in place of muse_route.
        self.use_k2_route = (
            not self.use_aiter_routing
            and k2_ops.route_supported(config)
            and torch.cuda.is_available()
        )
        if self.use_k2_route:
            k2_ops.warm_up(torch.device("cuda", torch.cuda.current_device()))
        self.expert_dim = config.moe_hidden_size
        self.post_norm_eps = config.post_norm_eps
        self.k1 = False  # set by MuseSparkTextModel when the fused kernels apply
        # gfx1250: `_forward_gfx1250` (AITER's split top-k, the FlyDSL combine).
        self.use_gfx1250_moe = get_gfx_runtime() == "gfx1250"
        self.use_muse_flydsl = (
            _use_muse_flydsl(atom_config)
            and self.expert_dim == 4096
            and self.top_k == 8
        )
        if self.use_muse_flydsl:
            self._flydsl_combine, _, self._split_topk = _muse_fused_ops()

        self.gate = MuseRouter(config.hidden_size, config.num_local_experts)
        self.pre_expert_proj = ReplicatedLinear(
            config.hidden_size,
            self.expert_dim,
            bias=False,
            quant_config=atom_config.quant_config,
            prefix=f"{prefix}.pre_expert_proj",
        )
        self.pre_expert_norm = MuseRMSNorm(self.expert_dim, config.rms_norm_eps)
        # The checkpoint keeps this under experts.; weights_mapping moves it here.
        self.post_expert_norm = MuseRMSNorm(
            self.expert_dim, config.post_norm_eps, input_scale=True
        )
        self.experts = FusedMoE(
            num_experts=config.num_local_experts,
            top_k=1,
            hidden_size=self.expert_dim,
            intermediate_size=config.moe_intermediate_size,
            reduce_results=False,
            renormalize=False,
            quant_config=atom_config.quant_config,
            prefix=f"{prefix}.experts",
            custom_routing_function=_slot_routing,
            config=config,
        )
        # Static expert -> rank placement (table of ep_place): relabels the expert id space, weights and router rows follow.
        _g2_layer = ep_place.layer_of(prefix)
        if (
            _g2_layer is not None
            and ep_place.supported(config)
            and ep_place.attach(self, _g2_layer)
            and _g2_layer == 0
        ):
            print(
                "static expert placement enabled (per-layer table, 62 layers)",
                flush=True,
            )
        # Norm + sort + MXFP4 quantisation of the decode MoE front in one kernel (moe_prep); the layer opts in here, the row count decides at run time.
        self.prep_experts = moe_prep.supported(self.experts)
        if get_gfx_runtime() == "gfx1250" and isinstance(
            self.experts.quant_method, UnquantizedFusedMoEMethod
        ):
            from atom.models.muse_spark.bf16 import MuseSparkBF16MoEMethod

            self.experts.quant_method = MuseSparkBF16MoEMethod(
                self.experts.quant_method.moe
            )
        method = self.experts.quant_method
        # Plain EP on gfx1250: the expert call takes the top-k ids directly
        # ("" keeps the paths below).
        self.ep_slots = self._ep_slots_kind(method)
        # MXFP4 EP slots straight into the FlyDSL combine, without the gather.
        if (
            self.ep_slots == "mxfp4"
            and self.use_muse_flydsl
            and has_native_slot_rows_ep()
        ):
            self.ep_slots = "mxfp4-rows"
        if self.ep_slots == "bf16":
            from atom.models.muse_spark.bf16 import muse_bf16_slots_ep

            self._bf16_slots_ep = muse_bf16_slots_ep
        self.use_native_slots = (
            not self.ep_slots
            and get_gfx_runtime() == "gfx1250"
            and self.top_k == 8
            and self.expert_dim == 4096
            and not self.experts.use_ep
            and self.experts.tp_size == 4
            and self.experts.dp_size == 1
            and isinstance(method, Mxfp4MoEMethod)
            and method.quant_type.value == QuantType.per_1x32.value
            and method.intermediate_size == 1024
            and not method.intermediate_pad
            and not method.static_input_scales
            and not self.experts.has_bias
            and not method.fp8_activations
            and method.is_guinterleave
            and has_native_slots()
        )
        if isinstance(method, Mxfp4MoEMethod) and not getattr(
            MuseSparkMoE, "_slots_logged", False
        ):
            MuseSparkMoE._slots_logged = True
            print(
                f"MoE expert slots: native_slots={self.use_native_slots} "
                f"use_ep={self.experts.use_ep} tp={self.experts.tp_size} "
                f"ep={self.experts.ep_size} local_experts={self.experts.local_num_experts} "
                f"inter={getattr(method, 'intermediate_size', None)}",
                flush=True,
            )
        if self.experts.use_ep and not getattr(MuseSparkMoE, "_ep_logged", False):
            MuseSparkMoE._ep_logged = True
            ex = self.experts
            logger.info(
                "Muse EP placement %s rank=%d/%d expert_tp=%d owned=%d "
                "w13=%s w2=%s method=%s ep_slots=%s",
                prefix,
                ex.ep_rank,
                ex.ep_size,
                ex.tp_size,
                ex.local_num_experts,
                tuple(ex.w13_weight.shape),
                tuple(ex.w2_weight.shape),
                type(ex.quant_method).__name__,
                self.ep_slots or ("native" if self.use_native_slots else "expanded"),
            )
        unsupported = _slot_moe_unsupported(self.experts, atom_config)
        if unsupported:
            raise NotImplementedError(unsupported)
        self.post_expert_proj = ReplicatedLinear(
            self.expert_dim,
            config.hidden_size,
            bias=False,
            quant_config=atom_config.quant_config,
            prefix=f"{prefix}.post_expert_proj",
        )
        # [pre_expert_proj; router high; router low], set by post_load when the
        # router and pre_expert_proj run as one op (`muse_spark/router_preproj.py`).
        self.register_buffer("router_preproj_weight", None, persistent=False)

    def post_load(self) -> None:
        """Hold ``pre_expert_proj`` and the split router weight as one tensor.

        Runs after every child's weight processing (the router's rows already
        in the static placement's order). Both originals become views of the
        merged weight. A preload client keeps the daemon's storage alive, so
        avoid allocating a private copy there (72 MiB per layer on Muse)."""
        pre = self.pre_expert_proj
        gate = self.gate
        if (
            not envs.ATOM_MUSE_MERGED_ROUTER_PREPROJ
            or envs.ATOM_PRELOAD == "server"
            or self.router_preproj_weight is not None
            or not (self.use_muse_flydsl and self.use_aiter_routing)
            or gate.split_weight is None
            or pre.bias is not None
            or pre.weight.dtype != torch.bfloat16
            or pre.weight.shape != (self.expert_dim, gate.split_weight.shape[1])
            or getattr(pre, "quant_type", QuantType.per_Token).value
            != QuantType.No.value
        ):
            return
        merged = torch.cat((pre.weight.data, gate.split_weight), dim=0)
        pre.weight.data = merged[: self.expert_dim]
        gate.split_weight = merged[self.expert_dim :]
        self.router_preproj_weight = merged
        if not getattr(MuseSparkMoE, "_logged_router_preproj", False):
            MuseSparkMoE._logged_router_preproj = True
            logger.info(
                "Muse MoE router + pre_expert_proj merged: weight %s, one GEMM up "
                "to %d rows",
                tuple(merged.shape),
                MERGED_MAX_ROWS,
            )

    def _ep_slots_kind(self, method) -> str:
        """Which EP expert call takes the top-k ids directly, or "" for none.

        Plain EP on gfx1250 only: experts whole on each rank (expert TP 1), no
        DP and no all-to-all kernel, the FlyDSL / grouped GEMM paths rather
        than the Triton MoE."""
        ex = self.experts
        if (
            get_gfx_runtime() != "gfx1250"
            or self.top_k != 8
            or not ex.use_ep
            or ex.tp_size != 1
            or ex.dp_size != 1
            or ex.expert_map is None
            or ex.has_bias
            or getattr(method, "fused_experts", None) is not None
        ):
            return ""
        from atom.models.muse_spark.bf16 import MuseSparkBF16MoEMethod

        if isinstance(method, MuseSparkBF16MoEMethod):
            return "bf16" if has_bf16_slots_ep() else ""
        if (
            isinstance(method, Mxfp4MoEMethod)
            and ex.expert_mask is not None
            and method.quant_type.value == QuantType.per_1x32.value
            and not method.intermediate_pad
            and not method.static_input_scales
            and not method.fp8_activations
            and method.is_guinterleave
            and not getattr(method, "use_triton", False)
            and not getattr(method, "use_triton_ep", False)
            and not getattr(method, "use_triton_decode", False)
            and not getattr(method, "use_flydsl_herd", False)
            and has_native_slots_ep()
        ):
            return "mxfp4"
        return ""

    def _route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_k2_route and self.gate.g1_w2 is not None:
            # Split-K partial router GEMM + route with the reduction folded in (rows > 256, i.e. prefill, take the original path inside the op).
            return g1_router.muse_g1_route(
                x, self.gate.g1_w2, self.gate.weight, self.gate.e_score_correction_bias
            )
        if (
            self.use_muse_flydsl
            and self.use_aiter_routing
            and self.gate.split_weight is not None
            and x.dtype == torch.bfloat16
        ):
            # The split GEMM's two halves go straight into AITER's top-k, which
            # adds them and applies the output multiplier before the sigmoid.
            return self._split_topk(
                self.gate(x, return_split=True),
                self.gate.e_score_correction_bias,
                self.top_k,
                self.multiplier,
                self.route_scale,
            )
        logits = self.gate(x)
        if self.use_aiter_routing:
            # One group covers all experts. The bias affects selection only.
            return rocm_aiter_grouped_topk(
                x,
                logits * self.multiplier,
                self.top_k,
                renormalize=True,
                num_expert_group=1,
                topk_group=1,
                scoring_func="sigmoid",
                e_score_correction_bias=self.gate.e_score_correction_bias,
                routed_scaling_factor=self.route_scale,
            )
        if self.use_k2_route:
            weights, ids = k2_ops.muse_k2_route(
                logits, self.gate.e_score_correction_bias
            )
            return weights, ids
        return muse_route(
            logits,
            self.gate.e_score_correction_bias,
            self.top_k,
            self.multiplier,
            self.route_scale,
        )

    def route_rows(
        self, x: torch.Tensor, k2: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``_route`` for the row-sharded eager path, FlyDSL route switchable per call."""
        if self.use_k2_route and not k2:
            return muse_route(
                self.gate(x),
                self.gate.e_score_correction_bias,
                self.top_k,
                self.multiplier,
                self.route_scale,
            )
        return self._route(x)

    def _forward_gfx1250(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.shape[0]
        if (
            self.router_preproj_weight is not None
            and x.dtype == torch.bfloat16
            and tokens != 0
        ):
            h, scores, ids = muse_router_preproj_op(
                x,
                self.router_preproj_weight,
                self.gate.e_score_correction_bias,
                self.pre_expert_norm.effective_weight,
                self.pre_expert_norm.eps,
                self.top_k,
                self.multiplier,
                self.route_scale,
            )
        else:
            scores, ids = self._route(x)
            h = self.pre_expert_proj(x)
            if (
                self.use_muse_flydsl
                and h.is_cuda
                and h.shape[0] != 0
                and h.dtype == x.dtype == torch.bfloat16
            ):
                from aiter import rms_norm

                h = rms_norm(
                    h, self.pre_expert_norm.effective_weight, self.pre_expert_norm.eps
                )
            else:
                h = self.pre_expert_norm(h).to(x.dtype)
        ex = self.experts
        if self.ep_slots == "mxfp4-rows" and h.dtype == torch.bfloat16:
            out = muse_native_slots_ep_combine(
                h,
                ids.to(torch.int32),
                scores.float().contiguous(),
                ex.w13_weight,
                ex.w2_weight,
                ex.w13_weight_scale,
                ex.w2_weight_scale,
                ex.expert_mask,
                self.post_expert_norm.effective_weight,
                self.post_norm_eps,
            )
            return self.post_expert_proj(tensor_model_parallel_all_reduce(out))
        if self.ep_slots.startswith("mxfp4"):
            y = muse_native_slots_ep(
                h,
                ids.to(torch.int32),
                ex.w13_weight,
                ex.w2_weight,
                ex.w13_weight_scale,
                ex.w2_weight_scale,
                ex.expert_mask,
            )
        elif self.ep_slots == "bf16":
            y = self._bf16_slots_ep(
                h, ids.to(torch.int32), ex.w13_weight, ex.w2_weight, ex.expert_map
            )
        elif self.use_native_slots:
            args = (
                h,
                ids,
                ex.w13_weight,
                ex.w2_weight,
                ex.w13_weight_scale,
                ex.w2_weight_scale,
            )
            y = muse_native_slots(*args)
        else:
            slots = h.repeat_interleave(self.top_k, dim=0)
            y = self.experts(slots, ids.reshape(-1, 1).float())
        # A TP-sharded expert returns a partial sum: complete it before the
        # per-slot norm. Under EP each slot is complete on its owning rank and
        # zero elsewhere, so the sum is reduced after the combine instead.
        if ex.tp_size > 1:
            y = tensor_model_parallel_all_reduce(y)
        slots = y.view(tokens, self.top_k, self.expert_dim)
        if (
            self.use_muse_flydsl
            and slots.dtype == torch.bfloat16
            and slots.is_contiguous()
        ):
            out = self._flydsl_combine(
                slots,
                scores.float().contiguous(),
                self.post_expert_norm.effective_weight,
                self.post_norm_eps,
            )
        else:
            out = post_expert_combine(
                slots,
                scores,
                self.post_expert_norm.effective_weight,
                self.post_norm_eps,
            )
        if ex.tp_size == 1 and ex.ep_size > 1:
            out = tensor_model_parallel_all_reduce(out)
        return self.post_expert_proj(out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_gfx1250_moe:
            return self._forward_gfx1250(x)
        tokens = x.shape[0]
        k1_slots = self.k1 and not self.use_native_slots
        prep = k1_slots and self.prep_experts
        # Route + prep + experts in one op: decode batches fold the route's launch into the prep launch
        # (moe_prep's route-in-prep variant); every other row count keeps the separate route below.
        route_fused = prep and self.use_k2_route and self.gate.g1_w2 is not None
        if route_fused:
            y, scores, ids = moe_prep.moe_experts_route(
                x,
                self.pre_expert_proj(x),
                self.gate.g1_w2,
                self.gate.weight,
                self.gate.e_score_correction_bias,
                self.pre_expert_norm.effective_weight,
                self.pre_expert_norm.eps,
                self.experts.layer_name,
            )
        else:
            scores, ids = self._route(x)
            if prep:
                # Fused pre_expert_norm + sort + quantisation + the experts; the prefill / > 256 row path of the op is the original one below.
                y = moe_prep.moe_experts(
                    self.pre_expert_proj(x),
                    ids,
                    self.pre_expert_norm.effective_weight,
                    self.pre_expert_norm.eps,
                    self.experts.layer_name,
                )
            elif k1_slots:
                # Fused pre_expert_norm and the top_k-fold row repeat in one kernel.
                slots = torch.ops.muse_k1.pre_expert_norm_expand(
                    self.pre_expert_proj(x),
                    self.pre_expert_norm.effective_weight,
                    self.pre_expert_norm.eps,
                    self.top_k,
                )
            else:
                h = self.pre_expert_norm(self.pre_expert_proj(x)).to(x.dtype)
        if self.use_native_slots:
            ex = self.experts
            args = (
                h,
                ids,
                ex.w13_weight,
                ex.w2_weight,
                ex.w13_weight_scale,
                ex.w2_weight_scale,
            )
            # EP: slots of experts on other ranks come back as zero rows.
            y = (
                muse_native_slots_ep(*args, ex.expert_mask)
                if ex.use_ep
                else muse_native_slots(*args)
            )
        elif not prep:
            if not k1_slots:
                slots = h.repeat_interleave(self.top_k, dim=0)
            y = self.experts(
                slots,
                ids.reshape(-1, 1) if self.use_k2_route else ids.reshape(-1, 1).float(),
            )
        # A TP-sharded expert returns a partial sum: complete it before the
        # per-slot norm. Under EP each slot is complete on its owning rank and
        # zero elsewhere, so the sum is reduced after the combine instead.
        if self.experts.tp_size > 1:
            y = tensor_model_parallel_all_reduce(y)
        if self.k1:
            # Fused per-slot input-scaled RMSNorm + weighted slot sum in one pass over y.
            out = torch.ops.muse_k1.post_expert_combine(
                y, scores, self.post_expert_norm.effective_weight, self.post_norm_eps
            )
        else:
            out = post_expert_combine(
                y.view(tokens, self.top_k, self.expert_dim),
                scores,
                self.post_expert_norm.effective_weight,
                self.post_norm_eps,
            )
        if self.experts.tp_size == 1 and self.experts.ep_size > 1:
            out = tensor_model_parallel_all_reduce(out)
        return self.post_expert_proj(out)


class MuseSparkDecoderLayer(nn.Module):
    def __init__(self, atom_config: Config, prefix: str, layer_num: int):
        super().__init__()
        config = atom_config.hf_config
        eps, post_eps = config.rms_norm_eps, config.post_norm_eps
        temperature = config.residual_gate_temperature
        if config.mlp_layer_types[layer_num] != "sparse":
            raise ValueError("Muse Spark Open is MoE in every layer")
        self.input_layernorm = MuseRMSNorm(config.hidden_size, eps)
        self.self_attn = MuseSparkAttention(
            atom_config, layer_num, prefix=f"{prefix}.self_attn"
        )
        self.post_attn_eps = post_eps
        self.post_attention_residual_gate = MuseResidualGate(
            config.hidden_size, temperature
        )
        self.pre_feedforward_layernorm = MuseRMSNorm(config.hidden_size, eps)
        self.mlp = MuseSparkMoE(atom_config, prefix=f"{prefix}.mlp")
        self.post_feedforward_layernorm = MuseRMSNorm(
            config.hidden_size, post_eps, input_scale=True
        )
        self.post_feedforward_residual_gate = MuseResidualGate(
            config.hidden_size, temperature
        )
        if _use_muse_flydsl(atom_config):
            _, self._flydsl_gate, _ = _muse_fused_ops()

    def forward(self, positions: torch.Tensor, stream: torch.Tensor) -> torch.Tensor:
        attn_in = self.input_layernorm(stream).to(torch.bfloat16)
        attn_out = self.self_attn(positions, attn_in)
        # post_attn_norm is weightless and leaves the branch in its dtype.
        attn_out = muse_rms(attn_out, None, self.post_attn_eps).to(attn_out.dtype)
        stream = self.post_attention_residual_gate(stream, attn_out)
        ffn_in = self.pre_feedforward_layernorm(stream).to(torch.bfloat16)
        ffn_out = self.mlp(ffn_in)
        ffn_out = self.post_feedforward_layernorm(ffn_out).to(ffn_out.dtype)
        return self.post_feedforward_residual_gate(stream, ffn_out)

    def forward_flydsl(
        self,
        positions: torch.Tensor,
        stream: torch.Tensor,
        attn_in: torch.Tensor,
        next_norm: MuseRMSNorm,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """gfx1250 layer body with AITER's fused residual gate. ``attn_in`` is
        this layer's normalized input; returns the stream after the layer and
        ``next_norm`` of it (the next layer's input, or the final norm)."""
        attn_out = self.self_attn(positions, attn_in)
        gate = self.post_attention_residual_gate
        norm = self.pre_feedforward_layernorm
        # post_attn_norm + residual gate + pre_feedforward_layernorm, one launch.
        stream, ffn_in = self._flydsl_gate(
            stream,
            attn_out,
            gate.alpha,
            gate.beta,
            norm.effective_weight,
            post_eps=self.post_attn_eps,
            pre_eps=norm.eps,
        )
        ffn_out = self.mlp(ffn_in)
        post = self.post_feedforward_layernorm
        gate = self.post_feedforward_residual_gate
        # post_feedforward_layernorm + residual gate + next_norm, one launch.
        return self._flydsl_gate(
            stream,
            ffn_out,
            gate.alpha,
            gate.beta,
            next_norm.effective_weight,
            post_weight=post.effective_weight,
            post_eps=post.eps,
            pre_eps=next_norm.eps,
        )

    def forward_k1(
        self, positions: torch.Tensor, stream: torch.Tensor, attn_in: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused layer body. ``attn_in`` is this layer's already-normalized input (bf16). Returns
        ``(ffn_out, stream)``: the MoE output still to be joined into the stream, and the stream
        after the attention gate.  The post-FFN boundary (post norm, residual gate, next layer's
        input norm, DFlash2 tap) is one kernel launched by the text model."""
        attn_out = self.self_attn(positions, attn_in)
        # Fused post_attn_norm + residual gate + pre_feedforward_layernorm.
        stream, ffn_in = torch.ops.muse_k1.gate_boundary(
            attn_out,
            stream,
            self.post_attention_residual_gate.alpha,
            self.post_attention_residual_gate.beta,
            None,
            self.pre_feedforward_layernorm.effective_weight,
            None,
            self.post_attn_eps,
            self.pre_feedforward_layernorm.eps,
        )
        return self.mlp(ffn_in), stream


@support_torch_compile
class MuseSparkTextModel(nn.Module):
    def __init__(self, *, atom_config: Config, prefix: str = ""):
        super().__init__()
        config = atom_config.hf_config
        if get_pp_group().world_size > 1:
            raise NotImplementedError("Muse Spark does not support pipeline parallel")
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size
        )
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix, layer_num=None: MuseSparkDecoderLayer(
                atom_config, prefix=prefix, layer_num=layer_num
            ),
            prefix=f"{prefix}.layers",
        )
        self.norm = MuseRMSNorm(
            config.hidden_size, config.rms_norm_eps, gain_center=0.0
        )
        # Standalone-draft (DSpark/DFlash2) aux capture, filled in-forward
        # because @support_torch_compile skips submodule forward hooks.
        self._aux_taps: dict = {}
        # Row-sharded prefill: the engine-level reason it can never run (None = may run).
        self._sp_cfg_reason = sp_prefill.config_unsupported_reason(atom_config)
        # gfx1250: AITER's fused residual gate at every block boundary.
        self.use_muse_flydsl = _use_muse_flydsl(atom_config)
        if self.use_muse_flydsl:
            own = self.layers[self.start_layer : self.end_layer]
            logger.info(
                "Muse FlyDSL enabled: %d decoder layers, %d MoE layers",
                len(own),
                sum(layer.mlp.use_muse_flydsl for layer in own),
            )
        # Fused attention-prologue / gate-boundary / post-expert-combine kernels (gfx950, Muse
        # TP4/EP4 shapes only; any other configuration keeps the original code path).
        tp = get_tensor_model_parallel_world_size()
        self.k1, k1_reason = k1_decision(
            config.hidden_size,
            config.moe_hidden_size,
            config.num_experts_per_tok,
            config.head_dim,
            config.num_attention_heads // tp,
            max(1, config.num_key_value_heads // tp),
        )
        if get_tensor_model_parallel_rank() == 0:
            logger.info(
                "fused elementwise/norm kernels %s: %s",
                "ENABLED" if self.k1 else "DISABLED",
                k1_reason,
            )
        if self.k1:
            for layer in self.layers[self.start_layer : self.end_layer]:
                rope = layer.self_attn.rotary_emb
                layer.self_attn.k1 = rope is None or (
                    rope.cos_cache.dtype == torch.bfloat16
                    and rope.cos_cache.shape[-1] == config.head_dim // 2
                )
                layer.mlp.k1 = True
        if get_tensor_model_parallel_rank() == 0:
            own = list(self.layers[self.start_layer : self.end_layer])
            logger.info(
                "attention prologue/out-gate fused on %d/%d layers (fused %s)",
                sum(1 for layer in own if getattr(layer.self_attn, "k1", False)),
                len(own),
                "on" if self.k1 else "off",
            )
            logger.info(
                "FlyDSL fused MoE routing on %d/%d layers",
                sum(1 for layer in own if getattr(layer.mlp, "use_k2_route", False)),
                len(own),
            )
            from atom.models.muse_spark.flydsl_attn import (
                log_attention_backend,
                log_attention_routes,
            )

            attn_impls = [
                getattr(getattr(layer.self_attn, "attn", None), "impl", None)
                for layer in own
            ]
            log_attention_backend(attn_impls)
            log_attention_routes(attn_impls)

    def process_weights_after_loading(self) -> None:
        """Parent-first, so before any layer's own hook: o_proj still holds the loaded shard.
        Builds every layer's whole o_proj or none, and logs which on rank 0."""
        sp_prefill.build_all(self, self._sp_cfg_reason)

    def set_aux_hidden_state_rows(self, layer_ids, buffers) -> None:
        """Bind the drafter's aux buffers (one per tapped target layer id) so
        this compiled forward writes each tapped layer's OUTPUT residual stream
        into them in place (buf[i] <- hidden_states[layer_id+1])."""
        self._aux_taps = {int(lid): buf for lid, buf in zip(layer_ids, buffers)}

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            h = self.get_input_embeddings(input_ids)
            # embed_norm: weightless, in the embedding dtype.
            h = muse_rms(h, None, self.config.rms_norm_eps).to(h.dtype)
        else:
            h = inputs_embeds
        stream = h.float()
        aux = self._aux_taps
        if self.k1:
            layers = list(self.layers[self.start_layer : self.end_layer])
            attn_in = layers[0].input_layernorm(stream).to(torch.bfloat16)
            for i, layer in enumerate(layers):
                ffn_out, stream = layer.forward_k1(positions, stream, attn_in)
                nxt = (
                    layers[i + 1].input_layernorm if i + 1 < len(layers) else self.norm
                )
                # Fused post_feedforward_layernorm + residual gate + next layer's input norm
                # (the final model norm after the last layer) + DFlash2 tap write, one kernel.
                stream, attn_in = torch.ops.muse_k1.gate_boundary(
                    ffn_out,
                    stream,
                    layer.post_feedforward_residual_gate.alpha,
                    layer.post_feedforward_residual_gate.beta,
                    layer.post_feedforward_layernorm.effective_weight,
                    nxt.effective_weight,
                    aux.get(self.start_layer + i) if aux else None,
                    layer.post_feedforward_layernorm.eps,
                    nxt.eps,
                )
            return attn_in
        if self.use_muse_flydsl and self.end_layer > self.start_layer:
            layers = list(self.layers[self.start_layer : self.end_layer])
            attn_in = layers[0].input_layernorm(stream).to(torch.bfloat16)
            for i, layer in enumerate(layers):
                # The last layer's boundary feeds the final norm, so one fused
                # kernel closes the stack as it does between layers.
                nxt = (
                    layers[i + 1].input_layernorm if i + 1 < len(layers) else self.norm
                )
                stream, attn_in = layer.forward_flydsl(positions, stream, attn_in, nxt)
                if aux:
                    buf = aux.get(self.start_layer + i)
                    if buf is not None:
                        buf[: stream.shape[0]].copy_(stream)
            return attn_in
        for i, layer in enumerate(self.layers[self.start_layer : self.end_layer]):
            stream = layer(positions, stream)
            if aux:
                buf = aux.get(self.start_layer + i)
                if buf is not None:
                    buf[: stream.shape[0]].copy_(stream)
        return self.norm(stream.to(torch.bfloat16)).to(torch.bfloat16)


class MuseSparkLMHead(ParallelLMHead):
    """fp32 logits (the reference accumulates and softcaps in fp32), laid out
    as `ParallelLMHead.forward`'s: ``(num_tokens, 1, vocab_size)``."""

    # this forward never takes the DP-sharded head: no bound, no calibration
    dp_sharded_dispatch = False
    # compute_logits applies output_multiplier and tanh softcap over lm_head
    logits_are_head = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        forward_context = get_forward_context()
        context = forward_context.context
        if context.is_prefill and not context.is_draft:
            last_indices = forward_context.attn_metadata.cu_seqlens_q[1:] - 1
            x = x[last_indices].contiguous()
        logits = torch.mm(x, self.weight.t(), out_dtype=torch.float32)
        if self.tp_size > 1:
            logits = tensor_model_parallel_all_gather(
                logits, use_custom=envs.ATOM_USE_CUSTOM_ALL_GATHER
            )
        return logits.unsqueeze(1)


class _LanguageModelHolder(nn.Module):
    """Gives the text stack the checkpoint's ``model.language_model.*`` names."""

    def __init__(self, atom_config: Config, prefix: str):
        super().__init__()
        self.language_model = MuseSparkTextModel(
            atom_config=atom_config, prefix=maybe_prefix(prefix, "language_model")
        )


def _prefill_route_sizes(num_tokens: int, top_k: int, num_experts: int) -> list[int]:
    """Sample small, aligned and tail chunks, including the block_m changes.

    The BF16 sort grows block_m when gates // num_experts exceeds 16, 32
    or 64. Include both sides of those changes and of the peak chunk. AITER
    can still specialize an unseen intermediate CTA count on first use.
    """
    sizes = {1, 2, 15, 16, 17, 31, 32, 33, 128, 256, 512, 1024, 2048, 4096}
    for block_m in (16, 32, 64):
        first = ((block_m + 1) * num_experts + top_k - 1) // top_k
        sizes.update((first - 1, first, first + 1))
    sizes.update((num_tokens - 1, num_tokens))
    return sorted(size for size in sizes if 0 < size <= num_tokens)


def _warmup_ep_routes(layers, num_tokens: int) -> None:
    """Warm one local expert of each routing layout, before any all-reduce."""
    from atom.model_ops.fused_moe_triton import routing_from_dispatched

    seen = set()
    for layer in layers:
        moe = layer.mlp
        ex = moe.experts
        if not ex.use_ep or ex.expert_map is None:
            continue
        key = (moe.ep_slots, moe.top_k, ex.local_num_experts, ex.expert_map.numel())
        if key in seen:
            continue
        seen.add(key)
        device = ex.expert_map.device
        sizes = _prefill_route_sizes(
            num_tokens, moe.top_k, max(1, ex.expert_map.numel() - 1)
        )
        ids = torch.arange(num_tokens * moe.top_k, device=device, dtype=torch.int32)
        ids = ids.remainder_(moe.top_k).view(num_tokens, moe.top_k)
        if moe.ep_slots.startswith("mxfp4"):
            # Grouped EP has its own sort. Exercise its actual local entry point
            # with scratch activations, without calling the layer's collective.
            for size in sorted({1, min(128, num_tokens), num_tokens}):
                x = torch.zeros(
                    (size, moe.expert_dim), device=device, dtype=torch.bfloat16
                )
                args = (
                    ex.w13_weight,
                    ex.w2_weight,
                    ex.w13_weight_scale,
                    ex.w2_weight_scale,
                    ex.expert_mask,
                )
                if moe.ep_slots == "mxfp4-rows":
                    muse_native_slots_ep_combine(
                        x,
                        ids[:size],
                        torch.ones_like(ids[:size], dtype=torch.float32),
                        *args,
                        moe.post_expert_norm.effective_weight,
                        moe.post_norm_eps,
                    )
                else:
                    muse_native_slots_ep(x, ids[:size], *args)
            continue
        weights = torch.ones_like(ids, dtype=torch.float32)
        # The expanded fallback routes one expert per row. Native BF16 keeps
        # the original top-k dimension, a compile-time key in ep_sort_routing.
        width = moe.top_k if moe.ep_slots == "bf16" else 1
        for size in sizes:
            routing_from_dispatched(
                weights[:size].view(-1, width),
                ids[:size].view(-1, width),
                ex.expert_map,
                ex.local_num_experts,
                None,
            )


class MuseSparkForConditionalGeneration(nn.Module):
    packed_modules_mapping: ClassVar[dict[str, tuple[str, str]]] = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
    }
    weights_mapping: ClassVar[dict[str, str]] = {
        ".mlp.experts.post_expert_norm.": ".mlp.post_expert_norm."
    }
    skip_weight_prefixes: ClassVar[list[str]] = [
        "model.vision_tower.",
        "model.vision_adapter.",
        "model.vision_projection.",
        "model.audio_tower.",
    ]

    def __init__(self, atom_config: Config, prefix: str = ""):
        super().__init__()
        self.atom_config = atom_config
        self.config = atom_config.hf_config
        if self.config.tie_word_embeddings:
            raise NotImplementedError("Muse Spark Open ships an untied lm_head")
        self.model = _LanguageModelHolder(atom_config, maybe_prefix(prefix, "model"))
        self.lm_head = MuseSparkLMHead(
            self.config.vocab_size,
            self.config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        # Bind the untied lm_head onto the text model so a standalone draft
        # (MuseSparkDFlash2) can share it after the drafter unwraps to it.
        self.model.language_model.lm_head = self.lm_head

    @property
    def language_model(self) -> MuseSparkTextModel:
        return self.model.language_model

    @torch.inference_mode()
    def warmup_prefill_kernels(self, rows: int) -> bool:
        if get_gfx_runtime() != "gfx1250" or rows <= 0:
            return False
        # First-loading a HIP module while another rank is waiting in a GPU
        # collective can deadlock. Load the prefill projection kernels locally
        # on every rank before entering the target's first collective.
        attn = self.language_model.layers[0].self_attn
        if attn.o_proj.weight.dtype != torch.bfloat16:
            return False
        projections = [attn.o_proj.weight]
        if attn.qkvg_weight is not None:
            projections.append(attn.qkvg_weight)
        for weight in projections:
            x = weight.new_zeros((rows, weight.size(1)))
            tgemm.mm(x, weight, otype=x.dtype)
        router = self.language_model.layers[0].mlp.gate
        if router.split_weight is not None:
            router(router.split_weight.new_zeros((rows, router.split_weight.size(1))))
        moe = self.language_model.layers[0].mlp
        if moe.router_preproj_weight is not None:
            # The merged GEMM's kernels at the decode row counts, and the split
            # path at these rows.
            for n in sorted({8, 16, 32, 64, 128, 256, MERGED_MAX_ROWS, rows}):
                muse_router_preproj_op(
                    moe.router_preproj_weight.new_zeros(
                        (n, moe.router_preproj_weight.size(1))
                    ),
                    moe.router_preproj_weight,
                    moe.gate.e_score_correction_bias,
                    moe.pre_expert_norm.effective_weight,
                    moe.pre_expert_norm.eps,
                    moe.top_k,
                    moe.multiplier,
                    moe.route_scale,
                )
        _warmup_ep_routes(self.language_model.layers, rows)
        return True

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.language_model.get_input_embeddings(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        language_model = self.language_model
        sp = sp_prefill.plan(language_model, input_ids.shape[0])
        if sp is not None:
            return sp_prefill.forward(
                language_model, input_ids, positions, inputs_embeds, sp
            )
        return language_model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return muse_logits(
            self.lm_head(hidden_states),
            self.config.output_multiplier,
            self.config.final_logit_softcapping,
        )

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.num_local_experts,
        )
