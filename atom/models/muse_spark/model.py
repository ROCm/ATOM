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
from atom.models.muse_spark.k1_ops import warm_up as k1_warm_up
from atom.models.muse_spark.math_ops import (
    muse_logits,
    muse_rms,
    muse_route,
    post_expert_combine,
    residual_gate_coeffs,
)
from atom.models.muse_spark.slots import (
    has_native_slots,
    muse_native_slots,
    muse_native_slots_ep,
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.split_weight is not None and x.dtype == torch.bfloat16:
            parts = tgemm.mm(x, self.split_weight, otype=torch.float32)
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

    def forward(
        self, positions: torch.Tensor, x: torch.Tensor, encoded=None
    ) -> torch.Tensor:
        return self.o_proj(self.forward_heads(positions, x, encoded=encoded))

    def forward_heads(
        self,
        positions: torch.Tensor,
        x: torch.Tensor,
        fuse=None,
        k1: bool = True,
        encoded=None,
    ) -> torch.Tensor:
        """Everything up to the output projection: this rank's heads' gated output.
        ``fuse`` (the row-sharded eager path) wraps the two per-head chains in
        compiled graphs; under the compiled TP path they are traced inline.
        ``k1=False`` (row-sharded eager path only) skips the fused kernels.
        ``encoded`` (optional ``(codes, scales)``) is the producer boundary's
        pre-encoded E4M3 qkvg input for ``x``; None keeps the stock
        ``muse_qkvg_project`` / ``encode_rows`` path (layer 0, prefill, other callers).
        """
        fuse = fuse or (lambda f: f)
        use_k1 = self.k1 and k1
        from atom.models.muse_spark.fixed_fp8 import (
            Fp8Rows,
            qkvg_rows_gemm,
        )

        if isinstance(x, Fp8Rows):
            # row-sharded prefill: the layer input arrived as E4M3 rows + scales (sp_prefill), the projection is the verify step's fp8 one
            projected = qkvg_rows_gemm(x, self.qkvg_fp8, self.qkvg_channels)
            qkv, gate = torch.split(
                projected, [self.q_size + 2 * self.kv_size, self.q_size], dim=-1
            )
        elif self.qkvg_fp8 is not None and self.qkvg_weight is not None:
            # The FP8 (33..512 decode / verify rows) or BF16 choice is made inside the op body, per captured graph size.
            from atom.models.muse_spark.qkvg import (
                muse_qkvg_project,
                muse_qkvg_project_encoded,
            )

            if encoded is None:
                projected = muse_qkvg_project(
                    x,
                    self.qkvg_weight,
                    self.qkvg_fp8,
                    self.qkvg_channels,
                    self.qkvg_fp8_shuffled,
                )
            else:
                codes, scales = encoded
                projected = muse_qkvg_project_encoded(
                    x,
                    self.qkvg_weight,
                    self.qkvg_fp8,
                    self.qkvg_channels,
                    codes,
                    scales,
                    self.qkvg_fp8_shuffled,
                )
            qkv, gate = torch.split(
                projected, [self.q_size + 2 * self.kv_size, self.q_size], dim=-1
            )
        elif self.qkvg_weight is not None:
            projected = tgemm.mm(x, self.qkvg_weight, otype=x.dtype)
            qkv, gate = torch.split(
                projected, [self.q_size + 2 * self.kv_size, self.q_size], dim=-1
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


def _merged_router_preproj_weight(pre, gate, expert_dim: int) -> torch.Tensor | None:
    """``pre_expert_proj.weight`` ``[expert_dim, hidden]`` and ``gate.g1_w2``
    ``[512, 8192]`` joined into one contiguous ``[4608, 8192]`` bf16 buffer and
    pointed back at its slices, or None where the layer keeps the separate path."""
    w2 = gate.g1_w2
    if w2 is None:
        return None
    pw = pre.weight.data
    if (
        pw.dim() != 2
        or w2.dim() != 2
        or pw.dtype != torch.bfloat16
        or w2.dtype != torch.bfloat16
        or pw.device != w2.device
        or pw.shape[1] != w2.shape[1]
        or tuple(w2.shape) != (2 * g1_router.EXPERTS, g1_router.HIDDEN)
        or pw.shape[0] != expert_dim
        or pre.bias is not None
        or pre.quant_type.value != QuantType.No.value
    ):
        return None
    merged = torch.cat((pw, w2), dim=0).contiguous()
    pre.weight.data = merged[: pw.shape[0]]
    gate.g1_w2 = merged[pw.shape[0] :]
    return merged


class _MergedRouterPreproj(nn.Module):
    """Post-load hook that builds ``router_preproj_weight`` over ``gate`` and
    ``pre_expert_proj`` once their own hooks have settled.

    ``MuseSparkMoE`` registers this module after both: the loader runs a
    module's hook before its children's, so a sibling registered last sees their
    final layouts (the order ``MergedBF16Linears`` in kimi_k3 relies on).
    ``linears`` looks them up on use so this does not register them again.
    """

    def __init__(self, linears):
        super().__init__()
        self.linears = linears
        self.merged_weight: torch.Tensor | None = None

    def process_weights_after_loading(self) -> None:
        pre, gate, expert_dim = self.linears()
        self.merged_weight = _merged_router_preproj_weight(pre, gate, expert_dim)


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
        self.use_native_slots = (
            get_gfx_runtime() == "gfx1250"
            and self.top_k == 8
            and self.expert_dim == 4096
            and (self.experts.use_ep or self.experts.tp_size == 4)
            and self.experts.dp_size == 1
            and isinstance(method, Mxfp4MoEMethod)
            and method.quant_type.value == QuantType.per_1x32.value
            and (self.experts.use_ep or method.intermediate_size == 1024)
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
        # Builds router_preproj_weight: pre_expert_proj.weight and gate.g1_w2 as
        # slices of one contiguous [4608, 8192] bf16 buffer for the single merged
        # FP32 GEMM. Registered after gate and pre_expert_proj so its post-load
        # hook runs after theirs; stays None where the shapes do not fit and the
        # model keeps the separate path.
        self.router_preproj = _MergedRouterPreproj(
            lambda: (self.pre_expert_proj, self.gate, self.expert_dim)
        )

    @property
    def router_preproj_weight(self) -> torch.Tensor | None:
        return self.router_preproj.merged_weight

    def _route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_k2_route and self.gate.g1_w2 is not None:
            # Split-K partial router GEMM + route with the reduction folded in (rows > 512, i.e. prefill, take the original path inside the op).
            return g1_router.muse_g1_route(
                x, self.gate.g1_w2, self.gate.weight, self.gate.e_score_correction_bias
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.shape[0]
        k1_slots = self.k1 and not self.use_native_slots
        prep = k1_slots and self.prep_experts
        # Route + prep + experts in one op: decode batches fold the route's launch into the prep launch
        # (moe_prep's route-in-prep variant); every other row count keeps the separate route below.
        route_fused = prep and self.use_k2_route and self.gate.g1_w2 is not None
        # Merged [pre_expert_proj | router hi | router lo] single FP32 GEMM when
        # process_weights_after_loading built the shared bf16 buffer; the op makes
        # the row-count decision (129..384 rows merged, others keep the original
        # path) where Dynamo cannot specialize it.
        route_merged = route_fused and self.router_preproj_weight is not None
        if route_merged:
            y, scores, ids = moe_prep.moe_experts_route_merged(
                x,
                self.router_preproj_weight,
                self.pre_expert_proj.weight,
                self.gate.g1_w2,
                self.gate.weight,
                self.gate.e_score_correction_bias,
                self.pre_expert_norm.effective_weight,
                self.pre_expert_norm.eps,
                self.experts.layer_name,
            )
        elif route_fused:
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
                # Fused pre_expert_norm + sort + quantisation + the experts; the prefill / > 512 row path of the op is the original one below.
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

    def forward_k1(
        self,
        positions: torch.Tensor,
        stream: torch.Tensor,
        attn_in: torch.Tensor,
        encoded=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused layer body. ``attn_in`` is this layer's already-normalized input (bf16);
        ``encoded`` is the optional ``(codes, scales)`` the producer boundary computed alongside
        it (encode_rows fusion).  Returns ``(ffn_out, stream)``: the MoE output still to be
        joined into the stream, and the stream after the attention gate.  The post-FFN boundary
        (post norm, residual gate, next layer's input norm, DFlash2 tap, and that input's E4M3
        encode when the step's row count and phase fall in the FP8 window, decided inside
        the op) is one kernel launched by the text model."""
        attn_out = self.self_attn(positions, attn_in, encoded=encoded)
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
        self.atom_config = atom_config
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
        # Host mirror of the draft's per-request ring slots (None until a draft
        # window kept as per-request state binds it, `bind_draft_window_aux`).
        self._sp_draft_window_aux = None
        # Row-sharded prefill: the engine-level reason it can never run (None = may run).
        self._sp_cfg_reason = sp_prefill.config_unsupported_reason(atom_config)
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
            from atom.models.muse_spark.fixed_fp8 import (
                FP8_ROWS_MAX,
                MuseFixedFp8Attention,
            )

            self.register_buffer(
                "_enc_codes",
                torch.empty(
                    (FP8_ROWS_MAX, config.hidden_size), dtype=torch.float8_e4m3fn
                ),
                persistent=False,
            )
            self.register_buffer(
                "_enc_scales",
                torch.empty((FP8_ROWS_MAX, 1), dtype=torch.float32),
                persistent=False,
            )
            for layer in self.layers[self.start_layer : self.end_layer]:
                rope = layer.self_attn.rotary_emb
                layer.self_attn.k1 = rope is None or (
                    rope.cos_cache.dtype == torch.bfloat16
                    and rope.cos_cache.shape[-1] == config.head_dim // 2
                )
                layer.mlp.k1 = True
                impl = layer.self_attn.attn.impl
                if isinstance(impl, MuseFixedFp8Attention):
                    # The layer's k1 decision (gfx950 + FlyDSL + shape/rope) is the
                    # packed prologue-store's FlyDSL gate, fixed once here.
                    impl.uses_flydsl_prologue_store = layer.self_attn.k1
        if self.k1 and torch.cuda.is_available():
            # Build and load every boundary-encode FlyDSL variant before graph capture.
            from atom.models.muse_spark import k1_store

            k1_store.warm_up(torch.device("cuda", torch.cuda.current_device()))
            k1_warm_up(torch.device("cuda", torch.cuda.current_device()))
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

    def bind_draft_window_aux(self, ring_slots) -> None:
        sp_prefill.bind_draft_window_aux(self, ring_slots)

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
            enc_pair = (self._enc_codes, self._enc_scales)
            attn_in = layers[0].input_layernorm(stream).to(torch.bfloat16)
            attn_encoded = None
            for i, layer in enumerate(layers):
                ffn_out, stream = layer.forward_k1(
                    positions, stream, attn_in, encoded=attn_encoded
                )
                nxt = (
                    layers[i + 1].input_layernorm if i + 1 < len(layers) else self.norm
                )
                # Fused post_feedforward_layernorm + residual gate + next layer's input norm
                # (the final model norm after the last layer) + DFlash2 tap write, one kernel.
                # For layers 0..N-2, `gate_boundary_encode` writes into the reusable 4 MiB
                # `_enc_codes`/`_enc_scales` buffers inside `fp8_projection_applies` (evaluated
                # inside the opaque custom op so `@support_torch_compile` does not fold phase).
                if i + 1 < len(layers):
                    stream, attn_in = torch.ops.muse_k1.gate_boundary_encode(
                        ffn_out,
                        stream,
                        layer.post_feedforward_residual_gate.alpha,
                        layer.post_feedforward_residual_gate.beta,
                        layer.post_feedforward_layernorm.effective_weight,
                        nxt.effective_weight,
                        aux.get(self.start_layer + i) if aux else None,
                        self._enc_codes,
                        self._enc_scales,
                        layer.post_feedforward_layernorm.eps,
                        nxt.eps,
                    )
                    attn_encoded = enc_pair
                else:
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
                    attn_encoded = None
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

    def local_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This TP rank's fp32 lm-head logits ``[num_tokens, vocab_size / tp]``:
        the local GEMM ``forward`` and the row all-to-all verify head read."""
        return torch.mm(hidden_states, self.weight.t(), out_dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        forward_context = get_forward_context()
        context = forward_context.context
        if context.is_prefill and not context.is_draft:
            last_indices = forward_context.attn_metadata.cu_seqlens_q[1:] - 1
            x = x[last_indices].contiguous()
        logits = self.local_logits(x)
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
        # Deferred: VerifyHead transitively imports flydsl.expr via rejection_sampler,
        # whereas model.py must remain importable without FlyDSL installed.
        from atom.models.muse_spark.verify_head import MuseRowA2AVerifyHead

        self.verify_head = MuseRowA2AVerifyHead(self, atom_config)

    @property
    def language_model(self) -> MuseSparkTextModel:
        return self.model.language_model

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.language_model.get_input_embeddings(input_ids)

    def bind_draft_window_aux(self, ring_slots) -> None:
        self.language_model.bind_draft_window_aux(ring_slots)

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
