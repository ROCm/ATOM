# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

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
import os
from typing import ClassVar

import torch
import torch.nn.functional as F
from aiter import QuantType
from aiter.dist.communication_op import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from aiter.dist.parallel_state import get_pp_group, get_tensor_model_parallel_world_size
from aiter.jit.utils.chip_info import get_gfx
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
from atom.models.muse_spark_math import (
    muse_logits,
    muse_rms,
    muse_route,
    post_expert_combine,
    residual_gate_coeffs,
)
from atom.models.muse_spark_ps11 import MuseSparkPs11Attention, use_muse_ps11
from atom.models.muse_spark_slots import (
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
from atom.utils.custom_register import direct_register_custom_op
from atom.utils.decorators import support_torch_compile
from atom.utils.forward_context import get_forward_context


def _slot_routing(hidden_states, gating_output, topk, renormalize):
    """FusedMoE routing for pre-expanded slots: the ``[rows, 1]`` "logits" are
    the expert ids themselves, each slot taken with weight 1."""
    del hidden_states, topk, renormalize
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


def _use_muse_flydsl(atom_config: Config) -> bool:
    return (
        os.environ.get("ATOM_MUSE_FLYDSL", "1") == "1"
        and get_gfx() == "gfx1250"
        and atom_config.torch_dtype == torch.bfloat16
        and atom_config.hf_config.hidden_size == 8192
    )


def _muse_attention_output_gate_impl(
    x: torch.Tensor,
    gate: torch.Tensor,
    head_dim: int,
    eps: float,
    unit_weight: torch.Tensor | None,
) -> torch.Tensor:
    from aiter.ops.triton.fusions.fused_sigmoid_mul import fused_sigmoid_mul

    if unit_weight is not None and x.shape[0] != 0:
        from aiter import rms_norm

        norm = rms_norm(x.view(-1, head_dim), unit_weight, eps).view_as(x)
        return fused_sigmoid_mul(norm, gate, round_sigmoid=True)

    return fused_sigmoid_mul(
        x,
        gate,
        torch.empty_like(x, memory_format=torch.contiguous_format),
        rms_group_size=head_dim,
        rms_eps=eps,
        round_sigmoid=True,
    )


_muse_attention_output_gate = direct_register_custom_op(
    "muse_attention_output_gate",
    _muse_attention_output_gate_impl,
    [],
    lambda x, gate, head_dim, eps, unit_weight: torch.empty_like(
        x, memory_format=torch.contiguous_format
    ),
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

    def process_weights_after_loading(self) -> None:
        if (
            self.weight.is_cuda
            and self.weight.shape == (256, 8192)
            and get_gfx() == "gfx1250"
        ):
            # The activation is already BF16. Split the FP32 weight so one
            # BF16 GEMM produces the high and residual dot products in FP32.
            high = self.weight.to(torch.bfloat16)
            low = (self.weight - high.float()).to(torch.bfloat16)
            self.split_weight = torch.cat((high, low), dim=0)

    def forward(self, x: torch.Tensor, return_split: bool = False) -> torch.Tensor:
        if self.split_weight is not None and x.dtype == torch.bfloat16:
            parts = tgemm.mm(x, self.split_weight, otype=torch.float32)
            if return_split:
                return parts
            high, low = parts.chunk(2, dim=-1)
            return high + low
        return F.linear(x.float(), self.weight)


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
        self.register_buffer("output_gate_unit_weight", None, persistent=False)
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
        self.use_muse_flydsl = _use_muse_flydsl(atom_config)
        has_rope_tables = (
            self.rotary_emb is not None
            and hasattr(self.rotary_emb, "cos_cache")
            and hasattr(self.rotary_emb, "sin_cache")
            and self.rotary_emb.cos_cache.dtype == torch.bfloat16
        )
        self.use_fused_rope_cache = (
            (has_rope_tables or (self.use_muse_flydsl and self.rotary_emb is None))
            and get_gfx() == "gfx1250"
            and self.head_dim == 64
            and atom_config.kv_cache_dtype == "bf16"
            and atom_config.torch_dtype == torch.bfloat16
            and atom_config.sequence_parallel_size == 1
            and not is_plugin_mode()
        )
        # `--kv-cache-dtype fp8` on gfx1250: the PS11 FP8 cache. The impl takes
        # the [q | k | v | gate] projection and returns the gated output.
        self.use_ps11 = use_muse_ps11(atom_config)
        if self.use_ps11 and not (
            self.head_dim == 64
            and atom_config.torch_dtype == torch.bfloat16
            and atom_config.sequence_parallel_size == 1
            and (self.rotary_emb is None or has_rope_tables)
        ):
            raise ValueError(
                "Muse Spark's FP8 KV (PS11) needs head_dim 64, BF16 activations, "
                "BF16 RoPE tables and no sequence parallelism"
            )
        attention_kwargs = {}
        if self.use_ps11:
            attention_kwargs = {
                "impl_cls": MuseSparkPs11Attention,
                "rotary_emb": self.rotary_emb,
                "muse_q_scale": self.qk_scale,
                "muse_norm_eps": self.norm_eps,
            }
        elif self.use_fused_rope_cache:
            from atom.models.muse_spark_attention import MuseSparkPagedAttention

            attention_kwargs = {
                "impl_cls": MuseSparkPagedAttention,
                "rotary_emb": self.rotary_emb,
                "muse_q_scale": self.qk_scale,
                "muse_norm_eps": self.norm_eps,
                "muse_reuse_v": self.use_muse_flydsl,
                "muse_max_model_len": atom_config.max_model_len,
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
            self.use_muse_flydsl
            and self.head_dim == 64
            and os.environ.get("ATOM_MUSE_ATTN_GATE_TWO_LAUNCH", "0") == "1"
        ):
            self.output_gate_unit_weight = torch.ones(
                self.head_dim, dtype=torch.bfloat16, device=gate.weight.device
            )
        if not (
            get_gfx() == "gfx1250"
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
        if self.qkvg_weight is not None:
            projected = tgemm.mm(x, self.qkvg_weight, otype=x.dtype)
            qkv, gate = projected.split(
                [self.q_size + 2 * self.kv_size, self.q_size], -1
            )
        else:
            qkv = self.qkv_proj(x)
            gate = self.gate_proj(x)
        q, k, v = torch.split(qkv, [self.q_size, self.kv_size, self.kv_size], dim=-1)
        dtype = x.dtype
        if self.use_ps11:
            # Norms, scale, RoPE, FP8 cache write and the output gate all run in
            # the attention (`MuseSparkPs11Attention`).
            qkvg = (
                projected
                if self.qkvg_weight is not None
                else torch.cat((qkv, gate), dim=-1)
            )
            return self.o_proj(self.attn(q, k, v, positions, qkv=qkvg))
        if self.use_fused_rope_cache:
            o = self.attn(q, k, v, positions, qkv=qkv)
        else:
            q = (self._head_rms(q).to(dtype) * self.qk_scale).contiguous()
            k = self._head_rms(k).to(dtype).contiguous()
            if self.rotary_emb is not None:
                q, k = self.rotary_emb(positions, q, k)
            o = self.attn(q, k, v.contiguous(), positions)
        if (
            self.use_muse_flydsl
            and self.head_dim == 64
            and o.is_cuda
            and o.dtype == gate.dtype == dtype == torch.bfloat16
            and o.ndim == gate.ndim == 2
            and o.shape == gate.shape
            and o.stride(1) == gate.stride(1) == 1
            and o.stride(0) >= o.shape[1]
            and gate.stride(0) >= gate.shape[1]
            and (self.output_gate_unit_weight is None or o.is_contiguous())
        ):
            o = _muse_attention_output_gate(
                o, gate, self.head_dim, self.norm_eps, self.output_gate_unit_weight
            )
        else:
            o = self._head_rms(o).to(dtype) * torch.sigmoid(gate)
        return self.o_proj(o)


class MuseSparkMoE(nn.Module):
    def __init__(self, atom_config: Config, prefix: str):
        super().__init__()
        config = atom_config.hf_config
        if config.num_shared_experts:
            raise ValueError("Muse Spark has routed experts only")
        self.top_k = config.num_experts_per_tok
        self.use_aiter_routing = (
            get_gfx() == "gfx1250"
            and config.num_local_experts == 256
            and self.top_k == 8
        )
        self.multiplier = config.output_multiplier
        self.route_scale = config.routed_scaling_factor
        self.expert_dim = config.moe_hidden_size
        self.post_norm_eps = config.post_norm_eps
        self.use_muse_flydsl = (
            _use_muse_flydsl(atom_config)
            and self.expert_dim == 4096
            and self.top_k == 8
        )
        if self.use_muse_flydsl:
            from aiter.ops.flydsl.muse_post_expert_combine import (
                flydsl_muse_post_expert_combine,
            )

            self._flydsl_combine = flydsl_muse_post_expert_combine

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
        if get_gfx() == "gfx1250" and isinstance(
            self.experts.quant_method, UnquantizedFusedMoEMethod
        ):
            from atom.models.muse_spark_bf16 import MuseSparkBF16MoEMethod

            self.experts.quant_method = MuseSparkBF16MoEMethod(
                self.experts.quant_method.moe
            )
        method = self.experts.quant_method
        self.use_native_slots = (
            get_gfx() == "gfx1250"
            and self.top_k == 8
            and self.expert_dim == 4096
            and self.experts.tp_size == 4
            and not self.experts.use_ep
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
        # Under EP the experts take the top-k ids and the unexpanded rows too:
        # "mxfp4" (AITER's grouped a8w4 GEMM) or "bf16" (the grouped a16w16
        # GEMMs); "" keeps the pre-expanded top-1 slots through FusedMoE.
        self.ep_slots = self._ep_slots_kind(method)
        # MXFP4 EP slots straight into the FlyDSL combine, without the gather.
        if (
            self.ep_slots == "mxfp4"
            and self.use_muse_flydsl
            and has_native_slot_rows_ep()
        ):
            self.ep_slots = "mxfp4-rows"
        if self.ep_slots == "bf16":
            from atom.models.muse_spark_bf16 import muse_bf16_slots_ep

            self._bf16_slots_ep = muse_bf16_slots_ep
        if self.experts.use_ep and prefix.rsplit(".", 2)[-2] in {"0", "1", "61"}:
            ex = self.experts
            owned = torch.where(ex.expert_map >= 0)[0].tolist()
            logging.getLogger("atom").info(
                "Muse EP placement %s rank=%d/%d expert_tp=%d owned=%d ids=%d..%d "
                "w13=%s w2=%s method=%s ep_slots=%s",
                prefix,
                ex.ep_rank,
                ex.ep_size,
                ex.tp_size,
                len(owned),
                owned[0],
                owned[-1],
                tuple(ex.w13_weight.shape),
                tuple(ex.w2_weight.shape),
                type(ex.quant_method).__name__,
                self.ep_slots or "expanded",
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

    def _ep_slots_kind(self, method) -> str:
        """Which EP expert call takes the top-k ids directly, or "" for none.

        Plain EP only: experts whole on each rank (expert TP 1), no DP and no
        all-to-all kernel, the FlyDSL / grouped GEMM paths rather than the
        Triton MoE."""
        ex = self.experts
        if (
            get_gfx() != "gfx1250"
            or self.top_k != 8
            or not ex.use_ep
            or ex.tp_size != 1
            or ex.dp_size != 1
            or ex.expert_map is None
            or ex.has_bias
            or getattr(method, "fused_experts", None) is not None
        ):
            return ""
        from atom.models.muse_spark_bf16 import MuseSparkBF16MoEMethod

        if isinstance(method, MuseSparkBF16MoEMethod):
            return "bf16"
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
        if (
            self.use_muse_flydsl
            and self.use_aiter_routing
            and self.gate.split_weight is not None
            and x.dtype == torch.bfloat16
        ):
            from aiter import biased_grouped_topk_split

            return biased_grouped_topk_split(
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
        return muse_route(
            logits,
            self.gate.e_score_correction_bias,
            self.top_k,
            self.multiplier,
            self.route_scale,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.shape[0]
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
        if self.ep_slots == "mxfp4-rows" and h.dtype == torch.bfloat16:
            ex = self.experts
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
        if self.use_native_slots:
            ex = self.experts
            y = muse_native_slots(
                h,
                ids,
                ex.w13_weight,
                ex.w2_weight,
                ex.w13_weight_scale,
                ex.w2_weight_scale,
            )
        elif self.ep_slots.startswith("mxfp4"):
            ex = self.experts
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
            ex = self.experts
            y = self._bf16_slots_ep(
                h, ids.to(torch.int32), ex.w13_weight, ex.w2_weight, ex.expert_map
            )
        else:
            slots = h.repeat_interleave(self.top_k, dim=0)
            y = self.experts(slots, ids.reshape(-1, 1).float())
        # A TP-sharded expert returns a partial sum: complete it before the
        # per-slot norm. Under EP each slot is complete on its owning rank and
        # zero elsewhere, so the sum is reduced after the combine instead.
        if self.experts.tp_size > 1:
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
            from aiter.ops.flydsl.muse_residual_gate import (
                flydsl_muse_residual_gate_rmsnorm,
            )

            self._flydsl_gate = flydsl_muse_residual_gate_rmsnorm

    def forward(
        self,
        positions: torch.Tensor,
        stream: torch.Tensor,
        attn_in: torch.Tensor | None = None,
        next_norm: MuseRMSNorm | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        if attn_in is not None:
            # Fused block boundary: the caller holds this layer's normalized input.
            return self.forward_flydsl(positions, stream, attn_in, next_norm)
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
        next_norm: MuseRMSNorm | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        attn_out = self.self_attn(positions, attn_in)
        gate = self.post_attention_residual_gate
        norm = self.pre_feedforward_layernorm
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
        if next_norm is None:
            # The final norm consumes a BF16-rounded residual stream.
            branch = post(ffn_out).to(ffn_out.dtype)
            return gate(stream, branch), None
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

    @staticmethod
    def aux_hidden_state(output) -> torch.Tensor:
        """The residual stream after this layer, which a DSpark draft taps.

        The fused path returns it with the next layer's normalized input.
        """
        return output[0] if isinstance(output, tuple) else output


@support_torch_compile
class MuseSparkTextModel(nn.Module):
    def __init__(self, *, atom_config: Config, prefix: str = ""):
        super().__init__()
        config = atom_config.hf_config
        if get_pp_group().world_size > 1:
            raise NotImplementedError("Muse Spark does not support pipeline parallel")
        self.config = config
        self.use_muse_flydsl = _use_muse_flydsl(atom_config)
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
        if self.use_muse_flydsl:
            layers = self.layers[self.start_layer : self.end_layer]
            logging.getLogger(__name__).info(
                "Muse FlyDSL enabled: %d decoder layers, %d MoE layers, %d QKV layers (%d no-RoPE)",
                len(layers),
                sum(layer.mlp.use_muse_flydsl for layer in layers),
                sum(layer.self_attn.use_fused_rope_cache for layer in layers),
                sum(
                    layer.self_attn.use_fused_rope_cache
                    and layer.self_attn.rotary_emb is None
                    for layer in layers
                ),
            )

        ps11 = [
            layer.self_attn.attn.impl
            for layer in self.layers[self.start_layer : self.end_layer]
            if layer.self_attn.use_ps11
        ]
        if ps11:
            sliding = sum(impl.ps11_window >= 0 for impl in ps11)
            logging.getLogger(__name__).info(
                "Muse PS11 FP8 attention: %d full + %d sliding layers, block %d",
                len(ps11) - sliding,
                sliding,
                atom_config.kv_cache_block_size,
            )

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
        layers = self.layers[self.start_layer : self.end_layer]
        if self.use_muse_flydsl and len(layers) > 0:
            attn_in = layers[0].input_layernorm(stream).to(torch.bfloat16)
            for index, layer in enumerate(layers):
                next_norm = (
                    layers[index + 1].input_layernorm
                    if index + 1 < len(layers)
                    else None
                )
                # Called as a module: a DSpark drafter taps the residual stream
                # with forward hooks on the decoder layers.
                stream, attn_in = layer(positions, stream, attn_in, next_norm)
        else:
            for layer in layers:
                stream = layer(positions, stream)
        return self.norm(stream.to(torch.bfloat16)).to(torch.bfloat16)


class MuseSparkLMHead(ParallelLMHead):
    """fp32 logits (the reference accumulates and softcaps in fp32)."""

    # Sampling and verification must both apply Muse's output scale and softcap.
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
        return logits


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

    @property
    def language_model(self) -> MuseSparkTextModel:
        return self.model.language_model

    @torch.inference_mode()
    def warmup_prefill_kernels(self, rows: int) -> None:
        if get_gfx() != "gfx1250":
            return
        # First-loading a HIP module while another rank is waiting in a GPU
        # collective can deadlock. Load the prefill projection kernels locally
        # on every rank before entering the target's first collective.
        from aiter.dist.parallel_state import get_tp_group

        attn = self.language_model.layers[0].self_attn
        if attn.o_proj.weight.dtype != torch.bfloat16:
            return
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
        if moe.experts.use_ep and moe.experts.expert_map is not None:
            # AITER specializes the EP histogram by gate-CTA count. Real
            # chunked prefills occupy shapes outside the decode graph sweep.
            # Warm with local scratch before any rank queues a collective.
            from atom.model_ops.fused_moe_triton import routing_from_dispatched

            gates = rows * moe.top_k
            ids = torch.zeros(
                (gates, 1), device=attn.o_proj.weight.device, dtype=torch.int32
            )
            weights = torch.ones_like(ids, dtype=torch.float32)
            for n in range(1, rows + 1):
                count = n * moe.top_k
                routing_from_dispatched(
                    weights[:count],
                    ids[:count],
                    moe.experts.expert_map,
                    moe.experts.w13_weight.shape[0],
                    None,
                )
        torch.cuda.synchronize()
        torch.distributed.barrier(group=get_tp_group().cpu_group)

    def draft_embedding_and_head(self):
        return self.language_model.embed_tokens, self.lm_head

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.language_model.get_input_embeddings(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.language_model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )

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
