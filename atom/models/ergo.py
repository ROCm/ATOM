# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Amazon Ergo (``ErgoForCausalLM``), text only.

Follows transformers' ``models/ergo/modeling_ergo.py`` and SGLang's
``srt/models/ergo.py`` (both Apache-2.0) for the numerics, with ATOM's layers:

- the residual stream stays fp32; each branch goes through a pre-norm (fp32,
  rounded to bf16 for the branch), a post-norm (fp32) and a learned residual
  gate ``sigmoid(g) * branch + sqrt(1 - sigmoid(g)^2) * residual``;
- attention has a fused ``wqkv``, per-head QK RMSNorm with fp32 weights; every
  4th layer is global with no position embedding, the others are windowed
  (512) with GPT-J (interleaved) RoPE;
- layer 0 has a dense ReLU^2 MLP; the others a MoE: sigmoid top-8 routing with
  the score-correction bias, renormalised and scaled, 256 non-gated ReLU^2
  MXFP4 experts on MXFP8 activations whose every route is RMS-normed with its
  expert's learned scale before the weighted sum (``fused_moe_triton``'s
  ``ActivationType.Relu2`` experts with a ``RouteNorm``), plus a shared ReLU^2
  expert followed by its own RMSNorm;
- fp32 embeddings, router logits and LM-head logits.

Under TP the attention, the dense MLP and the shared expert are tensor
parallel; the routed experts are expert parallel (an expert's output is
normalised before the sum, so it cannot be split): each rank holds
``num_experts / tp`` whole experts, routes every token, and the ranks' partial
sums are all-reduced.

Parameter names follow the checkpoint's training-export names
(``weights_mapper`` only adds the ``model.`` prefix and the ``.weight`` the
shared expert's two stacks lack); each tensor stored in another layout than
its parameter has the parameter's own ``weight_loader``.
"""

from __future__ import annotations

from typing import ClassVar

import torch
import torch.nn.functional as F
from aiter import ActivationType
from aiter.dist.parallel_state import get_pp_group, get_tp_group
from aiter.rotary_embedding import RotaryEmbedding
from aiter.tuned_gemm import tgemm
from torch import nn

from atom.config import Config
from atom.model_loader.weight_names import WeightsMapper
from atom.model_ops.base_attention import Attention
from atom.model_ops.embed_head import ParallelLMHead, VocabParallelEmbedding
from atom.model_ops.fused_moe_triton import (
    RouteNorm,
    routing_from_dispatched,
    triton_kernel_fused_experts,
)
from atom.model_ops.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from atom.model_ops.moe import MoEActivationQuant
from atom.model_ops.utils import atom_parameter
from atom.models.ergo_config import ergo_layer_is_dense, ergo_layer_is_global
from atom.models.utils import make_layers, maybe_prefix


def ergo_route(
    router_logits: torch.Tensor,
    correction_bias: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sigmoid top-k routing with the score-correction bias (selection only),
    renormalised and scaled, the weights rounded to bf16 as the reference does.
    Returns (weights fp32 [T, k], expert ids int32 [T, k])."""
    scores = router_logits.float().sigmoid()
    ids = (scores + correction_bias.float()).topk(top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, ids)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    weights = weights * routed_scaling_factor
    return weights.to(torch.bfloat16).float(), ids.to(torch.int32)


def local_expert_map(
    num_experts: int, first_local: int, num_local: int, device
) -> torch.Tensor:
    """int32 [E + 1]: global expert id -> local slot (-1 off this rank), and the
    trailing -1 sentinel ``routing_from_dispatched`` expects."""
    expert_map = torch.full((num_experts + 1,), -1, dtype=torch.int32)
    expert_map[first_local : first_local + num_local] = torch.arange(
        num_local, dtype=torch.int32
    )
    return expert_map.to(device)


def relu2(x: torch.Tensor) -> torch.Tensor:
    """``relu(x)^2``, computed in fp32 and returned in ``x``'s dtype."""
    return torch.relu(x.float()).square().to(x.dtype)


class ErgoRMSNorm(nn.Module):
    """RMSNorm computed in fp32 with an fp32 weight, returned in fp32."""

    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = atom_parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x.float(), self.weight.shape, self.weight, self.eps)


class ErgoNormScale(nn.Module):
    """A norm weight stored under the checkpoint's ``<name>.scale``."""

    def __init__(self, shape: tuple[int, ...]):
        super().__init__()
        self.scale = atom_parameter(torch.ones(shape, dtype=torch.float32))


class ErgoResidualGate(nn.Module):
    """``branch_coef * branch + residual_coef * residual`` from the learned
    ``scale``: ``sigmoid(scale)`` and ``sqrt(1 + s) * exp(-softplus(scale) / 2)``
    (= ``sqrt(1 - s^2)``), as transformers' ``ErgoResidualGate`` computes them."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.scale = atom_parameter(torch.zeros(hidden_size, dtype=torch.float32))
        self.register_buffer(
            "branch_coef", torch.empty(hidden_size, dtype=torch.float32), False
        )
        self.register_buffer(
            "residual_coef", torch.empty(hidden_size, dtype=torch.float32), False
        )

    def process_weights_after_loading(self):
        weight = self.scale.data.float()
        branch = weight.sigmoid()
        residual = torch.sqrt(1.0 + branch) * torch.exp(-0.5 * F.softplus(weight))
        self.branch_coef.copy_(branch)
        self.residual_coef.copy_(residual)

    def forward(self, branch: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return self.branch_coef * branch + self.residual_coef * residual


def _ergo_rotary_embedding(config, max_positions: int) -> RotaryEmbedding:
    """GPT-J (interleaved) RoPE over the whole head, its cos/sin table computed
    in float64 and stored in fp32, as the reference computes its angles."""
    head_dim = config.head_dim
    rope = RotaryEmbedding(
        head_dim,
        head_dim,
        max_positions,
        config.rope_theta,
        is_neox_style=False,
        dtype=torch.float32,
    )
    inv_freq = 1.0 / (
        float(config.rope_theta)
        ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
    )
    t = torch.arange(max_positions, dtype=torch.float64)
    freqs = torch.outer(t, inv_freq.to(t.device))
    cos = freqs.cos().float().unsqueeze(-2).unsqueeze(-2)
    sin = freqs.sin().float().unsqueeze(-2).unsqueeze(-2)
    rope.cos_cache.copy_(cos.to(rope.cos_cache.device))
    rope.sin_cache.copy_(sin.to(rope.sin_cache.device))
    return rope


class ErgoAttention(nn.Module):
    def __init__(
        self,
        atom_config: Config,
        layer_num: int,
        rotary_emb: RotaryEmbedding,
        prefix: str,
    ):
        super().__init__()
        config = atom_config.hf_config
        tp_size = get_tp_group().world_size
        self.head_dim = config.head_dim
        self.total_num_heads = config.num_attention_heads
        self.total_num_kv_heads = config.num_key_value_heads
        self.num_heads = self.total_num_heads // tp_size
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.is_global = ergo_layer_is_global(config, layer_num)

        self.wqkv = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.wqkv",
        )
        # The checkpoint stores q, k and v fused: split it for the TP shards.
        self.wqkv.weight.weight_loader = self._load_wqkv
        self.wo = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=None,
            reduce_results=True,
            prefix=f"{prefix}.wo",
        )
        self.q_norm = ErgoRMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = ErgoRMSNorm(self.head_dim, config.rms_norm_eps)

        scale = self.head_dim**-0.5
        global_scale = getattr(config, "global_attention_scale", None)
        if self.is_global and global_scale is not None:
            # transformers scales q and k by its square root each.
            scale *= global_scale
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            scale,
            self.num_kv_heads,
            kv_cache_dtype=atom_config.kv_cache_dtype,
            layer_num=layer_num,
            per_layer_sliding_window=None if self.is_global else config.sliding_window,
            rotary_emb=None if self.is_global else rotary_emb,
            prefix=f"{prefix}.attn",
            config=atom_config,
        )

    def _load_wqkv(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        q, k, v = loaded_weight.split(
            [
                self.total_num_heads * self.head_dim,
                self.total_num_kv_heads * self.head_dim,
                self.total_num_kv_heads * self.head_dim,
            ],
            dim=0,
        )
        for shard_id, shard in (("q", q), ("k", k), ("v", v)):
            self.wqkv.weight_loader(param, shard, shard_id)

    def _norm_heads(self, x: torch.Tensor, norm: ErgoRMSNorm) -> torch.Tensor:
        heads = x.unflatten(-1, (-1, self.head_dim))
        return norm(heads).to(x.dtype).flatten(-2)

    def forward(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        qkv = self.wqkv(x)
        q, k, v = torch.split(qkv, [self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = self._norm_heads(q, self.q_norm)
        k = self._norm_heads(k, self.k_norm)
        o = self.attn(q, k, v.contiguous(), positions)
        return self.wo(o)


class ErgoDenseMLP(nn.Module):
    """The leading layers' MLP: ``down(relu2(up(x)))``."""

    def __init__(self, config, prefix: str):
        super().__init__()
        self.up = ColumnParallelLinear(
            config.hidden_size,
            config.first_dense_intermediate_size,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.up",
        )
        self.down = RowParallelLinear(
            config.first_dense_intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=None,
            reduce_results=True,
            prefix=f"{prefix}.down",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(relu2(self.up(x)))


def _transposed_loader(linear):
    """A loader for a weight stored [in, out]: the linear's own on its
    transpose."""

    def load(param: nn.Parameter, loaded_weight: torch.Tensor):
        linear.weight_loader(param, loaded_weight.t())

    return load


class ErgoMoE(nn.Module):
    def __init__(self, config, prefix: str):
        super().__init__()
        tp = get_tp_group()
        hidden = config.hidden_size
        inter = config.moe_intermediate_size
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.moe_routed_scaling_factor
        self.eps = config.rms_norm_eps
        self.tp_size = tp.world_size
        assert self.num_experts % self.tp_size == 0, (
            f"Ergo shards its {self.num_experts} experts over the TP ranks "
            f"(expert parallel); {self.tp_size} does not divide them"
        )
        self.num_local_experts = self.num_experts // self.tp_size
        self.first_local_expert = tp.rank_in_group * self.num_local_experts
        n_local = self.num_local_experts

        # Router: the checkpoint's [hidden, experts] bf16 kernel, kept as
        # [experts, hidden] in fp32 (bf16 values, exact): fp32 logits of bf16
        # products, as the reference's bf16 x bf16 -> fp32 GEMM.
        self.gate_kernel = atom_parameter(
            torch.empty(self.num_experts, hidden, dtype=torch.float32)
        )
        self.gate_kernel.weight_loader = self._load_gate_kernel
        self.router_bias = atom_parameter(
            torch.zeros(self.num_experts, dtype=torch.float32)
        )

        # This rank's experts, MXFP4 as stored: [E, N, K/2] and E8M0 [E, N, K/32].
        def stack(n, k_packed):
            p = atom_parameter(torch.empty(n_local, n, k_packed, dtype=torch.uint8))
            p.weight_loader = self._load_local_experts
            return p

        self.up_proj = stack(inter, hidden // 2)
        self.up_proj_scale = stack(inter, hidden // 32)
        self.down_proj = stack(hidden, inter // 2)
        self.down_proj_scale = stack(hidden, inter // 32)
        self.expert_output_norm = ErgoNormScale((n_local, hidden))
        self.expert_output_norm.scale.weight_loader = self._load_local_experts
        self.register_buffer(
            "expert_map",
            local_expert_map(
                self.num_experts,
                self.first_local_expert,
                n_local,
                torch.get_default_device(),
            ),
            persistent=False,
        )

        # The shared expert, tensor parallel; stored [in, out].
        self.shared_up_proj = ColumnParallelLinear(
            hidden,
            config.shared_intermediate_size,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.shared_up_proj",
        )
        self.shared_up_proj.weight.weight_loader = _transposed_loader(
            self.shared_up_proj
        )
        self.shared_down_proj = RowParallelLinear(
            config.shared_intermediate_size,
            hidden,
            bias=False,
            quant_config=None,
            reduce_results=True,
            prefix=f"{prefix}.shared_down_proj",
        )
        self.shared_down_proj.weight.weight_loader = _transposed_loader(
            self.shared_down_proj
        )
        self.shared_expert_output_norm = ErgoNormScale((hidden,))

    def _load_gate_kernel(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        # The reference rounds the router to bf16 before its fp32 GEMM.
        param.data.copy_(loaded_weight.to(torch.bfloat16).t().float())

    def _load_local_experts(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        first = self.first_local_expert
        local = loaded_weight[first : first + self.num_local_experts]
        assert local.shape == param.shape, (
            f"Ergo expert stack {tuple(loaded_weight.shape)} -> this rank's "
            f"{tuple(local.shape)}, expected {tuple(param.shape)}"
        )
        param.data.copy_(local)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        router_logits = x.float() @ self.gate_kernel.t()
        topk_weights, topk_ids = ergo_route(
            router_logits, self.router_bias, self.top_k, self.routed_scaling_factor
        )
        if x.shape[0] == 0:
            routed = torch.zeros(0, x.shape[-1], dtype=torch.float32, device=x.device)
        else:
            routing_data, gather_idx, scatter_idx, gate_valid, _ = (
                routing_from_dispatched(
                    topk_weights,
                    topk_ids,
                    self.expert_map,
                    self.num_local_experts,
                    None,
                )
            )
            # This rank's experts: routes to other ranks' are left out (gate_valid),
            # and the ranks' partial sums are all-reduced below.
            routed = triton_kernel_fused_experts(
                None,
                x,
                self.up_proj.transpose(-2, -1),
                self.down_proj.transpose(-2, -1),
                routing_data,
                gather_idx,
                scatter_idx,
                self.top_k,
                activation=ActivationType.Relu2,
                w13_scale=self.up_proj_scale.transpose(-2, -1),
                w2_scale=self.down_proj_scale.transpose(-2, -1),
                act_quant=MoEActivationQuant.FP8,
                gate_valid=gate_valid,
                expert_map=self.expert_map,
                route_norm=RouteNorm(
                    self.expert_output_norm.scale, self.eps, topk_ids, topk_weights
                ),
            )
        if self.tp_size > 1:
            routed = get_tp_group().all_reduce(routed)
        shared = self.shared_down_proj(relu2(self.shared_up_proj(x)))
        shared = F.rms_norm(
            shared.float(),
            self.shared_expert_output_norm.scale.shape,
            self.shared_expert_output_norm.scale,
            self.eps,
        ).to(x.dtype)
        return routed.to(x.dtype) + shared


class ErgoDecoderLayer(nn.Module):
    def __init__(
        self,
        atom_config: Config,
        layer_num: int,
        rotary_emb: RotaryEmbedding,
        prefix: str,
    ):
        super().__init__()
        config = atom_config.hf_config
        hidden, eps = config.hidden_size, config.rms_norm_eps
        self.layer_idx = layer_num
        self.attention_norm = ErgoRMSNorm(hidden, eps)
        self.attention = ErgoAttention(
            atom_config, layer_num, rotary_emb, prefix=f"{prefix}.attention"
        )
        self.post_attention_norm = ErgoRMSNorm(hidden, eps)
        self.post_attention_residual = ErgoResidualGate(hidden)
        self.ffn_norm = ErgoRMSNorm(hidden, eps)
        if ergo_layer_is_dense(config, layer_num):
            self.feed_forward = ErgoDenseMLP(config, prefix=f"{prefix}.feed_forward")
        else:
            self.feed_forward = ErgoMoE(config, prefix=f"{prefix}.feed_forward")
        self.post_ffn_norm = ErgoRMSNorm(hidden, eps)
        self.post_ffn_residual = ErgoResidualGate(hidden)

    def forward(self, positions: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        """``residual``: the fp32 residual stream; returns the next one."""
        x = self.attention_norm(residual).to(torch.bfloat16)
        x = self.attention(positions, x)
        x = self.post_attention_norm(x)
        residual = self.post_attention_residual(x, residual)
        x = self.ffn_norm(residual).to(torch.bfloat16)
        x = self.feed_forward(x)
        x = self.post_ffn_norm(x)
        return self.post_ffn_residual(x, residual)


class ErgoModel(nn.Module):
    def __init__(self, atom_config: Config, prefix: str = ""):
        super().__init__()
        config = atom_config.hf_config
        self.config = config
        assert (
            get_pp_group().world_size == 1
        ), "Ergo does not support pipeline parallelism yet"
        self.tok_embeddings = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, prefix=f"{prefix}.tok_embeddings"
        )
        # The checkpoint's embeddings are fp32, and the residual stream with them.
        self.tok_embeddings.weight = atom_parameter(
            torch.empty_like(self.tok_embeddings.weight, dtype=torch.float32)
        )
        self.tok_embeddings.weight.weight_loader = self.tok_embeddings.weight_loader
        max_positions = min(
            config.max_position_embeddings,
            max(atom_config.max_model_len or 0, config.sliding_window),
        )
        self.rotary_emb = _ergo_rotary_embedding(config, max_positions)
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix, layer_num=None: ErgoDecoderLayer(
                atom_config, layer_num, self.rotary_emb, prefix=prefix
            ),
            prefix=f"{prefix}.layers",
        )
        self.norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = (
            inputs_embeds.float()
            if inputs_embeds is not None
            else self.tok_embeddings(input_ids)
        )
        for layer in self.layers[self.start_layer : self.end_layer]:
            residual = layer(positions, residual)
        # The LM head reads the final norm rounded to its bf16 weight's dtype.
        return self.norm(residual).to(torch.bfloat16)


class ErgoLMHead(ParallelLMHead):
    """``ParallelLMHead`` with fp32 logits of the bf16 operands."""

    def local_logits(self, x: torch.Tensor, out: torch.Tensor | None = None):
        if out is not None:
            return super().local_logits(x, out=out)
        return tgemm.mm(x, self.weight, self.bias, otype=torch.float32)


class ErgoForCausalLM(nn.Module):
    packed_modules_mapping: ClassVar[dict[str, tuple[str, int]]] = {}
    # The checkpoint's training-export names, under `model.` (`_is_past_last_layer`
    # reads `model.layers.N.`); the shared expert's stacks have no `.weight`.
    weights_mapper = WeightsMapper(
        orig_to_new_prefix={
            "tok_embeddings.": "model.tok_embeddings.",
            "layers.": "model.layers.",
            "norm.": "model.norm.",
            "output.": "lm_head.",
        },
        orig_to_new_suffix={
            ".shared_up_proj": ".shared_up_proj.weight",
            ".shared_down_proj": ".shared_down_proj.weight",
        },
    )

    def __init__(self, atom_config: Config, prefix: str = ""):
        super().__init__()
        self.atom_config = atom_config
        self.config = atom_config.hf_config
        self.model = ErgoModel(atom_config, prefix=maybe_prefix(prefix, "model"))
        self.lm_head = ErgoLMHead(
            self.config.vocab_size,
            self.config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.tok_embeddings(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)
