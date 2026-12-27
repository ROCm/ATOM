# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Kimi-K3.1-Pro DFlash2 draft: the DFlash2 block on five MLA layers.

`RadixArk/Kimi-K3.1-Dflash2-Preview` is the profile-driven DFlash2 draft
(`DFlash2Model`: fused taps, block convolutions, candidate selector) with
DeepSeek-style MLA attention instead of GQA, read block-causally over a
1024-key sliding window.

Each layer attends in the absorbed form. ``q_nope`` is multiplied into the
latent space by ``kv_b_proj``'s K half, so a head's query is
``[q_nope @ W_UK, rope(q_pe)]`` and every head reads the same cached row
``[kv_a_layernorm(kv_c), rope(k_pe)]`` (576 wide) as its key; the first 512
columns of that row are the value, which ``kv_b_proj``'s V half lifts back to
``v_head_dim`` before ``o_proj``. The cache is therefore one KV head of the
latent width, in a pool of the draft's own outside the target's DCP group
(`DFlash2Model.kv_pool_spec`), read by the same sliding-window unified
attention as the GQA drafts. The row is stored as both K and V so the reader
needs no MLA-specific layout.

The context rows go through the K/V half of the same projection, from
``hidden_norm(fc(taps))``; the taps are the attn-residual mixtures the next
target layer forms (`KimiDecoderLayer.aggregate_hidden_state`), as SGLang
captures them for a Kimi-K3 target with an attn-residual bank.
"""

from __future__ import annotations

from typing import ClassVar

import torch
from aiter.dist.parallel_state import get_tensor_model_parallel_world_size
from aiter.rotary_embedding import get_rope
from torch import nn

from atom.model_loader.weight_names import WeightsMapper
from atom.model_ops.dflash2_kv_write import dflash2_mla_rows
from atom.model_ops.layernorm import RMSNorm
from atom.model_ops.linear import (
    ColumnParallelLinear,
    MergedReplicatedLinear,
    RowParallelLinear,
)
from atom.models.deepseek_v2 import yarn_get_mscale
from atom.models.dflash2.layers import DFlash2DecoderLayer, DFlash2GroupedConv
from atom.models.dflash2.model import DFlash2Model
from atom.models.dspark_draft import (
    KVCacheBinding,
    draft_rope_kwargs,
    linear_out,
)
from atom.models.kimi_k3_dspark_gqa import successor_aux_extract
from atom.models.qwen3 import Qwen3MLP
from atom.models.utils import is_neox_rope_style


class KimiDFlash2MLAAttention(nn.Module):
    """Absorbed MLA over a one-head latent pool, read by the DFlash2 block."""

    # `DFlash2Attention`'s interface to `DFlash2Model`: the cached latent row
    # is one KV head of ``head_dim``; ``softmax_scale`` carries the YaRN
    # mscale.
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rotary_emb: nn.Module
    softmax_scale: float

    def __init__(self, config, layer_num: int, prefix: str = "") -> None:
        super().__init__()
        mla = config.dflash2_mla
        tp_size = get_tensor_model_parallel_world_size()
        self.hidden_size = int(config.hidden_size)
        self.total_num_heads = int(config.num_attention_heads)
        if self.total_num_heads % tp_size:
            raise ValueError(
                f"Kimi DFlash2 has {self.total_num_heads} heads, not divisible "
                f"by TP {tp_size}"
            )
        self.num_heads = self.total_num_heads // tp_size
        self.q_lora_rank = mla["q_lora_rank"]
        self.kv_lora_rank = mla["kv_lora_rank"]
        self.qk_nope_head_dim = mla["qk_nope_head_dim"]
        self.qk_rope_head_dim = mla["qk_rope_head_dim"]
        self.v_head_dim = mla["v_head_dim"]
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        # The cached row, and what the block reader is built for.
        self.num_kv_heads = 1
        self.head_dim = self.kv_lora_rank + self.qk_rope_head_dim
        if int(config.head_dim) != self.head_dim or config.num_key_value_heads != 1:
            raise ValueError(
                "Kimi DFlash2 expects its config re-declared as one latent KV "
                f"head of {self.head_dim}, got {config.num_key_value_heads} x "
                f"{config.head_dim}"
            )

        self.fused_qkv_a_proj = MergedReplicatedLinear(
            self.hidden_size,
            [self.q_lora_rank, self.head_dim],
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.fused_qkv_a_proj",
        )
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            self.q_lora_rank,
            self.total_num_heads * self.qk_head_dim,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.q_b_proj",
        )
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.total_num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.kv_b_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.v_head_dim,
            self.hidden_size,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.o_proj",
        )

        rope_kwargs = draft_rope_kwargs(
            config,
            rope_type="deepseek_yarn",
            is_neox_style=is_neox_rope_style(
                config, "rope_interleave", default_is_neox=False
            ),
        )
        if rope_kwargs["is_neox_style"]:
            raise ValueError("Kimi DFlash2 is trained with interleaved RoPE")
        self.rotary_emb = get_rope(
            self.qk_rope_head_dim, rotary_dim=self.qk_rope_head_dim, **rope_kwargs
        )
        self.softmax_scale = self.qk_head_dim**-0.5
        rope_scaling = rope_kwargs["rope_scaling"]
        if rope_scaling:
            mscale = yarn_get_mscale(
                float(rope_scaling["factor"]),
                float(rope_scaling.get("mscale_all_dim", False)),
            )
            self.softmax_scale *= mscale * mscale

        self.kv = KVCacheBinding(layer_num)
        self.block_attn = None
        # kv_b_proj's K and V halves per local head, built after loading.
        self.w_kc: torch.Tensor | None = None  # [H, nope, kv_lora]
        self.w_vc: torch.Tensor | None = None  # [H, kv_lora, v_head]

    def use_block_read(self, block_attn) -> None:
        self.block_attn = block_attn
        self.kv.check_cache = block_attn.check_cache

    def absorb_kv_b_proj(self) -> None:
        weight = self.kv_b_proj.weight.view(
            self.num_heads, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank
        )
        w_k, w_v = weight.split([self.qk_nope_head_dim, self.v_head_dim], dim=1)
        self.w_kc = w_k.contiguous()
        self.w_vc = w_v.transpose(1, 2).contiguous()

    def process_weights_after_loading(self) -> None:
        self.absorb_kv_b_proj()

    def _rope_caches(self):
        rope = self.rotary_emb
        return rope.cos_cache.flatten(1), rope.sin_cache.flatten(1)

    def write_rows(
        self,
        q_lat,
        q_pe,
        kv_a,
        positions,
        slots,
        num_layers=1,
        norm_weight=None,
        cache_stride_l=0,
    ):
        """Write ``num_layers`` layers' latent rows from ``kv_a`` (laid out
        side by side) at ``slots`` (`dflash2_mla_rows`); returns the query
        ``[q_lat, rope(q_pe)]`` if ``q_lat`` is given."""
        if kv_a.shape[0] != slots.numel():
            raise ValueError(
                "DFlash2 writes the KV of every context or block row: got "
                f"{kv_a.shape[0]} rows for {slots.numel()} slots"
            )
        cos, sin = self._rope_caches()
        return dflash2_mla_rows(
            q_lat,
            q_pe,
            kv_a,
            self.head_dim,
            num_layers,
            positions,
            slots,
            self.kv_a_layernorm.weight if norm_weight is None else norm_weight,
            0 if norm_weight is None else norm_weight.stride(0),
            self.kv_a_layernorm.eps,
            cos,
            sin,
            self.kv.k_cache,
            self.kv.v_cache,
            cache_stride_l,
            self.kv.k_scale,
            self.kv.v_scale,
        )

    def context_kv_weight(self) -> torch.Tensor:
        return self.fused_qkv_a_proj.weight[self.q_lora_rank :]

    def context_norm_weight(self) -> torch.Tensor:
        return self.kv_a_layernorm.weight

    def write_context_rows(
        self, kv, num_layers, positions, slots, norm_weight=None, cache_stride_l=0
    ) -> None:
        self.write_rows(
            None, None, kv, positions, slots, num_layers, norm_weight, cache_stride_l
        )

    def write_context_kv(self, ctx_hidden, positions, slot_mapping) -> None:
        from aiter.tuned_gemm import tgemm

        kv_a = tgemm.mm(ctx_hidden, self.context_kv_weight(), None)
        self.write_context_rows(kv_a, 1, positions, slot_mapping)

    def forward(self, positions, hidden_states):
        from atom.utils.forward_context import get_forward_context

        rows = hidden_states.shape[0]
        qkv_a = linear_out(self.fused_qkv_a_proj(hidden_states))
        q_c, kv_a = qkv_a.split([self.q_lora_rank, self.head_dim], dim=-1)
        q = linear_out(self.q_b_proj(self.q_a_layernorm(q_c.contiguous())))
        q_nope, q_pe = q.view(rows, self.num_heads, self.qk_head_dim).split(
            [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )
        if self.w_kc is None:
            self.absorb_kv_b_proj()
        q_lat = torch.bmm(q_nope.transpose(0, 1), self.w_kc)
        if not self.kv.bound:
            out = q_lat.new_zeros((rows, self.num_heads, self.kv_lora_rank))
        else:
            metadata = get_forward_context().attn_metadata
            query = self.write_rows(
                q_lat, q_pe, kv_a, positions, metadata.slot_mapping[:rows]
            )
            out = self.block_attn(
                query,
                self.kv.k_cache,
                self.kv.v_cache,
                metadata.block_tables,
                metadata.context_lens[: metadata.block_tables.shape[0]],
                metadata.cu_seqlens_q,
                metadata.max_seqlen_q,
                metadata.max_seqlen_k,
                self.kv.k_scale,
                self.kv.v_scale,
            )[..., : self.kv_lora_rank]
        out = torch.bmm(out.transpose(0, 1), self.w_vc).transpose(0, 1)
        return linear_out(self.o_proj(out.reshape(rows, -1)))


class KimiDFlash2DecoderLayer(DFlash2DecoderLayer):
    """`DFlash2DecoderLayer` with MLA attention; same forward."""

    def __init__(
        self,
        config,
        layer_num: int,
        quant_config=None,
        prefix: str = "",
        block_size=None,
    ) -> None:
        nn.Module.__init__(self)
        self.self_attn = KimiDFlash2MLAAttention(
            config, layer_num, prefix=f"{prefix}.self_attn"
        )
        self.mlp = Qwen3MLP(
            config.hidden_size,
            config.intermediate_size,
            config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        conv = config.dflash_config
        args = {
            "hidden_size": int(config.hidden_size),
            "taps": int(conv["conv_kernel_size"]),
            "group_size": int(conv["conv_group_size"]),
            "block_size": int(block_size or conv["block_size"]),
            "quant_config": quant_config,
        }
        self.attention_conv = DFlash2GroupedConv(
            **args, prefix=f"{prefix}.attention_conv"
        )
        self.mlp_conv = DFlash2GroupedConv(**args, prefix=f"{prefix}.mlp_conv")


class KimiK3DFlash2(DFlash2Model):
    """The Kimi-K3.1-Pro DFlash2 draft (`DFlash2Model` builds it for an MLA
    config)."""

    decoder_layer_class = KimiDFlash2DecoderLayer

    packed_modules_mapping: ClassVar[dict[str, tuple]] = {
        "q_a_proj": ("fused_qkv_a_proj", 0),
        "kv_a_proj_with_mqa": ("fused_qkv_a_proj", 1),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }
    weights_mapper = WeightsMapper(orig_to_new_prefix={"norm.": "final_norm."})

    def _target_aux_extract(self, target_layers, layer_ids):
        """Bind Kimi's successor-layer attn-residual stream after base checks."""
        return successor_aux_extract(
            target_layers,
            layer_ids,
            draft_name="Kimi DFlash2",
        )
