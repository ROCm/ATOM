# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The native DFlash2 draft's attention: its GQA layer with the fused q/k
norm, RoPE and KV write, and the paged block read over AIter unified
attention, with a torch reference of the block's visibility."""

from __future__ import annotations

import torch
from aiter.ops.unified_attention import unified_attention
from aiter.rotary_embedding import get_rope
from torch import nn

from atom.model_ops.dflash2_kv_write import dflash2_norm_rope_cache
from atom.model_ops.layernorm import DualRMSNorm, RMSNorm
from atom.model_ops.linear import QKVParallelLinear, RowParallelLinear
from atom.models.dspark_draft import KVCacheBinding, draft_rope_kwargs, linear_out


def dflash2_paged_block_attention(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    kv_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    max_query_len: int,
    max_kv_len: int,
    k_descale: torch.Tensor,
    v_descale: torch.Tensor,
    entry_tokens: int,
    sliding_window: int,
    *,
    softmax_scale: float | None = None,
    causal_block: bool = False,
) -> torch.Tensor:
    """Run DFlash2's uniform query block through AIter unified attention."""
    batch = kv_lens.shape[0]
    if query_start_loc.shape[0] != batch + 1 or query.shape[0] != (
        batch * max_query_len
    ):
        raise ValueError(
            "DFlash2 requires a uniform active query width represented by "
            "query_start_loc and max_query_len"
        )
    if k_cache.shape[1] != entry_tokens or v_cache.shape[1] != entry_tokens:
        raise ValueError(
            f"DFlash2 expected {entry_tokens} cache rows per entry, got "
            f"K={k_cache.shape[1]} and V={v_cache.shape[1]}"
        )

    if sliding_window > 0:
        # Graph recording sees only the block. Keep the AIter KV split large
        # enough for every replayed left window plus the live query block.
        max_kv_len = max(max_kv_len, sliding_window + max_query_len - 1)
    output = query.new_empty((*query.shape[:-1], v_cache.shape[-1]))
    return unified_attention(
        q=query,
        k=k_cache,
        v=v_cache,
        out=output,
        cu_seqlens_q=query_start_loc,
        max_seqlen_q=max_query_len,
        seqused_k=kv_lens,
        max_seqlen_k=max_kv_len,
        softmax_scale=(
            query.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
        ),
        causal=True,
        window_size=(sliding_window - 1, 0) if sliding_window > 0 else (-1, -1),
        block_table=block_tables,
        softcap=0.0,
        q_descale=None,
        k_descale=k_descale,
        v_descale=v_descale,
        equal_seqlen_q=True,
        bidirectional_query_block=not causal_block,
    )


class DFlash2Attention(nn.Module):
    """Qwen3 GQA projection/cache contract used by the DFlash2 block."""

    # What `DFlash2Model` reads off its first layer's attention to build the
    # block reader; `KimiDFlash2MLAAttention` declares the same.
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rotary_emb: nn.Module
    softmax_scale: float

    def __init__(
        self, config, layer_num: int, quant_config=None, prefix="", block_size=None
    ):
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.total_num_heads = int(config.num_attention_heads)
        self.total_num_kv_heads = int(config.num_key_value_heads)
        self.block_size = int(block_size or config.dflash_config["block_size"])
        self.head_dim = int(config.head_dim)
        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=bool(config.attention_bias),
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.num_heads = self.qkv_proj.num_heads
        self.num_kv_heads = self.qkv_proj.num_kv_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.softmax_scale = self.head_dim**-0.5
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.qk_norm = DualRMSNorm(
            self.q_norm,
            self.k_norm,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            prefix=f"{prefix}.qk_norm",
        )
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            **draft_rope_kwargs(config, is_neox_style=True),
        )
        self.kv = KVCacheBinding(layer_num)
        self.block_attn = None

    def use_block_read(self, block_attn) -> None:
        self.block_attn = block_attn
        self.kv.check_cache = block_attn.check_cache

    def _qkv(self, hidden_states):
        qkv = linear_out(self.qkv_proj(hidden_states))
        return qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

    def forward(self, positions, hidden_states):
        from atom.utils.forward_context import get_forward_context

        q, k, v = self._qkv(hidden_states)
        if not self.kv.bound:
            q, k = self.qk_norm(q, k)
            q, k = self.rotary_emb(positions, q, k)
            output = q.new_zeros((q.shape[0], self.num_heads * self.head_dim))
            return linear_out(self.o_proj(output))
        metadata = get_forward_context().attn_metadata
        q = self.norm_rope_write(
            q, k, v, 0, 1, positions, metadata.slot_mapping[: q.shape[0]]
        )
        output = self.block_attn(
            q.view(-1, self.num_heads, self.head_dim),
            self.kv.k_cache,
            self.kv.v_cache,
            metadata.block_tables,
            metadata.context_lens[: metadata.block_tables.shape[0]],
            metadata.cu_seqlens_q,
            metadata.max_seqlen_q,
            metadata.max_seqlen_k,
            self.kv.k_scale,
            self.kv.v_scale,
        )
        return linear_out(self.o_proj(output.flatten(1)))

    def norm_rope_write(
        self,
        q,
        k,
        v,
        kv_stride_l,
        num_layers,
        positions,
        slots,
        k_weight=None,
        cache_stride_l=0,
    ):
        """q/k norm + RoPE and the K/V write of ``num_layers`` layers from
        this one's (`dflash2_norm_rope_cache`); returns the query, if any."""
        if k.shape[0] != slots.numel():
            raise ValueError(
                "DFlash2 writes the KV of every context or block row: got "
                f"{k.shape[0]} rows for {slots.numel()} slots"
            )
        rope = self.rotary_emb
        return dflash2_norm_rope_cache(
            q,
            k,
            v,
            kv_stride_l,
            num_layers,
            positions,
            slots,
            None if q is None else self.q_norm.weight,
            self.k_norm.weight if k_weight is None else k_weight,
            0 if k_weight is None else k_weight.stride(0),
            self.qk_norm._eps,
            rope.cos_cache.squeeze(-2).squeeze(-2),
            rope.sin_cache.squeeze(-2).squeeze(-2),
            self.kv.k_cache,
            self.kv.v_cache,
            cache_stride_l,
            self.kv.k_scale,
            self.kv.v_scale,
        )

    def write_context_kv(self, ctx_hidden, positions, slot_mapping):
        from aiter.tuned_gemm import tgemm

        kv = tgemm.mm(ctx_hidden, self.context_kv_weight(), None)
        self.write_context_rows(kv, 1, positions, slot_mapping)

    def context_kv_weight(self) -> torch.Tensor:
        """The rows of the projection a context row's KV comes from."""
        return self.qkv_proj.weight[self.q_size :]

    def context_norm_weight(self) -> torch.Tensor:
        return self.k_norm.weight

    def write_context_rows(
        self, kv, num_layers, positions, slots, norm_weight=None, cache_stride_l=0
    ) -> None:
        """Write ``num_layers`` layers' context KV, laid out side by side in
        ``kv``, from this layer's cache at ``cache_stride_l``."""
        self.norm_rope_write(
            None,
            kv[:, : self.kv_size],
            kv[:, self.kv_size : 2 * self.kv_size],
            2 * self.kv_size,
            num_layers,
            positions,
            slots,
            k_weight=norm_weight,
            cache_stride_l=cache_stride_l,
        )


def dflash2_block_attention_mask(
    query_positions: torch.Tensor,
    key_positions: torch.Tensor,
    *,
    block_start: int,
    block_size: int,
    sliding_window: int,
) -> torch.Tensor:
    """Exact DFlash2 visibility: sliding context plus the whole draft block."""
    queries = query_positions[:, None]
    keys = key_positions[None, :]
    block = (keys >= block_start) & (keys < block_start + block_size)
    context = (keys < block_start) & (keys >= queries - sliding_window + 1)
    return block | context


def dflash2_masked_attention_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    query_positions: torch.Tensor,
    key_positions: torch.Tensor,
    block_start: int,
    block_size: int,
    sliding_window: int,
) -> torch.Tensor:
    """Small PyTorch reference for the per-query DFlash2 attention mask."""
    mask = dflash2_block_attention_mask(
        query_positions,
        key_positions,
        block_start=block_start,
        block_size=block_size,
        sliding_window=sliding_window,
    )
    scores = query.float() @ key.float().transpose(-1, -2)
    scores.masked_fill_(~mask, float("-inf"))
    return (scores.softmax(-1) @ value.float()).to(query.dtype)


class DFlash2SlidingBlockAttention:
    """Host wrapper for ATOM's dynamic-width DFlash2 block read."""

    def __init__(
        self,
        *,
        block_rows: int,
        num_kv_heads: int,
        head_size: int,
        cache_block_size: int,
        kv_dtype: torch.dtype,
        sliding_window: int,
        softmax_scale: float,
        causal_block: bool,
    ) -> None:
        self.block_size = int(block_rows)
        self.num_kv_heads = int(num_kv_heads)
        self.head_size = int(head_size)
        self.cache_block_size = int(cache_block_size)
        self.kv_dtype = kv_dtype
        self.sliding_window = int(sliding_window)
        self.softmax_scale = float(softmax_scale)
        self.causal_block = bool(causal_block)

    def check_cache(self, k_cache, v_cache) -> None:
        built = (self.cache_block_size, self.num_kv_heads, self.head_size)
        for name, cache in (("K", k_cache), ("V", v_cache)):
            if (tuple(cache.shape[1:]), cache.dtype) != (built, self.kv_dtype):
                raise ValueError(
                    f"DFlash2 block attention was built for [entries, *{built}] "
                    f"in {self.kv_dtype}, but is bound to a {name} cache of "
                    f"{tuple(cache.shape)} in {cache.dtype}"
                )

    def __call__(
        self,
        q,
        k_cache,
        v_cache,
        block_tables,
        kv_lens,
        query_start_loc,
        max_query_len,
        max_kv_len,
        k_descale,
        v_descale,
    ):
        batch = kv_lens.shape[0]
        if max_query_len != self.block_size or q.shape[0] != batch * self.block_size:
            raise ValueError(
                f"DFlash2 attention needs uniform active width {self.block_size}, "
                f"got max_query_len={max_query_len} and {q.shape[0]} rows for "
                f"B={batch}"
            )
        return dflash2_paged_block_attention(
            q,
            k_cache,
            v_cache,
            block_tables,
            kv_lens,
            query_start_loc,
            max_query_len,
            max_kv_len,
            k_descale,
            v_descale,
            self.cache_block_size,
            self.sliding_window,
            softmax_scale=self.softmax_scale,
            causal_block=self.causal_block,
        )
