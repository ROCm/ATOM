# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors
"""The Qwen3-shaped GQA DSpark draft backbone the GQA drafts share.

A SpecForge DFlash/DSpark draft on plain Qwen3 GQA layers: ``fc`` fuses the
target's aux taps, ``hidden_norm`` norms them, and each layer attends
non-causally over the cached context K/V followed by the block's own K/V, with
q/k RMS-normed per head BEFORE rope. The norms run here, not in `Attention`,
whose non-fused path ropes first. `k_norm` is row-wise, so the context half
can be normed when it is cached and the block half in the block pass.
`embed_tokens` and `lm_head` are shared from the target.

`PagedAttentionImpl` is causal on every arm, so the block pass writes with
`aiter.reshape_and_cache_flash` and reads through `DSparkGQABlockAttention`.

The draft stays out of the DCP group: it is plain TP and needs no LSE merge.
It still rides the target's block ids, and under DCP one id addresses
`block_size * dcp` global positions, so its pool is entry-granular
(`blocks_per_entry = dcp`, read through `MhaKvPool.fa_views`) and every slot
and block table addressing it is in that unit.

An fp8 pool takes one per-tensor scale: `reshape_and_cache_flash` and
`unified_attention` both load a single scalar per launch. The checkpoints ship
no KV scales, so `kv_pool_spec` declares the unit scale, every layer binds one
shared 1.0, and the pool declares no per-token scale planes.

Users: `kimi_k3_dspark_gqa` (Kimi-K3's RadixArk and Kimi-K3.1 drafts) and
`qwen3_dspark` (the Qwen3 DSpark draft).
"""

from typing import ClassVar

import aiter
import torch
from aiter.rotary_embedding import get_rope
from aiter.tuned_gemm import tgemm
from torch import nn

from atom.model_loader.weight_names import WeightsMapper
from atom.model_ops.attentions.dspark_block_attn import DSparkGQABlockAttention
from atom.model_ops.layernorm import DualRMSNorm, RMSNorm
from atom.model_ops.linear import (
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from atom.models.dspark_draft import (
    AllocationCap,
    DSparkDraftModel,
    DSparkGQADecoderLayer,
    KVCacheBinding,
    draft_quant_config,
    draft_rope_kwargs,
    linear_out,
)
from atom.models.qwen3 import Qwen3MLP
from atom.spec_decode.draft_kv import DraftKvPoolSpec, draft_kv_dtype
from atom.spec_decode.dspark_fused_prep import saturate_kv, saturate_kv_block
from atom.utils.forward_context import get_forward_context


def _head_dim(config) -> int:
    return getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)


class DSparkGQAAttention(nn.Module):
    """One DSpark GQA draft layer's attention, with a second entry for context rows.

    `forward` is the block pass over the noise stream. `write_context_kv` is the
    target-derived half: it runs the same k/v projections over the projected aux
    context and scatters the result into this layer's rows of the draft's own KV
    pool, so the block pass then attends context and noise in one call.
    """

    def __init__(
        self,
        config,
        layer_num: int,
        quant_config=None,
        prefix: str = "",
    ):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.total_num_heads = config.num_attention_heads
        self.total_num_kv_heads = config.num_key_value_heads
        self.head_dim = _head_dim(config)

        # Plain TP: the draft is outside the target's DCP group, so `o_proj`'s
        # input shard is exactly the head slice the read produces.
        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.num_heads = self.qkv_proj.num_heads
        self.num_kv_heads = self.qkv_proj.num_kv_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self._saturate_block = saturate_kv_block(self.kv_size)
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        # Per-head QK-norm; the context write norms k alone.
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
        """Read the block through `block_attn`, and bind only a pool it was
        built for."""
        self.block_attn = block_attn
        self.kv.check_cache = block_attn.check_cache

    def _qkv(self, hidden_states: torch.Tensor):
        qkv = linear_out(self.qkv_proj(hidden_states))
        return qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor):
        """One block pass: write this block's own K/V, then attend non-causally.

        Not the paged `Attention` op, which is causal on every arm and would
        mask silently.
        """
        fwd_ctx = get_forward_context()
        attn_metadata = fwd_ctx.attn_metadata

        q, k, v = self._qkv(hidden_states)
        q, k = self.qk_norm(q, k)
        # Norm, then rope: the reference's order.
        q, k = self.rotary_emb(positions, q, k)

        n = q.shape[0]
        if not self.kv.bound:
            # Warmup runs before the pool is allocated, and still has to run
            # the rest of the block so profiling counts its activations.
            o = q.new_zeros((n, self.num_heads * self.head_dim))
            return linear_out(self.o_proj(o))
        k_cache, v_cache = self.kv.k_cache, self.kv.v_cache

        # The write goes FIRST: the read takes the block's own T rows out of
        # the pool with the prefix, and the next block's prefix is these rows.
        self._write_kv(k, v, attn_metadata.slot_mapping[:n], k_cache, v_cache)
        o = self._attend_block(q, attn_metadata, k_cache, v_cache)
        return linear_out(self.o_proj(o))

    def _write_kv(self, k, v, slot_mapping, k_cache, v_cache) -> None:
        """Scatter K/V into this layer's rows of the pool: the block's own rows
        on the block pass, the context rows on `write_context_kv`.
        """
        if k_cache.dtype.itemsize == 1:
            # The pool's scale is 1.0 (`kv_pool_spec`), and a plain cast turns
            # an out-of-range value into NaN, which a context row -- written
            # once -- would carry for the request's life. Saturate, as the read
            # does for q.
            fmax = torch.finfo(k_cache.dtype).max
            k, v = saturate_kv(k, v, fmax, self._saturate_block)
        aiter.reshape_and_cache_flash(
            k.view(-1, self.num_kv_heads, self.head_dim),
            v.view(-1, self.num_kv_heads, self.head_dim),
            k_cache,
            v_cache,
            slot_mapping,
            "fp8" if k_cache.dtype.itemsize == 1 else "auto",
            self.kv.k_scale,
            self.kv.v_scale,
        )

    def _attend_block(self, q, attn_metadata, k_cache, v_cache):
        """The block's one non-causal read: aiter `unified_attention`, folded.

        Keys are `[0, context_lens[b])` of the pool, the T block rows included;
        `block_tables` is entry-granular, as the `fa_views` page is. No LSE
        merge: outside the DCP group the local read is the whole softmax.
        """
        bs = attn_metadata.block_tables.shape[0]
        o = self.block_attn(
            q.view(-1, self.num_heads, self.head_dim),
            k_cache,
            v_cache,
            attn_metadata.block_tables,
            attn_metadata.context_lens[:bs],
            self.kv.k_scale,
            self.kv.v_scale,
        )
        return o.reshape(-1, self.num_heads * self.head_dim)

    def write_context_kv(
        self,
        ctx_hidden: torch.Tensor,  # [N, hidden] projected aux context
        positions: torch.Tensor,  # [N] absolute positions
        slot_mapping: torch.Tensor,  # [N] destination slots in the draft pool
    ) -> None:
        """Project the target-derived context and cache it as this layer's K/V.

        Only the k and v rows of the fused QKV weight run: the context rows
        never need a query. The draft is BF16 (`draft_quant_config`), whose
        merged weight is the shards' rows laid end to end, so the row slice is a
        contiguous view of exactly the k and v shards.
        """
        kv = tgemm.mm(ctx_hidden, self.qkv_proj.weight[self.q_size :], None)
        k, v = kv.split([self.kv_size, self.kv_size], dim=-1)
        # v is not normed, matching the reference.
        k = self.k_norm(k)
        # Absolute positions, so a cached row stays valid on every later step.
        k = self.rotary_emb(positions, k)
        self._write_kv(k, v, slot_mapping, self.kv.k_cache, self.kv.v_cache)


class DSparkGQALayer(DSparkGQADecoderLayer):
    """A Qwen3 decoder layer over ``attention_cls``."""

    attention_cls = DSparkGQAAttention

    def __init__(
        self,
        config,
        layer_num: int,
        quant_config=None,
        prefix: str = "",
    ):
        super().__init__()
        self.self_attn = self.attention_cls(
            config,
            layer_num,
            quant_config,
            prefix=f"{prefix}.self_attn",
        )
        # SpecForge builds these drafts on a plain Qwen3 config; the MLP is Qwen3's.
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


def check_rope_covers(max_model_len: int, rope_rows: int) -> None:
    """Refuse a `max_model_len` past the draft's rope cache.

    Both passes clamp their positions to the cache's last row. Only rows past
    `max_model_len` reach the clamp: verify rows up to `mtp_k` past the
    request's last token, and block rows up to T past its anchor. The block
    rewrites those rows before it reads them, or the request has finished.
    """
    if max_model_len > rope_rows:
        raise ValueError(
            f"max_model_len {max_model_len} exceeds the DSpark GQA draft's rope "
            f"cache of {rope_rows} positions; lower --max-model-len to at "
            f"most {rope_rows}"
        )


class DSparkGQADraft(DSparkDraftModel):
    """The paged Qwen3-shaped GQA DSpark draft: ``fc`` + ``hidden_norm`` over
    the taps, ``num_hidden_layers`` of ``decoder_layer_cls``, ``final_norm``,
    and one block read shared by every layer. A flavor names itself
    (``draft_name``), and adds its heads and target contract."""

    block_attention_is_mla = False
    kv_pool_spec = DraftKvPoolSpec()
    # The base `_sample_block` hands the binding to the head's `sample_block`,
    # so `DSparkProposer` may arm lossless speculative sampling here.
    supports_lossless_draft = True
    decoder_layer_cls: ClassVar[type[nn.Module]] = DSparkGQALayer
    #: How errors (`draft_quant_config`) name this draft.
    draft_name: ClassVar[str] = "DSpark GQA"

    packed_modules_mapping: ClassVar[dict[str, tuple]] = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    # The checkpoint's final norm is `norm`; the base `block_backbone` reads
    # `final_norm`. Prefix-anchored: `hidden_norm` and the layers' norms keep
    # their names.
    weights_mapper = WeightsMapper(orig_to_new_prefix={"norm.": "final_norm."})

    # embed_tokens / lm_head are the target's.
    skip_weight_prefixes: ClassVar[list[str]] = [
        "embed_tokens.",
        "lm_head.",
    ]

    def __init__(self, atom_config, layer_offset: int = 0):
        super().__init__()
        config = atom_config.hf_config
        # BF16 only: `--online_quant_config` would otherwise re-quantize every
        # draft linear its exclude list misses.
        quant_config = draft_quant_config(config, draft=self.draft_name)

        self.config = config
        self.vocab_size = int(config.vocab_size)
        self.hidden_size = config.hidden_size

        # Aux fusion: [N, hidden * len(target_layer_ids)] -> [N, hidden].
        # Replicated: the aux hidden states arrive replicated, and a
        # row-parallel split would cost an all-reduce every drafting step.
        self.fc = ReplicatedLinear(
            self.hidden_size * len(config.dspark_target_layer_ids),
            self.hidden_size,
            bias=False,
            prefix="fc",
        )
        self.hidden_norm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps)

        self.layers = nn.ModuleList(
            [
                self.decoder_layer_cls(
                    config,
                    layer_offset + i,
                    quant_config,
                    prefix=f"layers.{i}",
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.final_norm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        # The last row of the rope cache. YaRN sizes it from
        # `original_max_position_embeddings * factor`, which equals the target's
        # default `max_model_len`, while block positions reach T past it.
        self._rope_max_row = (
            int(self.layers[0].self_attn.rotary_emb.cos_cache.shape[0]) - 1
        )
        check_rope_covers(int(atom_config.max_model_len), self._rope_max_row + 1)
        self.init_block_fields(config)

        # Bound by `share_with_target`.
        self.embed_tokens = None
        self.lm_head = None

        # `prepare_paged_block`'s per-request allocation.
        self._alloc_cap = AllocationCap(
            int(atom_config.max_num_seqs), torch.get_default_device()
        )

        # One block read for every layer, built before any capture, for the
        # pool `draft_kv_builder` builds from the same two calls, and the
        # per-rank KV heads the layers project.
        self._block_attn = self._build_block_attn(atom_config, self.layers[0].self_attn)
        for layer in self.layers:
            layer.self_attn.use_block_read(self._block_attn)

    def _build_block_attn(self, atom_config, attn):
        return DSparkGQABlockAttention(
            torch.get_default_device(),
            max_bs=int(atom_config.max_num_seqs),
            max_model_len=int(atom_config.max_model_len),
            num_kv_heads=attn.num_kv_heads,
            head_size=attn.head_dim,
            block_size=int(self.kv_pool_spec.entry_tokens(atom_config)),
            kv_dtype=draft_kv_dtype(atom_config),
            softmax_scale=attn.head_dim**-0.5,
        )

    def prepare_paged_block(
        self,
        attn_metadata,
        block_tables,
        block_positions,  # [running_bs, T]
        slots,  # [running_bs, T] the block's KV write slots
        ctx_lens,  # [running_bs] anchor + 1 + T, read as `context_lens`
        allocated_pages,  # [>= scheduled_bs] host, blocks each request holds
        scheduled_bs: int,
        entry_tokens: int,  # tokens one block id spans, the slots' unit
    ) -> None:
        """Keep the block inside the blocks each request was allocated.

        The block writes up to T positions past the anchor, which can run past
        the scheduler's allocation; that table column reads as block 0, another
        request's entry. Such positions are neither written (slot -1) nor read
        (the context is capped at the allocation), as MiniMax-M3.1's draft does.
        """
        alloc = self._alloc_cap.apply(
            allocated_pages, scheduled_bs, block_positions, slots, entry_tokens
        )
        torch.minimum(ctx_lens, alloc, out=ctx_lens)

    def write_context_kv(
        self, taps, positions, slot_mapping=None, pcp_num_tokens=None
    ) -> None:
        # Verify rows reach `mtp_k` past the request's last token, so past the
        # rope cache near `max_model_len` (`check_rope_covers`). Out of place:
        # `positions` is the target's.
        super().write_context_kv(
            taps,
            positions.clamp(max=self._rope_max_row),
            slot_mapping,
            pcp_num_tokens,
        )

    # -- DSparkDraftModel contract ----------------------------------------

    def rope_positions(self, positions):
        # Block positions run T past `max_model_len`, so they pass the cache in
        # the last T of a max-length context, whose drafts cannot be verified
        # anyway (`check_rope_covers`).
        return positions.clamp(max=self._rope_max_row)


__all__ = [
    "DSparkGQAAttention",
    "DSparkGQADraft",
    "DSparkGQALayer",
    "check_rope_covers",
]
