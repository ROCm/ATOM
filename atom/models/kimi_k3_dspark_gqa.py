# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Kimi-K3 DSpark GQA draft: the SpecForge/SGLang DSpark speculator.

`RadixArk/Kimi-K3-DSpark` (a SpecForge DFlash checkpoint): the same
block-parallel draft and Markov head as `kimi_k3_dspark.py`, on 5 Qwen3-style
GQA layers instead of MLA. As there, the checkpoint's confidence head is not
loaded, so the draft returns no confidence. `embed_tokens` and `lm_head` are
shared from the target. The fusion width is ``len(target_layer_ids)`` (5), not
the config's ``num_target_layers`` (the target's depth).

Each layer attends non-causally over the cached context K/V followed by the
block's own K/V, with q/k RMS-normed per head BEFORE rope. The norms run here,
not in `Attention`, whose non-fused path ropes first. `k_norm` is row-wise, so
the context half can be normed when it is cached and the block half in the
block pass.

`PagedAttentionImpl` is causal on every arm, so the block pass writes with
`aiter.reshape_and_cache_flash` and reads with `unified_attention` on the
folded block: one `qlen == 1` row per request carrying its `T * G` query rows,
which the causal mask admits over every key (see `_attend_non_causal`). The
read widens block ids to int64 before the page stride, which an entry this
wide needs.

The draft stays out of the DCP group: it is plain TP and needs no LSE merge.
It still rides the target's block ids, and under DCP one id addresses
`block_size * dcp` global positions, so its pool is entry-granular
(`blocks_per_entry = dcp`, read through `MhaKvPool.fa_views`) and every slot
and block table addressing it is in that unit.

An fp8 pool takes one per-tensor scale: `reshape_and_cache_flash` and
`unified_attention` both load a single scalar per launch. The checkpoint ships
no KV scales, so `kv_pool_spec` declares the unit scale, every layer binds one
shared 1.0, and the pool declares no per-token scale planes.

On gfx1250 the pool is stored in the SHUFFLE order instead (DCP 1 only;
`ATOM_DSPARK_GQA_SHUFFLED_KV`, `gqa_pool_shuffled`): written by
`aiter.reshape_and_cache(asm_layout=True)` at the same unit scale, read with
`shuffled_kv_cache` by the 3D Gluon kernel. The instance's `kv_pool_spec`
carries the choice, so the pool, this read and the P/D transfer regions are
built from one answer.
"""

import logging
from typing import ClassVar

import aiter
import torch
from aiter import rotary_embedding as aiter_rope
from aiter.jit.utils.chip_info import get_gfx
from aiter.rotary_embedding import get_rope
from aiter.tuned_gemm import tgemm
from torch import nn

from atom.config import QuantizationConfig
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
from atom.spec_decode.drafter import AuxCaptureSpec, tap_is_resident
from atom.utils import envs
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")


def _head_dim(config) -> int:
    return getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)


def _triton_rope_sbhd():
    """aiter's in-place cached-positions Triton RoPE over ``[s, b, h, d]``
    (looked up at the call: only ``AITER_ROPE_TRITON_BACKEND`` runs need it)."""
    from aiter.ops.triton.rope.rope import rope_cached_positions_fwd_inplace

    return rope_cached_positions_fwd_inplace


# Relative slack on the bounds below for the bf16 roundings on the way to the
# pool: the normed row, the projection's output and the rope's, ~2^-9 apiece.
_FP8_BOUND_SLACK = 1.02


def kv_magnitude_bounds(
    w_v: torch.Tensor,  # [kv_size, hidden] the v rows of the fused QKV weight
    k_norm_w: torch.Tensor,  # [head_dim]
    block_norm_w: torch.Tensor,  # [hidden] the layer's input_layernorm
    ctx_norm_w: torch.Tensor,  # [hidden] the draft's hidden_norm
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
) -> tuple[float, float, float]:
    """Upper bounds of ``|k|``, and of ``|v|`` on the block and on the context
    write, over every input.

    A row out of an RMSNorm, before its weight ``w``, has an L2 norm of at most
    ``sqrt(dim)``. So output ``j`` of the projection that follows is at most
    ``sqrt(dim) * ||W[j] * w||_2`` (Cauchy-Schwarz; a row along ``W[j] * w``
    reaches it). The v rows see the layer's ``input_layernorm`` on the block and
    ``hidden_norm`` on the context. K is RMS-normed again per head, so a head's
    L2 norm is at most ``sqrt(head_dim) * max|k_norm.w|``. The rope then turns
    each pair, scaling its norm by at most the caches' largest
    ``sqrt(cos^2 + sin^2)`` (YaRN's mscale), and no element exceeds its pair's
    norm."""
    w_v = w_v.float()
    hidden = w_v.shape[1]
    gain = (rope_cos.float().square() + rope_sin.float().square()).sqrt().max()
    k = k_norm_w.numel() ** 0.5 * k_norm_w.float().abs().max() * gain
    v_block = hidden**0.5 * (w_v * block_norm_w.float()).norm(dim=1).max()
    v_ctx = hidden**0.5 * (w_v * ctx_norm_w.float()).norm(dim=1).max()
    return float(k), float(v_block), float(v_ctx)


def gqa_mlp_quant_config(config) -> QuantizationConfig | None:
    """The layers' MLPs' own quantization under ``ATOM_DSPARK_GQA_FP8_MLP``:
    128x128 block FP8 (`per_block_fp8`, the target's dense format), re-quantized
    at load from the BF16 checkpoint. None keeps them on the draft's config."""
    if not envs.ATOM_DSPARK_GQA_FP8_MLP:
        return None
    return QuantizationConfig(
        config, online_quant_config={"global_quant_config": "per_block_fp8"}
    )


class KimiK3DSparkGQAAttention(nn.Module):
    """One DSpark GQA draft layer's attention, with a second entry for context rows.

    `forward` is the block pass over the noise stream. `write_context_kv` is the
    target-derived half: it runs the same k/v projections over the projected aux
    context and scatters the result into this layer's rows of the draft's own KV
    pool, so the block pass then attends context and noise in one call.
    """

    # Whether this layer's k, and its v on the block pass and on the context
    # write, provably stay inside an fp8 pool's range (`bound_fp8_writes`), so
    # `_write_kv` need not saturate them. False saturates.
    k_fits_fp8: bool = False
    v_fits_fp8_block: bool = False
    v_fits_fp8_ctx: bool = False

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
        self._write_kv(
            k,
            v,
            attn_metadata.slot_mapping[:n],
            k_cache,
            v_cache,
            self.v_fits_fp8_block,
        )
        o = self._attend_non_causal(q, attn_metadata, k_cache, v_cache)
        return linear_out(self.o_proj(o))

    def _write_kv(self, k, v, slot_mapping, k_cache, v_cache, v_fits_fp8=False) -> None:
        """Scatter K/V into this layer's rows of the pool: the block's own rows
        on the block pass, the context rows on `write_context_kv`. In the
        pool's order, which its views' rank says: FLASH 4-D, SHUFFLE 5-D.
        ``v_fits_fp8``: this write's v provably stays inside an fp8 pool's
        range (`v_fits_fp8_block` / `v_fits_fp8_ctx`).
        """
        if k_cache.dtype.itemsize == 1:
            # The pool's scale is 1.0 (`kv_pool_spec`), and a plain cast turns
            # an out-of-range value into NaN, which a context row -- written
            # once -- would carry for the request's life. Saturate, as the read
            # does for q, unless the weights prove it a no-op.
            fmax = torch.finfo(k_cache.dtype).max
            if not self.k_fits_fp8:
                k = k.clamp(-fmax, fmax)
            if not v_fits_fp8:
                v = v.clamp(-fmax, fmax)
        args = (
            k.view(-1, self.num_kv_heads, self.head_dim),
            v.view(-1, self.num_kv_heads, self.head_dim),
            k_cache,
            v_cache,
            slot_mapping,
            "fp8" if k_cache.dtype.itemsize == 1 else "auto",
            self.kv.k_scale,
            self.kv.v_scale,
        )
        if k_cache.dim() == 5:
            # `ShuffleLayout.kv_views`: K [n, h, D/x, E, x], V [n, h, E/x, D, x]
            aiter.reshape_and_cache(*args, asm_layout=True)
        else:
            aiter.reshape_and_cache_flash(*args)

    def _attend_non_causal(self, q, attn_metadata, k_cache, v_cache):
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
        k = self._rope_k(positions, k)
        self._write_kv(
            k, v, slot_mapping, self.kv.k_cache, self.kv.v_cache, self.v_fits_fp8_ctx
        )

    def bound_fp8_writes(
        self, block_norm_w: torch.Tensor, ctx_norm_w: torch.Tensor, fp8_max: float
    ) -> tuple[float, float, float]:
        """Set which of this layer's fp8 pool writes need no saturation: those
        whose bound (`kv_magnitude_bounds`, with `_FP8_BOUND_SLACK`) stays
        below ``fp8_max``. Returns the bounds."""
        rope = self.rotary_emb
        bounds = kv_magnitude_bounds(
            self.qkv_proj.weight[self.q_size + self.kv_size :],
            self.k_norm.weight,
            block_norm_w,
            ctx_norm_w,
            rope.cos_cache,
            rope.sin_cache,
        )
        self.k_fits_fp8, self.v_fits_fp8_block, self.v_fits_fp8_ctx = (
            b * _FP8_BOUND_SLACK < fp8_max for b in bounds
        )
        return bounds

    def _rope_k(self, positions: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """RoPE of the context keys alone, with no query.

        aiter's Triton RoPE (``AITER_ROPE_TRITON_BACKEND=1``, which the K3
        recipe sets) views a lone tensor as ``[tokens, heads, dim]`` and then
        hands it to its ``[s, b, h, d]`` kernel, which refuses it ("expected
        4, got 3"). That kernel takes ``[N, 1, heads, dim]`` with positions
        ``[N, 1]`` and the cos / sin caches as built, ``[positions, 1, 1,
        dim / 2]``, so on that backend the keys go to it directly, in place,
        with ``forward_triton``'s cache dtype and rotate style. Every other
        backend takes the call as before."""
        rope = self.rotary_emb
        if not getattr(aiter_rope, "AITER_ROPE_TRITON_BACKEND", False):
            return rope(positions, k)
        k = k.contiguous()
        rope.cos_cache = rope.cos_cache.to(k.device, dtype=k.dtype)
        rope.sin_cache = rope.sin_cache.to(k.device, dtype=k.dtype)
        _triton_rope_sbhd()(
            k.view(-1, 1, self.num_kv_heads, self.head_dim),
            rope.cos_cache,
            rope.sin_cache,
            positions.view(-1, 1),
            0 if rope.is_neox_style else 1,
            reuse_freqs_front_part=True,
            nope_first=False,
        )
        return k


class KimiK3DSparkGQADecoderLayer(DSparkGQADecoderLayer):
    def __init__(
        self,
        config,
        layer_num: int,
        quant_config=None,
        prefix: str = "",
        mlp_quant_config=None,
    ):
        super().__init__()
        self.self_attn = KimiK3DSparkGQAAttention(
            config,
            layer_num,
            quant_config,
            prefix=f"{prefix}.self_attn",
        )
        # SpecForge builds this draft on a plain Qwen3 config; its MLP is Qwen3's.
        self.mlp = Qwen3MLP(
            config.hidden_size,
            config.intermediate_size,
            config.hidden_act,
            quant_config=quant_config if mlp_quant_config is None else mlp_quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )


def gqa_pool_shuffled(atom_config) -> bool:
    """Whether the draft's own pool is SHUFFLE rather than FLASH.

    `ATOM_DSPARK_GQA_SHUFFLED_KV`: "auto" is SHUFFLE on gfx1250 at DCP 1. There
    the FLASH read takes Triton, and a read long enough to split goes to a
    Gluon reduce whose TDM block needs a power-of-two head count, which the
    folded block (448 query rows at 16 KV heads) is not. Elsewhere FLASH, as
    the draft was validated. Any other value is a flag.
    """
    raw = envs.ATOM_DSPARK_GQA_SHUFFLED_KV
    if raw == "auto":
        dcp = atom_config.decode_context_parallel_size
        return dcp == 1 and get_gfx() == "gfx1250"
    return bool(raw) and raw not in ("0", "false", "no", "off")


def _check_rope_covers(max_model_len: int, rope_rows: int) -> None:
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


class KimiK3DSparkGQA(DSparkDraftModel):
    """The Kimi-K3 DSpark GQA draft (the RadixArk SpecForge DFlash checkpoint).

    Registered as ``K3DSparkGQAModel``, which `SpeculativeConfig.hf_config_override`
    renames the checkpoint's generic ``DSparkDraftModel`` to.
    """

    block_attention_is_mla = False
    # FLASH; `__init__` gives the instance the configured order.
    kv_pool_spec = DraftKvPoolSpec()
    # The base `_sample_block` hands the binding to the head's `sample_block`,
    # so `DSparkProposer` may arm lossless speculative sampling here.
    supports_lossless_draft = True
    # Verify a sampled block as one (Sun et al. 2024), as the Kimi-K3 MLA draft
    # does (#4046): the same output law, never fewer accepted drafts in
    # expectation. Nothing in the rule depends on the draft's backbone.
    lossless_block_verify = True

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

    # confidence_head predicts a per-position accept probability and is used at
    # training time (and by SGLang for adaptive block length); ATOM runs a fixed
    # block, so it is never read. embed_tokens / lm_head are the target's.
    skip_weight_prefixes: ClassVar[list[str]] = [
        "confidence_head.",
        "embed_tokens.",
        "lm_head.",
    ]

    def __init__(self, atom_config, layer_offset: int = 0):
        super().__init__()
        config = atom_config.hf_config
        # BF16 only: `--online_quant_config` would otherwise re-quantize every
        # draft linear its exclude list misses.
        quant_config = draft_quant_config(config, draft="Kimi-K3 DSpark GQA")
        mlp_quant_config = gqa_mlp_quant_config(config)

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
                KimiK3DSparkGQADecoderLayer(
                    config,
                    layer_offset + i,
                    quant_config,
                    prefix=f"layers.{i}",
                    mlp_quant_config=mlp_quant_config,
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
        _check_rope_covers(int(atom_config.max_model_len), self._rope_max_row + 1)
        self.init_block_fields(config)

        # Bound by `share_with_target`.
        self.embed_tokens = None
        self.lm_head = None

        # `prepare_paged_block`'s per-request allocation.
        self._alloc_cap = AllocationCap(
            int(atom_config.max_num_seqs), torch.get_default_device()
        )

        # The pool's order, on the instance: `draft_kv_builder` and the
        # proposer read the spec off the built draft.
        self.kv_pool_spec = DraftKvPoolSpec(shuffled=gqa_pool_shuffled(atom_config))
        # An fp8 pool's range, which `process_weights_after_loading` bounds
        # each layer's K / V writes against; None for a 16-bit pool.
        kv_dtype = draft_kv_dtype(atom_config)
        self._pool_fp8_max = (
            float(torch.finfo(kv_dtype).max) if kv_dtype.itemsize == 1 else None
        )

        # One block read for every layer, built before any capture, for the
        # pool `draft_kv_builder` builds from the same two calls, and the
        # per-rank KV heads the layers project.
        attn = self.layers[0].self_attn
        block_attn = DSparkGQABlockAttention(
            torch.get_default_device(),
            max_bs=int(atom_config.max_num_seqs),
            max_model_len=int(atom_config.max_model_len),
            num_kv_heads=attn.num_kv_heads,
            head_size=attn.head_dim,
            block_size=int(self.kv_pool_spec.entry_tokens(atom_config)),
            kv_dtype=draft_kv_dtype(atom_config),
            softmax_scale=attn.head_dim**-0.5,
            shuffled=self.kv_pool_spec.shuffled,
            fp8_q=envs.ATOM_DSPARK_GQA_FP8_Q,
        )
        for layer in self.layers:
            layer.self_attn.use_block_read(block_attn)

    def process_weights_after_loading(self) -> None:
        """Skip the saturation before an fp8 pool write wherever the loaded
        weights prove it a no-op (`KimiK3DSparkGQAAttention.bound_fp8_writes`).
        The loader calls this parent-first, so the layers' weights are still as
        the checkpoint stores them."""
        if self._pool_fp8_max is None:
            return
        bounds = [
            layer.self_attn.bound_fp8_writes(
                layer.input_layernorm.weight,
                self.hidden_norm.weight,
                self._pool_fp8_max,
            )
            for layer in self.layers
        ]
        logger.info(
            "DSpark GQA fp8 pool writes: |k| / |v block| / |v context| bounds %s "
            "against %.0f; saturation skipped for k %s, v block %s, v context %s",
            [tuple(round(b, 1) for b in layer) for layer in bounds],
            self._pool_fp8_max,
            [layer.self_attn.k_fits_fp8 for layer in self.layers],
            [layer.self_attn.v_fits_fp8_block for layer in self.layers],
            [layer.self_attn.v_fits_fp8_ctx for layer in self.layers],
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

    # -- the target feature this draft was trained on ----------------------

    @classmethod
    def target_aux_capture_spec(cls, layer_ids, hidden_size, target_layers):
        """Tap the target's AGGREGATE stream, not its running prefix.

        Kimi-K3 does not carry a plain pre-norm residual stream. It carries a
        BANK of per-``attn_res_block_size`` snapshots plus a RUNNING PREFIX,
        recombined at each attn-residual site by a softmax mixture over the
        bank plus the prefix (`AttnRes`). ATOM's generic aux tap reconstructs
        the prefix alone (`KimiDecoderLayer.aux_hidden_state`) and discards the
        bank.

        This checkpoint was trained on the mixture the NEXT target layer forms,
        so that is the feature it has to see; the target layer reconstructs it
        (`KimiDecoderLayer.aggregate_hidden_state`). It is a per-draft
        contract: the MLA draft (`KimiK3DSpark`) wants the raw prefix, and gets
        it by not implementing this method.

        A classmethod, because under PP the stages that hold no draft build the
        same contract from the class (`draft_aux_capture_spec`): each arms only
        the taps it runs, and the rest reach the draft through the relay. The
        mixture reads the NEXT layer's attn-residual weights, so a tapped layer
        and its successor have to run on one stage.
        """
        # lid -> the layer that scores lid's aggregate. Keyed by the layer's OWN
        # `layer_idx`, which is what the extract can read back off the module it
        # is handed: a module int attribute, which Dynamo constant-folds inside
        # the target's traced region, where an `id()`-keyed lookup would
        # graph-break.
        taps: dict[int, nn.Module] = {}
        for lid in layer_ids:
            if lid == -1:
                continue  # the embedding tap: no mixture below the first layer
            # Anything else that cannot form the aggregate would leave this tap
            # on the prefix, a feature the checkpoint was not trained on.
            if not 0 <= lid < len(target_layers) - 1:
                raise ValueError(
                    f"DSpark GQA aggregate tap on target layer {lid}: needs a "
                    f"successor layer in a {len(target_layers)}-layer stack"
                )
            if not tap_is_resident(target_layers, lid):
                # Another PP stage runs this layer: it forms the aggregate
                # through this same method and relays it here.
                continue
            if not tap_is_resident(target_layers, lid + 1):
                raise NotImplementedError(
                    f"DSpark GQA aggregate tap on target layer {lid}: its scoring "
                    f"layer {lid + 1} runs on another PP stage. Split the stages "
                    "so that every tapped layer and the one after it share a stage."
                )
            # The checkpoint arch is generic (see `hf_config_override`), so the
            # target is checked here, where its layers are known.
            if not hasattr(target_layers[lid], "check_aggregate_source"):
                raise ValueError(
                    "The Kimi-K3 DSpark GQA draft serves a Kimi-K3 target only; "
                    f"target layer {lid} is {type(target_layers[lid]).__name__}"
                )
            if target_layers[lid].layer_idx != lid:
                raise ValueError(
                    f"DSpark GQA aggregate tap on target layer {lid}: the stack's "
                    f"layer {lid} has layer_idx {target_layers[lid].layer_idx}"
                )
            target_layers[lid].check_aggregate_source(target_layers[lid + 1])
            taps[lid] = target_layers[lid + 1]

        if taps:
            logger.info(
                "DSpark GQA aggregate tap armed on target layers %s", sorted(taps)
            )

        def extract(output, block):
            # The base hook copies the mix in place into the same fixed capture
            # buffer the prefix would have filled, so cudagraph capture is
            # unaffected.
            return block.aggregate_hidden_state(output, taps[block.layer_idx])

        return AuxCaptureSpec(layer_ids, hidden_size, extract)

    def write_context_kv(
        self, taps, positions, slot_mapping=None, pcp_num_tokens=None
    ) -> None:
        # Verify rows reach `mtp_k` past the request's last token, so past the
        # rope cache near `max_model_len` (`_check_rope_covers`). Out of place:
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
        # anyway (`_check_rope_covers`).
        return positions.clamp(max=self._rope_max_row)
