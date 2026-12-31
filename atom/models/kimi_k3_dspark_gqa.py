# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors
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
which the causal mask admits over every key (see `_attend_block`). The
read widens block ids to int64 before the page stride, which an entry this
wide needs.

`KimiK3DSparkGQASWA` is the released Kimi-K3.1 draft
(`Inferact/Kimi-K3.1-Pro-DSpark`, a speculators checkpoint): the same weights
layout on 5 layers of 96 q / 16 kv heads, but every layer is a CAUSAL
2048-key sliding window -- block row i sees the context's keys within the
window and block rows up to i -- with a plain theta-10000 rope, and it was
trained on the target's running prefix, as the MLA draft is. Its K/V lives in
a per-request window ring in the target's KDA state slot
(`dspark_window_ring`), not in this paged pool, and each block row reads
its window from the ring as its own `unified_attention` sequence, q in bf16.

The draft stays out of the DCP group: it is plain TP and needs no LSE merge.
It still rides the target's block ids, and under DCP one id addresses
`block_size * dcp` global positions, so its pool is entry-granular
(`blocks_per_entry = dcp`, read through `MhaKvPool.fa_views`) and every slot
and block table addressing it is in that unit.

An fp8 pool takes one per-tensor scale: `reshape_and_cache_flash` and
`unified_attention` both load a single scalar per launch. The checkpoint ships
no KV scales, so `kv_pool_spec` declares the unit scale, every layer binds one
shared 1.0, and the pool declares no per-token scale planes.
"""

import logging
from typing import ClassVar

import torch
from torch import nn

from atom.config import get_current_atom_config
from atom.model_ops.attentions.dspark_block_attn import DSparkGQAWindowBlockAttention
from atom.models.dspark_gqa import (
    DSparkGQAAttention,
    DSparkGQADraft,
    DSparkGQALayer,
    check_rope_covers,
)
from atom.spec_decode.drafter import AuxCaptureSpec
from atom.spec_decode.dspark_window_ring import dspark_window_ring

logger = logging.getLogger("atom")


def successor_aux_extract(target_layers, layer_ids, *, draft_name: str):
    """Build Kimi's aggregate extractor from each tapped layer's successor."""
    # layer_id -> the layer that scores layer_id's aggregate. Keyed by the
    # layer's OWN `layer_idx`, which is what the extract can read back off the
    # module it is handed: a module int attribute, which Dynamo constant-folds
    # inside the target's traced region, where an `id()`-keyed lookup would
    # graph-break.
    successors: dict[int, nn.Module] = {}
    for layer_id in layer_ids:
        if layer_id == -1:
            continue  # the embedding tap: no mixture below the first layer
        # Anything else that cannot form the aggregate would leave this tap on
        # the prefix, a feature the checkpoint was not trained on.
        if not 0 <= layer_id < len(target_layers) - 1:
            raise ValueError(
                f"{draft_name} aggregate tap on target layer {layer_id}: needs "
                f"a successor layer in a {len(target_layers)}-layer stack"
            )
        layer = target_layers[layer_id]
        # The checkpoint arch is generic (see `hf_config_override`), so the
        # target is checked here, where its layers are known.
        if not hasattr(layer, "check_aggregate_source"):
            raise ValueError(
                f"The {draft_name} draft serves a Kimi-K3 target only; "
                f"target layer {layer_id} is {type(layer).__name__}"
            )
        if layer.layer_idx != layer_id:
            raise ValueError(
                f"{draft_name} aggregate tap on target layer {layer_id}: the "
                f"stack's layer {layer_id} has layer_idx {layer.layer_idx}"
            )
        successor = target_layers[layer_id + 1]
        layer.check_aggregate_source(successor)
        successors[layer_id] = successor

    def extract(output, block):
        # The base hook copies the mix in place into the same fixed capture
        # buffer the prefix would have filled, so cudagraph capture is
        # unaffected.
        return block.aggregate_hidden_state(output, successors[block.layer_idx])

    return extract


# The GQA backbone is shared with the Qwen3 DSpark draft (`dspark_gqa`); these
# names are the Kimi drafts' own, and what the tests reach it by.
KimiK3DSparkGQAAttention = DSparkGQAAttention
KimiK3DSparkGQADecoderLayer = DSparkGQALayer
_check_rope_covers = check_rope_covers


class KimiK3DSparkGQA(DSparkGQADraft):
    """The Kimi-K3 DSpark GQA draft (the RadixArk SpecForge DFlash checkpoint).

    Registered as ``K3DSparkGQAModel``, which `SpeculativeConfig.hf_config_override`
    renames the checkpoint's generic ``DSparkDraftModel`` to.
    """

    # The window ring this draft's KV lives in, or None for the paged pool;
    # only the sliding-window draft sets one (`dspark_window_ring`).
    window_ring = None
    draft_name = "Kimi-K3 DSpark GQA"

    # confidence_head predicts a per-position accept probability and is used at
    # training time (and by SGLang for adaptive block length); ATOM runs a fixed
    # block, so it is never read. embed_tokens / lm_head are the target's.
    skip_weight_prefixes: ClassVar[list[str]] = [
        "confidence_head.",
        "embed_tokens.",
        "lm_head.",
    ]

    # -- the target feature this draft was trained on ----------------------

    def target_aux_capture_spec(self, layer_ids, hidden_size, target_layers):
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
        """
        extract = successor_aux_extract(
            target_layers, layer_ids, draft_name="Kimi-K3 DSpark GQA"
        )
        tapped = sorted(layer_id for layer_id in layer_ids if layer_id != -1)
        if tapped:
            logger.info("DSpark GQA aggregate tap armed on target layers %s", tapped)

        return AuxCaptureSpec(layer_ids, hidden_size, extract)


class KimiK3DSparkGQASWAAttention(KimiK3DSparkGQAAttention):
    """A causal sliding-window layer: each block row attends the last
    ``sliding_window`` keys up to itself, read from the window ring
    (`DSparkGQAWindowBlockAttention`)."""

    def _attend_block(self, q, attn_metadata, k_cache, v_cache):
        o = self.block_attn(
            q.view(-1, self.num_heads, self.head_dim),
            k_cache,
            v_cache,
            self.kv.k_scale,
            self.kv.v_scale,
        )
        return o.reshape(-1, self.num_heads * self.head_dim)


class KimiK3DSparkGQASWADecoderLayer(KimiK3DSparkGQADecoderLayer):
    attention_cls = KimiK3DSparkGQASWAAttention


class KimiK3DSparkGQASWA(KimiK3DSparkGQA):
    """The released Kimi-K3.1 DSpark draft (`Inferact/Kimi-K3.1-Pro-DSpark`).

    Registered as ``K3DSparkGQASWAModel``, which `atom.config` names the
    speculators checkpoint after flattening its config. Same weights and pool
    as the RadixArk draft; the block read is causal over a window of
    ``config.sliding_window`` keys, and the feature is the target's running
    prefix.
    """

    decoder_layer_cls = KimiK3DSparkGQASWADecoderLayer
    # Trained on vLLM's default Kimi-K3 aux capture (`prefix_only`), the
    # running prefix the generic tap reconstructs, not on the aggregate the
    # RadixArk checkpoint reads.
    target_aux_capture_spec = None

    def _build_block_attn(self, atom_config, attn):
        # The proposer builds this draft from a copy of the engine config whose
        # hf_config is the draft's own (`_build_draft_model`); the ring is the
        # target's (`dspark_window_ring` asks for a Kimi target), so it is
        # sized from the engine's config, as the target's builder sizes it.
        ring = self.window_ring = dspark_window_ring(get_current_atom_config())
        window = int(self.config.sliding_window)
        built = (len(self.layers), attn.num_kv_heads, attn.head_dim, window)
        wanted = (
            None
            if ring is None
            else (ring.layers, ring.kv_heads, ring.head_dim, ring.window)
        )
        if built != wanted:
            raise ValueError(
                f"the DSpark window ring was sized for (layers, kv heads, head "
                f"dim, window) {wanted}, but the draft built {built}"
            )
        return DSparkGQAWindowBlockAttention(
            torch.get_default_device(),
            max_bs=int(atom_config.max_num_seqs),
            num_kv_heads=attn.num_kv_heads,
            block_rows=int(atom_config.speculative_config.num_speculative_tokens),
            head_size=attn.head_dim,
            page_tokens=ring.page_tokens,
            kv_dtype=ring.kv_dtype,
            softmax_scale=attn.head_dim**-0.5,
            window=window,
        )

    def prepare_ring_block(
        self,
        row_slots,  # [running_bs] each request's state slot, -1 for none
        anchors,  # [running_bs] each request's last context position
        block_positions,  # [running_bs, T]
        slots,  # [running_bs, T] out: the block rows' ring slots
        scheduled_bs: int,
        tags,  # [state slots, R] int32
        tag_store,  # tags' flat storage, one dump element past them
    ) -> None:
        """The block over the window ring: its rows' write slots, their tags
        cleared (a block row is not a context row), and every row's window cut
        to what its request's ring holds (`DSparkGQAWindowBlockAttention.prepare_ring`).
        """
        self._block_attn.prepare_ring(
            row_slots, anchors, block_positions, slots, scheduled_bs, tags, tag_store
        )
