# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DeepSeek-V4.1 DSpark on the ATOM plugin, SGLang 0.5.23: a greedy draft
(``SGLANG_DSPARK_USE_GREEDY_DRAFT=1``) folded into the draft CUDA graph runs
ATOM's sharded fused Markov argmax instead of SGLang's Markov chain.

SGLang's folded draft tail calls ``DsparkDraftSampler._markov_block`` from
``__call__`` (unless a megakernel sampler is attached). Native ATOM drafts
the same greedy block off each rank's vocab shard
(``DeepseekV41DSpark._head_and_sample_sharded``): one fused bias-GEMV +
argmax per position (``dspark_markov_argmax_tp``) whose ranks exchange only
``(max, id)``, no step logits and no ``[B*T, V]`` gather.

The patch is installed by this plugin's V4.1 draft wrapper
(``attach_shared_modules``), the model of the process's only
``DsparkDraftSampler``: it offers ``atom_v41_greedy_draft_block``, samples
from the anchor and has no confidence head. For a greedy draft the patched
``_markov_block`` calls that hook, broadcasts the ``[B, gamma]`` block once
over SGLang's TP-sync site, and writes ``sampler.out``. SGLang's own
``__call__`` then fills ``verify_ids``. A sampled draft and a hook that
declines (`atom_v41_greedy_draft_block` returns None) run the original
``_markov_block``. A megakernel step never calls ``_markov_block``.

Shape guard: the sampler attributes this reads and the source shape of
``_markov_block`` / ``draft_markov_block``; where they differ, the original
stays and one line logs why. The plugin runs on SGLang 0.5.23 only
(`sglang_version_guard` refuses any other at launch, before this installs).
"""

from __future__ import annotations

import logging
from functools import wraps

import torch

from atom.plugin.sglang.patches.sglang_version_guard import (
    missing_source_needles,
    sglang_version,
)

logger = logging.getLogger("atom")

_SAMPLER_ATTRS = (
    "model",
    "gamma",
    "query_token_num",
    "sample_from_anchor",
    "greedy_draft",
    "out",
    "confidence_out",
    "_tp_sync",
)


# What the replaced ``_markov_block`` does, so the fused block stays its
# equivalent: ``draft_markov_block`` lands in ``self.out``; a greedy chain
# syncs ids over the DSpark draft TP-sync site and keeps no step logits.
_MARKOV_NEEDLES = (
    "draft_markov_block(",
    "greedy_draft=self.greedy_draft",
    "self.out[: draft_tokens.numel()].copy_(",
)
_BLOCK_NEEDLES = (
    "tp_sync.sync(SpecTpSyncSite.DSPARK_DRAFT",
    "if greedy_draft:",
    "return torch.stack(draft_tokens, dim=1), None",
)


def _upstream_shape_error(sampler_cls, block_fn=None) -> str | None:
    if "_markov_block" not in vars(sampler_cls) and not hasattr(
        sampler_cls, "_markov_block"
    ):
        return "DsparkDraftSampler defines no _markov_block"
    missing = missing_source_needles(
        sampler_cls.__init__, [f"self.{name} =" for name in _SAMPLER_ATTRS]
    )
    if missing is None:
        return "DsparkDraftSampler.__init__ has no source"
    if missing:
        return f"DsparkDraftSampler no longer sets {missing}"
    missing = missing_source_needles(sampler_cls._markov_block, _MARKOV_NEEDLES)
    if missing is None:
        return "DsparkDraftSampler._markov_block has no source"
    if missing:
        return f"DsparkDraftSampler._markov_block no longer reads {missing}"
    if block_fn is None:
        from sglang.srt.speculative.dspark_components import dspark_draft

        block_fn = getattr(dspark_draft, "draft_markov_block", None)
        if block_fn is None:
            return "dspark_draft.draft_markov_block is missing"
    missing = missing_source_needles(block_fn, _BLOCK_NEEDLES)
    if missing is None:
        return "draft_markov_block has no source"
    if missing:
        return f"draft_markov_block no longer reads {missing}"
    return None


def fused_greedy_markov(
    sampler, model_hidden, sample_hidden, anchor, bs: int
) -> torch.Tensor | None:
    """Run the greedy block through the model's ATOM hook into ``sampler.out``.

    Returns the ``[B, gamma]`` token block, or ``None`` when the hook does not
    apply. ``sample_hidden`` is unused: the ATOM hook reads ``model_hidden``.
    """
    del sample_hidden
    if not sampler.greedy_draft:
        return None
    from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

    tokens = sampler.model.atom_v41_greedy_draft_block(
        model_hidden, anchor, sampler.gamma
    )
    if tokens is None:
        return None
    tokens = sampler._tp_sync.sync(SpecTpSyncSite.DSPARK_DRAFT, tokens)
    sampler.out[: tokens.numel()].copy_(tokens.reshape(-1))
    return tokens


def install_dspark_fused_greedy_draft_patch() -> bool:
    """Install the fused greedy ``_markov_block`` (idempotent)."""
    from sglang.srt.speculative.dspark_components import dspark_draft_sampler

    cls = dspark_draft_sampler.DsparkDraftSampler
    if getattr(cls, "_atom_v41_fused_greedy", False):
        return True
    reason = _upstream_shape_error(cls)
    if reason is not None:
        logger.warning(
            "ATOM DeepSeek-V4.1 DSpark: fused greedy draft tail not installed "
            "(%s); a greedy draft runs SGLang's Markov chain",
            reason,
        )
        return False
    original = cls._markov_block

    @wraps(original)
    def _markov_block(self, model_hidden, sample_hidden, anchor, bs: int):
        # A confidence head keeps SGLang's chain (it needs step features).
        # A megakernel step never reaches ``_markov_block``.
        if self.confidence_out is None:
            tokens = fused_greedy_markov(self, model_hidden, sample_hidden, anchor, bs)
            if tokens is not None:
                return tokens, None
        return original(self, model_hidden, sample_hidden, anchor, bs)

    cls._markov_block = _markov_block
    cls._atom_v41_fused_greedy = True
    logger.info(
        "ATOM DeepSeek-V4.1 DSpark: a graph-folded greedy draft runs ATOM's "
        "sharded fused Markov argmax (DsparkDraftSampler._markov_block; "
        "sglang %s)",
        sglang_version(),
    )
    return True
