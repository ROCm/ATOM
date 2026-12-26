# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The official Qwen3 DSpark draft: the shared GQA DSpark backbone
(`dspark_gqa`) plus the checkpoint's confidence head."""

import torch

from atom.models.dspark_draft import DSparkConfidenceHead
from atom.models.dspark_gqa import DSparkGQADraft


def _confidence_field(config, name: str) -> bool:
    """A confidence-head switch of the draft config, top level or under
    ``dflash_config``; absent is on, as the official checkpoint and the
    trainer's ``DSparkModel`` default to."""
    value = getattr(config, name, None)
    if value is None:
        dflash = getattr(config, "dflash_config", None)
        if isinstance(dflash, dict):
            value = dflash.get(name)
    return True if value is None else bool(value)


class Qwen3DSpark(DSparkGQADraft):
    """Official Qwen3 DSpark checkpoint, including inference confidence."""

    draft_name = "Qwen3 DSpark GQA"
    supports_draft_weight_update = True

    def normalize_draft_weight_name(self, name: str) -> str:
        """The trainer's name for a tensor, as the loader's ``weights_mapper``
        would rename it (one declaration for the load and the live sync)."""
        return self.weights_mapper._map_name(name) or name

    def __init__(self, atom_config, layer_offset: int = 0):
        super().__init__(atom_config, layer_offset)
        config = self.config
        # Built as the checkpoint was trained (`atomrl.models.dspark.DSparkModel`
        # `enable_confidence_head` / `confidence_head_with_markov`), so a draft
        # trained without the head, or with a hidden-only head, loads strictly
        # instead of keeping a randomly initialized one or failing on its shape.
        self.confidence_uses_markov = (
            _confidence_field(config, "confidence_head_with_markov")
            and self.markov_head.rank > 0
        )
        self.confidence_head = (
            DSparkConfidenceHead(
                self.hidden_size,
                self.markov_head.rank if self.confidence_uses_markov else 0,
                bias=True,
            )
            if _confidence_field(config, "enable_confidence_head")
            else None
        )
        # Only a confidence-scheduled verify reads the confidence (the proposer
        # drops it otherwise), so without the schedule the block skips it.
        self.emit_confidence = self.confidence_head is not None and bool(
            atom_config.dspark.confidence_schedule
        )

    def head_and_sample(
        self,
        hidden: torch.Tensor,
        anchor_ids: torch.Tensor,
        num_draft: int,
        *,
        greedy: bool = False,
    ):
        bs = anchor_ids.shape[0]
        base_logits = self.lm_head(hidden).view(bs, num_draft, -1)
        draft_ids = self._sample_block(base_logits, anchor_ids, greedy)
        if not self.emit_confidence:
            return draft_ids, None
        block_hidden = hidden.view(bs, num_draft, -1)
        if self.confidence_uses_markov:
            predecessor_ids = torch.cat(
                (anchor_ids.view(bs, 1), draft_ids[:, :-1]), dim=1
            )
            markov_embeds = self.markov_head.markov_w1(predecessor_ids)
        else:
            markov_embeds = block_hidden.new_empty(bs, num_draft, 0)
        return draft_ids, self.confidence_head(block_hidden, markov_embeds)


__all__ = ["Qwen3DSpark"]
