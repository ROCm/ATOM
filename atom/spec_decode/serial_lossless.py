# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`EagleProposer`'s lossless state: the sampled passes of its draft steps."""

from dataclasses import replace
from functools import partial

from atom.spec_decode.draft_graph import DraftGraph
from atom.spec_decode.dspark_lossless import DSparkLossless


class SerialDraftLossless(DSparkLossless):
    """`DSparkLossless` for a drafter that runs a pass a draft, of a
    `SampledMTPDraft`."""

    def __init__(self, drafter):
        super().__init__(drafter)
        self._model = drafter.model
        self._logits_dtype = drafter.config.torch_dtype
        self._sampled_passes: tuple[DraftGraph, ...] = ()

    def _id_head(self, i: int):
        """Draft step ``i``'s sampled head, for `EagleProposer._draft_ids`."""
        return partial(self._model.sample_draft_ids, position=i)

    def step_passes(self, greedy: DraftGraph) -> tuple[DraftGraph, ...]:
        """The passes to declare for draft steps 1+ in place of ``greedy``, the
        first the one whose buffers all stage into: ``greedy`` where it is
        declared, and a sampled one a step, as a recording bakes which q row it
        writes and its noise offset."""
        passes = (greedy,) if self.declares_greedy else ()
        self._sampled_passes = ()
        for i in range(1, self.staging.slots.rows_per_slot):
            sampled = replace(
                greedy,
                epilogue=partial(greedy.epilogue, id_head=self._id_head(i)),
                variant=f"sampled{i}",
                buffers_of=passes[0] if passes else None,
            )
            passes += (sampled,)
            self._sampled_passes += (sampled,)
        return passes

    def step_choice(self, i: int):
        """`EagleProposer._step_choice` of the staged propose, or None where it
        drafts greedily. One answer for all its steps."""
        if self.drafts_greedy:
            return None
        declared = i and self._sampled_passes
        return self._sampled_passes[i - 1] if declared else None, self._id_head(i)

    def warmup_heads(self, capture_sizes) -> None:
        """Build the sampler's kernels where no declared pass's warmup did: one
        draft a step declares none."""
        if self._sampled_passes:
            return
        for bs in sorted(capture_sizes):
            self._model.warmup_sampler(bs, self._logits_dtype)
