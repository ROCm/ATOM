# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A serial MTP draft that samples (ATOM_SPEC_LOSSLESS_SAMPLING).

`SampledMTPDraft` gives a draft model that `EagleProposer` runs what
`DSparkLossless` asks of a sampled draft. Draft step ``k`` samples its token
from ``softmax(logits_k / T)`` within the request's top-k / top-p and stores
that q, by the op the DSpark blocks sample with (`dspark_markov_sample`). The
previous draft is already an input of an MTP step's forward, so its logits
need no Markov bias: the op's tables are zeros, and ``logits + 0 @ 0`` is
``logits`` to the bit.
"""

from types import SimpleNamespace
from typing import TYPE_CHECKING, ClassVar

import torch

if TYPE_CHECKING:
    from atom.models.dspark_draft import DraftSampling

#: Columns of the zero tables, the fewest `tests/gpu/test_dspark_markov_sample.py`
#: runs the op at.
_ZERO_TABLE_RANK = 64


class SampledMTPDraft:
    """Mixin of a draft model with ``config.vocab_size`` and
    ``compute_logits(hidden_states)``, the logits ``compute_draft_ids`` takes
    the argmax of. It holds no tensor until `build_zero_tables`, which only
    an arming drafter calls."""

    supports_lossless_draft: ClassVar[bool] = True
    #: Each draft is accepted on its own ratio (`DSparkDraftModel`).
    lossless_block_verify: ClassVar[bool] = False
    #: Bound by `DSparkLossless.bind_target`.
    draft_sampling: "DraftSampling | None" = None
    #: The op's two Markov tables (one zero tensor) and previous ids.
    markov_head: SimpleNamespace | None = None
    _previous_ids: torch.Tensor | None = None

    @property
    def vocab_size(self) -> int:
        return int(self.config.vocab_size)

    def build_zero_tables(self, max_num_seqs: int, device) -> None:
        # Plain attributes, no parameters: no checkpoint holds them.
        table = torch.zeros(
            self.vocab_size, _ZERO_TABLE_RANK, dtype=torch.bfloat16, device=device
        )
        weight = SimpleNamespace(weight=table)
        self.markov_head = SimpleNamespace(markov_w1=weight, markov_w2=weight)
        self._previous_ids = torch.zeros(max_num_seqs, dtype=torch.int32, device=device)

    def drop_zero_tables(self) -> None:
        self.markov_head = self._previous_ids = None

    def lossless_sample_shard(self) -> None:
        """None: every TP rank samples the gathered logits."""

    def sample_draft_ids(
        self, hidden_states: torch.Tensor, position: int, *, out: torch.Tensor
    ) -> torch.Tensor:
        """Draft ``position``'s id of every row into ``out`` [B], its q into
        the row's own q rows. A row without any (greedy, padding, mid-prompt)
        takes the argmax, the lowest id of a tie, as ``compute_draft_ids``."""
        logits = self.compute_logits(hidden_states)
        self._sample(logits.reshape(out.shape[0], -1), position, out)
        return out

    def warmup_sampler(self, num_rows: int, dtype: torch.dtype) -> None:
        """Build the op's kernels for a batch of ``num_rows``. The caller has
        cleared the q row bases, so no q is written."""
        device = self._previous_ids.device
        logits = torch.zeros(num_rows, self.vocab_size, dtype=dtype, device=device)
        self._sample(logits, 0, torch.empty(num_rows, dtype=torch.int32, device=device))

    def _sample(self, logits: torch.Tensor, position: int, out: torch.Tensor) -> None:
        # Imported here: the op needs FlyDSL, which an unarmed host may lack.
        from atom.model_ops.spec_sampling.draft.dspark_markov_sample import (
            sample_position,
        )

        sampling, head = self.draft_sampling, self.markov_head
        sample_position(
            logits,
            self._previous_ids[: out.shape[0]],
            head.markov_w1.weight,
            head.markov_w2.weight,
            out,
            sampling,
            position,
            position * sampling.position_stride,
        )
