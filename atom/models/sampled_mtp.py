# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A serial MTP draft that samples (ATOM_SPEC_LOSSLESS_SAMPLING).

`SampledMTPDraft` gives a draft model that `EagleProposer` runs what
`DSparkLossless` asks of a sampled draft. Draft step ``k`` samples its token
from ``softmax(logits_k / T)`` within the request's top-k / top-p and stores
that q, by the op the DSpark blocks sample with (`dspark_markov_sample`). The
previous draft is already an input of an MTP step's forward, so its logits
need no Markov bias: both of the op's tables are one of zeros, and ``logits + 0 @ 0`` is
``logits`` to the bit.
"""

import torch

from atom.models.dspark_draft import LosslessDraft

#: Columns of the zero table, the fewest `tests/gpu/test_dspark_markov_sample.py`
#: runs the op at.
_ZERO_TABLE_RANK = 64


class SampledMTPDraft(LosslessDraft):
    """Mixin of a draft `nn.Module` with ``config.vocab_size`` and
    ``compute_logits(hidden_states)``, the logits ``compute_draft_ids`` takes
    the argmax of. It holds no tensor until `allocate_lossless_work`, which
    only an armed drafter calls."""

    supports_lossless_draft = True

    @property
    def vocab_size(self) -> int:
        return int(self.config.vocab_size)

    def build_zero_inputs(self, max_bs: int, device) -> None:
        """What the op reads as both Markov tables and as the previous ids.
        Not persistent: no checkpoint holds them."""
        table = torch.zeros(
            self.vocab_size, _ZERO_TABLE_RANK, dtype=torch.bfloat16, device=device
        )
        ids = torch.zeros(max_bs, dtype=torch.int32, device=device)
        self.register_buffer("zero_table", table, persistent=False)
        self.register_buffer("zero_ids", ids, persistent=False)

    def lossless_draft_unsupported(self, device) -> str | None:
        """The step contract the sampled head does not serve, or None: the op
        runs a zero table on any GPU it has kernels for."""
        if getattr(self, "draft_returns_head_input", False):
            return "its draft step returns the head's input, not hidden states"
        return None

    def allocate_lossless_work(
        self, owner, max_bs, vocab_size, logits_dtype, device, shard
    ):
        """The op's work over the whole vocab (``shard`` is None), and its
        zero inputs."""
        from atom.model_ops.spec_sampling.draft.markov_sample_launch import (
            dspark_markov_sample_work,
        )

        self.build_zero_inputs(max_bs, device)
        tables = self.zero_table, self.zero_table
        return dspark_markov_sample_work(
            owner, max_bs, vocab_size, *tables, logits_dtype, device
        )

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
        device = self.zero_ids.device
        logits = torch.zeros(num_rows, self.vocab_size, dtype=dtype, device=device)
        self._sample(logits, 0, torch.empty(num_rows, dtype=torch.int32, device=device))

    def _sample(self, logits: torch.Tensor, position: int, out: torch.Tensor) -> None:
        # Imported here: the op needs FlyDSL, which an unarmed host may lack.
        from atom.model_ops.spec_sampling.draft.dspark_markov_sample import (
            sample_position,
        )

        sampling = self.draft_sampling
        sample_position(
            logits,
            self.zero_ids[: out.shape[0]],
            self.zero_table,
            self.zero_table,
            out,
            sampling,
            position,
            position * sampling.position_stride,
        )
