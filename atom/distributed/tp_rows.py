# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""TP row sharding shared by residual and model-tail paths."""

import torch
from aiter.dist.parallel_state import get_tp_group
from torch import nn


def _pad_rows(x: torch.Tensor, missing: int) -> torch.Tensor:
    """`x` with `missing` zero rows appended on dim 0, for any rank."""
    if not missing:
        return x
    return nn.functional.pad(x, (0, 0) * (x.dim() - 1) + (0, missing))


class TpRowShard:
    """Shard rows across TP ranks, gather rows, or scatter partial sums.

    Pad to a multiple of the TP size and drop padded rows on gather.
    Per-token work runs locally; consumers needing every row gather first.
    """

    def __init__(self, num_tokens: int, tp_size: int, tp_rank: int) -> None:
        self.num_tokens = num_tokens
        self.chunk = -(-num_tokens // tp_size)
        self.pad = self.chunk * tp_size - num_tokens
        self.start = tp_rank * self.chunk
        self.group = get_tp_group()

    def shard(self, x: torch.Tensor) -> torch.Tensor:
        """Replicated `[T, ...]` -> this rank's rows (a view unless padded).

        Only the local rows are padded, never the whole replicated tensor."""
        rows = x[self.start : self.start + self.chunk]
        return _pad_rows(rows, self.chunk - rows.shape[0])

    def own(self, x: torch.Tensor) -> torch.Tensor:
        """`[T, ...]` -> a view of this rank's real rows (fewer than `chunk`
        on the last rank of a padded step)."""
        return x[self.start : self.start + self.chunk]

    def place(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's rows (padded or real only) -> a `[T, ...]` tensor
        holding the real ones at their offset; its other rows are left unset."""
        assert x.shape[0] <= self.chunk, f"{x.shape[0]} rows, chunk {self.chunk}"
        out = x.new_empty((self.num_tokens, *x.shape[1:]))
        own = self.own(out)
        own.copy_(x[: own.shape[0]])
        return out

    def gather(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's rows (padded or real only) -> all `[T, ...]` rows."""
        assert x.shape[0] <= self.chunk, f"{x.shape[0]} rows, chunk {self.chunk}"
        x = _pad_rows(x.contiguous(), self.chunk - x.shape[0])
        out = self.group.all_gather(x, use_custom=False, dim=0)
        return out[: self.num_tokens] if self.pad else out

    def scatter(self, x: torch.Tensor) -> torch.Tensor:
        """Per-rank partial sums over all `[T, ...]` rows -> summed local rows."""
        return self.group.reduce_scatter_tensor(
            _pad_rows(x.contiguous(), self.pad), use_custom=False, dim=0
        )
