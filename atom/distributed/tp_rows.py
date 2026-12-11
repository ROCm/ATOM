# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""TP row sharding shared by residual and model-tail paths."""

from collections.abc import Callable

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

    def gather(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's rows -> all `[T, ...]` rows."""
        out = self.group.all_gather(x.contiguous(), use_custom=False, dim=0)
        return out[: self.num_tokens] if self.pad else out

    def scatter(self, x: torch.Tensor) -> torch.Tensor:
        """Per-rank partial sums over all `[T, ...]` rows -> summed local rows."""
        return self.group.reduce_scatter_tensor(
            _pad_rows(x.contiguous(), self.pad), use_custom=False, dim=0
        )

    def scatter_on(
        self, x: torch.Tensor, stream: torch.cuda.Stream | None
    ) -> Callable[[], torch.Tensor]:
        """`scatter(x)` queued on `stream` after the current stream's work so
        far, so it can overlap what the current stream runs next. The returned
        callable makes the current stream wait for it and returns the rows.

        The same PyNccl reduce `scatter` issues; NCCL runs one communicator's
        operations in issue order whatever their stream. Both buffers stay
        current-stream blocks: the output is allocated here and `x` is held
        until the wait. (`record_stream` would defer every free until the GPU
        catches up, growing the cache while the host runs layers ahead.)
        Without a stream or PyNccl it scatters at once on the current stream.
        It issues PyNccl directly: a subclass whose `scatter` takes another
        path gets that path only in this fallback."""
        comm = self.group.device_communicator
        nccl = None if comm is None else comm.pynccl_comm
        if stream is None or nccl is None or nccl.disabled:
            out = self.scatter(x)
            return lambda: out
        held = [_pad_rows(x.contiguous(), self.pad)]
        out = held[0].new_empty((self.chunk, *x.shape[1:]))
        stream.wait_stream(torch.cuda.current_stream())
        nccl.reduce_scatter(out, held[0], stream=stream)
        done = stream.record_event()

        def rows() -> torch.Tensor:
            torch.cuda.current_stream().wait_event(done)
            held.clear()
            return out

        return rows
