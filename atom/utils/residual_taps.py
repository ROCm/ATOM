# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A drafter's taps read where an all-reduce wrote them.

At decode sizes a tapped layer leaves its tap to the all-reduce that consumes
its output (`MiniMaxM3DecoderLayer.tap_via_next_ar`): that all-reduce's residual
output is the tap, and aiter copies it into the capture buffer the layer
registered. A graph writes each tensor of its forward at the address it was
recorded with, so for a recorded forward the residual output can be the tap
itself: while `keep_taps` is open, what a layer registers (`tap_sink`) takes the
tensor instead of its rows, and the recording's holder keeps it as long as the
recording (`TokenGraph.hold`).
"""

import contextlib
from collections.abc import Iterator, Sequence

import torch

_open: "KeptTaps | None" = None


class KeptTaps:
    """The taps a forward of ``rows`` rows left in tensors of its own, each
    under the capture buffer it stands for."""

    def __init__(self, rows: int):
        self.rows = rows
        self._tensors: dict[int, torch.Tensor] = {}

    def __len__(self) -> int:
        return len(self._tensors)

    def take(self, buffer: torch.Tensor, rows, value: torch.Tensor) -> bool:
        """Keep ``value`` for ``buffer[rows]``: only the whole forward's rows,
        as the buffer would hold them. False: not taken."""
        whole = isinstance(rows, slice) and rows == slice(0, self.rows)
        if not whole or value.dtype != buffer.dtype:
            return False
        if value.shape != (self.rows, *buffer.shape[1:]):
            return False
        self._tensors[buffer.data_ptr()] = value
        return True

    def of(self, buffers: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        """The forward's taps in ``buffers``' order: the tensor kept for a
        buffer, else the buffer's own rows, which the forward wrote."""
        return [self._tensors.get(b.data_ptr(), b[: self.rows]) for b in buffers]


class _TapSink:
    """A capture buffer as `register_residual_tap` takes it while the taps are
    kept: the all-reduce stores its residual output with ``sink[rows] = value``."""

    def __init__(self, kept: KeptTaps, buffer: torch.Tensor):
        self._kept, self._buffer = kept, buffer

    def __setitem__(self, rows, value: torch.Tensor) -> None:
        if not self._kept.take(self._buffer, rows, value):
            self._buffer[rows] = value


@contextlib.contextmanager
def keep_taps(rows: int) -> Iterator[KeptTaps]:
    """Around the recording of one forward of ``rows`` rows: its taps stay in
    the tensors the all-reduces write, collected in the `KeptTaps` it yields."""
    global _open
    previous, _open = _open, KeptTaps(rows)
    try:
        yield _open
    finally:
        _open = previous


def keeping_taps() -> bool:
    """Whether a `keep_taps` is open."""
    return _open is not None


def tap_sink(buffer: torch.Tensor):
    """What a tapped layer registers with the all-reduce that consumes its
    output: the capture buffer, or inside `keep_taps` its stand-in."""
    return buffer if _open is None else _TapSink(_open, buffer)
