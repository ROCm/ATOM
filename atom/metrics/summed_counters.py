# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Counter increments summed in process, for counters a hot path charges."""

WRITE_INTERVAL_S = 1.0


class SummedCounters:
    """Sums increments and writes them at most once a second, or when the caller
    forces it: with multiprocess storage every write is a locked mmap store. One
    thread only."""

    def __init__(self):
        self._sums = {}
        self._next_write = 0.0

    @property
    def unwritten(self) -> bool:
        return bool(self._sums)

    def due(self, now: float) -> bool:
        """Whether `write_due` would write what is summed by `now`."""
        return now >= self._next_write

    def add(self, counter, amount: float = 1) -> None:
        self._sums[counter] = self._sums.get(counter, 0) + amount

    def write_due(self, now: float, *, force: bool = False) -> None:
        """Write the sums if the last write is a second old, or at once by `force`."""
        if not self._sums or not (force or self.due(now)):
            return
        self._next_write = now + WRITE_INTERVAL_S
        for counter, amount in self._sums.items():
            counter.inc(amount)
        self._sums.clear()
