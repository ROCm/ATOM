# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Hold a stream behind a spin kernel while a test stages a race against it.

The spin ends on time, not when the host is ready. A host stall can outlast it,
and a stream that shares the default stream's hardware queue cannot be
overtaken at all. Either way nothing raced, so a try counts only if the stream
was still parked when it mattered (`ParkedStream`), and one that does not count
is run again (`run_until_staged`)."""

from collections import Counter

import pytest
import torch

# ~20 ms on MI355X; the host work of one try takes well under 1 ms.
SPIN_CYCLES = 50_000_000
# A stall or a garbage collection spoils one try, so most tries count. With
# four in five spoiled the host or the stream is at fault, not chance.
MAX_TRIES_PER_STAGED = 5


class ParkedStream:
    """`stream`, with a spin kernel queued ahead of whatever comes next on it."""

    def __init__(self, stream):
        with torch.cuda.stream(stream):
            torch.cuda._sleep(SPIN_CYCLES)
            self._spin_done = stream.record_event()

    def is_parked(self):
        return not self._spin_done.query()

    def is_overtaken(self):
        """Whether the current stream's work so far ran before the parked work."""
        torch.cuda.current_stream().synchronize()
        return self.is_parked()

    def is_overtaken_by_new_write(self):
        """Whether the current stream can overtake at all, i.e. has a hardware
        queue of its own: for a try whose own write waits for the parked work."""
        torch.empty(1, device="cuda").fill_(0)
        return self.is_overtaken()


def run_until_staged(trial, num_staged=1):
    """Run `trial`, which returns (staged, result), until `num_staged` tries have
    staged their race. Returns (staged, result) of every try."""
    max_tries = MAX_TRIES_PER_STAGED * num_staged
    tries = []
    num_unstaged = 0
    while len(tries) - num_unstaged < num_staged:
        if len(tries) == max_tries:
            pytest.fail(
                f"the spin kernel ended before the try was staged in {num_unstaged} "
                f"of {max_tries} tries ({num_staged} staged tries needed): the host "
                "stalls, or the parked stream shares the other stream's hardware "
                f"queue. Results: {dict(Counter(result for _, result in tries))}"
            )
        staged, result = trial()
        num_unstaged += not staged
        tries.append((staged, result))
    return tries
