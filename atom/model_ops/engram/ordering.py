# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""One order on every rank for the staging's side-stream TP all-gather and the
forward's TP reduces.

A collective's kernel holds its GPU until every rank has joined it. Two in
flight on two streams start in either order on each rank, and ranks that start
different ones first wait for each other forever."""

import torch

# The event closing the all-gather a forward left on the side stream.
_gather_done: torch.cuda.Event | None = None


def order_reduces_after(done: torch.cuda.Event | None) -> None:
    """Leaves ``done``, the end of the all-gather, to the `wait_side_gather` the
    model calls ahead of its first TP reduce (None: nothing to wait for)."""
    global _gather_done
    _gather_done = done


def wait_side_gather() -> None:
    """Orders what the current stream runs next after the all-gather, once. The
    wait is on the GPU: the compute before it still overlaps the side stream."""
    global _gather_done
    # Only a run may take the event, not a trace. Under torch.compile the
    # caller, layer 0's attention, is an opaque op whose body runs.
    if torch.compiler.is_compiling() or _gather_done is None:
        return
    done, _gather_done = _gather_done, None
    torch.cuda.current_stream().wait_event(done)
