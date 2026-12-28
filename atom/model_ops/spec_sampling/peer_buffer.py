# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Peer allocation and launch generations for lossless sampling.

Markov and standalone Race each own a buffer and two int32 counters.
All ranks run the same sequence for a given owner. Every CTA reads the
committed generation before it arrives. The last arrival resets the CTA
count and commits the next generation. Payload visibility depends on the
reader's scope in ``atom.mono.device.hand_off``.
"""

from typing import NamedTuple

import torch
from flydsl.expr import gpu
from flydsl.expr.typing import Int32

from atom.mono.device.hand_off import ACROSS_LAUNCHES, store_for
from atom.mono.device.ops import rsrc, traced
from atom.mono.device.pointers import ld_inv_i32
from atom.mono.device.queue import take, word
from atom.mono.device.sync import Mailbox
from atom.mono.runtime.lifecycle import owned_peer_buffer


class SamplePeers(NamedTuple):
    """A rank's sample buffer as a launch takes it: its own bytes
    (``bytes``, uint8), every rank's base (``peer_bases``, int64, by TP
    rank) and the launch count words (``launch_counts``)."""

    bytes: torch.Tensor
    peer_bases: torch.Tensor
    launch_counts: torch.Tensor


def open_sample_peers(
    owner, nbytes: int, group, tp_rank: int, tp_size: int, device
) -> SamplePeers:
    """``owner``'s sample buffer of ``nbytes`` over the ``tp_size`` ranks of
    ``group`` (its CPU group; None at one rank), collective over it: every
    rank must reach it. Zeroed once, every rank past its zeroing before any
    rank can launch (device sync, then a group barrier: a peer's first push
    is never wiped by a zeroing still queued here). Its mappings close when
    ``owner`` is dropped. A single-rank Markov launch needs no peer payload."""
    launch_counts = torch.zeros(2, dtype=torch.int32, device=device)
    if not nbytes:
        assert tp_size == 1
        return SamplePeers(
            torch.empty(0, dtype=torch.uint8, device=device),
            torch.zeros(1, dtype=torch.int64, device=device),
            launch_counts,
        )
    buffer, _ = owned_peer_buffer(owner, nbytes, group, tp_rank, tp_size, device)
    buffer.bytes.zero_()
    if tp_size > 1:
        torch.cuda.synchronize(device)
        torch.distributed.barrier(group=group)
    return SamplePeers(buffer.bytes, buffer.addresses, launch_counts)


def begin_peer_launch(counts):
    """Return the next nonzero tag before any CTA can finish this launch."""
    return Mailbox.next_tag(ld_inv_i32(counts))


@traced
def finish_peer_launch(counts, tag, grid, tid):
    """Advance the generation for the next launch after all CTAs read this one."""
    gpu.barrier()
    if tid == 0:
        arrived = take(word(counts + 4))
        if arrived == grid - 1:
            store_for(ACROSS_LAUNCHES, Int32(0), rsrc(counts, 8), 1)
            store_for(ACROSS_LAUNCHES, tag, rsrc(counts, 8), 0)
