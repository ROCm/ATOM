# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A TP group seen from inside a kernel: every rank's peer buffer, and an
all-reduce's sum of the ranks' partials. ``tp_size`` is a build-time constant.

Use ``rank_bases`` for a short, statically indexed send. A reused or
dynamically indexed table occupies one VGPR. Load it with ``peer_bases``
for a coalesced vector load at full exec. ``scalar_peer_bases`` uses
scalar loads and explicit lane writes and also works at partial exec.
Resolve the destination before narrowing exec for the publishing lane."""

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

from atom.mono.device.ops import (
    LaneTableAddr,
    bf2_f32,
    i64_words,
    lane_table64,
    lane_table_entries,
    pin_s,
    write_lane_i32,
)
from atom.mono.device.pointers import scalar_load


class PeerBases:
    """One wave's peer pointers. Index by a constant or a wave-uniform rank
    in 0 .. tp_size - 1. Both loaders use the same two half-waves."""

    def __init__(self, *, words, tp_size, pin_index=None):
        self.words = words
        self.tp_size = tp_size
        self.pin_index = pin_index

    def __len__(self):
        return self.tp_size

    def __getitem__(self, p):
        if isinstance(p, int):
            assert 0 <= p < self.tp_size, f"rank {p} of {self.tp_size}"
        return LaneTableAddr(self.words, p, self.pin_index)

    def __iter__(self):
        return iter([self[p] for p in range(self.tp_size)])


def peer_bases(peers, tp_size):
    """Load the table once at full exec. Pin constant lane indices so LLVM
    cannot merge reads and hold their results across stages."""
    return PeerBases(
        words=lane_table64(peers, tp_size), tp_size=tp_size, pin_index=pin_s
    )


def _peer_base(peers, rank):
    return scalar_load(peers + fx.Int64(8 * rank), fx.Int64)


def rank_bases(peers, tp_size: int) -> tuple:
    """Every rank's peer buffer base off the ``peers`` table, an ``s_load``
    each where traced (``pointers.scalar_load``)."""
    return tuple(_peer_base(peers, r) for r in range(tp_size))


def scalar_peer_bases(peers, tp_size):
    """Build a lane table without a vector read of the address array.

    On gfx9, s_load does not contribute to vmcnt. A vector load of the
    table would wait behind outstanding vector reads, or delay the first
    data loads when the table is built at entry.
    Each writelane defines its destination regardless of the EXEC mask.
    """
    entries = lane_table_entries(num_entries=tp_size)
    words = fx.Int32(llvm.mlir_undef(T.i32))
    for p in range_constexpr(tp_size):
        lo, hi = i64_words(_peer_base(fx.Int64(peers), p))
        words = write_lane_i32(lo, p, words)
        words = write_lane_i32(hi, p + entries, words)
    return PeerBases(words=words, tp_size=tp_size)


class OwnBase:
    """A group of one rank's peer buffer bases: this rank's own (``sym``),
    rank 0 of one, whatever the ``peers`` table holds. ``[p]``: 0, or a
    traced rank (every rank of a group of one is 0)."""

    def __init__(self, sym):
        self.sym = sym

    def __len__(self):
        return 1

    def __getitem__(self, p):
        if isinstance(p, int):
            assert p == 0, f"rank {p} of 1"
        return self.sym

    def __iter__(self):
        return iter([self.sym])


def group_view(peers, sym, rank, tp_size):
    """A group of ``tp_size`` ranks seen from this one: (every rank's peer buffer
    base, this rank's index in the group, tp_size); a group of one ``OwnBase``."""
    if tp_size == 1:
        return OwnBase(sym), fx.Int32(0), 1
    return peer_bases(peers, tp_size), rank, tp_size


def sum_partials(poll, own, pair_of, tp_size):
    """The ``tp_size`` ranks' bf16 pair partials at ``pair_of(src)`` of the mailbox
    region ``own``, summed in fp32 in rank order 0 .. tp_size - 1: one poll batch ->
    (lo sum, hi sum). Every rank sums in the same order, so they agree."""
    return sum_partials_batch(poll, own, [pair_of], tp_size)[0]


def poll_words(poll, own, ats):
    """The value words of pairs ``ats`` of the mailbox region ``own``, all in
    one poll batch: a round trip for every pass of a strided stage."""
    return [w[0] for w in poll([(own, at, 1) for at in ats], len(ats))]


def sum_partials_batch(poll, own, pairs_of, tp_size):
    """``sum_partials`` of several items at once, every item's ``tp_size`` pairs
    (``pairs_of[i](src)``) in one poll: [(lo sum, hi sum)] an item, each in
    rank order."""
    n = len(pairs_of)
    specs = [(own, pairs_of[i](src), 1) for i in range(n) for src in range(tp_size)]
    ws = poll(specs) if n == 1 else poll(specs, len(specs))
    out = []
    for i in range_constexpr(n):
        acc0, acc1 = bf2_f32(ws[i * tp_size][0])
        for src in range_constexpr(1, tp_size):
            lo, hi = bf2_f32(ws[i * tp_size + src][0])
            acc0 = acc0 + lo
            acc1 = acc1 + hi
        out.append((acc0, acc1))
    return out
