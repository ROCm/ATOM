# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A TP group seen from inside a kernel: every rank's peer buffer, and an
all-reduce's sum of the ranks' partials. ``tp`` is a build-time constant."""

import flydsl.expr as fx
from flydsl.expr import range_constexpr

from atom.mono.device.ops import LaneAddr, bf2_f32, lane_table64


class PeerBases:
    """Every rank's peer buffer base, the ``peers`` table (an i64 a rank) in one
    VGPR (``lane_table64``): loaded once, read where a put or poll uses it
    (``LaneAddr``), so a put's address waits on no load of its own and the
    bases hold no SGPRs between uses. ``[p]``: a Python int in 0 .. tp - 1
    (the table holds no other: a lane past it reads its last entry), or a
    wave-uniform traced rank."""

    def __init__(self, peers, tp):
        self.words = lane_table64(peers, tp)
        self.tp = tp

    def __len__(self):
        return self.tp

    def __getitem__(self, p):
        if isinstance(p, int):
            assert 0 <= p < self.tp, f"rank {p} of {self.tp}"
        return LaneAddr(self.words, p)

    def __iter__(self):
        return iter([self[p] for p in range(self.tp)])


def peer_bases(peers, tp):
    """Every rank's peer buffer base (``PeerBases``)."""
    return PeerBases(peers, tp)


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


def group_view(peers, sym, rank, n):
    """A group of ``n`` ranks seen from this one: (every rank's peer buffer
    base, this rank's index in the group, n); a group of one ``OwnBase``."""
    if n == 1:
        return OwnBase(sym), fx.Int32(0), 1
    return PeerBases(peers, n), rank, n


def sum_partials(poll, own, pair_of, tp):
    """The ``tp`` ranks' bf16 pair partials at ``pair_of(src)`` of the mailbox
    region ``own``, summed in fp32 in rank order 0 .. tp - 1: one poll batch ->
    (lo sum, hi sum). Every rank sums in the same order, so they agree."""
    return sum_partials_batch(poll, own, [pair_of], tp)[0]


def poll_words(poll, own, ats):
    """The value words of pairs ``ats`` of the mailbox region ``own``, all in
    one poll batch: a round trip for every pass of a strided stage."""
    return [w[0] for w in poll([(own, at, 1) for at in ats], len(ats))]


def sum_partials_batch(poll, own, pairs_of, tp):
    """``sum_partials`` of several items at once, every item's ``tp`` pairs
    (``pairs_of[i](src)``) in one poll: [(lo sum, hi sum)] an item, each in
    rank order."""
    n = len(pairs_of)
    specs = [(own, pairs_of[i](src), 1) for i in range(n) for src in range(tp)]
    ws = poll(specs) if n == 1 else poll(specs, len(specs))
    out = []
    for i in range_constexpr(n):
        acc0, acc1 = bf2_f32(ws[i * tp][0])
        for src in range_constexpr(1, tp):
            lo, hi = bf2_f32(ws[i * tp + src][0])
            acc0 = acc0 + lo
            acc1 = acc1 + hi
        out.append((acc0, acc1))
    return out
