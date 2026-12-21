# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A TP group seen from inside a kernel: every rank's peer buffer, and an
all-reduce's sum of the ranks' partials. ``tp`` is a build-time constant."""

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

from atom.mono.device.ops import (
    IntrinsicLaneAddr,
    LaneAddr,
    bf2_f32,
    i64_words,
    lane_table64,
    lane_table_entries,
    write_lane_i32,
)
from atom.mono.device.pointers import scalar_load


class PeerTable:
    """Every rank's peer buffer base, a lane table (``words``) of ``tp``
    ranks: ``PeerBases``' and ``IntrinsicPeerBases``' alike but for the
    table's load and its entries' address (``address_type``)."""

    def __init__(self, words, tp):
        self.words = words
        self.tp = tp

    def __len__(self):
        return self.tp

    def __getitem__(self, p):
        if isinstance(p, int):
            assert 0 <= p < self.tp, f"rank {p} of {self.tp}"
        return self.address_type(self.words, p)

    def __iter__(self):
        return iter([self[p] for p in range(self.tp)])


class PeerBases(PeerTable):
    """Every rank's peer buffer base, the ``peers`` table (an i64 a rank) in one
    VGPR (``lane_table64``): loaded once, read where a put or poll uses it
    (``LaneAddr``), so a put's address waits on no load of its own and the
    bases hold no SGPRs between uses. ``[p]``: a Python int in 0 .. tp - 1
    (the table holds no other: a lane past it reads its last entry), or a
    wave-uniform traced rank."""

    address_type = LaneAddr

    def __init__(self, peers, tp):
        super().__init__(lane_table64(peers, tp), tp)


def peer_bases(peers, tp):
    """Every rank's peer buffer base (``PeerBases``)."""
    return PeerBases(peers, tp)


def intrinsic_lane_table64(table, n):
    """``ops.lane_table64`` without an asm: entries 0 .. n - 1 (n <=
    `lane_table_entries`) of the i64 table at ``table`` in one VGPR of the
    target's wave, entry p's low word in lane p, its high word in lane p +
    `lane_table_entries`, the other lanes undefined. Built where it is
    traced: each entry one ``s_load`` (`pointers.scalar_load`, which ``ops``
    cannot import: hence here), its words written into their lanes by
    ``v_writelane``, which writes its lane whatever the exec mask, so the
    table is whole wherever its construction lands, under a branch too."""
    entries = lane_table_entries()
    assert n <= entries, f"{n} entries: a lane table holds {entries}"
    words = fx.Int32(llvm.mlir_undef(T.i32))
    for p in range_constexpr(n):
        lo, hi = i64_words(scalar_load(fx.Int64(table) + 8 * p, fx.Int64))
        words = write_lane_i32(lo, p, words)
        words = write_lane_i32(hi, p + entries, words)
    return words


class IntrinsicPeerBases(PeerTable):
    """``PeerBases`` without an asm: the table `intrinsic_lane_table64`'s
    (a lane past it holds nothing, so ``[p]`` is in 0 .. tp - 1), a rank's
    base read through ``ops.IntrinsicLaneAddr``. The lossless sampling's
    kernels take it."""

    address_type = IntrinsicLaneAddr

    def __init__(self, peers, tp):
        super().__init__(intrinsic_lane_table64(peers, tp), tp)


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
