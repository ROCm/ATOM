# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""In-place re-layout plan for a per-rank byte arena.

Every rank of a parallel group holds one arena of the same size. Layout A and
layout B each place every piece of the payload at a (rank, offset); a piece
may have several B destinations (a tensor replicated under B). The plan moves
the bytes from A to B inside the arenas, with at most ``scratch_slots`` chunk
buffers of extra memory per rank.

A move reads its A source before any move writes over that source. Moves are
grouped into rounds: in a round a rank sends at most ``max_sends`` chunks' bytes
and receives at most ``max_recvs`` chunks' bytes (and, with ``peer_chunks``, at
most that many chunks' bytes to or from any one peer, so a round spreads over
every link), and every move in the round reads bytes that no move of this or a
later round has overwritten yet. ``coalesce`` merges a round's moves that are
contiguous at both ends into one op (one P2P transfer instead of many). When the remaining moves
all wait on each other (a cycle), one of them is first copied into a scratch
slot on its destination rank, which releases its source; the copy into the
final place happens once the destination is free. ``stage_all`` stages every
blocked move a free slot and the round's budget allow, not just one, so many
cycles break in one round (it may need more slots).

The plan is a pure function of the two layouts, so every rank computes the same
plan. It holds no tensors; ``simulate`` runs it on bytearrays to check it.
"""

from __future__ import annotations

import bisect
import itertools
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Piece:
    """``nbytes`` bytes at ``src`` in layout A, wanted at each of ``dsts`` in B."""

    nbytes: int
    src: tuple[int, int]
    dsts: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class Op:
    """One chunk copy. ``src_slot`` / ``dst_slot`` is a scratch slot index (then
    the offset is unused) or None for the arena."""

    src_rank: int
    src_off: int
    dst_rank: int
    dst_off: int
    nbytes: int
    src_slot: int | None = None
    dst_slot: int | None = None


@dataclass
class Plan:
    rounds: list[list[Op]] = field(default_factory=list)
    scratch_slots: int = 0
    # slots past ``scratch_slots`` (indices ``scratch_slots ..``) a round may
    # read blocked moves' sources into ahead of time (``prefetch_slots``)
    prefetch_slots: int = 0
    chunk_bytes: int = 0
    moved_bytes: int = 0
    kept_bytes: int = 0

    def summary(self) -> str:
        return (
            f"{len(self.rounds)} rounds, {self.moved_bytes} B moved, "
            f"{self.kept_bytes} B kept in place, {self.scratch_slots} scratch slot(s) "
            f"+ {self.prefetch_slots} prefetch of {self.chunk_bytes} B"
        )


@dataclass
class _Move:
    idx: int
    src: tuple[int, int]
    dst: tuple[int, int]
    n: int
    readers_left: int = 0  # moves that read bytes this move's dst overwrites
    staged: int | None = None  # scratch slot holding the source bytes
    read_done: bool = False


class _Intervals:
    """Per-rank sorted intervals -> owner ids, for overlap queries."""

    def __init__(self):
        self._starts: dict[int, list[int]] = defaultdict(list)
        self._items: dict[int, list[tuple[int, int, int]]] = defaultdict(list)

    def add(self, rank: int, off: int, n: int, owner: int) -> None:
        self._items[rank].append((off, off + n, owner))

    def freeze(self) -> None:
        for r in self._items:
            self._items[r].sort()
            self._starts[r] = [a for a, _, _ in self._items[r]]
        self._maxlen = {
            r: max((b - a for a, b, _ in v), default=0) for r, v in self._items.items()
        }

    def overlapping(self, rank: int, off: int, n: int) -> list[int]:
        items = self._items.get(rank)
        if not items:
            return []
        lo = bisect.bisect_left(self._starts[rank], off - self._maxlen[rank] + 1)
        out = []
        for a, b, owner in items[lo:]:
            if a >= off + n:
                break
            if b > off:
                out.append(owner)
        return out


def _split(pieces: list[Piece], chunk: int) -> tuple[list[_Move], int]:
    moves: list[_Move] = []
    kept = 0
    for p in pieces:
        for d in p.dsts:
            if d == p.src:
                kept += p.nbytes
                continue
            for o in range(0, p.nbytes, chunk):
                n = min(chunk, p.nbytes - o)
                moves.append(
                    _Move(len(moves), (p.src[0], p.src[1] + o), (d[0], d[1] + o), n)
                )
    return moves, kept


def _check_layout(pieces: list[Piece], arena_bytes: int) -> None:
    for which in ("src", "dst"):
        iv = _Intervals()
        for i, p in enumerate(pieces):
            locs = [p.src] if which == "src" else list(p.dsts)
            for r, off in locs:
                if off < 0 or off + p.nbytes > arena_bytes:
                    raise ValueError(f"piece {i} {which} out of the arena")
                iv.add(r, off, p.nbytes, i)
        iv.freeze()
        for r, items in iv._items.items():
            for (a0, b0, i0), (a1, _, i1) in itertools.pairwise(items):
                if a1 < b0:
                    raise ValueError(
                        f"layout {which}: pieces {i0} and {i1} overlap on rank {r}"
                    )


def plan_relayout(
    pieces: list[Piece],
    arena_bytes: int,
    chunk_bytes: int,
    scratch_slots: int = 1,
    max_sends: int = 1,
    max_recvs: int = 1,
    peer_chunks: int | None = None,
    stage_all: bool = False,
    coalesce: bool = False,
    prefetch_slots: int = 0,
) -> Plan:
    """Plan the in-place move of ``pieces`` from layout A to layout B.

    ``prefetch_slots``: per rank, slots past the scratch ones in which a round
    reads, with the link budget its writes left, the sources of moves still
    blocked from writing, so the writers waiting on those reads run next round:
    a chain of moves each waiting on the next one's read takes two rounds, not
    its length. Only prefetches use them, so cycles still break in
    ``scratch_slots``.

    Raises ValueError on overlapping layouts and RuntimeError when the moves
    cannot finish with ``scratch_slots`` slots per rank.
    """
    _check_layout(pieces, arena_bytes)
    moves, kept = _split(pieces, chunk_bytes)
    plan = Plan(
        scratch_slots=scratch_slots,
        chunk_bytes=chunk_bytes,
        kept_bytes=kept,
        prefetch_slots=prefetch_slots,
    )
    plan.moved_bytes = sum(m.n for m in moves)
    if not moves:
        return plan

    # A move's write must wait for every other move that reads the bytes it
    # overwrites. Bytes kept in place are never overwritten (layouts B are
    # disjoint), so only moved sources matter.
    srcs = _Intervals()
    for m in moves:
        srcs.add(m.src[0], m.src[1], m.n, m.idx)
    srcs.freeze()
    blocks: list[list[int]] = [[] for _ in moves]  # reader -> writers it blocks
    for m in moves:
        for r in srcs.overlapping(m.dst[0], m.dst[1], m.n):
            if r != m.idx:
                blocks[r].append(m.idx)
                m.readers_left += 1

    free_slots: dict[int, list[int]] = defaultdict(
        lambda: list(range(scratch_slots - 1, -1, -1))
    )
    free_prefetch: dict[int, list[int]] = defaultdict(
        lambda: list(range(scratch_slots + prefetch_slots - 1, scratch_slots - 1, -1))
    )
    pending = {m.idx for m in moves}

    def finish_read(m: _Move, done_reads: list[int]) -> None:
        m.read_done = True
        done_reads.append(m.idx)

    while pending:
        sends: dict[int, int] = defaultdict(int)
        recvs: dict[int, int] = defaultdict(int)
        links: dict[tuple[int, int], int] = defaultdict(int)
        ops: list[Op] = []
        done_reads: list[int] = []
        freed_slots: list[tuple[int, int]] = []

        # a rank's bytes in and out a round, up to max_sends / max_recvs full
        # chunks (many small moves share a round)
        def busy(
            src_rank: int, dst_rank: int, n: int, sends=sends, recvs=recvs, links=links
        ) -> bool:
            if src_rank == dst_rank:
                return False  # local copies do not use the link
            out, inn = sends[src_rank], recvs[dst_rank]
            if peer_chunks is not None:
                link = links[src_rank, dst_rank]
                if link and link + n > peer_chunks * chunk_bytes:
                    return True
            return bool(
                (out and out + n > max_sends * chunk_bytes)
                or (inn and inn + n > max_recvs * chunk_bytes)
            )

        def take(
            src_rank: int, dst_rank: int, n: int, sends=sends, recvs=recvs, links=links
        ) -> None:
            if src_rank != dst_rank:
                sends[src_rank] += n
                recvs[dst_rank] += n
                links[src_rank, dst_rank] += n

        # 1) moves whose destination is free: write it, from the arena or scratch
        for idx in sorted(pending):
            m = moves[idx]
            if m.readers_left:
                continue
            if m.staged is not None:
                r = m.dst[0]
                ops.append(Op(r, 0, r, m.dst[1], m.n, src_slot=m.staged))
                freed_slots.append((r, m.staged))
                m.staged = None
                pending.discard(idx)
                continue
            if busy(m.src[0], m.dst[0], m.n):
                continue
            take(m.src[0], m.dst[0], m.n)
            ops.append(Op(m.src[0], m.src[1], m.dst[0], m.dst[1], m.n))
            finish_read(m, done_reads)
            pending.discard(idx)

        # 2) nothing could write: break a cycle by staging a blocked move's source
        if not ops:
            for idx in sorted(pending):
                m = moves[idx]
                # (with stage_all) a move a staging of this round already
                # unblocked writes next round: staging it too would only
                # spend a slot on a cycle already broken
                if m.read_done or not m.readers_left:
                    continue
                if busy(m.src[0], m.dst[0], m.n):
                    continue
                slots = free_slots[m.dst[0]]
                if not slots:
                    continue
                slot = slots.pop()
                take(m.src[0], m.dst[0], m.n)
                ops.append(Op(m.src[0], m.src[1], m.dst[0], 0, m.n, dst_slot=slot))
                m.staged = slot
                if not stage_all:
                    finish_read(m, done_reads)
                    break
                # the read is done at the round's start: release its writers
                # now, so the rest of this pass sees which cycles it broke
                m.read_done = True
                for w in blocks[m.idx]:
                    moves[w].readers_left -= 1
            if not ops:
                raise RuntimeError(
                    f"relayout stuck with {len(pending)} moves left: "
                    f"{scratch_slots} scratch slot(s) per rank are not enough"
                )

        # 3) the link budget left: read ahead the sources of blocked moves
        # that writers wait on, the ones unblocking the most writers first
        if prefetch_slots:
            waiting = [
                (-sum(moves[w].readers_left == 1 for w in blocks[idx]), idx)
                for idx in pending
                if blocks[idx]
                and moves[idx].readers_left
                and not moves[idx].read_done
                and moves[idx].staged is None
            ]
            for _, idx in sorted(waiting):
                m = moves[idx]
                slots = free_prefetch[m.dst[0]]
                if not slots or busy(m.src[0], m.dst[0], m.n):
                    continue
                slot = slots.pop()
                take(m.src[0], m.dst[0], m.n)
                ops.append(Op(m.src[0], m.src[1], m.dst[0], 0, m.n, dst_slot=slot))
                m.staged = slot
                finish_read(m, done_reads)

        for idx in done_reads:
            for w in blocks[idx]:
                moves[w].readers_left -= 1
        for r, s in freed_slots:
            (free_slots if s < scratch_slots else free_prefetch)[r].append(s)
        plan.rounds.append(_coalesced(ops) if coalesce else ops)
    return plan


def _self_overlap(op: Op) -> bool:
    return (
        op.src_rank == op.dst_rank
        and op.src_off < op.dst_off + op.nbytes
        and op.dst_off < op.src_off + op.nbytes
    )


def _coalesced(ops: list[Op]) -> list[Op]:
    """A round's arena-to-arena ops merged where one continues another at both
    ends (same ranks). Moves in a round never write what another reads, so
    merging changes no byte; a merged local copy that would read its own
    destination is left apart (the executor would copy it whole first)."""
    staged = [op for op in ops if op.src_slot is not None or op.dst_slot is not None]
    plain = sorted(
        (op for op in ops if op.src_slot is None and op.dst_slot is None),
        key=lambda op: (op.src_rank, op.dst_rank, op.src_off),
    )
    out: list[Op] = []
    for op in plain:
        last = out[-1] if out else None
        if (
            last is not None
            and last.src_rank == op.src_rank
            and last.dst_rank == op.dst_rank
            and last.src_off + last.nbytes == op.src_off
            and last.dst_off + last.nbytes == op.dst_off
        ):
            merged = Op(
                last.src_rank,
                last.src_off,
                last.dst_rank,
                last.dst_off,
                last.nbytes + op.nbytes,
            )
            if not _self_overlap(merged):
                out[-1] = merged
                continue
        out.append(op)
    return out + staged


def simulate(
    plan: Plan, arenas: dict[int, bytearray], chunk_bytes: int | None = None
) -> dict[int, bytearray]:
    """Run ``plan`` on per-rank bytearrays (in place) with round semantics: every
    read of a round sees the arenas as they were at the start of the round."""
    cb = chunk_bytes or plan.chunk_bytes
    slots = plan.scratch_slots + plan.prefetch_slots
    scratch = {r: [bytearray(cb) for _ in range(slots)] for r in arenas}
    for ops in plan.rounds:
        data = []
        for op in ops:
            if op.src_slot is not None:
                data.append(bytes(scratch[op.src_rank][op.src_slot][: op.nbytes]))
            else:
                data.append(
                    bytes(arenas[op.src_rank][op.src_off : op.src_off + op.nbytes])
                )
        for op, d in zip(ops, data):
            if op.dst_slot is not None:
                scratch[op.dst_rank][op.dst_slot][: op.nbytes] = d
            else:
                arenas[op.dst_rank][op.dst_off : op.dst_off + op.nbytes] = d
    return arenas


def plan_with_least_scratch(
    pieces: list[Piece], arena_bytes: int, chunk_bytes: int, max_slots: int = 64, **kw
) -> Plan:
    """A plan with few scratch slots per rank: the first of 1, 2, 4, ... up to
    ``max_slots`` that works."""
    err: RuntimeError | None = None
    slots = 1
    # staging many moves a round first (fewer rounds), else one (fewer slots)
    tries = [True, False] if kw.pop("stage_all", False) else [False]
    while slots <= max_slots:
        for stage_all in tries:
            try:
                return plan_relayout(
                    pieces, arena_bytes, chunk_bytes, slots, stage_all=stage_all, **kw
                )
            except RuntimeError as e:
                err = e
        slots *= 2
    raise RuntimeError(f"no plan within {max_slots} scratch slots per rank") from err
