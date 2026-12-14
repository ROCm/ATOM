# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Pair two parallel layouts of one weight arena a rank (e.g. TP4 and PP4 of
the same 4 GPUs) and plan the switch both ways.

Each layout gives every tensor an arena offset on the rank that holds it.

``joint_layout`` chooses both layouts together, from sizes alone, so that
a rank's own shards stay in place. A P tensor's bytes come from T as one of:

- ``split``: the T shards of a TP-split weight, landed back to back ("concat
  order") and, when post-load processing scattered them (``BlockMap``),
  permuted into full order on the P rank;
- ``replicated``: every listed T copy equals the P tensor; T -> P reads one,
  P -> T writes all;
- ``slice``: the P tensor is a part of a tensor T holds whole on every rank
  (a TP shard of a DP layout's copy): T -> P reads it from the T copy on its
  own GPU, P -> T writes every copy from the parts. Each T copy is permuted
  so that the parts lie back to back ("T side" ``Permute``s);
- ``reshard``: each layout splits the tensor its own way, rank for rank of
  the same size (experts whole by EP rank vs every expert's TP slice): an
  all-to-all (``reshard.reshard_moves``), each side's part permuted so that
  what one rank sends another lies back to back.

A switch T -> P is the byte moves (``relayout.Plan``), then the per-rank
permutations; P -> T is the inverse permutations, then the reverse moves.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from atom.parallel_switch.relayout import Piece, Plan, plan_with_least_scratch
from atom.parallel_switch.reshard import BlockMap, Runs, widen

ALIGN = 256


@dataclass
class PTensor:
    """One tensor of layout P and where its bytes are in layout T.

    ``sources``: (T rank, T arena offset, bytes); for ``split`` in concat
    order, summing to ``nbytes``; for ``replicated`` each of ``nbytes``."""

    rank: int
    name: str
    nbytes: int
    kind: str  # "split" | "replicated" | "runs" | "slice" | "reshard"
    sources: list[tuple[int, int, int]]
    bmap: BlockMap | None = None  # split only; None: concat order is full order
    # the guest keeps its own copy (its bytes are not a permutation of the
    # owner's): the switch only carries the owner's bytes through its place
    private: bool = False
    # kind "runs" (shards that repeat some of the tensor's bytes): byte runs
    # relative to the shards and to this tensor (``reshard.Runs``)
    runs: Runs | None = None
    # a later guest group's copy of a tensor the first group holds: made by
    # the switch to P like it; P -> T reads one copy of each byte (on the
    # destination's GPU where one is)
    copy: bool = False
    # kind "slice": where this part's blocks are in the T copy (``reshard.
    # locate``; None: the guest keeps its own, the part carries T's bytes);
    # kind "reshard": where they are in the T parts back to back (``reshard.
    # locate_part``, the parts one permutation)
    located: BlockMap | None = None
    # kind "reshard" (planned): this part's moves ``(T rank, T offset, P
    # offset, bytes)``, and on the first part each T rank's permute
    moves: list | None = None
    t_maps: list | None = None

    def __post_init__(self):
        if self.kind == "runs":
            if self.runs is None:
                raise ValueError(f"{self.name}: runs kind without runs")
        elif self.kind == "split":
            if sum(n for _, _, n in self.sources) != self.nbytes:
                raise ValueError(f"{self.name}: shard bytes != tensor bytes")
        elif self.kind == "replicated":
            if any(n != self.nbytes for _, _, n in self.sources):
                raise ValueError(f"{self.name}: a copy's size differs")
        elif self.kind == "reshard":
            if sum(n for _, _, n in self.sources) < self.nbytes:
                raise ValueError(f"{self.name}: T parts smaller than the tensor")
        elif self.kind == "slice":
            if any(n <= self.nbytes for _, _, n in self.sources):
                raise ValueError(f"{self.name}: a part no smaller than the copy")
        else:
            raise ValueError(f"{self.name}: unknown kind {self.kind}")


@dataclass
class Permute:
    rank: int
    offset: int
    bmap: BlockMap
    # a T tensor's (``slice``): to concat order before T -> P, back after
    # P -> T; else a P tensor's: to full order after T -> P, back before P -> T
    t_side: bool = False


@dataclass
class SwitchPlan:
    """Both directions of a T <-> P switch."""

    arena_bytes: int
    p_offsets: dict[int, dict[str, int]]
    to_p: Plan
    to_t: Plan
    permutes: list[Permute] = field(default_factory=list)
    # layout T tensors whose bytes no P tensor carries: they must sit where no
    # P tensor does (``joint_layout`` puts them past every P tensor)
    t_uncovered: list[str] = field(default_factory=list)

    def tmp_bytes(self, rank: int) -> int:
        """The temporary buffer a rank's permutations need."""
        return max((p.bmap.nbytes for p in self.permutes if p.rank == rank), default=0)


@dataclass(frozen=True)
class PSpec:
    """A P tensor's size and its T sources' (rank, bytes), in concat order for
    ``split``; what ``joint_layout`` needs before any byte is compared."""

    rank: int
    name: str
    nbytes: int
    kind: str
    sources: tuple[tuple[int, int], ...]
    copy: bool = False  # a later guest group's (``PTensor.copy``)


def _up(x: int, align: int) -> int:
    return -(-x // align) * align


def joint_layout(
    p_specs: list[PSpec],
    t_sizes: dict[int, dict[str, int]],
    align: int = ALIGN,
) -> tuple[dict[int, dict[str, int]], dict[int, dict[str, int]], int]:
    """Lay out P and T together so that a rank's own shard of each of its P
    tensors sits at the same offset in both (those bytes never move).

    P tensors go back to back on their rank. In a ``split`` tensor's region
    the T shard of the same rank is placed at its concat position; the other
    shards' positions are holes T fills with the shards that rank holds of
    other ranks' P tensors (the same sizes, so they fit exactly); what is
    left goes after the P tensors. Returns (T offsets, P offsets, arena
    bytes), both offset tables ``{rank: {name: offset}}``."""
    ranks = sorted(set(t_sizes) | {s.rank for s in p_specs})
    p_off: dict[int, dict[str, int]] = {r: {} for r in ranks}
    t_off: dict[int, dict[str, int]] = {r: {} for r in ranks}
    end = dict.fromkeys(ranks, 0)
    holes: dict[int, list[list[int]]] = {r: [] for r in ranks}
    for sp in p_specs:
        r = sp.rank
        base = _up(end[r], align)
        p_off[r][sp.name] = base
        end[r] = base + sp.nbytes
        mine = sp.name in t_sizes.get(r, {})
        if sp.kind == "replicated":
            if mine and any(s == r for s, _ in sp.sources):
                t_off[r][sp.name] = base
            continue
        if sp.kind in ("split_dup", "slice"):
            # shards that repeat some bytes, or a part of a T copy: they never
            # sit at their place in this region; the region is room for other
            # owner tensors
            holes[r].append([base, sp.nbytes])
            continue
        if sum(n for _, n in sp.sources) != sp.nbytes:
            raise ValueError(f"{sp.name}: shard bytes != tensor bytes")
        c = 0
        for s, n in sp.sources:
            pos = base + c
            if pos % align == 0:
                if s == r and mine and t_sizes[r][sp.name] == n:
                    t_off[r][sp.name] = pos
                else:
                    holes[r].append([pos, n])
            c += n
    referenced = {(src, sp.name) for sp in p_specs for src, _ in sp.sources}
    for r in ranks:
        # T tensors no P tensor is made from (e.g. a draft only one layout
        # runs) keep their bytes across a switch: past every P tensor, never
        # in a hole a switch fills
        for name, n in t_sizes.get(r, {}).items():
            if (r, name) not in referenced:
                off = _up(end[r], align)
                t_off[r][name] = off
                end[r] = off + n
        todo = sorted(
            (
                (n, name)
                for name, n in t_sizes.get(r, {}).items()
                if name not in t_off[r]
            ),
            key=lambda x: -x[0],
        )
        hs = holes[r]
        for n, name in todo:
            fit = [h for h in hs if h[1] >= n]
            if fit:
                h = min(fit, key=lambda h: h[1])
                t_off[r][name] = h[0]
                used = _up(n, align)
                h[0] += used
                h[1] -= used
                if h[1] <= 0:
                    hs.remove(h)
            else:
                off = _up(end[r], align)
                t_off[r][name] = off
                end[r] = off + n
    return t_off, p_off, _up(max(end.values(), default=0), align)


def pair(
    t_offsets: dict[int, dict[str, tuple[int, int]]],
    p_tensors: list[PTensor],
    p_off: dict[int, dict[str, int]],
    arena_bytes: int,
    chunk_bytes: int,
    align: int = ALIGN,
    max_sends: int = 1,
    max_recvs: int = 1,
    **plan_kw,
) -> SwitchPlan:
    """Plan both switch directions between the two layouts (``joint_layout``'s
    or any other). ``t_offsets[rank][name] = (offset, bytes)``: every T tensor,
    to report the ones no P tensor carries. ``plan_kw``: the planner's
    ``peer_chunks`` / ``stage_all`` / ``coalesce`` (``relayout``)."""
    to_p: list[Piece] = []
    to_t: list[Piece] = []
    copies: list[Piece] = []
    permutes: list[Permute] = []
    # a slice's part: where it starts in its T copy's concat order
    at: dict[tuple[str, int], int] = {}
    end: dict[tuple[str, bool], int] = {}
    t_permuted: set[str] = set()
    for t in sorted((t for t in p_tensors if t.kind == "slice"), key=lambda t: t.rank):
        at[(t.name, t.rank)] = end.get((t.name, t.copy), 0)
        end[(t.name, t.copy)] = at[(t.name, t.rank)] + t.nbytes
    for t in p_tensors:
        base = p_off[t.rank][t.name]
        back = copies if t.copy else to_t
        if t.kind == "slice":
            c = at[(t.name, t.rank)]
            own = {r: o for r, o, _ in t.sources}
            # parts of more bytes than the copy (a guest keeping its own)
            # carry it up to its end
            n = min(t.nbytes, t.sources[0][2] - c)
            if n > 0:
                to_p.append(Piece(n, (t.rank, own[t.rank] + c), ((t.rank, base),)))
                back.append(
                    Piece(n, (t.rank, base), tuple((r, o + c) for r, o in own.items()))
                )
            # each owner copy permuted once: a later guest group's parts
            # (``copy``) read the same copies, already in concat order
            if (
                c == 0
                and t.bmap is not None
                and not t.bmap.identity
                and t.name not in t_permuted
            ):
                t_permuted.add(t.name)
                for r, o in own.items():
                    permutes.append(Permute(r, o, widen(t.bmap), t_side=True))
            continue
        if t.kind == "reshard":
            # every rank's part is its own (a DP guest's ranks are "copies"
            # by name only): each written back
            own = {r: o for r, o, _ in t.sources}
            for r, t_at, p_at, n in t.moves:
                to_p.append(Piece(n, (r, own[r] + t_at), ((t.rank, base + p_at),)))
                to_t.append(Piece(n, (t.rank, base + p_at), ((r, own[r] + t_at),)))
            if t.bmap is not None and not t.bmap.identity:
                permutes.append(Permute(t.rank, base, widen(t.bmap)))
            for r, m in enumerate(t.t_maps or ()):
                if not m.identity:
                    permutes.append(Permute(r, own[r], widen(m), t_side=True))
            continue
        if t.kind == "runs":
            shard_at = {s: off for s, off, _ in t.sources}
            for s, so, fo, n in t.runs.to_full:
                to_p.append(Piece(n, (s, shard_at[s] + so), ((t.rank, base + fo),)))
            for fo, n, dsts in t.runs.to_shards:
                back.append(
                    Piece(
                        n,
                        (t.rank, base + fo),
                        tuple((s, shard_at[s] + so) for s, so in dsts),
                    )
                )
            continue
        if t.kind == "replicated":
            src = next(
                ((r, o) for r, o, _ in t.sources if r == t.rank),
                (t.sources[0][0], t.sources[0][1]),
            )
            to_p.append(Piece(t.nbytes, src, ((t.rank, base),)))
            back.append(
                Piece(t.nbytes, (t.rank, base), tuple((r, o) for r, o, _ in t.sources))
            )
            continue
        c = 0
        for r, off, n in t.sources:
            to_p.append(Piece(n, (r, off), ((t.rank, base + c),)))
            back.append(Piece(n, (t.rank, base + c), ((r, off),)))
            c += n
        if t.bmap is not None and not t.bmap.identity and not t.private:
            permutes.append(Permute(t.rank, base, widen(t.bmap)))
    covered: dict[int, list[tuple[int, int]]] = {}
    for t in p_tensors:
        for r, off, n in t.sources:
            covered.setdefault(r, []).append((off, off + n))
    t_uncovered = []
    for r, tensors in t_offsets.items():
        iv = sorted(covered.get(r, []))
        for name, (off, n) in tensors.items():
            pos = off
            for a, b in iv:
                if a <= pos < b:
                    pos = b
                if pos >= off + n:
                    break
            if pos < off + n:
                t_uncovered.append(f"r{r}:{name}")
    kw = {"max_sends": max_sends, "max_recvs": max_recvs, **plan_kw}
    return SwitchPlan(
        arena_bytes,
        p_off,
        plan_with_least_scratch(_merged(to_p), arena_bytes, chunk_bytes, **kw),
        plan_with_least_scratch(
            _merged(_local_writers(to_t, copies)), arena_bytes, chunk_bytes, **kw
        ),
        permutes,
        t_uncovered,
    )


def _merged(pieces: list[Piece]) -> list[Piece]:
    """Pieces of one source made one, written to all their destinations."""
    merged: dict[tuple, list] = {}
    for pc in pieces:
        merged.setdefault((pc.src, pc.nbytes), []).extend(pc.dsts)
    return [Piece(n, src, tuple(d)) for (src, n), d in merged.items()]


def _local_writers(pieces: list[Piece], copies: list[Piece]) -> list[Piece]:
    """P -> T: each T byte written once: where several P tensors hold it (a
    later group's copies, a TP guest's ranks' whole tensors), from the one on
    its own GPU if any, else the first."""
    src: dict[tuple, tuple] = {}
    for pc in pieces + copies:
        for d in pc.dsts:
            key = (d, pc.nbytes)
            if key not in src or (pc.src[0] == d[0] != src[key][0]):
                src[key] = pc.src
    if len(src) == sum(len(pc.dsts) for pc in pieces) and not copies:
        return pieces
    return [Piece(n, src[(d, n)], (d,)) for (d, n) in src]


def simulate_switch(plan: SwitchPlan, arenas: dict, to: str) -> None:
    """Run a switch on per-rank uint8 CPU tensors (tests, dry runs)."""
    import torch

    from atom.parallel_switch.relayout import simulate
    from atom.parallel_switch.reshard import to_concat, to_full

    def moves(p: Plan) -> None:
        ba = {r: bytearray(a.numpy().tobytes()) for r, a in arenas.items()}
        simulate(p, ba)
        for r, b in ba.items():
            arenas[r].copy_(torch.frombuffer(b, dtype=torch.uint8))

    def permute(fn, t_side=False) -> None:
        for pm in plan.permutes:
            if pm.t_side == t_side:
                region = arenas[pm.rank][pm.offset : pm.offset + pm.bmap.nbytes]
                fn(region, pm.bmap, torch.empty_like(region))

    if to == "p":
        permute(to_concat, t_side=True)
        moves(plan.to_p)
        permute(to_full)
    elif to == "t":
        permute(to_concat)
        moves(plan.to_t)
        permute(to_full, t_side=True)
    else:
        raise ValueError(to)
