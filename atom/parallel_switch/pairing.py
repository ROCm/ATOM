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
  P -> T writes all.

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
    kind: str  # "split" | "replicated" | "runs"
    sources: list[tuple[int, int, int]]
    bmap: BlockMap | None = None  # split only; None: concat order is full order
    # the guest keeps its own copy (its bytes are not a permutation of the
    # owner's): the switch only carries the owner's bytes through its place
    private: bool = False
    # kind "runs" (shards that repeat some of the tensor's bytes): byte runs
    # relative to the shards and to this tensor (``reshard.Runs``)
    runs: Runs | None = None
    # a later guest group's copy of a tensor the first group holds: made by
    # the switch to P like it, never read back (P -> T reads the first's)
    copy: bool = False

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
        else:
            raise ValueError(f"{self.name}: unknown kind {self.kind}")


@dataclass
class Permute:
    rank: int
    offset: int
    bmap: BlockMap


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
        if sp.kind == "split_dup":
            # shards that repeat some bytes: they never sit at their place
            # in this region; the region is room for other owner tensors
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
    to_t_all: list[Piece] = []
    permutes: list[Permute] = []
    for t in p_tensors:
        base = p_off[t.rank][t.name]
        # a copy's T -> P pieces join the first group's (one read, both
        # written); its P -> T ones are not made
        to_t = [] if t.copy else to_t_all
        if t.kind == "runs":
            shard_at = {s: off for s, off, _ in t.sources}
            for s, so, fo, n in t.runs.to_full:
                to_p.append(Piece(n, (s, shard_at[s] + so), ((t.rank, base + fo),)))
            for fo, n, dsts in t.runs.to_shards:
                to_t.append(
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
            to_t.append(
                Piece(t.nbytes, (t.rank, base), tuple((r, o) for r, o, _ in t.sources))
            )
            continue
        c = 0
        for r, off, n in t.sources:
            to_p.append(Piece(n, (r, off), ((t.rank, base + c),)))
            to_t.append(Piece(n, (t.rank, base + c), ((r, off),)))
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
    merged: dict[tuple, list] = {}
    for pc in to_p:
        merged.setdefault((pc.src, pc.nbytes), []).extend(pc.dsts)
    to_p = [Piece(n, src, tuple(d)) for (src, n), d in merged.items()]
    kw = {"max_sends": max_sends, "max_recvs": max_recvs, **plan_kw}
    return SwitchPlan(
        arena_bytes,
        p_off,
        plan_with_least_scratch(to_p, arena_bytes, chunk_bytes, **kw),
        plan_with_least_scratch(to_t_all, arena_bytes, chunk_bytes, **kw),
        permutes,
        t_uncovered,
    )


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

    def permute(fn) -> None:
        for pm in plan.permutes:
            region = arenas[pm.rank][pm.offset : pm.offset + pm.bmap.nbytes]
            fn(region, pm.bmap, torch.empty_like(region))

    if to == "p":
        moves(plan.to_p)
        permute(to_full)
    elif to == "t":
        permute(to_concat)
        moves(plan.to_t)
    else:
        raise ValueError(to)
