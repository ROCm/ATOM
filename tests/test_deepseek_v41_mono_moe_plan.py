# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""I3 (DESIGN_v3 4.9) for the V4.1 mono K2b: for any routing, every ug flag a
down round polls is one an ug task writes this step and announces that slot's
MID rows, and those rows cover every pick of the slot. The functions under
test are the ones the kernel calls (``mono/moe_plan.py``); the route table is
built by ``stage_route``'s rules."""

import random

import pytest

from atom.models.deepseek_v41.mono import moe_plan as mplan
from atom.models.deepseek_v41.mono.kernels.dims import UG_PART, Dims


def route_table(counts):
    """``stage_route``'s table from each used expert's pick count, in slot order:
    slot_first, tile_first (one past the last slot: the totals) and tile_slot."""
    slot_first, tile_first, tile_slot = [0], [0], []
    for u, n in enumerate(counts):
        slot_first.append(slot_first[-1] + n)
        tiles = mplan.pick_tiles(n)
        tile_first.append(tile_first[-1] + tiles)
        tile_slot += [u] * tiles
    return slot_first, tile_first, tile_slot


def routings(tokens, experts, topk, n=60):
    """Random routings (each token picks ``topk`` distinct experts), the
    concentrated one (every token the same experts) among them."""
    rng = random.Random(tokens * 1000 + experts)
    out = [[tokens] * topk]
    for _ in range(n):
        pool = rng.randrange(topk, experts + 1)
        hits = {}
        for _ in range(tokens):
            for e in rng.sample(range(pool), topk):
                hits[e] = hits.get(e, 0) + 1
        out.append([hits[e] for e in sorted(hits)])
    return out


def ug_writes(counts, ug_parts, multi):
    """flag -> (slot, its pick rows) of every ug task the step runs."""
    slot_first, tile_first, tile_slot = route_table(counts)
    units = tile_first[-1] if multi else len(counts)
    writes = {}
    for task in range(mplan.ug_tasks(units, ug_parts)):
        unit, part = task // ug_parts, task % ug_parts
        assert mplan.ug_flag(unit, part, ug_parts) == task
        if multi:
            u = tile_slot[unit]
            first = mplan.tile_pick0(slot_first[u], unit, tile_first[u])
            rows = range(first, min(first + mplan.TILE, slot_first[u + 1]))
        else:
            u = unit
            rows = range(slot_first[u], slot_first[u + 1])
        writes[task] = (u, set(rows))
    return writes


def down_polls(counts, u, ug_parts, multi, slot_tiles, polled_tile=mplan.polled_tile):
    """The flags a down round polls for slot u (``_down_ug_flag``)."""
    _, tile_first, _ = route_table(counts)
    if not multi:
        return {mplan.ug_flag(u, p, ug_parts) for p in range(ug_parts)}
    tiles = tile_first[u + 1] - tile_first[u]
    return {
        mplan.ug_flag(polled_tile(tile_first[u], tiles, j), p, ug_parts)
        for j in range(slot_tiles)
        for p in range(ug_parts)
    }


SHAPES = [(384, 6), (128, 3)]  # the target's routed experts, the draft's


def parts(tp, ug_groups):
    return mplan.ug_parts(Dims(tp).inter_real // UG_PART, ug_groups)


@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("ug_groups", [1, 2])
@pytest.mark.parametrize("tokens", [6, 12, 16, 18, 24, 40, 48])
@pytest.mark.parametrize("experts,topk", SHAPES)
def test_every_polled_flag_is_written_for_its_slot(
    tp, ug_groups, tokens, experts, topk
):
    ug_parts = parts(tp, ug_groups)
    multi = tokens > mplan.TILE
    slot_tiles = mplan.pick_tiles(tokens)
    for counts in routings(tokens, experts, topk):
        slot_first, _, _ = route_table(counts)
        writes = ug_writes(counts, ug_parts, multi)
        for u in range(len(counts)):
            polled = down_polls(counts, u, ug_parts, multi, slot_tiles)
            assert polled <= set(writes), (counts, u)
            assert {writes[f][0] for f in polled} == {u}, (counts, u)
            rows = set().union(*(writes[f][1] for f in polled))
            assert rows >= set(range(slot_first[u], slot_first[u + 1])), (counts, u)


def test_unclamped_tile_polls_the_next_slots_flags():
    """Positive control: a slot's j-th tile without the clamp to its last runs
    into the next slot's tiles past one token tile."""

    def unclamped(tile_first, tiles, j):
        return tile_first + j

    ug_parts, tokens = parts(4, 2), 24
    counts = [1, tokens]  # slot 0: one tile of the two a slot may have
    writes = ug_writes(counts, ug_parts, multi=True)
    polled = down_polls(
        counts, 0, ug_parts, True, mplan.pick_tiles(tokens), polled_tile=unclamped
    )
    assert {writes[f][0] for f in polled if f in writes} != {0}


def run_cover(runs, n, task_parts=mplan.run_parts):
    """Each part of ``runs`` runs of ``n`` parts (a run's first part run n,
    ``moe.ug_tile_coords``) as many times as the by-XCD tasks compute it: a
    whole run once, then each run again as ``n`` pieces (``moe.xcd_task``'s
    tail), the pieces' parts counted apart."""
    whole, pieces = {}, {}
    for run in range(runs):
        for p, live in task_parts(run * n, 0, True, n):
            if live:
                whole[p] = whole.get(p, 0) + 1
        for off in range(n):
            for p, live in task_parts(run * n, off, False, n):
                if live:
                    pieces[p] = pieces.get(p, 0) + 1
    return whole, pieces


@pytest.mark.parametrize("tp", [1, 2, 4])
@pytest.mark.parametrize("ug_groups", [1, 2])
@pytest.mark.parametrize("n", [1, 2])
def test_run_tasks_cover_every_part_once(tp, ug_groups, n):
    """Expert parallel (TP 1: the whole width) and TP: a whole run's task and
    a tail run's piece tasks each compute every part of the run exactly once,
    so a tile's runs cover its ``ug_parts`` parts -- whether the task's x is
    resident in LDS or gathered (``moe.ug_tile_run``: one rule for both)."""
    ug_parts = parts(tp, ug_groups)
    if ug_parts % n:
        pytest.skip("runs of n parts only where n divides the parts")
    want = {p: 1 for p in range(ug_parts)}
    whole, pieces = run_cover(ug_parts // n, n)
    assert whole == want
    assert pieces == want


def test_first_part_only_misses_a_runs_parts():
    """Positive control: a task computing its run's first part alone (the
    resident branch before 2026-11-30) leaves every run's other part unset."""

    def first_only(part, off, whole, n):
        return [(part, True)]

    whole, pieces = run_cover(4, 2, task_parts=first_only)
    assert whole != {p: 1 for p in range(8)}
    assert pieces != {p: 1 for p in range(8)}


# down by unit's hidden blocks a pick tile (``moe.DOWN_UNIT_BLOCKS``) and the
# pick tiles a unit takes at most (``moe.DOWN_TILE_GROUP``)
DOWN_UNIT_BLOCKS, DOWN_TILE_GROUP = 20, 2


@pytest.mark.parametrize(
    "n,lo,count",
    [(1, 0, 5), (7, 3, 2), (7, 3, 30), (13, 0, 26), (13, 5, 8), (5, 9, 40)],
)
def test_tile_major_takes_a_range_once_tile_by_tile(n, lo, count):
    """The tile-major order of an XCD's range is a permutation of it whose
    tiles never go back (a range of one major: in place)."""
    order = [mplan.tile_major(i, lo, count, n) for i in range(count)]
    assert sorted(order) == list(range(lo, lo + count))
    tiles = [f % n for f in order]
    assert tiles == sorted(tiles)


def by_xcd_ug(counts, ug_parts, p):
    """Down by unit's ug tasks as the kernel takes them (``moe.ug_xcd_next``):
    each XCD's range of the part-major runs, tile by tile, its tail runs as
    pieces -> (flag -> times written, each XCD's tiles in its order)."""
    _, tile_first, _ = route_table(counts)
    n, runs_a_tile = tile_first[-1], ug_parts // p
    written, orders = {}, []
    for x in range(mplan.XCDS):
        lo, runs = mplan.xcd_range(n * runs_a_tile, x)
        order = []
        for j in range(mplan.xcd_tasks(runs, p)):
            run, off, whole = mplan.xcd_task(j, runs, p)
            task = mplan.tile_major(run, lo, runs, n)
            tile, part = task % n, task // n * p
            order.append(tile)
            for q, live in mplan.run_parts(part, off, whole, p):
                if live:
                    f = mplan.ug_flag(tile, q, ug_parts)
                    written[f] = written.get(f, 0) + 1
        orders.append(order)
    return written, orders


@pytest.mark.parametrize("ug_groups", [1, 2])
@pytest.mark.parametrize("tokens", [8, 16, 24, 48, 96, 160, 288])
def test_down_unit_waits_on_flags_written_for_its_picks(ug_groups, tokens):
    """I3 for down by unit (expert parallel: an expert's whole width): every
    (tile, part) flag is written exactly once by the by-XCD ug tasks, each
    XCD's tiles in order; every down unit's flags (``unit_flags``) are among
    them, its tiles' rows cover the picks it reads, and the units' tile-major
    order takes every unit once."""
    ug_parts = parts(1, ug_groups)
    p = 2 if ug_parts % 2 == 0 else 1
    for counts in routings(tokens, 384, 6, n=20):
        slot_first, tile_first, tile_slot = route_table(counts)
        n = tile_first[-1]
        written, orders = by_xcd_ug(counts, ug_parts, p)
        assert written == {f: 1 for f in range(n * ug_parts)}, counts
        assert all(o == sorted(o) for o in orders)
        units = []
        for x in range(mplan.XCDS):
            lo, count = mplan.xcd_range(n * DOWN_UNIT_BLOCKS, x)
            order = [mplan.tile_major(j, lo, count, n) for j in range(count)]
            assert [f % n for f in order] == sorted(f % n for f in order)
            units += order
        assert sorted(units) == list(range(n * DOWN_UNIT_BLOCKS))
        for v in range(n):
            u = tile_slot[v]
            if (v - tile_first[u]) % DOWN_TILE_GROUP:
                continue
            first = mplan.tile_pick0(slot_first[u], v, tile_first[u])
            count = slot_first[u + 1] - first
            flag0, flags = mplan.unit_flags(v, count, ug_parts, DOWN_TILE_GROUP)
            polled = range(flag0, flag0 + flags)
            assert set(polled) <= set(written)
            tiles = {f // ug_parts for f in polled}
            assert {tile_slot[t] for t in tiles} == {u}
            rows = set().union(
                *(range(mplan.tile_pick0(slot_first[u], t, tile_first[u]),
                        mplan.tile_pick0(slot_first[u], t, tile_first[u]) + mplan.TILE)
                  for t in tiles)
            )  # fmt: skip
            read = range(first, first + min(DOWN_TILE_GROUP * mplan.TILE, count))
            assert rows >= set(read), (counts, v)


def test_one_tile_flags_miss_a_two_tile_unit():
    """Positive control: the unit of a 32-pick slot (two tiles, one group)
    waiting as if a group were one tile announces only its first tile's
    rows, not the 32 it reads."""
    ug_parts = parts(1, 2)
    read = set(range(DOWN_TILE_GROUP * mplan.TILE))
    for group, covered in ((1, False), (DOWN_TILE_GROUP, True)):
        flag0, flags = mplan.unit_flags(0, 32, ug_parts, group)
        tiles = {f // ug_parts for f in range(flag0, flag0 + flags)}
        rows = {t * mplan.TILE + r for t in tiles for r in range(mplan.TILE)}
        assert (rows >= read) is covered
