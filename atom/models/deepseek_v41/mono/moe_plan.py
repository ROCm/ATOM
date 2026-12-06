# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Every per-step decision of which K2b ug flags (UGF) and intermediate rows
(MID) the ug stage writes and the down stage reads, defined once (DESIGN_v3
4.9, I3), the way ``index_plan`` does the indexer's.

The route table (``stage_route``) gives each expert with picks a slot of U, its
picks a run from ``slot_first``, and, past one token tile, its picks tiles of
``TILE`` from ``tile_first`` (each tile's slot ``tile_slot``). An ug task covers
a unit -- a slot, or past one token tile a pick tile -- and one of ``ug_parts`` parts
of the intermediate; its flag is ``ug_flag``. A down round polls each of its
slots' flags (``polled_tile`` its tiles) before it reads their MID rows. Called
by the kernel on traced Int32 and by the CPU property test on Python ints.
"""

from atom.models.deepseek_v41.mono import index_plan as ip
from atom.mono.plan.arith import sel
from atom.mono.plan.execution import BLOCKS, XCDS

TILE = 16  # picks a pick tile: an MFMA's N
# the CTAs of an XCD (CTA bid on XCD bid % XCDS)
XCD_CTAS = BLOCKS // XCDS


def pick_tiles(count):
    """A slot's pick tiles: its ``count`` picks, ``TILE`` a tile."""
    return ip.cdiv(count, TILE)


def ug_parts(groups, ug_groups):
    """A unit's ug parts: the expert's ``groups`` FP4 groups of its real width,
    ``ug_groups`` a part. A part wholly in the padding is not run: MID's padded
    columns stay the step's zeros, against zero weights in down."""
    return ip.cdiv(groups, ug_groups)


def ug_flag(unit, part, ug_parts):
    """The UGF pair of ug task (``unit``, ``part``), ``ug_parts`` parts a unit."""
    return unit * ug_parts + part


def ug_tasks(units, ug_parts):
    """A step's ug tasks: every part of each of its ``units``."""
    return units * ug_parts


def run_parts(first, off, whole, n, step=1):
    """The parts an ug task of a run of ``n`` adjacent parts from ``first``
    computes, ``step`` apart (a part's first FP4 group: ``ug_groups``), each
    as (part, live): a whole run's every part, a piece (not ``whole``) its
    part ``off`` alone (``moe.xcd_task``); a task of one part (``n`` 1) that
    part. The first is always live; ``whole`` may be traced."""
    if n == 1:
        return [(first, True)]
    base = first + off * step
    return [(base, True)] + [(base + k * step, whole) for k in range(1, n)]


def xcd_range(total, xcd):
    """XCD ``xcd``'s contiguous range of ``total`` tasks: (first, count)."""
    per = (total + XCDS - 1) // XCDS
    lo = xcd * per
    return lo, ip.imax(ip.imin(per, total - lo), 0)


def xcd_tail(runs, p):
    """Of an XCD's ``runs`` (``p`` pieces each), the last ones split into a
    task a piece: about a piece a CTA of the XCD, the stage's last round (a
    run each left the CTAs a run apart, and the next stage waits on every
    CTA)."""
    return ip.imin(runs, XCD_CTAS // p) if p > 1 else 0


def xcd_tasks(runs, p):
    """An XCD's queue length: its whole runs, then its tail's pieces."""
    return runs + xcd_tail(runs, p) * (p - 1)


def xcd_task(j, runs, p):
    """An XCD's task j (``xcd_tasks``): (run, piece, whole) -- a whole run j,
    or past them piece ``piece`` of a tail run."""
    assert p & (p - 1) == 0
    head = runs - xcd_tail(runs, p)
    tail = j >= head
    s = ip.imax(j - head, 0)
    run = sel(tail, head + (s >> (p.bit_length() - 1)), j)
    return run, sel(tail, s & (p - 1), 0), j < head


def tile_major(i, lo, count, n):
    """The ``i``-th of an XCD's tasks ``lo`` .. ``lo + count`` of a stage
    numbered major * ``n`` + tile (``moe.ug_tile_coords``: a run of parts,
    ``moe.down_unit``: a hidden block, then the pick tile), taken tile by tile
    -- each tile's tasks of the range in major order -- so the step's tiles
    complete in order on every XCD and a down unit waits only on its own
    tile's ug flags (``unit_flags``). -> the task's number.

    The range: the first major's tiles from ``t0``, ``m`` whole majors, the
    last major's tiles up to ``t1`` (one major alone: in place). Tile v holds
    m + [v >= t0] + [v <= t1] of its tasks, so the tiles before v hold a sum
    linear in three segments, split at t0 and t1 + 1."""
    r0 = lo // n
    t0 = lo - r0 * n
    last = lo + count - 1
    r1 = last // n
    t1 = last - r1 * n
    m = ip.imax(r1 - r0 - 1, 0)
    early = t0 <= t1 + 1
    a = sel(early, t0, t1 + 1)
    b = sel(early, t1 + 1, t0)
    # tasks a tile: m + 1 below a, m + 2 (early) or m between, m + 1 from b
    s2 = sel(early, m + 2, m)
    pa = (m + 1) * a
    pb = pa + s2 * (b - a)
    v1 = i // (m + 1)
    v2 = a + (i - pa) // ip.imax(s2, 1)
    v3 = b + (i - pb) // (m + 1)
    first, middle = i < pa, i < pb
    v = sel(first, v1, sel(middle, v2, v3))
    q = sel(
        first,
        i - v1 * (m + 1),
        sel(middle, i - pa - (v2 - a) * s2, i - pb - (v3 - b) * (m + 1)),
    )
    major = sel(v >= t0, r0, r0 + 1) + q
    return sel(r0 == r1, lo + i, major * n + v)


def unit_flags(tile, count, ug_parts, group):
    """The ug flags a down unit of ``tile`` waits on: its group's tiles' every
    part, contiguous from ``tile``'s first -- the tile and (``count`` picks of
    its slot from the tile's first past ``TILE``) the next ones, ``group`` at
    most (``moe.down_unit_lead``). -> (first flag, flags)."""
    return ug_flag(tile, 0, ug_parts), ip.imin(group, pick_tiles(count)) * ug_parts


def tile_pick0(slot_first, tile, tile_first):
    """Pick tile ``tile``'s first pick, its slot's picks from ``slot_first`` and
    tiles from ``tile_first``."""
    return slot_first + (tile - tile_first) * TILE


def polled_tile(tile_first, tiles, j):
    """The pick tile a down round polls as a slot's ``j``-th, the slot's
    ``tiles`` tiles from ``tile_first``: the last past them."""
    return tile_first + ip.imin(j, tiles - 1)
