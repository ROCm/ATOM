# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A step's routing as per-expert token bitmaps in LDS, so every CTA derives
the same pick order whatever order its threads' writes land in: each pick
ORs its token's bit into its expert's bitmap (``mark_token``); an expert's
pick count is a popcount, and a pick's rank among its expert's picks the
bitmap's tokens below its own (``tokens_below``). A step whose picks fit one
wave lays out the same table from a sort of its lanes instead
(``wave_route_table``)."""

import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import math as fmath

from atom.mono.device.bitonic import wave_sort_ascending
from atom.mono.device.ops import ballot, dpp_i32, lanes_below, popcount, traced


def mark_token(mask, words: int, e, t) -> None:
    """Token t into expert e's bitmap (``words`` i32 an expert at LDS ``mask``)."""
    fx.llvm.atomic_or(
        mask + (e * words + t // 32), fx.Int32(1) << (t % 32), syncscope="workgroup"
    )


def tokens_below(mask, words: int, e, t):
    """The tokens below t in expert e's bitmap: token t's rank among e's picks."""
    rank = fx.Int32(0)
    for w in range_constexpr(words):
        lo = t - 32 * w
        keep = (lo >= 32).select(
            fx.Int32(-1),
            (lo > 0).select((fx.Int32(1) << fx.max(lo, 0)) - 1, fx.Int32(0)),
        )
        rank = rank + popcount(fx.ptr_load(mask + (e * words + w)) & keep)
    return rank


@traced
def wave_route_table(ids, mine, lane, n, rs, tab, pick_tiles):
    """The route table the token bitmaps lay out (``mark_token`` /
    ``tokens_below``) for a step's ``n`` picks a lane of one wave: lane p's
    pick p of expert ``ids`` where ``mine`` (an invalid pick enters no slot),
    laid out in LDS ``tab`` as ``rs`` places its words (``experts``,
    ``picks``, ``max_u``, ``order0``, ``first0``, ``expert_slot0``,
    ``multi``, ``slot_tiles``, ``tile_first0``, ``tile_slot0``); a slot's
    tiles ``pick_tiles(count)``.

    The picks' keys (expert, pick) sorted ascending (``wave_sort_ascending``)
    are the pick order, a slot's picks by token ascending as the bitmaps'
    ranks give them (a token picks an expert once): lane r holds the pick at
    position r. A slot starts where the expert changes; its slot is the
    starts below it (a ballot), and U, the slots' first positions and, past
    one token tile, their pick tiles follow from the starts' ballots. Each
    expert of U gets its slot (``expert_slot0``); the other experts' entries
    are not written."""
    valid = popcount(ballot(mine))
    # (expert, pick) keys, the other lanes' above every key
    key = mine.select(ids * 64 + lane, fx.Int32(rs.experts * 64))
    key = wave_sort_ascending(key, lane, 32 if n <= 32 else 64)
    e, pick = key >> 6, key & 63
    # sorted, the valid picks hold lanes 0 .. valid - 1
    mine = lane < valid
    # the previous position's expert (DPP wave_shr:1; lane 0 takes none)
    e_prev = dpp_i32(key, 0x138) >> 6
    start = mine & ((lane == 0) | (e != e_prev))
    starts = ballot(start)
    n_u = popcount(starts)
    below = lanes_below(starts, lane)
    slot = start.select(below, below - 1)
    if mine:
        fx.ptr_store(pick, tab + (rs.order0 + lane))
        fx.ptr_store(slot, tab + (2 * rs.picks + 1 + rs.max_u + pick))
    if start:
        fx.ptr_store(e, tab + (2 * n + 1 + slot))
        fx.ptr_store(lane, tab + (rs.first0 + slot))
        fx.ptr_store(slot, tab + (rs.expert_slot0 + e))
    if lane == 0:
        fx.ptr_store(n_u, tab + 2 * n)
        # the picks of U: every valid pick
        fx.ptr_store(valid, tab + (rs.first0 + n_u))
    if const_expr(rs.multi):
        # a slot's picks run to its last position: the next start's below,
        # or the last valid pick
        last = (starts >> 1) | (fx.Int64(1) << fx.Int64(fx.max(valid - 1, 0)))
        count = fx.Int32(fmath.cttz(last >> fx.Int64(lane))) + 1
        tiles = pick_tiles(count)
        # the slots' pick tiles below each start: a slot's 1 + its tiles
        # past each further TILE picks
        tf = below
        total = n_u
        for t in range_constexpr(1, rs.slot_tiles):
            more = ballot(start & (tiles > t))
            tf = tf + lanes_below(more, lane)
            total = total + popcount(more)
        if start:
            fx.ptr_store(tf, tab + (rs.tile_first0 + slot))
            for j in range_constexpr(rs.slot_tiles):
                if j < tiles:
                    fx.ptr_store(slot, tab + (rs.tile_slot0 + tf + j))
        if lane == 0:
            fx.ptr_store(total, tab + (rs.tile_first0 + n_u))
