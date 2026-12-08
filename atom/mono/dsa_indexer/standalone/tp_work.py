# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Request metadata and rank-local contiguous windows of the actual layer."""

import flydsl.expr as fx
from flydsl.expr import range_constexpr

from atom.mono.device.ops import (
    ld_i32,
    traced,
    uniform,
    wave_incl_scan,
    wave_sum,
)
from atom.mono.dsa_indexer.standalone import plan as ip
from atom.mono.dsa_indexer.standalone import tp_plan as tp
from atom.mono.dsa_indexer.standalone.lanes import wave_max


@traced
def row_work(c, row):
    request = ld_i32(c["args"]["ix_meta"], row * 4)
    last = ld_i32(c["args"]["ix_meta"], row * 4 + 2)
    raw = ld_i32(c["args"]["ibound"], row)
    request_bound = ld_i32(c["args"]["ibound"], fx.max(last, 0))
    mode = tp.work_kind(
        request_bound,
        c["ix_total"],
        c["ix_requests"],
        c["world"],
        c["ix_local"],
        tp.short_ctx(c["S"]),
    )
    mode = (request >= 0).select(mode, fx.Int32(tp.LOCAL))
    first, count = tp.key_window(
        raw, request_bound, fx.max(request, 0), c["world"], c["rank"], mode
    )
    count = (request >= 0).select(count, fx.Int32(0))
    return mode, request % c["world"], first, count


def initialize(c):
    if c["S"] > 64:
        return _initialize_wide(c)
    return _initialize_one(c)


@traced
def _initialize_wide(c):
    """`initialize` past one wave: the tiles' sums and maxima combined."""
    lane, s = c["lane"], c["S"]
    meta = c["args"]["ix_meta"]
    bound = c["args"]["ibound"]
    total = fx.Int32(0)
    long_first = fx.Int32(0)
    for tile in range_constexpr(-(-s // 64)):
        r = lane + 64 * tile
        row = fx.min(r, s - 1)
        request = ld_i32(meta, row * 4)
        first = ld_i32(meta, row * 4 + 1)
        last = ld_i32(meta, row * 4 + 2)
        live = (r < s) & (request >= 0)
        start = live & (r == first)
        request_bound = ld_i32(bound, fx.max(last, 0))
        first_bound = ld_i32(bound, fx.max(first, 0))
        total = total + uniform(wave_sum(start.select(request_bound, fx.Int32(0))))
        long_first = fx.max(
            long_first,
            uniform(wave_max((start & (first_bound > tp.short_ctx(s))).select(1, 0))),
        )
    c["ix_total"] = total
    c["ix_requests"] = uniform(ld_i32(meta, 3)) & 0xFFFF
    c["ix_local"] = long_first == 0


@traced
def _initialize_one(c):
    s = c["S"]
    lane = c["lane"]
    row = fx.min(lane, c["S"] - 1)
    meta = c["args"]["ix_meta"]
    request = ld_i32(meta, row * 4)
    first = ld_i32(meta, row * 4 + 1)
    last = ld_i32(meta, row * 4 + 2)
    bound = c["args"]["ibound"]
    live = (lane < c["S"]) & (request >= 0)
    start = live & (lane == first)
    request_bound = ld_i32(bound, fx.max(last, 0))
    first_bound = ld_i32(bound, fx.max(first, 0))
    c["ix_total"] = uniform(wave_sum(start.select(request_bound, fx.Int32(0))))
    c["ix_requests"] = uniform(ld_i32(meta, 3)) & 0xFFFF
    c["ix_local"] = (
        uniform(wave_max((start & (first_bound > tp.short_ctx(s))).select(1, 0))) == 0
    )


def initialize_scores(c):
    if c["S"] > 64:
        return _initialize_scores_wide(c)
    return _initialize_scores_one(c)


@traced
def _initialize_scores_wide(c):
    """`initialize_scores` past one wave: ``ix_active_tiles`` (row, active,
    0-based rank among the active rows) a tile, the ranks carried across."""
    initialize(c)
    lane, s = c["lane"], c["S"]
    bound = c["args"]["ibound"]
    carry = fx.Int32(0)
    tiles = []
    for tile in range_constexpr(-(-s // 64)):
        r = lane + 64 * tile
        row = fx.min(r, s - 1)
        live = (r < s) & (ld_i32(c["args"]["ix_meta"], row * 4) >= 0)
        mode, owner, _offset, count = row_work(c, row)
        active = (
            live
            & ((mode != tp.OWNED) | (owner == c["rank"]))
            & (count > 0)
            & (ld_i32(bound, row) > ip.TOPK)
        )
        one = active.select(1, 0)
        tiles.append((r, active, wave_incl_scan(one, lane) - 1 + carry))
        carry = carry + uniform(wave_sum(one))
    c["ix_active_rows"] = carry
    c["ix_active_tiles"] = tiles


@traced
def _initialize_scores_one(c):
    initialize(c)
    lane = c["lane"]
    row = fx.min(lane, c["S"] - 1)
    live = (lane < c["S"]) & (ld_i32(c["args"]["ix_meta"], row * 4) >= 0)
    bound = c["args"]["ibound"]
    mode, owner, _offset, count = row_work(c, row)
    active = (
        live
        & ((mode != tp.OWNED) | (owner == c["rank"]))
        & (count > 0)
        & (ld_i32(bound, row) > ip.TOPK)
    )
    c["ix_active_rows"] = uniform(wave_sum(active.select(1, 0)))
    c["ix_active_prefix"] = wave_incl_scan(active.select(1, 0), lane) - 1
    c["ix_active"] = active
