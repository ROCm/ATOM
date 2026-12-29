# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Each row's work on this rank as the step's metadata wrote it
(``metadata._row_work``: decided once a step, ``tp_plan.reference_work`` its
host reference), and the score stage's active rows."""

import flydsl.expr as fx
from flydsl.expr import range_constexpr

from atom.mono.device.ops import (
    ld_i32,
    traced,
    uniform,
    wave_incl_scan,
    wave_sum,
)
from atom.mono.dsa_indexer import plan as ip
from atom.mono.dsa_indexer import tp_plan as tp


@traced
def row_work(c, row):
    """``row``'s (mode, owner rank, first key column, key count) on this rank:
    its ``tp_plan.IX_WORDS`` words in the layer's ratio's ``ix_meta``."""
    meta = c["args"]["ix_meta"]
    request = ld_i32(meta, row * tp.IX_WORDS)
    mode = ld_i32(meta, row * tp.IX_WORDS + 4)
    first = ld_i32(meta, row * tp.IX_WORDS + 5)
    count = ld_i32(meta, row * tp.IX_WORDS + 6)
    return mode, request % c["world"], first, count


def initialize_scores(c):
    if c["S"] > 64:
        return _initialize_scores_wide(c)
    return _initialize_scores_one(c)


@traced
def _initialize_scores_wide(c):
    """`initialize_scores` past one wave: ``ix_active_tiles`` (row, active,
    0-based rank among the active rows) a tile, the ranks carried across."""
    lane, s = c["lane"], c["S"]
    bound = c["args"]["ibound"]
    carry = fx.Int32(0)
    tiles = []
    for tile in range_constexpr(-(-s // 64)):
        r = lane + 64 * tile
        row = fx.min(r, s - 1)
        live = (r < s) & (ld_i32(c["args"]["ix_meta"], row * tp.IX_WORDS) >= 0)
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
    lane = c["lane"]
    row = fx.min(lane, c["S"] - 1)
    live = (lane < c["S"]) & (ld_i32(c["args"]["ix_meta"], row * tp.IX_WORDS) >= 0)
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
