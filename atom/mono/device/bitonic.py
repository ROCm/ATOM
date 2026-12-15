# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Bitonic networks over one wave's lanes, an entry a lane -- no LDS, no
barrier, the same compare-exchanges whatever the data.

- ``wave_sort``: the wave's 64 signed 64-bit keys in descending order (lane 0
  the largest), exchanged by xor shuffles;
- ``wave_merge_top``: the 64 largest of two such sorted waves' entries,
  sorted: c_i = max(a_i, b_{63 - i}) is bitonic and holds them, then one
  bitonic merge;
- ``wave_sort_ascending``: i32 keys ascending within each run of 32 or 64
  lanes, exchanged by DPP and the permlane swaps.
"""

import flydsl.expr as fx
from flydsl.expr import range_constexpr

from atom.mono.device.ops import (
    dpp_i32,
    i64_of,
    i64_words,
    lane_gather,
    permlane_swap,
    xshfl,
)

LANES = 64


def _partner(v, j):
    """Lane ``lane ^ j``'s 64-bit value."""
    lo, hi = i64_words(v)
    return i64_of(xshfl(lo, j), xshfl(hi, j))


def _exchange(v, lane, j, desc):
    """One compare-exchange of the pair (lane, lane ^ j): the lower lane keeps
    the larger where ``desc`` (the pair's block sorts descending), else the
    smaller."""
    other = _partner(v, j)
    lower = (lane & j) == 0
    keep_max = (lower & desc) | (~lower & ~desc)
    return keep_max.select(fx.max(v, other), fx.min(v, other))


def _merge(v, lane):
    """A bitonic wave sorted descending: strides 32 .. 1, the lower lane of
    each pair the larger."""
    for j in (32, 16, 8, 4, 2, 1):
        other = _partner(v, j)
        v = ((lane & j) == 0).select(fx.max(v, other), fx.min(v, other))
    return v


def wave_sort(v, lane):
    """The wave's 64 entries (``v``, a lane's) sorted descending."""
    for k in (2, 4, 8, 16, 32):
        # blocks of k alternate in direction, then the whole wave descends
        desc = (lane & k) == 0
        j = k // 2
        for _ in range_constexpr(k.bit_length() - 1):
            v = _exchange(v, lane, j, desc)
            j //= 2
    return _merge(v, lane)


def wave_merge_top(a, b, lane):
    """The 64 largest of two waves' entries, each sorted descending, sorted
    descending."""
    lo, hi = i64_words(b)
    rev = fx.Int32(LANES - 1) - lane
    b_rev = i64_of(lane_gather(lo, rev), lane_gather(hi, rev))
    return _merge(fx.max(a, b_rev), lane)


def _swap_min_max(x, off):
    """(min, max) of x and lane ``lane ^ off``'s x, off 16 or 32: a
    v_permlane*_swap gives a lane its own value and its partner's."""
    a, b = permlane_swap(off, x, x)
    return fx.min(a, b), fx.max(a, b)


def wave_sort_ascending(x, lane, size):
    """The wave's i32 keys sorted ascending in lane order within each run of
    ``size`` (32 or 64) lanes: a bitonic network in its flip form, every
    compare ascending (a block's first step compares lane i with i ^ (k - 1),
    the lower lane keeping the min, then the half-cleaners i ^ j). Partners by
    DPP within a row (quad perms, row mirrors, row shifts) and the permlane
    swaps across rows."""
    k = 2
    while k <= size:
        low = (lane & (k // 2)) == 0
        if k == 2:
            p = dpp_i32(x, 0xB1)  # lane ^ 1
        elif k == 4:
            p = dpp_i32(x, 0x1B)  # quad mirror: lane ^ 3
        elif k == 8:
            p = dpp_i32(x, 0x141)  # half-row mirror: lane ^ 7
        else:
            p = dpp_i32(x, 0x140)  # row mirror: lane ^ 15
            if k >= 32:
                a, b = permlane_swap(16, p, p)
                p = ((lane & 16) != 0).select(a, b)  # lane ^ 31
            if k == 64:
                a, b = permlane_swap(32, p, p)
                p = ((lane & 32) != 0).select(a, b)  # lane ^ 63
        x = low.select(fx.min(x, p), fx.max(x, p))
        j = k // 4
        while j >= 1:
            low = (lane & j) == 0
            if j >= 16:
                mn, mx = _swap_min_max(x, j)
            elif j >= 4:
                # the lower lane's partner j above it (row_shl), the upper's
                # j below (row_shr)
                mn = fx.min(x, dpp_i32(x, 0x100 + j))
                mx = fx.max(x, dpp_i32(x, 0x110 + j))
            else:
                p = dpp_i32(x, 0xB1 if j == 1 else 0x4E)  # lane ^ 1, lane ^ 2
                mn, mx = fx.min(x, p), fx.max(x, p)
            x = low.select(mn, mx)
            j //= 2
        k *= 2
    return x
