# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""An indexer's key walk: one wave's stream of key steps over a piece of
query rows, model-free.

A wave walks ``count`` steps, each ``tiles`` key tiles; ``depth`` steps of
keys are in flight across the loop's back edge (each buffer refilled with the
keys ``depth`` steps on right after its step's MFMAs), the pages a trip
further ahead. A step scores one row at a time: the row's MFMAs over the
step's tiles in one burst at raised priority, then the row's combine of each
tile -- one row's MFMA results live at once, not one tile's of every row.
What the walk does not know -- the rows (how many, where they live), the key
format and its loads, the page table, the combine, where a step's logits go
-- is the model's (``WalkModel``). A SIMD's two waves split one stream of
steps by their measured step costs (``pair_split``).
"""

from collections.abc import Callable
from dataclasses import dataclass

import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl

from atom.mono.device.ops import traced


@dataclass(frozen=True)
class WalkModel:
    """A scorer's parts of the walk, each called where the walk emits it.

    depth / tiles / buffer: steps of keys in flight, key tiles a step, a
    step's carried words (its tiles and their scales);
    prologue(c) -> ctx: what a step computes before its rows (handed to
    ``burst`` and ``finish``);
    burst(ctx, row, kv, kvs) -> accs[tile]: a row's MFMAs over the tiles;
    combine(acc, row) -> logit: a (row, tile)'s value from its MFMA results;
    finish(ctx, rows, per_row, st): the step's logits, from every row's
    combined tiles (cross-lane, stores, block keys);
    early(page) -> tiles or None: a refill's tile addresses ahead of the
    step's MFMAs (None: none);
    load(page, early) -> (kv, kvs): a step's key tiles and scales;
    page(k) -> page: step k's page, read a trip ahead."""

    depth: int
    tiles: int
    buffer: int
    prologue: Callable
    burst: Callable
    combine: Callable
    finish: Callable
    early: Callable | None
    load: Callable
    page: Callable


@traced
def walk_step(c, model, rows, kv, kvs, st, after_mfmas):
    """Step st of every row off its key tiles ``kv`` / scales ``kvs``;
    ``after_mfmas`` once the last row's MFMAs have read the keys."""
    ctx = model.prologue(c)
    per_row = []
    for r in range_constexpr(len(rows)):
        # raised while a row's MFMAs issue, so the SIMD's other wave is not
        # interleaved into the burst
        rocdl.s_setprio(1)
        accs = model.burst(ctx, rows[r], kv, kvs)
        rocdl.s_setprio(0)
        if const_expr(r == len(rows) - 1):
            rocdl.sched_barrier(0)
            after_mfmas()
            rocdl.sched_barrier(0)
        per_row.append([model.combine(accs[nt], rows[r]) for nt in range(model.tiles)])
    model.finish(ctx, rows, per_row, st)


@traced
def walk(c, model, rows, count, step_of, init, step=walk_step):
    """This wave's ``count`` steps ``step_of(k)`` of ``rows``, off the keys
    ``init`` holds in flight: ``depth`` buffers of ``buffer`` words, then the
    ``depth`` pages of the next trip. ``step(c, model, rows, kv, kvs, st,
    after_mfmas)`` scores one step (``walk_step``: the model's burst /
    combine / finish; a scorer whose step does not split that way passes its
    own, the loop staying this one)."""
    depth, buffer, tiles = model.depth, model.buffer, model.tiles
    # (names bound out here must not be rebound in the loop body, or the
    # rewriter carries them as loop state)
    trips = count // depth
    for j, state in range(0, fx.Int64(trips), 1, init=init):
        k0 = fx.Int32(j) * depth
        pages_in = [state[depth * buffer + i] for i in range(depth)]
        bufs, pages = [], []
        for i in range_constexpr(depth):
            k = k0 + i
            # the refill's tiles' addresses ahead of this step's MFMAs, their
            # wait behind them (``early``; None where the model has none)
            early = None
            if const_expr(model.early is not None):
                early = model.early(
                    (k + depth < count).select(pages_in[i], fx.Int32(0))
                )

            def refill(
                i=i, k=k, pages_in=pages_in, bufs=bufs, pages=pages, early=early
            ):
                page = (k + depth < count).select(pages_in[i], fx.Int32(0))
                kv, kvs = model.load(page, early)
                bufs.append(kv + [kvs])
                pages.append(model.page(k + 2 * depth))

            mine = [state[i * buffer + e] for e in range(buffer)]
            step(c, model, rows, mine[:tiles], mine[tiles], step_of(k), refill)
        out = []
        for b in bufs:
            out += b
        carried = yield out + pages

    tail = count - trips * depth
    for i in range_constexpr(depth - 1):
        if fx.Int32(i) < tail:
            mine = [carried[i * buffer + e] for e in range(buffer)]
            step(
                c, model, rows, mine[:tiles], mine[tiles], step_of(trips * depth + i),
                lambda: None,
            )  # fmt: skip


def pair_split(n, older, younger, depth):
    """The older wave's share of a SIMD pair's ``n`` (>= 0) steps, ``lo`` =
    n younger / (older + younger) rounded down or one more, ``older`` and
    ``younger`` the waves' relative times a step (their sum a power of two:
    a shift, no division). A walk the pair's issue paces: whichever of the two
    ends the pair's later wave first. A walk of fewer than 2 ``depth`` steps,
    each wave's keys all in flight before its first step, its loads pace:
    ``lo``."""
    assert (older + younger).bit_count() == 1
    lo = (n * younger) >> (older + younger).bit_length() - 1
    end_lo = fx.max(lo * older, (n - lo) * younger)
    end_hi = fx.max((lo + 1) * older, (n - lo - 1) * younger)
    paced = (end_hi < end_lo) & (n >= 2 * depth)
    return paced.select(lo + 1, lo)
