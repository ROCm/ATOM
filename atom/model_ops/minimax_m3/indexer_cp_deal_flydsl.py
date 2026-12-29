# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The length-proportional deal of a context-parallel scorer's blocks over its
workgroups, computed inside the launch (FlyDSL, wave32).

A grid (requests, P) that gives every request P workgroups waits for the longest
context: its workgroups hold ceil(live / P) blocks while a short request's hold
one or none. Here the same requests x P workgroups are dealt over all the
requests' live blocks with one chunk size, the smallest whose chunks fit the
grid. ``indexer_cp_deal`` is this arithmetic on the host, with its proof and the
shapes it does not serve.

Every wave computes it from the step's own lengths, a request a lane, so a graph
replay deals its own step.
"""

import flydsl.expr as fx
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

WAVE = 32
WAVE_LOG2 = 5


def _lane_value(x, lane):
    """``x`` of lane ``lane`` (alike in every lane), for every lane."""
    return fx.Uint32(
        rocdl.readlane(T.i32, fx.as_ir_value(x), fx.as_ir_value(fx.Int32(lane)))
    )


def live_blocks(length, rank, world, local, blocks):
    """`indexer_cp_deal.live_blocks` on Int32: the blocks rank ``rank`` of
    ``world`` scores of a request of ``length`` tokens, at most ``local`` of the
    launch's ``blocks``."""
    zero = fx.Int32(0)
    held = (length + 127) // 128
    held = (held < blocks).select(held, blocks)
    live = (held - rank + (world - 1)) // world
    live = (live < zero).select(zero, live)
    return (live < local).select(live, local)


def deal_blocks(lens, batch, programs, live_of, xcds=1):
    """This workgroup's share, (request, length, start, count): it scores the
    request's live blocks [start, start + count), none (count 0) past the last
    chunk. Four Int32, alike in every lane of the workgroup.

    ``lens``: Int32 pointer to the [batch] lengths, batch <= 32; ``programs``: P of
    the grid (batch, P); ``live_of(length)``: the blocks to score of a request of
    that length (`live_blocks`); ``xcds``: the device's XCD count (a workgroup's
    linear id modulo it is its XCD), 1 to give chunk k to workgroup k.
    """
    zero, one = fx.Uint32(0), fx.Uint32(1)
    lane = fx.Int32(gpu.thread_id("x")) % WAVE
    on = lane < batch
    length = fx.Int32(lens[on.select(lane, fx.Int32(0))])
    live = on.select(fx.Uint32(live_of(length)), zero)
    groups = fx.Uint32(batch * programs)

    # The smallest chunk that fits is ceil(sum(live) / groups) or one more.
    total = live
    for d in range_constexpr(WAVE_LOG2):
        total = total + total.shuffle_xor(1 << d, WAVE)
    size = (_lane_value(total, 0) + groups - 1) // groups
    size = (size > one).select(size, one)
    # Each request's chunks at both sizes, a half-word each (all requests' are at
    # most groups + 2 batch), and their sums over the lanes up to its own.
    chunks = (live + size - 1) // size + ((live + size) // (size + 1)) * 65536
    ends, total = chunks, chunks
    for d in range_constexpr(WAVE_LOG2):
        other = total.shuffle_xor(1 << d, WAVE)
        ends = ends + ((lane & (1 << d)) != 0).select(other, zero)
        total = total + other
    used = _lane_value(total, 0)
    fits = (used & 0xFFFF) <= groups
    half = fits.select(zero, fx.Uint32(16))
    size = fits.select(size, size + 1)
    used = used.shrui(half) & 0xFFFF
    ends = ends.shrui(half) & 0xFFFF
    chunks = chunks.shrui(half) & 0xFFFF

    # Chunk k, in request order, goes to XCD k // per: an XCD's L2 then holds whole
    # runs of a score row. Where an XCD has no `per` workgroups (a nearly full grid
    # that is no multiple of the XCDs) chunk k is workgroup k's.
    x, y = fx.Uint32(gpu.block_id("x")), fx.Uint32(gpu.block_id("y"))
    chunk = y * fx.Uint32(batch) + x
    if xcds > 1:
        per = (used + (xcds - 1)) // xcds
        rank = chunk // xcds
        run = (rank < per).select((chunk % xcds) * per + rank, used)
        chunk = (per <= groups // xcds).select(run, chunk)

    dealt = chunk < used
    past = rocdl.ballot(T.i32, fx.as_ir_value(ends > chunk))
    at = fx.Int32(fx.cttz(fx.Int32(past))) & (WAVE - 1)  # the chunk's request
    start = (chunk - _lane_value(ends - chunks, at)) * size
    count = _lane_value(live, at) - start
    count = (count < size).select(count, size)
    return (
        at,
        fx.Int32(_lane_value(length, at)),
        fx.Int32(dealt.select(start, zero)),
        fx.Int32(dealt.select(count, zero)),
    )
