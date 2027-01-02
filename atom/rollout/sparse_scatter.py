# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Device-only TP filtering, address mapping and BF16 bit updates."""

import triton
import triton.language as tl


@triton.jit
def _scatter(
    dst,
    positions,
    values,
    count,
    stride,
    start,
    width,
    offset,
    ADD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lanes = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = lanes < count
    pos = tl.load(positions + lanes, valid, other=0)
    # Row parallel shards own a range in each input row. Column parallel
    # and packed shards are the same operation with just one such row.
    row = pos // stride
    col = pos - row * stride - start
    owned = valid & (col >= 0) & (col < width)
    target = dst + row * width + col + offset
    value = tl.load(values + lanes, owned, other=0)
    if ADD:
        value = value + tl.load(target, owned, other=0)
    tl.store(target, value, owned)


def scatter(words, positions, values, shard, additive):
    # Caller has checked bounds and uniqueness, and fenced earlier readers.
    n = positions.numel()
    _scatter[(triton.cdiv(n, 256),)](
        words,
        positions,
        values,
        n,
        shard.stride,
        shard.start,
        shard.width,
        shard.offset,
        ADD=additive,
        BLOCK=256,
    )


# Varying patch lengths must not trigger alignment-based JIT variants.
@triton.jit(do_not_specialize=["count"])
def _scatter_many(
    table,
    positions,
    values,
    count,
    entries,
    LEVELS: tl.constexpr,
    ADD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lanes = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = lanes < count
    pos = tl.load(positions + lanes, valid, other=0)
    # The table covers a contiguous bucket and starts at word zero.
    # Find the last start <= pos. Only local, verified pointers enter it.
    slot = tl.full((BLOCK,), 0, tl.int32)
    for i in tl.static_range(LEVELS):
        candidate = slot + (1 << (LEVELS - 1 - i))
        start = tl.load(table + 2 * candidate, candidate < entries, other=-1)
        slot = tl.where((candidate < entries) & (start <= pos), candidate, slot)
    base = tl.load(table + 2 * slot)
    addr = tl.load(table + 2 * slot + 1)
    target = tl.cast(addr, tl.pointer_type(tl.int16)) + (pos - base)
    value = tl.load(values + lanes, valid, other=0)
    if ADD:
        value = value + tl.load(target, valid, other=0)
    tl.store(target, value, valid)


def scatter_many(table, positions, values, additive):
    n = positions.numel()
    entries = table.size(0)
    _scatter_many[(triton.cdiv(n, 256),)](
        table,
        positions,
        values,
        n,
        entries,
        LEVELS=(entries - 1).bit_length(),
        ADD=additive,
        BLOCK=256,
    )
