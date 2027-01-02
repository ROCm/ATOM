# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Stable GPU compaction for large BF16 buckets."""

import torch
import triton
import triton.language as tl


@triton.jit
def _count(src, old, counts, n, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    idx = block * BLOCK + tl.arange(0, BLOCK)
    valid = idx < n
    changed = tl.load(src + idx, valid, other=0) != tl.load(old + idx, valid, other=0)
    tl.store(counts + block, tl.sum(changed.to(tl.int32), 0))


@triton.jit
def _pack(src, old, ends, positions, values, n, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    start = tl.load(ends + block - 1, block > 0, other=0)
    if tl.load(ends + block) > start:
        idx = block * BLOCK + tl.arange(0, BLOCK)
        valid = idx < n
        words = tl.load(src + idx, valid, other=0)
        changed = words != tl.load(old + idx, valid, other=0)
        out = start + (tl.cumsum(changed.to(tl.int32), 0) - 1)
        tl.store(positions + out, idx, changed)
        tl.store(values + out, words, changed)


@triton.jit
def _bitmap(src, old, ends, data, n, bitmap_bytes, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    idx = block * BLOCK + lanes
    valid = idx < n
    words = tl.load(src + idx, valid, other=0)
    changed = words != tl.load(old + idx, valid, other=0)
    bits = changed.to(tl.int32) << (lanes % 8)
    packed = tl.sum(tl.reshape(bits, (BLOCK // 8, 8)), 1)
    byte = block * (BLOCK // 8) + tl.arange(0, BLOCK // 8)
    tl.store(data + byte, packed, byte < bitmap_bytes)

    start = tl.load(ends + block - 1, block > 0, other=0)
    out = start + (tl.cumsum(changed.to(tl.int32), 0) - 1)
    # The bitmap can end at an odd address. Write little-endian words
    # as bytes so that the payload needs neither padding nor a realign copy.
    ptr = data + bitmap_bytes + out.to(tl.int64) * 2
    tl.store(ptr, words & 255, changed)
    tl.store(ptr + 1, (words >> 8) & 255, changed)


def compact(current, previous, profile):
    """Scan block counts, then emit sorted sparse words directly to the wire."""
    words = current.view(torch.int16)
    old = previous.view(torch.int16)
    n = words.numel()
    block = 2048
    grid = (triton.cdiv(n, block),)
    with torch.cuda.device(words.device):
        counts = words.new_empty(grid, dtype=torch.int32)
        _count[grid](words, old, counts, n, block)
        ends = counts.cumsum(0, dtype=torch.int32)
        k = int(ends[-1].item())
        if not k:
            return "skip", current.new_zeros(1)
        bitmap_bytes = (n + 7) // 8
        bitmap = profile == "bitmap" or (
            profile in ("auto", "compact") and bitmap_bytes < 4 * k
        )
        if profile == "gap12d4" or (profile == "compact" and not bitmap):
            from . import gap12d4

            if 4 + 2 * k >= current.numel():
                return "full", current
            positions = words.new_empty(k, dtype=torch.int32)
            values = words.new_empty(k)
            _pack[grid](words, old, ends, positions, values, n, block)
            return gap12d4.select(profile, positions, values, old, current)
        if bitmap:
            size = bitmap_bytes + 2 * k
            if size >= current.numel():
                return "full", current
            data = current.new_empty(size)
            _bitmap[grid](words, old, ends, data, n, bitmap_bytes, block)
            return "bitmap", data
        if 6 * k >= current.numel():
            return "full", current
        data = current.new_empty(6 * k)
        positions = data[: 4 * k].view(torch.int32)
        values = data[4 * k :].view(torch.int16)
        _pack[grid](words, old, ends, positions, values, n, block)
        return "index32", data
