# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Triton kernels behind ``gather.gather_units``; only GPU callers import them."""

import triton
import triton.language as tl


@triton.jit
def gather_unit_words(
    src,
    indices,
    dst,
    src_offsets,
    src_words,
    dst_words,
    BLOCK: tl.constexpr,
):
    """Program ``(u, b)`` fills block ``b`` of ``BLOCK`` words of output unit ``u``,
    word ``w`` from word ``src_offsets[w]`` of source unit ``indices[u]``."""
    unit = tl.program_id(0)
    word = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = word < dst_words
    block_id = tl.load(indices + unit).to(tl.int64)
    offset = tl.load(src_offsets + word, mask=mask)
    value = tl.load(src + block_id * src_words + offset, mask=mask)
    tl.store(dst + unit * dst_words + word, value, mask=mask)


@triton.jit
def gather_item_words(
    base,
    index,
    dst,
    items,
    BLOCK: tl.constexpr,
):
    """Program ``(j, b, i)`` fills block ``b`` of ``BLOCK`` words of unit ``j``
    of item ``i``, whose row of ``items`` (int64, ``gather.ITEM_WORDS`` a row)
    names its first ``index`` entry, its units, its source view's word from
    ``base``, the source unit words, its output word, the unit words, its
    offset table's word from ``base`` and whether the unit is whole. Unit ``j``
    is source unit ``index[first + j]``; its word ``w`` comes from word
    ``offsets[w]`` of that unit, or word ``w`` of a whole unit."""
    row = items + tl.program_id(2) * 8
    unit = tl.program_id(0)
    if unit < tl.load(row + 1):
        words = tl.load(row + 5)
        word = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = word < words
        source = tl.load(index + tl.load(row) + unit)
        if tl.load(row + 7) != 0:
            offset = word.to(tl.int64)
        else:
            offset = tl.load(base + tl.load(row + 6) + word, mask=mask).to(tl.int64)
        value = tl.load(
            base + tl.load(row + 2) + source * tl.load(row + 3) + offset, mask=mask
        )
        tl.store(dst + tl.load(row + 4) + unit * words + word, value, mask=mask)
