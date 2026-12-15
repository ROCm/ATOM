# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The renorm's floor sums a thread's packed key words (a tile's two key
counts a word, the first low) `_PACKED_COUNT_WORDS_WITHOUT_CARRY` at a time
as 32-bit words and parts each group's halves: the same counts as parting
every word, for any counts a tile can hold. No GPU."""

import numpy as np
import pytest

from atom.model_ops.spec_sampling.verify.layout import TILE
from atom.model_ops.spec_sampling.verify.renorm.top_k_top_p_renorm_from_tile_stats import (
    _PACKED_COUNT_WORDS_WITHOUT_CARRY,
)

TILE_COUNTS = (1, 7, 15, 16, 32, 33, 40, 64)


def grouped(words):
    """The floor's sums: each group of `_PACKED_COUNT_WORDS_WITHOUT_CARRY`
    words added as uint32, then its halves parted."""
    n0 = n1 = 0
    for g in range(0, len(words), _PACKED_COUNT_WORDS_WITHOUT_CARRY):
        s = np.uint32(0)
        for w in words[g : g + _PACKED_COUNT_WORDS_WITHOUT_CARRY]:
            s = np.uint32(s + w)
        n0 += int(s) & 0xFFFF
        n1 += int(s) >> 16
    return n0, n1


def parted(firsts, seconds):
    return int(firsts.sum()), int(seconds.sum())


def packed(firsts, seconds):
    return [np.uint32(a | (b << 16)) for a, b in zip(firsts.tolist(), seconds.tolist())]


@pytest.mark.parametrize("tiles", TILE_COUNTS)
def test_grouped_packed_sums_equal_per_key_sums_at_full_counts(tiles):
    full = np.full(tiles, TILE, dtype=np.int64)
    assert grouped(packed(full, full)) == parted(full, full)


@pytest.mark.parametrize("tiles", TILE_COUNTS)
def test_grouped_packed_sums_equal_per_key_sums_at_random_counts(tiles):
    rng = np.random.default_rng(tiles)
    for _ in range(200):
        firsts = rng.integers(0, TILE + 1, tiles)
        seconds = rng.integers(0, TILE + 1, tiles)
        assert grouped(packed(firsts, seconds)) == parted(firsts, seconds)


def test_a_group_of_full_low_halves_does_not_carry():
    assert (
        _PACKED_COUNT_WORDS_WITHOUT_CARRY * TILE
        <= 0xFFFF
        < (_PACKED_COUNT_WORDS_WITHOUT_CARRY + 1) * TILE
    )
