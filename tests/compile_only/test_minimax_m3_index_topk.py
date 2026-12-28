# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3 lightning-indexer selection: the launch policies, plain Python that
needs the Triton stack (the module under test defines `@triton.jit` kernels, and a
decorator runs at import) but no GPU -- the prefill tile width, the decode score
chunks, the packed-key bound, and the cached aiter support answer. The kernels below
them are tests/gpu/test_minimax_m3_index_topk.py, whose `TOPK` these share.
"""

from __future__ import annotations

import pytest
import torch
from gpu.test_minimax_m3_index_topk import TOPK

from atom.model_ops.minimax_m3 import index_topk as m
from atom.model_ops.minimax_m3.index_topk import (
    DECODE_SCORE_MIN_BLOCKS,
    DECODE_SCORE_TARGET_GRID,
    PREFILL_TOPK_MAX_BLOCK_SIZE_K,
    PREFILL_TOPK_MIN_BLOCK_SIZE_K,
    SPARSE_BLOCK_SIZE,
    _decode_score_chunks,
    _prefill_topk_block_size_k,
    _require_packable,
)


class TestPrefillTileWidth:
    """clamp(next_pow2(max_block), MIN, MAX), and the two ends of the clamp."""

    @pytest.mark.parametrize(
        "max_block,want",
        [
            (1, PREFILL_TOPK_MIN_BLOCK_SIZE_K),
            (68, 128),
            (128, 128),
            (129, 256),
            (384, 512),
            (896, 1024),
            (2048, PREFILL_TOPK_MAX_BLOCK_SIZE_K),
            (100_000, PREFILL_TOPK_MAX_BLOCK_SIZE_K),
        ],
    )
    def test_width(self, max_block, want):
        assert _prefill_topk_block_size_k(max_block) == want

    def test_width_is_a_power_of_two(self):
        # The selector tiles with tl.arange and folds with tl.topk; both need it.
        for mb in range(1, 2000):
            w = _prefill_topk_block_size_k(mb)
            assert w & (w - 1) == 0

    def test_width_never_below_the_topk_it_must_hold(self):
        # tl.static_assert(BLOCK_SIZE_K >= BLOCK_SIZE_T) in the kernel.
        for mb in (1, 2, 15, 16, 17, 4096):
            assert _prefill_topk_block_size_k(mb) >= TOPK


class TestDecodeScoreChunks:
    """A grid dim, so: shape-constant, positive, and never past the blocks."""

    @pytest.mark.parametrize("batch", [1, 2, 7, 8, 50, 64, 256, 1024])
    @pytest.mark.parametrize("max_block", [1, 2, 63, 64, 256, 800, 8192])
    def test_bounds_and_coverage(self, batch, max_block):
        # Not a power of two: it is a grid dim, not a tile, so nothing indexes
        # it with tl.arange. What has to hold is that the chunks cover every
        # block and that none of them is empty by construction.
        n = _decode_score_chunks(batch, max_block)
        assert 1 <= n <= max_block
        # Two bounds, one per end of the batch range.
        assert n <= max(1, -(-max_block // DECODE_SCORE_MIN_BLOCKS))
        assert batch * n <= max(DECODE_SCORE_TARGET_GRID, batch)
        chunk_blocks = -(-max_block // n)
        assert chunk_blocks * n >= max_block
        assert chunk_blocks * (n - 1) < max_block

    def test_the_ceiling_binds_at_high_batch(self):
        """The floor alone would return the same count at every batch.

        Asserted against a literal rather than DECODE_SCORE_TARGET_GRID: a bound
        read from the constant moves with it, so raising the constant back out
        of range would satisfy the assertion instead of failing it.
        """
        assert _decode_score_chunks(8, 8192) > _decode_score_chunks(128, 8192)
        assert _decode_score_chunks(128, 8192) * 128 <= 16384

    @pytest.mark.parametrize("batch", [1, 64])
    def test_an_empty_bound_still_gives_a_grid(self, batch):
        """`cdiv(max_block, cdiv(max_block, chunks))` divides by its own inner
        result, which is zero when there is nothing to score. The exception
        lands outside any kernel launch, so on tp>1 one rank raises and the
        rest wait in the next collective -- the shape a hang takes."""
        assert _decode_score_chunks(batch, 0) == 1

    def test_shrinks_with_batch(self):
        # A larger batch must not buy more chunks per request: the grid is
        # (request, chunk), so that would multiply into a pointless grid.
        prev = _decode_score_chunks(1, 4096)
        for batch in (2, 4, 16, 64, 256, 4096):
            cur = _decode_score_chunks(batch, 4096)
            assert cur <= prev
            prev = cur

    @pytest.mark.parametrize("max_block", [3, 5, 64, 800, 2464, 8192, 65534])
    @pytest.mark.parametrize("batch", [1, 8, 64])
    def test_a_chunk_walks_at_least_min_blocks(self, batch, max_block):
        """The floor is the whole point of the split rule: a chunk down to one
        block pays the query-tile load, which sits outside the block loop, for
        a single block of work. Deleting the clamp must turn this red."""
        n = _decode_score_chunks(batch, max_block)
        assert -(-max_block // n) >= DECODE_SCORE_MIN_BLOCKS

    @pytest.mark.parametrize("max_block,want_chunks", [(1, 1), (2, 1), (4, 2)])
    def test_the_floor_is_a_target_not_a_guarantee(self, max_block, want_chunks):
        """Right above MIN_BLOCKS the floor cannot hand out a second full
        chunk: max_block=4 splits into 2 chunks of 2, under the floor. Nothing
        is wrong with that -- 2 blocks still amortize the query tile -- but the
        floor is a target, so `test_a_chunk_walks_at_least_min_blocks` skips
        this range rather than asserting something untrue about it."""
        assert _decode_score_chunks(1, max_block) == want_chunks


class TestPackableBound:
    """The packed key spends its low 16 bits on a 1-based block id."""

    def test_accepts_what_fits(self):
        _require_packable(0xFFFE)

    @pytest.mark.parametrize("max_block", [0xFFFF, 0x10000, 1 << 20])
    def test_rejects_what_does_not(self, max_block):
        # ValueError and not AssertionError: `max_block` comes from the launch
        # flags, so `python -O` must not be able to turn this into a wrap.
        with pytest.raises(ValueError, match="packed top-k addresses"):
            _require_packable(max_block)

    def test_the_bound_is_reachable_from_a_real_config(self):
        # 0xFFFE blocks is an 8.4M-token context; the assert is a guard rail,
        # not a limit anyone meets. Pin the arithmetic so a block-size change
        # that would bring it into range fails here first.
        assert 0xFFFE * SPARSE_BLOCK_SIZE > 8_000_000


def test_aiter_support_is_asked_once_per_width_k_and_device(monkeypatch):
    """Steps of any length share one cached answer per (width, k, device); bounds
    shorter than the rows decline before the cache."""
    asked, ran = [], []

    def supported(score, bounds, idx, k):
        asked.append(score.shape[1])
        return score.shape[1] <= 512

    monkeypatch.setattr(m, "_AITER_SERVES", {})
    monkeypatch.setattr(
        m, "_small_k_selector", lambda: (lambda *a: ran.append(a[0].shape), supported)
    )

    def select(heads, total_q, width, bounds=None):
        meta = {"device": "meta"}
        return m._select_with_aiter(
            torch.empty(heads, total_q, width, **meta),
            torch.empty(heads, total_q, TOPK, dtype=torch.int32, **meta),
            torch.empty(bounds or heads * total_q, dtype=torch.int32, **meta),
            TOPK,
            0,
            1,
        )

    assert [select(4, t, 300) for t in (1024, 2048, 3001)] == [True] * 3
    assert [select(4, t, 600) for t in (1024, 2048)] == [False] * 2
    assert asked == [300, 600] and len(m._AITER_SERVES) == 2
    assert not select(1, 8, 300, bounds=4)  # decode bounds shorter than the rows
    assert asked == [300, 600] and len(ran) == 3
