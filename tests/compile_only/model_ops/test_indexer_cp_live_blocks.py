# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3 indexer-CP decode scorer's grid, sized by the batch and not the
launch width, without a GPU; the scorer and local top-k launched far wider
than the requests are in tests/gpu/model_ops/test_indexer_cp_live_blocks.py."""

import pytest
import triton

from atom.model_ops.minimax_m3 import indexer_context_parallel as cp


@pytest.mark.parametrize("batch", [1, 8, 32])
def test_grid_follows_batch_not_launch_width(batch):
    widest = cp._context_score_programs(batch, 1 << 20)
    for local_blocks in (2048, 1 << 16):
        assert cp._context_score_programs(batch, local_blocks) == widest
    for local_blocks in (1, 8, 64):
        programs = cp._context_score_programs(batch, local_blocks)
        assert 1 <= programs <= triton.cdiv(local_blocks, cp.CP_SCORE_MIN_SPAN)
