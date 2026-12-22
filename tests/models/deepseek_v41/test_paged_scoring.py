# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Bounded logits bands must preserve paged top-k and candidate filtering.

Here the bands' sizing; the paged scorer and the unit tiles on the device are
in tests/gpu/models/deepseek_v41/test_paged_scoring.py.
"""

import pytest

from atom.model_ops.sparse_indexer_chunk import sparse_indexer_row_chunk


def test_million_token_context_does_not_allocate_eight_gib_logits():
    # 8192 queries against a 4x-compressed 1M context used to request ~8 GiB.
    rows, width = 8192, 1048576 // 4
    band = sparse_indexer_row_chunk(rows, width, 2048)
    assert 0 < band < rows
    assert band * width * 4 < 2 * 1024**3


@pytest.mark.parametrize("budget_mb", [0, 8, 64, 2048])
@pytest.mark.parametrize("index_fp4", [False, True])
def test_serving_workspace_respects_logits_budget(monkeypatch, budget_mb, index_fp4):
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry
    from atom.model_ops.deepseek_v41.score_workspace import ScoreWorkspace
    from atom.utils import envs

    monkeypatch.setattr(envs, "ATOM_SPARSE_INDEXER_LOGITS_BUDGET_MB", budget_mb)
    geometry = V41PoolGeometry(
        2,
        ((0, 1), (1, 2)),
        256,
        128,
        512,
        128,
        index_block_rows=8,
        index_fp4=index_fp4,
    )
    # Run the actual serving constructor without allocating multi-GiB buffers.
    rows, columns = 8192, 1048576 // geometry.block_size
    workspace = ScoreWorkspace(geometry, rows, columns, "meta", pages=columns)
    capacity = workspace._logits.numel()
    cap_bytes = min(budget_mb or 2048, 2048) * 1024**2
    assert 0 < capacity * workspace._logits.element_size() < cap_bytes
    for ratio in (1, 2):
        full_width = columns * geometry.rows_per_page(ratio)
        for width in (full_width, full_width - 8, full_width // 2, 1024):
            band = workspace.logits_rows(rows, width)
            logits = workspace.logits(band, width)
            assert 0 < band <= rows
            assert logits.numel() * logits.element_size() < cap_bytes
            assert logits.untyped_storage().nbytes() == capacity * 4
            assert workspace._logits.numel() == capacity
