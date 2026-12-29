# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Bounded logits bands must preserve paged top-k and candidate filtering: the
paged scorer and the unit tiles on the device. The bands' sizing on the host
is in tests/models/deepseek_v41/test_paged_scoring.py."""

import pytest
import torch


@pytest.mark.parametrize("candidate_mode", ["none", "produce", "consume"])
@pytest.mark.parametrize("live_units", [256, 255, 128])
@pytest.mark.parametrize("use_workspace", [False, True])
def test_paged_scoring_bands_match_one_shot(
    monkeypatch, candidate_mode, live_units, use_workspace
):
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry
    from atom.model_ops.deepseek_v41 import paged_scoring as scoring
    from atom.model_ops.deepseek_v41.candidate_table import bind_candidates
    from atom.model_ops.deepseek_v41.index_plane import IndexUnits
    from atom.model_ops.deepseek_v41.score_workspace import ScoreWorkspace
    from atom.model_ops.indexer import score as shared
    from atom.utils import envs

    torch.manual_seed(312)
    rows, heads, dim, tile, units = 257, 32, 128, 8, 256
    width = tile * units
    values = torch.randn(units, tile * dim, device="cuda").to(torch.float8_e4m3fn)
    scales = torch.ones(units, tile, dtype=torch.float32, device="cuda")
    plane = torch.cat((values.view(torch.uint8), scales.view(torch.uint8)), dim=1)
    plane = IndexUnits(plane.view(units, tile, dim + 4))
    query = torch.randn(rows, heads, dim, dtype=torch.bfloat16, device="cuda")
    weights = torch.randn(rows, heads, dtype=torch.bfloat16, device="cuda")
    tiles = torch.arange(units, dtype=torch.int32, device="cuda").repeat(rows, 1)
    live_width = tile * live_units
    visible = torch.randint(
        1, live_width + 1, (rows,), dtype=torch.int32, device="cuda"
    )
    visible[::17] = 0
    candidates = None
    if candidate_mode == "consume":
        # Keep half the blocks. Even the compacted 1024-column plane must
        # cross the 1 MiB budget, so this case still exercises row bands.
        # Use the producer's per-row list: valid blocks are ascending,
        # include the newest visible block, and pad short rows with -1.
        _, candidates = scoring.score_topk_paged(
            query,
            weights,
            plane,
            tiles,
            visible,
            topk=64,
            weights_scale=0.01,
            block_size=tile,
            candidate_count=128,
        )
        candidates = bind_candidates(
            candidates,
            tiles,
            torch.arange(rows, dtype=torch.int32, device="cuda"),
            1,
            visible,
            rows_per_block=tile,
        )
    kwargs = {
        "topk": 64,
        "weights_scale": 0.01,
        "candidates": candidates,
        "block_size": tile,
        "candidate_count": 8 if candidate_mode == "produce" else 0,
    }
    monkeypatch.setattr(envs, "ATOM_SPARSE_INDEXER_LOGITS_BUDGET_MB", 2048)
    expected = scoring.score_topk_paged(query, weights, plane, tiles, visible, **kwargs)
    # Both full and compacted widths cross 1 MiB and leave a short tail.
    monkeypatch.setattr(envs, "ATOM_SPARSE_INDEXER_LOGITS_BUDGET_MB", 1)
    bands = []
    real_score = shared._fp8_paged_mqa_logits

    def observe_band(*args, **kwargs):
        logits = args[3]
        bands.append((logits.shape[0], logits.numel() * logits.element_size()))
        return real_score(*args, **kwargs)

    monkeypatch.setattr(shared, "_fp8_paged_mqa_logits", observe_band)
    # unit_table materializes a contiguous output after slicing page columns.
    live_tiles = tiles[:, :live_units].contiguous()
    workspace = None
    if use_workspace:
        geometry = V41PoolGeometry(
            2, ((0, 1), (1, 2)), 16, 128, 512, 128, index_block_rows=tile
        )
        workspace = ScoreWorkspace(geometry, rows, width // 16, "cuda")
        storage = workspace._logits.data_ptr()
        assert workspace._logits.numel() * 4 < 1024**2
    actual = scoring.score_topk_paged(
        query, weights, plane, live_tiles, visible, workspace=workspace, **kwargs
    )
    assert len(bands) > 1 and sum(count for count, _ in bands) == rows
    assert max(size for _, size in bands) < 1024**2
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    if expected[1] is not None:
        torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
    if workspace is not None:
        assert workspace._logits.data_ptr() == storage


@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("index_block_rows", [8, 16, 32])
def test_unit_tiles_bound_prefill_but_keep_decode_capacity(decode, index_block_rows):
    from types import SimpleNamespace

    from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry
    from atom.model_ops.deepseek_v41.unit_table import unit_table

    # A chunk starting after a cached prefix crosses a page boundary. Its
    # bound is the absolute end, not the two query rows in this microbatch.
    tables = torch.arange(2 * 1024, dtype=torch.int32, device="cuda").view(2, 1024)
    batches = torch.tensor([0, 0, 1, -1], dtype=torch.int32, device="cuda")
    step = SimpleNamespace(
        block_tables=tables,
        batch_ids=batches,
        tiles={},
        tile_workspace=None,
        decode=decode,
        requests=(SimpleNamespace(end=1025), SimpleNamespace(end=512)),
    )
    cache = SimpleNamespace(
        workspace=None,
        geometry=V41PoolGeometry(
            1,
            ((0, 2),),
            1024,
            4,
            512,
            128,
            index_block_rows=index_block_rows,
        ),
    )
    actual = PagedAttentionCache.unit_tiles(cache, step, 2)
    units_per_page = 512 // index_block_rows
    full = unit_table(tables, batches, units_per_page)
    columns = 1024 if decode else 2
    assert actual.shape == (4, columns * units_per_page)
    torch.testing.assert_close(actual, full[:, : columns * units_per_page])
    assert PagedAttentionCache.unit_tiles(cache, step, 2) is actual
