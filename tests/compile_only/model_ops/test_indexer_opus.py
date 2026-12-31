# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""New OPUS API: band mapping, schedule ownership and packed output, on the
host with the OPUS module replaced. The gfx950 query layout, logits and graph
replay on a GPU are in tests/gpu/model_ops/test_indexer_opus.py."""

import ast
import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import atom.model_ops.indexer.rows as rows_module


@pytest.mark.parametrize("is_decode", [False, True], ids=["prefill", "decode"])
@pytest.mark.parametrize(
    "heads,max_qlen,pages_per_block",
    [
        (64, 1, 1),
        (64, 4, 1),
        (64, 6, 1),
        (64, 8, 1),
        (64, 9, 1),
        (64, 20, 1),
        (64, 8192, 1),
        (32, 3, 1),
        (32, 3, 16),
        (32, 20, 32),
    ],
)
def test_opus_bands_keep_sequence_mapping_and_schedule_identity(
    monkeypatch, heads, max_qlen, pages_per_block, is_decode
):
    calls = []

    class Config:
        block_table_width = 2

        def schedule_buffers(self):
            return object()

    @lru_cache
    def config(device, **bounds):
        assert bounds["heads"] == heads
        assert bounds["max_qlen"] == max_qlen
        assert bounds["pages_per_block"] == pages_per_block
        assert bounds["page_size"] == (8 if heads == 32 else 64)
        return Config()

    def schedule(cfg, starts, ends, *, buffers):
        calls.append((cfg, starts, ends, buffers))
        return object()

    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.opus.pa_mqa_logits_mxfp4",
        SimpleNamespace(
            mqa_logits_mxfp4_config=config,
            mqa_logits_mxfp4_schedule=schedule,
        ),
    )
    sequences = rows_module.Fp4MqaRaggedMetadata(
        torch.tensor([0, 2, 5], dtype=torch.int32),
        max_qlen,
        torch.tensor([[3], [7]], dtype=torch.int32),
        pages_per_block,
    )
    ends = torch.tensor([7, 8, 3, 4, 5, 0], dtype=torch.int32)
    storages = rows_module.Fp4LaunchStorages("cpu", 6, 2)

    def prepare(ubatch):
        return rows_module.fp4_rows(
            ends,
            64,
            None,
            sequences,
            heads=heads,
            page_size=8 if heads == 32 else 64,
            layout=rows_module.NATURAL,
            is_decode=is_decode,
            bands=((0, 3), (3, 6)),
            storage=storages[ubatch],
        ).fp4_bands

    first, second, other = prepare(""), prepare(""), prepare("ubatch1")
    assert [b["query_start_loc"].tolist() for b in second] == [[0, 2, 3], [0, 0, 2]]
    assert [b["row_ends"].tolist() for b in second] == [[7, 8, 3], [4, 5, 0]]
    assert all(b["block_tables"].tolist() == [[3, 0], [7, 0]] for b in second)
    assert (
        first[1]["query_start_loc"].data_ptr()
        == second[1]["query_start_loc"].data_ptr()
    )
    assert (
        first[1]["query_start_loc"].data_ptr() != other[1]["query_start_loc"].data_ptr()
    )
    if is_decode and heads == 64 and max_qlen <= 8:
        assert len(calls) == 6
        assert calls[0][3] is calls[2][3]
        assert calls[0][3] is not calls[4][3]
        for launch, call in zip(second, calls[2:4]):
            assert launch["cfg"] is call[0]
            assert launch["query_start_loc"] is call[1]
            assert launch["row_ends"] is call[2]
    else:
        assert not calls
        assert all(b["schedule"] is None for b in second)


def test_v41_candidate_band_forwards_packed_offsets(monkeypatch):
    # Run the production argument mapping without loading unrelated FP8
    # kernels, whose Triton imports probe a GPU even for this host-only test.
    path = Path(__file__).parents[3] / "atom/model_ops/indexer/score.py"
    function = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "_fp4_band_logits"
    )
    function.decorator_list = []
    namespace = {
        "torch": torch,
        "NATURAL": rows_module.NATURAL,
        "MFMA": rows_module.MFMA,
    }
    exec(  # noqa: S102 -- executes the production OPUS argument mapping
        compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"),
        namespace,
    )

    seen = {}
    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.opus.pa_mqa_logits_mxfp4",
        SimpleNamespace(
            mqa_logits_mxfp4=lambda *args, **kwargs: seen.update(args=args, **kwargs)
        ),
    )
    values = torch.empty(3, 1, 32, 64, dtype=torch.uint8)
    scales = torch.empty(3, 1, 32, 4, dtype=torch.uint8)
    weights = torch.empty(3, 32, dtype=torch.bfloat16)
    cache = rows_module.IndexCache(
        torch.empty(8, 8, 64), torch.empty(8, 8, 4), 8, rows_module.NATURAL
    )
    cfg = object()
    launch = {
        "cfg": cfg,
        "schedule": None,
        "query_start_loc": torch.arange(4, dtype=torch.int32),
        "row_ends": torch.tensor([8, 16, 24], dtype=torch.int32),
        "block_tables": torch.zeros(3, 8, dtype=torch.int32),
    }
    rows = rows_module.IndexRows(
        launch["row_ends"],
        64,
        ((0, 3),),
        rows_module.RowSplit.of(3),
        fp4_bands=(launch,),
    )
    out = torch.empty(48)
    offsets = torch.tensor([0, 8, 24], dtype=torch.int64)
    namespace["_fp4_band_logits"](
        values, scales, weights, cache, out, offsets, 0.125, 0, rows
    )
    assert seen["out"] is out and seen["out_offsets"] is offsets
    assert seen["cfg"] is cfg and seen["weight_scale"] == 0.125
    assert seen["args"][0].shape == (3, 32, 64)
    assert seen["args"][1].shape == (3, 32, 4)
    assert seen["args"][4] is weights


@pytest.mark.parametrize(
    "page_size,pages_per_block", [(8, 1), (8, 16), (64, 1), (128, 1), (128, 2)]
)
def test_mfma_blocks_preserve_their_rows_in_opus_config(
    monkeypatch, page_size, pages_per_block
):
    seen = {}

    def config(device, **bounds):
        seen.update(bounds)
        return SimpleNamespace(block_table_width=1)

    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.opus.pa_mqa_logits_mxfp4",
        SimpleNamespace(mqa_logits_mxfp4_config=config, mqa_logits_mxfp4_schedule=None),
    )
    table = torch.tensor([[3]], dtype=torch.int32)
    sequences = rows_module.Fp4MqaRaggedMetadata(
        torch.tensor([0, 1], dtype=torch.int32), 1, table, pages_per_block
    )
    rows = rows_module.fp4_rows(
        torch.tensor([1], dtype=torch.int32),
        page_size * pages_per_block,
        None,
        sequences,
        heads=32,
        page_size=page_size,
        layout=rows_module.MFMA,
    )
    assert seen["page_size"] == min(page_size, 64)
    assert seen["page_size"] * seen["pages_per_block"] == page_size * pages_per_block
    assert rows.fp4_bands[0]["block_tables"] is table
