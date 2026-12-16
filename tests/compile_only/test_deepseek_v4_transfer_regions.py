# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors
"""The DeepSeek-V4 metadata builder's FP4 index rows through ATOM's real
indexer rows (`atom.model_ops.indexer.rows`, which imports aiter). The builder
is the one tests/test_deepseek_v4_transfer_regions.py loads; the rest of the
transfer-region and row-split tests are there."""

import sys
from types import SimpleNamespace

import pytest
import torch
from test_deepseek_v4_transfer_regions import load_v4_builder_cls


@pytest.fixture(scope="module")
def v4_builder_cls():
    return load_v4_builder_cls()


@pytest.mark.parametrize("state", ["DECODE", "PREFILL_NATIVE", "PREFILL_PREFIX"])
@pytest.mark.parametrize("layout", ["fp4-gfx950-opus", "fp4-gfx1250-natural"])
def test_opus_index_rows_keep_request_starts_and_split(
    v4_builder_cls, monkeypatch, layout, state
):
    from atom.model_ops.indexer import rows

    module = v4_builder_cls._index_rows.__globals__
    monkeypatch.setitem(module, "fp4_rows", rows.fp4_rows)
    monkeypatch.setitem(module, "Fp4MqaRaggedMetadata", rows.Fp4MqaRaggedMetadata)

    class Config:
        block_table_width = 2

        def schedule_buffers(self):
            return object()

    cfg, schedule = Config(), object()
    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.opus.pa_mqa_logits_mxfp4",
        SimpleNamespace(
            mqa_logits_mxfp4_config=lambda *a, **kw: cfg,
            mqa_logits_mxfp4_schedule=lambda *a, **kw: schedule,
        ),
    )
    builder = v4_builder_cls.__new__(v4_builder_cls)
    builder._indexer_fp4 = True
    builder.indexer_layout = layout
    builder.index_logits_workspace = None
    builder.index_n_heads = 64
    builder.csa_rows_per_block = 64
    builder._fp4_launches = rows.Fp4LaunchStorages("cpu", 3, 2)
    metadata = SimpleNamespace(
        max_seqlen_q=9,
        block_tables=torch.tensor([[2], [5]], dtype=torch.int32),
        state=module["AttnState"][state],
    )
    starts = torch.tensor([0, 1, 3], dtype=torch.int32)
    ends = torch.tensor([65, 7, 8], dtype=torch.int32)
    split = rows.RowSplit.striped(13, 2, 4)

    result = builder._index_rows(
        metadata,
        ends,
        128,
        query_start_loc=starts,
        max_qlen=2,
        split=split,
        recorded_as="" if state == "DECODE" else None,
    )

    assert result.split is split
    assert result.bands == ((0, 3),)
    [launch] = result.fp4_bands
    assert launch["cfg"] is cfg
    assert launch["schedule"] is (schedule if state == "DECODE" else None)
    assert launch["query_start_loc"].tolist() == starts.tolist()
    assert launch["row_ends"].tolist() == ends.tolist()
    assert launch["block_tables"].tolist() == [[2, 0], [5, 0]]
