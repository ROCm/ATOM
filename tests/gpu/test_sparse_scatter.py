# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fused TP routing and writes, including packed offsets and wrapping int16."""

import pytest
import torch

from atom.rollout.sparse_loader import Shard
from atom.rollout.sparse_scatter import scatter, scatter_many


@pytest.mark.parametrize("additive", [True, False])
@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("rank", range(4))
def test_fused_tp_scatter(dim, rank, additive):
    rows, cols = 64, 128
    n = rows * cols
    start = 17
    dest = torch.full((n // 4 + 2 * start,), 32767, dtype=torch.int16, device="cuda")
    expected = dest.clone()
    full = torch.full((n,), 32767, dtype=torch.int16, device="cuda")
    positions = torch.arange(1, n, 7, device="cuda")
    values = torch.arange(1, positions.numel() + 1, device="cuda").short()
    full[positions] = full[positions] + values if additive else values
    expected[start:-start] = full.view(rows, cols).chunk(4, dim)[rank].reshape(-1)
    stride = cols if dim else n
    width = stride // 4
    shard = Shard("packed", "v", dest.data_ptr(), stride, rank * width, width, start)
    scatter(dest, positions, values, shard, additive)
    assert torch.equal(dest, expected)


@pytest.mark.parametrize("count", [4, 5, 128, 131])
@pytest.mark.parametrize("additive", [True, False])
def test_bucket_scatter(count, additive):
    params = [
        torch.full((i + 3,), 32767, dtype=torch.int16, device="cuda")
        for i in range(count)
    ]
    offsets = []
    start = 0
    for param in params:
        offsets.append((start, param.data_ptr()))
        start += param.numel()
    table = torch.tensor(offsets, dtype=torch.long, device="cuda")
    pos = torch.arange(start, device="cuda")
    values = (pos + 1).short()
    expected = torch.cat(params) + values if additive else values
    scatter_many(table, pos, values, additive)
    assert torch.equal(torch.cat(params), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_table_requires_dense_checkpoint_and_unique_destinations():
    from atom.rollout.sparse_loader import _build_table

    buffers = torch.empty(4, 32, dtype=torch.bfloat16, device="cuda")
    wire = torch.empty(256, dtype=torch.uint8, device="cuda")
    entries = [{"offset": 64 * i, "nbytes": 64} for i in range(4)]
    parts = [
        Shard(str(i), None, row.data_ptr(), 32, 0, 32)
        for i, row in enumerate(buffers)
    ]
    mapping = {str(i): (None, None, row) for i, row in enumerate(buffers)}
    table = _build_table(entries, parts, wire, mapping)
    assert table[:, 0].tolist() == [0, 32, 64, 96]
    assert table[:, 1].tolist() == [p.address for p in parts]
    assert _build_table(entries, [parts[0]] * 4, wire, mapping) is None
    assert _build_table(entries, parts[:-1] + [buffers[3]], wire, mapping) is None
    entries[1]["offset"] += 2
    assert _build_table(entries, parts, wire, mapping) is None


def test_packed_table_offsets_and_credit():
    from dataclasses import replace
    from unittest.mock import Mock

    from atom.rollout.sparse_loader import BucketWrite, _build_table

    param = torch.zeros(128, dtype=torch.bfloat16, device="cuda")
    wire = torch.empty(256, dtype=torch.uint8, device="cuda")
    entries = [{"offset": 64 * i, "nbytes": 64} for i in range(4)]
    mapping = {"packed": (None, None, param)}
    parts = [
        Shard("packed", i, param.data_ptr(), 32, 0, 32, i * 32)
        for i in (2, 0, 3, 1)
    ]
    table = _build_table(entries, parts, wire, mapping)
    pos = torch.arange(128, device="cuda")
    runner = Mock()
    BucketWrite(parts, table, pos, pos.short(), False).apply(runner, mapping)
    runner._await_readers_of.assert_called_once_with(param)
    assert [c.args[1] for c in runner._sync.credit_part.call_args_list] == [2, 0, 3, 1]
    assert torch.equal(param.view(torch.int16).view(4, 32)[[2, 0, 3, 1]].flatten(), pos.short())
    for offset in (-1, 31, 97):
        parts[0] = replace(parts[0], offset=offset)
        assert _build_table(entries, parts, wire, mapping) is None
