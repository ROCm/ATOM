# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU checks of the content matcher between a full weight and its TP shards."""

import pytest

torch = pytest.importorskip("torch")

from atom.parallel_switch.match import match_shard

TP = 4


def _w(*shape):
    g = torch.Generator().manual_seed(5)
    return torch.randint(-(2**7), 2**7, shape, dtype=torch.int8, generator=g)


def test_column_split_is_contiguous():
    full = _w(256, 384)
    for s, shard in enumerate(full.chunk(TP, 0)):
        m = match_shard(full, shard)
        assert m.kind == "contiguous"
        assert m.runs == [(0, s * shard.numel(), shard.numel())]


def test_merged_qkv_is_runs():
    q, k, v = _w(512, 128), _w(128, 128) + 1, _w(128, 128) + 2
    full = torch.cat([q, k, v])
    s = 2
    shard = torch.cat([t.chunk(TP, 0)[s] for t in (q, k, v)])
    m = match_shard(full, shard)
    assert m.kind == "runs" and len(m.runs) == 3 and m.unmatched_bytes == 0


def test_row_split_is_strided():
    full = _w(64, 512)  # split on the inner dim: 128 B a row
    shard = full.chunk(TP, 1)[1]
    m = match_shard(full, shard)
    assert m.kind == "strided"
    assert len(m.runs) == 64
    assert m.runs[0] == (0, 128, 128) and m.runs[1][1] - m.runs[0][1] == 512


def test_tp_dependent_processing_is_unmatched():
    full = _w(256, 128)
    shard = full.chunk(TP, 0)[0]
    swizzled = shard.view(4, 16, 128).transpose(0, 1).contiguous()  # tile shuffle
    swizzled = swizzled ^ 0x5A  # bytes that exist nowhere in the full tensor
    m = match_shard(full, swizzled)
    assert m.kind == "unmatched" and m.unmatched_bytes > 0


def test_repeated_blocks_extend_runs():
    full = torch.zeros(256, 64, dtype=torch.int8)  # padding-like
    full[:, 0] = torch.arange(256, dtype=torch.int8)
    shard = full.chunk(TP, 0)[3]
    m = match_shard(full, shard)
    assert m.kind == "contiguous" and m.runs[0][1] == 3 * shard.numel()
