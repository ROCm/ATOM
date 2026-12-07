# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A PP weight broadcast carries a run of tensors: how they are cut, and that
their bytes come back out of the buffer unchanged."""

from __future__ import annotations

import torch
from atomrl.engine.training import megatron_native_engine as eng

METAS = [
    ("a", [3, 5], torch.bfloat16),  # 30 B
    ("b", [7], torch.float32),  # 28 B
    ("c", [], torch.float32),  # a scalar, 4 B
    ("d", [64, 64], torch.bfloat16),  # 8192 B, larger than the chunk
    ("e", [2, 3], torch.int64),  # 48 B
]


def test_runs_are_consecutive_aligned_and_bounded():
    groups = eng._pp_chunk_plan(METAS, chunk_bytes=128)
    assert [[i for i, _, _ in g] for g in groups] == [[0, 1, 2], [3], [4]]
    for g in groups:
        for _, off, _ in g:
            assert off % eng._PP_CHUNK_ALIGN == 0
    assert [n for _, _, n in groups[0]] == [30, 28, 4]


def test_no_chunking_is_a_broadcast_per_tensor():
    groups = eng._pp_chunk_plan(METAS, chunk_bytes=0)
    assert [[i for i, _, _ in g] for g in groups] == [[0], [1], [2], [3], [4]]


def test_packed_tensors_come_back_bit_for_bit():
    g = torch.Generator().manual_seed(0)
    tensors = [
        torch.randn(3, 5, generator=g).to(torch.bfloat16),
        torch.randn(7, generator=g),
        torch.tensor(1.5),
        torch.randn(64, 64, generator=g).to(torch.bfloat16),
        torch.arange(6, dtype=torch.int64).view(2, 3) - 3,
    ]
    group, *_ = eng._pp_chunk_plan(METAS, chunk_bytes=128)
    flat = torch.empty(group[-1][1] + group[-1][2], dtype=torch.uint8)
    for i, off, n in group:
        flat[off : off + n].copy_(tensors[i].reshape(-1).view(torch.uint8))
    out = list(eng._pp_chunk_views(flat, METAS, group))
    assert [name for name, _ in out] == ["a", "b", "c"]
    for (i, _, _), (_, t) in zip(group, out):
        assert t.dtype == tensors[i].dtype and t.shape == tensors[i].shape
        assert torch.equal(
            t.reshape(-1).view(torch.uint8), tensors[i].reshape(-1).view(torch.uint8)
        )
