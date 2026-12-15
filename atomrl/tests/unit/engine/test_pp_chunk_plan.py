# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A PP weight broadcast carries a run of tensors: how they are cut, and that
their bytes come back out of the buffer unchanged."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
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


def test_export_limits_use_one_collective(monkeypatch):
    calls = []
    real_tensor = torch.tensor

    def reduce(bounds, op):
        calls.append(op)
        assert op == eng.dist.ReduceOp.MAX
        # Another rank requests less prefetch and disables chunking.
        other = real_tensor([256, -256, 0, 0])
        bounds.copy_(torch.maximum(bounds, other))

    monkeypatch.setenv("ATOMRL_SYNC_PREFETCH_MB", "768")
    monkeypatch.setenv("ATOMRL_SYNC_PP_CHUNK_MB", "128")
    monkeypatch.setattr(eng.dist, "get_rank", lambda: 1)
    monkeypatch.setattr(eng.dist, "all_reduce", reduce)
    monkeypatch.setattr(
        torch, "tensor", lambda data, dtype, device: real_tensor(data, dtype=dtype)
    )
    assert eng.MegatronNativeEngine._agreed_export_limits_mb() == (256, 0)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "sink, consumers, sends, broadcasts",
    [(0, None, 1, 0), (1, None, 0, 0), (None, {1}, 0, 0), (None, {0}, 0, 2)],
)
def test_pp_export_routing(monkeypatch, sink, consumers, sends, broadcasts):
    # Rank 2 owns the second stage of the PP group [0, 2]. Rank 1 belongs
    # to a different group. All groups must still gather their local weights.
    group = object()
    mpu = SimpleNamespace(
        get_pipeline_model_parallel_world_size=lambda: 2,
        get_pipeline_model_parallel_group=lambda: group,
        get_pipeline_model_parallel_rank=lambda: 1,
    )
    monkeypatch.setitem(
        sys.modules, "megatron.core", SimpleNamespace(parallel_state=mpu)
    )
    engine = object.__new__(eng.MegatronNativeEngine)
    engine.export_sink_rank = sink
    engine.export_consumer_ranks = consumers
    engine._agreed_export_limits_mb = lambda: (0, 0)
    data = torch.tensor([2.0])
    engine._stage_plan = lambda stack: ["local"]
    engine._stage_metadata = lambda plan: [(plan[0], (1,), data.dtype)]
    engine._stage_named_params = lambda plan: iter([(plan[0], data)])
    transfers = []
    real_empty = torch.empty

    def gather(metas, local, group):
        metas[:] = [[("remote", (1,), data.dtype)], local]

    def broadcast(t, src, group):
        transfers.append(("broadcast", src))
        if src == 0:
            t.fill_(1)

    monkeypatch.setattr(eng.dist, "get_rank", lambda: 2)
    monkeypatch.setattr(eng.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(eng.dist, "get_global_rank", lambda group, i: i * 2)
    monkeypatch.setattr(eng.dist, "all_gather_object", gather)
    monkeypatch.setattr(eng.dist, "broadcast", broadcast)
    monkeypatch.setattr(
        eng.dist, "send", lambda t, dst, group: transfers.append(("send", dst))
    )
    monkeypatch.setattr(
        torch, "empty", lambda shape, dtype, device=None: real_empty(shape, dtype=dtype)
    )
    result = [(k, t.item()) for k, t in engine._full_named_params()]
    assert result == ([("remote", 1.0)] if broadcasts else []) + [("local", 2.0)]
    assert transfers == [("send", 0)] * sends + [
        ("broadcast", i * 2) for i in range(broadcasts)
    ]
