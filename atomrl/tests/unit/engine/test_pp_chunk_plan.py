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


def test_packed_tensors_come_back_bit_for_bit(monkeypatch):
    real_empty = torch.empty
    monkeypatch.setattr(
        torch, "empty", lambda size, dtype, device: real_empty(size, dtype=dtype)
    )
    g = torch.Generator().manual_seed(0)
    tensors = [
        torch.randn(3, 5, generator=g).to(torch.bfloat16),
        torch.randn(7, generator=g),
        torch.tensor(1.5),
        torch.randn(64, 64, generator=g).to(torch.bfloat16),
        torch.arange(6, dtype=torch.int64).view(2, 3) - 3,
    ]
    group, *_ = eng._pp_chunk_plan(METAS, chunk_bytes=128)
    flat = eng._pp_chunk_buffer(group)
    assert flat.numel() == group[-1][1] + group[-1][2]
    taken = []

    def own_next(name, shape, dtype):
        taken.append(name)
        return tensors[[m[0] for m in METAS].index(name)]

    packed = eng._pp_chunk_pack(flat, METAS, group, own_next)
    # Each source is yielded once copied, before the next one is taken.
    for name, t in packed:
        assert taken[-1] == name and t is tensors[len(taken) - 1]
    assert taken == ["a", "b", "c"]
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
    pairs = engine._full_named_params(sink_rank=sink, consumer_ranks=consumers)
    result = [(k, t.item()) for k, t in pairs]
    assert result == ([("remote", 1.0)] if broadcasts else []) + [("local", 2.0)]
    assert transfers == [("send", 0)] * sends + [
        ("broadcast", i * 2) for i in range(broadcasts)
    ]


def test_positive_prefetch_refills_in_order_across_a_remote_stage(monkeypatch):
    mpu = SimpleNamespace(
        get_pipeline_model_parallel_world_size=lambda: 2,
        get_pipeline_model_parallel_group=lambda: object(),
        get_pipeline_model_parallel_rank=lambda: 1,
    )
    monkeypatch.setitem(
        sys.modules, "megatron.core", SimpleNamespace(parallel_state=mpu)
    )
    monkeypatch.setenv("ATOMRL_SYNC_PREFETCH_MB", "1")
    monkeypatch.setenv("ATOMRL_SYNC_PP_CHUNK_MB", "0")
    monkeypatch.setattr(eng.dist, "get_rank", lambda: 1)
    monkeypatch.setattr(eng.dist, "get_global_rank", lambda group, i: i)
    monkeypatch.setattr(eng.dist, "get_world_size", lambda group: 2)
    calls = []
    monkeypatch.setattr(
        eng.dist, "all_reduce", lambda bounds, op: calls.append(bounds.tolist())
    )
    real_tensor = torch.tensor
    real_empty = torch.empty
    monkeypatch.setattr(
        torch, "tensor", lambda data, dtype, device: real_tensor(data, dtype=dtype)
    )
    monkeypatch.setattr(
        torch, "empty", lambda shape, dtype, device: real_empty(shape, dtype=dtype)
    )

    # Each local tensor fills the budget so the next one needs a refill.
    local = [(f"local{i}", (1 << 18,), torch.float32) for i in (1, 2, 3)]
    produced = []

    def source(items):
        for i, (name, shape, dtype) in enumerate(items, 1):
            produced.append(name)
            yield name, torch.full(shape, float(i), dtype=dtype)

    def gather(output, metadata, group):
        output[:] = [[("remote", (3,), torch.float32)], metadata]

    def broadcast(t, src, group):
        if src == 0:
            assert produced == ["local1"]
            t.fill_(-1)

    monkeypatch.setattr(eng.dist, "all_gather_object", gather)
    monkeypatch.setattr(eng.dist, "broadcast", broadcast)
    engine = object.__new__(eng.MegatronNativeEngine)
    engine._stage_plan = lambda stack: local
    engine._stage_metadata = lambda items: items
    engine._stage_named_params = source
    received = list(engine._full_named_params())
    assert calls == [[1, -1, 0, 0]]
    assert [k for k, _ in received] == ["remote", "local1", "local2", "local3"]
    for (_, tensor), val in zip(received, [-1, 1, 2, 3], strict=True):
        assert torch.equal(tensor, torch.full_like(tensor, val))


def test_sink_local_stage_is_drained_one_tensor_at_a_time(monkeypatch):
    monkeypatch.setattr(eng.dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(eng.dist, "get_global_rank", lambda group, i: i)
    monkeypatch.setattr(eng.dist, "get_rank", lambda: 0)
    seen = []

    def take(name, shape, dtype):
        seen.append(name)
        return torch.zeros(shape, dtype=dtype)

    items = eng.MegatronNativeEngine._stream_to_sink(
        0, object(), 0, [METAS[:3]], 1024, take, lambda: None
    )
    assert next(items)[0] == "a"
    assert seen == ["a"]
    assert [name for name, _ in items] == ["b", "c"]


@pytest.mark.parametrize("budget_mb,large", [(1, False), (0, False), (1, True)])
def test_packed_export_delivery(monkeypatch, budget_mb, large):
    from atomrl.engine.training import model_specs
    from atomrl.workers.actor_worker import AtomActorWorker

    # Feed rank 1's real packed payload into rank 0's receive path.
    stage = [
        [(f"{r}.a", torch.tensor([r + 1.0])), (f"{r}.b", torch.tensor([3 + r, 5 + r]))]
        for r in range(2)
    ]
    if large:
        stage[1].insert(0, ("large", torch.arange(262145, dtype=torch.float32)))
    meta = [[(k, t.shape, t.dtype) for k, t in row] for row in stage]
    rank = 1
    mpu = SimpleNamespace(
        get_pipeline_model_parallel_world_size=lambda: 2,
        get_pipeline_model_parallel_group=lambda: object(),
        get_pipeline_model_parallel_rank=lambda: rank,
    )
    monkeypatch.setitem(
        sys.modules, "megatron.core", SimpleNamespace(parallel_state=mpu)
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    real_empty = torch.empty
    monkeypatch.setattr(
        torch, "empty", lambda shape, dtype, device=None: real_empty(shape, dtype=dtype)
    )
    monkeypatch.setattr(eng.dist, "get_rank", lambda: rank)
    monkeypatch.setattr(eng.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(eng.dist, "get_global_rank", lambda group, i: i)

    def gather(output, local, group):
        output[:] = meta

    monkeypatch.setattr(eng.dist, "all_gather_object", gather)
    wire = []

    def send(t, dst, group):
        assert dst == 0 and rank == 1
        wire.append(t.clone())

    def receive(t, src, group):
        assert src == 1 and rank == 0
        sent = next(incoming)
        assert t.shape == sent.shape and t.dtype == sent.dtype
        t.copy_(sent)

    monkeypatch.setattr(eng.dist, "send", send)
    monkeypatch.setattr(eng.dist, "recv", receive)
    monkeypatch.setattr(model_specs.gpt, "megatron_to_hf", lambda pairs, dims: pairs)
    engine = object.__new__(eng.MegatronNativeEngine)
    engine.module = object()
    engine._dims = None
    engine._spec = model_specs.QWEN3_DENSE
    engine._agreed_export_limits_mb = lambda: (0, budget_mb)
    engine._stage_plan = lambda stack: stage[rank]
    engine._stage_metadata = lambda recipes: meta[rank]
    engine._stage_named_params = iter
    worker = object.__new__(AtomActorWorker)
    worker._engine = engine

    def capture_export(params, *args, codec, acknowledged_version, direct_sparse):
        assert codec == "full"
        assert acknowledged_version is None
        assert not direct_sparse
        return list(params)

    worker._broadcast_weights_rdma = capture_export
    worker.rank = rank
    assert worker.send_weights_rdma(version=1, bucket_size_mb=1) == {"writer": False}
    assert len(wire) == (2 if large or budget_mb == 0 else 1)
    incoming = iter(wire)
    worker.rank = rank = 0
    received = worker.send_weights_rdma(version=1, bucket_size_mb=1)
    assert not hasattr(engine, "export_sink_rank")
    assert next(incoming, None) is None
    incoming = iter(wire)
    broadcasts = []

    def broadcast(t, src, group):
        broadcasts.append(src)
        if src == 1:
            receive(t, src, group)

    monkeypatch.setattr(eng.dist, "broadcast", broadcast)
    stream, _ = engine.get_per_tensor_param(consumer_ranks={0})
    delivered = list(stream)
    assert broadcasts == [0] * (1 if budget_mb else 2) + [1] * len(wire)
    assert next(incoming, None) is None
    for actual in (received, delivered):
        for (k, t), (name, expected) in zip(actual, stage[0] + stage[1], strict=True):
            assert k == name and t.dtype == expected.dtype
            assert torch.equal(t, expected)


@pytest.mark.parametrize("family", ["DSV3", "QWEN3_MOE"])
@pytest.mark.parametrize("targets", [{"sink_rank": 0}, {"consumer_ranks": {0, 2}}])
@pytest.mark.parametrize("stack", [False, True])
def test_moe_export_forwards_target_and_preserves_router_bias(
    monkeypatch, family, targets, stack
):
    from atomrl.engine.training import model_specs

    engine = object.__new__(eng.MegatronNativeEngine)
    engine.module = object()
    engine._spec = getattr(model_specs, family)
    engine._dims = object()
    seen = []

    def gather(stack_experts=False, **route):
        seen.append((stack_experts, route))
        yield "expert", torch.ones(1)

    engine._full_megatron_named_params_moe = gather
    engine._router_bias_buffers = lambda: iter([("router_bias", torch.zeros(1))])
    monkeypatch.setattr(model_specs.dsv3, "megatron_to_hf", lambda pairs: pairs)
    monkeypatch.setattr(model_specs.gpt, "megatron_to_hf", lambda pairs, dims: pairs)
    stream, _ = engine.get_per_tensor_param(stack_experts=stack, **targets)
    names = [name for name, _ in stream]
    assert seen == [(stack and family == "QWEN3_MOE", targets)]
    assert names == (["expert", "router_bias"] if family == "DSV3" else ["expert"])


def test_pp_packed_sender_releases_materialized_gathers(monkeypatch):
    import weakref

    # Simulate a remote TP stage. The consumer drops each local result.
    metas = [(f"p{i}", (4,), torch.float32) for i in range(4)]
    monkeypatch.setattr(eng.dist, "get_rank", lambda: 1)
    monkeypatch.setattr(eng.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(eng.dist, "get_global_rank", lambda group, rank: rank)
    allocate = torch.empty
    monkeypatch.setattr(
        torch, "empty", lambda shape, dtype, device: allocate(shape, dtype=dtype)
    )
    sources = []
    sent = []

    def gather(k, shape, dtype):
        # An iterator can still hold its previous yield, but not the whole group.
        assert all(ref() is None for ref in sources[:-1])
        tensor = torch.full(shape, float(len(sources)), dtype=dtype)
        sources.append(weakref.ref(tensor))
        return tensor

    def send(tensor, dst, group):
        assert dst == 0
        sent.append(tensor.clone())

    monkeypatch.setattr(eng.dist, "send", send)
    pairs = eng.MegatronNativeEngine._stream_to_sink(
        0, object(), 1, [[], metas], 1024, gather, lambda: None
    )
    for i, (k, t) in enumerate(pairs):
        assert k == f"p{i}" and t.tolist() == [float(i)] * 4
        del t
    assert len(sources) == 4 and len(sent) == 1
    assert all(ref() is None for ref in sources)
    group = next(iter(eng._pp_chunk_plan(metas, 1024)))
    for i, offset, nbytes in group:
        assert (
            sent[0][offset : offset + nbytes].view(torch.float32).tolist()
            == [float(i)] * 4
        )


def test_pp_broadcast_releases_previous_buffer_before_next_allocation(monkeypatch):
    import weakref

    mpu = SimpleNamespace(
        get_pipeline_model_parallel_world_size=lambda: 2,
        get_pipeline_model_parallel_group=lambda: object(),
        get_pipeline_model_parallel_rank=lambda: 0,
    )
    monkeypatch.setitem(
        sys.modules, "megatron.core", SimpleNamespace(parallel_state=mpu)
    )
    # Local packed pair, remote singleton, then a second packed pair.
    local = [("a", (1,), torch.float32), ("b", (1,), torch.float32)]
    remote = [("large", (1 << 19,), torch.float32), *local]

    def gather(output, entry, group):
        output[:] = [entry, remote]

    monkeypatch.setattr(eng.dist, "all_gather_object", gather)
    monkeypatch.setattr(eng.dist, "get_global_rank", lambda group, i: i)
    monkeypatch.setattr(eng.dist, "broadcast", lambda t, src, group: None)
    engine = object.__new__(eng.MegatronNativeEngine)
    engine._agreed_export_limits_mb = lambda: (0, 1)
    engine._stage_plan = lambda stack: local
    engine._stage_metadata = lambda plan: plan
    engine._stage_named_params = lambda plan: (
        (k, torch.ones(shape)) for k, shape, _ in plan
    )
    allocate = torch.empty
    buffers = []

    def tracked_empty(shape, *, dtype, device):
        assert all(ref() is None for ref in buffers)
        buf = allocate(shape, dtype=dtype)
        buffers.append(weakref.ref(buf))
        return buf

    monkeypatch.setattr(torch, "empty", tracked_empty)
    stream = engine._full_named_params()
    # The consumer releases each view before requesting the next one.
    assert [next(stream)[0] for _ in range(5)] == ["a", "b", "large", "a", "b"]
    assert list(stream) == []
    assert len(buffers) == 3
