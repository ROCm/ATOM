# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Colocated CUDA-IPC weight sync to an ATOM replica with TP > 1.

An ATOM replica listens on its rank-0 socket only and copies every bucket to
its other GPUs itself, so only the actor on the replica's first GPU sends. The
trainer passes the replica manager's TP and backend; the worker reads neither
from its config.
"""

from __future__ import annotations

import sys
import typing
from types import ModuleType, SimpleNamespace

import pytest
import torch
from atomrl.workers.actor_worker import AtomActorWorker


class _Sender:
    built: typing.ClassVar[list[dict]] = []

    def __init__(self, **kwargs):
        _Sender.built.append(kwargs)
        self.stats: dict[str, float] = {}

    async def async_send_weights(self, stream):
        # Not drained: the real stream moves every tensor to the device.
        return True


# What the trainer passes for TP2 ATOM replicas.
ATOM_TP2 = {"rollout_tp": 2, "is_atom": True}


@pytest.fixture
def worker(monkeypatch):
    fake_ray = ModuleType("ray")
    fake_ray.get_runtime_context = lambda: SimpleNamespace(get_job_id=lambda: "job-0")
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    fake_transfer = ModuleType("atomrl.engine.inference.bucketed_weight_transfer")
    fake_transfer.BucketedWeightSender = _Sender
    monkeypatch.setitem(
        sys.modules,
        "atomrl.engine.inference.bucketed_weight_transfer",
        fake_transfer,
    )
    _Sender.built = []

    w = object.__new__(AtomActorWorker)
    w.config = {}
    w._peak_carry_alloc = 0.0
    w._peak_carry_reserved = 0.0
    w.world_size = 4
    return w


@pytest.mark.parametrize("rank", [1, 3])
def test_only_the_replicas_first_gpu_sends_to_atom(worker, rank) -> None:
    drained: list[str] = []

    def export():
        # The Megatron engines' one-shot generator: its gathers are collectives,
        # so a rank that sends nothing must still run it to the end.
        for name in ("model.embed_tokens.weight", "model.norm.weight"):
            drained.append(name)
            yield name, torch.zeros(4, dtype=torch.bfloat16)

    worker.rank = rank
    worker._engine = SimpleNamespace(
        # With param_offload the drained export is offloaded again here too.
        offload_exported_params=lambda: drained.append("offload"),
        get_per_tensor_param=lambda *a, **kw: (export(), None),
    )

    stats = worker.update_weights_ipc_send(**ATOM_TP2)

    assert _Sender.built == []
    assert drained == ["model.embed_tokens.weight", "model.norm.weight", "offload"]
    assert stats["send_s"] == 0.0 and "total_s" in stats


def test_a_replicas_first_gpu_sends_to_that_replica(worker) -> None:
    worker.rank = 2
    params = [("model.norm.weight", torch.zeros(4, dtype=torch.bfloat16))]
    worker._engine = SimpleNamespace(
        offload_exported_params=lambda: None,
        get_per_tensor_param=lambda *a, **kw: (params, None),
        largest_export_tensor_bytes=lambda keep_fp32=False: 8,
    )

    worker.update_weights_ipc_send(**ATOM_TP2)

    [kwargs] = _Sender.built
    assert kwargs["zmq_handle"].endswith("-replica-1-rank-0.sock")


@pytest.mark.parametrize("rank", [1, 2])
def test_the_export_is_read_by_the_replicas_first_ranks_only(worker, rank) -> None:
    """The PP export may skip groups without a sender, and only during the sync."""
    seen = []
    engine = SimpleNamespace(
        export_consumer_ranks="preserve",
        largest_export_tensor_bytes=lambda keep_fp32=False: 8,
        offload_exported_params=lambda: None,
    )

    def get_per_tensor_param(*_a, **_kw):
        seen.append(_kw.get("consumer_ranks"))
        return [("model.norm.weight", torch.zeros(4, dtype=torch.bfloat16))], None

    engine.get_per_tensor_param = get_per_tensor_param
    worker.rank = rank
    worker._engine = engine

    worker.update_weights_ipc_send(**ATOM_TP2)

    # TP2 replicas over 4 actors: ranks 0 and 2 send.
    assert seen == [frozenset({0, 2})]
    assert engine.export_consumer_ranks == "preserve"


@pytest.mark.parametrize("rank", [1, 3])
def test_a_checkpoint_format_sync_sends_from_every_gpu_of_the_replica(
    worker, monkeypatch, rank
) -> None:
    """ATOM opens one socket per TP rank for it, so every rank reads the export
    and sends to the TP rank on its own GPU."""
    from atomrl.workers import actor_worker

    seen = []
    monkeypatch.setattr(
        actor_worker, "export_like_checkpoint", lambda stream, layout: stream
    )
    monkeypatch.setattr(
        AtomActorWorker,
        "_rollout_fp8_checkpoint_layout",
        lambda self: SimpleNamespace(max_sent_nbytes=lambda: 8),
    )

    def get_per_tensor_param(*_a, **kw):
        seen.append(kw.get("consumer_ranks"))
        return [("model.norm.weight", torch.zeros(4))], None

    worker.rank = rank
    worker._engine = SimpleNamespace(
        get_per_tensor_param=get_per_tensor_param,
        offload_exported_params=lambda: None,
    )

    worker.update_weights_ipc_send(fp8_quantize=True, **ATOM_TP2)

    assert seen == [None]
    assert len(_Sender.built) == 1
    assert _Sender.built[0]["zmq_handle"].endswith(
        f"-replica-{rank // 2}-rank-{rank % 2}.sock"
    )


@pytest.mark.parametrize("rollout_tp, replica", [(2, 1), (1, 2)])
def test_sender_addresses_the_tp_it_is_given(worker, rollout_tp, replica) -> None:
    # A config that disagrees is not read: the manager's TP is the one source.
    worker.config = {
        "policy": {
            "generation_backend": "atom",
            "generation": {"atom_cfg": {"tensor_parallel_size": 4}},
        }
    }
    worker.rank = 2
    worker._engine = SimpleNamespace(
        offload_exported_params=lambda: None,
        get_per_tensor_param=lambda *a, **kw: ([], None),
        largest_export_tensor_bytes=lambda keep_fp32=False: 8,
    )
    worker.update_weights_ipc_send(rollout_tp=rollout_tp, is_atom=True)
    [kwargs] = _Sender.built
    assert kwargs["zmq_handle"].endswith(f"-replica-{replica}-rank-0.sock")


def test_non_sender_counts_gather_memory(worker, monkeypatch) -> None:
    worker.rank = 1
    worker._engine = SimpleNamespace(
        offload_exported_params=lambda: None,
        get_per_tensor_param=lambda **kw: ([], None),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 2 << 30)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 6 << 30)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 7 << 30)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    stats = worker.update_weights_ipc_send(**ATOM_TP2)
    assert stats["peak_alloc_gb"] == 6.0
    assert stats["peak_extra_gb"] == 4.0


def test_non_sender_stages_offloaded_shards_before_gather(worker, monkeypatch):
    """A non-sender still joins the sender's GPU-mesh collectives."""
    import torch.distributed.tensor

    events = []

    class Shard:
        device_mesh = SimpleNamespace(device_type="cuda")

        def __init__(self, name, device):
            self.name = name
            self.device = torch.device(device)

        def to(self, device, *, non_blocking):
            assert non_blocking
            events.append(("stage", self.name))
            return Shard(self.name, device)

        def full_tensor(self):
            assert self.device.type == self.device_mesh.device_type
            events.append(("gather", self.name))

    def export(*, stack_experts, stage_on_gpu, consumer_ranks):
        assert consumer_ranks == {0, 2}
        assert not stack_experts and not stage_on_gpu
        return [("a", Shard("a", "cpu")), ("b", Shard("b", "cuda"))], None

    monkeypatch.setattr(torch.distributed.tensor, "DTensor", Shard)
    worker.rank = 1
    worker._engine = SimpleNamespace(
        offload_exported_params=lambda: None, get_per_tensor_param=export
    )

    worker.update_weights_ipc_send(**ATOM_TP2)

    assert events == [("stage", "a"), ("gather", "a"), ("gather", "b")]
    assert not _Sender.built
