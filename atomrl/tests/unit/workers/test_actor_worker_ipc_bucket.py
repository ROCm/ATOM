# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The colocated CUDA-IPC weight sync's bucket floor for ATOM, on CPU tensors."""

from __future__ import annotations

import sys
import typing
from types import ModuleType, SimpleNamespace

import pytest
import torch
from atomrl.engine.training.base_engine import BaseEngine
from atomrl.engine.training.fsdp_engine import FSDP2Engine
from atomrl.engine.training.megatron_base_engine import MegatronBaseEngine
from atomrl.engine.training.megatron_engine import MegatronEngine
from atomrl.workers.actor_worker import AtomActorWorker


class _Sender:
    """Captures the (name, tensor) stream instead of putting it on a socket."""

    captured: typing.ClassVar[list[str]] = []
    last_kwargs: typing.ClassVar[dict] = {}

    def __init__(self, **kwargs):
        _Sender.last_kwargs = kwargs
        _Sender.captured = []
        self.stats: dict[str, float] = {}

    async def async_send_weights(self, stream):
        _Sender.captured.extend(name for name, _ in stream)
        return True


class _StreamEngine:
    """A Megatron engine's export: one-shot, and sized by the engine."""

    is_param_offload_enabled = False

    def __init__(self, params):
        self.params = params
        self.asked = []

    def get_per_tensor_param(self, **kwargs):
        return iter(self.params), None

    def largest_export_tensor_bytes(self, keep_fp32=False):
        self.asked.append(keep_fp32)
        return 768 << 20


@pytest.fixture
def worker(monkeypatch):
    fake_ray = ModuleType("ray")
    fake_ray.get_runtime_context = lambda: SimpleNamespace(get_job_id=lambda: "job-0")
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    fake_transfer = ModuleType("atomrl.engine.inference.bucketed_weight_transfer")
    fake_transfer.BucketedWeightSender = _Sender
    monkeypatch.setitem(
        sys.modules, "atomrl.engine.inference.bucketed_weight_transfer", fake_transfer
    )
    # The CPU lane has no device: the send's move to CUDA keeps the tensor here.
    real_to = torch.Tensor.to

    def to(self, *args, **kwargs):
        if args and str(args[0]) == "cuda":
            return self
        return real_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", to)
    w = object.__new__(AtomActorWorker)
    w.rank = 0
    w._peak_carry_alloc = 0.0
    w._peak_carry_reserved = 0.0
    w._engine = _StreamEngine(
        [
            ("model.layers.0.self_attn.q_proj.weight", torch.zeros(4, 4).bfloat16()),
            ("model.norm.weight", torch.zeros(4).bfloat16()),
        ]
    )
    return w


def test_atom_bucket_floor_comes_from_the_engine_and_the_stream_is_sent_whole(
    worker,
) -> None:
    """Sizing the bucket by scanning a one-shot export used to drain it, so the
    sync sent nothing ("ATOM online weight reload: weights=0")."""
    worker.config = {
        "policy": {"generation_backend": "atom", "model_name": "Qwen/Qwen3-8B"}
    }
    worker.update_weights_ipc_send()
    assert _Sender.captured == [
        "model.layers.0.self_attn.q_proj.weight",
        "model.norm.weight",
    ]
    assert _Sender.last_kwargs["min_bucket_bytes"] == 768 << 20
    assert worker._engine.asked == [False]


def test_vllm_needs_no_bucket_floor(worker) -> None:
    worker.config = {"policy": {"generation_backend": "vllm"}}
    worker.update_weights_ipc_send()
    assert _Sender.last_kwargs["min_bucket_bytes"] == 0
    assert worker._engine.asked == []


@pytest.mark.parametrize("backend", ["atom", "ATOM", "Atom"])
def test_atom_ipc_uses_the_rollout_tp_regardless_of_backend_case(worker, backend):
    worker.rank = 11
    worker.config = {
        "policy": {
            "generation_backend": backend,
            "generation": {
                "atom_cfg": {"tensor_parallel_size": 8},
                "vllm_cfg": {"tensor_parallel_size": 1},
            },
        }
    }
    worker.update_weights_ipc_send()
    assert _Sender.last_kwargs["zmq_handle"].endswith("-replica-1-rank-3.sock")
    assert _Sender.last_kwargs["double_buffer"] is False


@pytest.mark.parametrize("engine_cls", [MegatronBaseEngine, MegatronEngine])
def test_a_megatron_engine_sizes_its_export_from_the_checkpoint_it_loaded(
    engine_cls,
) -> None:
    engine = object.__new__(engine_cls)
    engine._record_export_sizes(
        {
            "model.embed_tokens.weight": torch.zeros(64, 32, dtype=torch.bfloat16),
            "lm_head.weight": torch.zeros(80, 32, dtype=torch.float32),
        }
    )
    # FP32 goes out as BF16 unless kept.
    assert engine.largest_export_tensor_bytes() == 80 * 32 * 2
    assert engine.largest_export_tensor_bytes(keep_fp32=True) == 80 * 32 * 4


@pytest.mark.parametrize("engine_cls", [MegatronBaseEngine, MegatronEngine])
def test_a_megatron_export_without_recorded_sizes_is_refused(engine_cls) -> None:
    """A Megatron module holds this rank's shards, smaller than what it sends."""
    with pytest.raises(RuntimeError, match="largest tensor"):
        object.__new__(engine_cls).largest_export_tensor_bytes()


def test_an_engine_says_how_it_sizes_its_export() -> None:
    with pytest.raises(NotImplementedError):
        object.__new__(BaseEngine).largest_export_tensor_bytes()


def test_the_fsdp_export_is_sized_from_the_module() -> None:
    engine = object.__new__(FSDP2Engine)
    engine.module = torch.nn.Linear(32, 16).float()
    assert engine.largest_export_tensor_bytes() == 16 * 32 * 2
