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
    """Captures the (name, tensor) stream instead of putting it on a socket:
    the names in order, and the tensors by name."""

    captured: typing.ClassVar[list[str]] = []
    tensors: typing.ClassVar[dict[str, torch.Tensor]] = {}
    last_kwargs: typing.ClassVar[dict] = {}

    def __init__(self, **kwargs):
        _Sender.last_kwargs = kwargs
        _Sender.captured = []
        _Sender.tensors = {}
        self.stats: dict[str, float] = {}

    async def async_send_weights(self, stream):
        for name, tensor in stream:
            _Sender.captured.append(name)
            _Sender.tensors[name] = tensor
        return True


class _StreamEngine:
    """A Megatron engine's export: one-shot, and sized by the engine.
    ``offloaded`` records how many tensors the sender had taken at each
    ``offload_exported_params``; ``get_per_tensor_param`` raises
    ``reload_error`` if set."""

    def __init__(self, params):
        self.params = params
        self.asked = []
        self.offloaded: list[int] = []
        self.reload_error: Exception | None = None

    def offload_exported_params(self):
        self.offloaded.append(len(_Sender.captured))

    def get_per_tensor_param(self, **kwargs):
        if self.reload_error is not None:
            raise self.reload_error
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
    w.world_size = 1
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
    worker.config = {}
    worker.update_weights_ipc_send(is_atom=True)
    assert _Sender.captured == [
        "model.layers.0.self_attn.q_proj.weight",
        "model.norm.weight",
    ]
    assert _Sender.last_kwargs["min_bucket_bytes"] == 768 << 20
    assert worker._engine.asked == [False]


def test_vllm_needs_no_bucket_floor(worker) -> None:
    worker.config = {}
    worker.update_weights_ipc_send(is_atom=False)
    assert _Sender.last_kwargs["min_bucket_bytes"] == 0
    assert worker._engine.asked == []


def test_the_export_is_offloaded_once_the_sender_took_it(worker) -> None:
    worker.config = {}
    worker.update_weights_ipc_send()
    assert worker._engine.offloaded == [2]


def test_the_export_is_offloaded_when_the_send_fails(worker, monkeypatch) -> None:
    async def failing_send(self, stream):
        for name, _ in stream:
            _Sender.captured.append(name)
            raise RuntimeError("the receiver left")

    monkeypatch.setattr(_Sender, "async_send_weights", failing_send)
    worker.config = {}
    with pytest.raises(RuntimeError, match="receiver left"):
        worker.update_weights_ipc_send()
    assert worker._engine.offloaded == [1]


def test_the_export_is_offloaded_when_the_engine_fails_to_hand_it_out(
    worker,
) -> None:
    """The engine reloads offloaded parameters before work that can raise in
    ``get_per_tensor_param`` itself (PP > 1), so the call is inside the try."""
    worker._engine.reload_error = RuntimeError("metadata gather failed")
    worker.config = {}
    _Sender.captured = []
    with pytest.raises(RuntimeError, match="metadata gather failed"):
        worker.update_weights_ipc_send()
    assert worker._engine.offloaded == [0]


def test_the_base_engine_has_nothing_to_offload_after_an_export() -> None:
    """FSDP's export offloads its own parameters; it inherits this no-op."""
    assert FSDP2Engine.offload_exported_params is BaseEngine.offload_exported_params
    assert object.__new__(BaseEngine).offload_exported_params() is None


def _fp8_checkpoint(path):
    """A block-FP8 checkpoint without scaled weights: no FP8 quantizer runs."""
    from safetensors.torch import save_file

    save_file(
        {
            "model.layers.0.self_attn.q_proj.weight": torch.zeros(4, 4).bfloat16(),
            "model.norm.weight": torch.zeros(4),
            "mtp.0.norm.weight": torch.zeros(64),
        },
        str(path / "model.safetensors"),
    )
    return str(path)


def test_a_checkpoint_format_sync_sends_the_checkpoints_tensors(
    worker, tmp_path
) -> None:
    worker.config = {"policy": {"model_name": _fp8_checkpoint(tmp_path)}}
    worker.update_weights_ipc_send(fp8_quantize=True, is_atom=True)
    assert _Sender.captured == [
        "model.layers.0.self_attn.q_proj.weight",
        "model.norm.weight",
    ]
    # The layout's largest sent tensor (the BF16 q_proj weight, 32 bytes), not
    # the engine's estimate, and not the larger unsent mtp. tensor.
    assert _Sender.last_kwargs["min_bucket_bytes"] == 4 * 4 * 2
    assert worker._engine.asked == []


def test_a_checkpoint_format_sync_keeps_fp32_tensors_fp32(worker, tmp_path) -> None:
    """The checkpoint's FP32 norm goes out bit-exact: a round trip through BF16
    on the way would round 1 + 2**-20 to 1."""
    norm = torch.full((4,), 1.0 + 2**-20)
    worker._engine = _StreamEngine(
        [
            ("model.layers.0.self_attn.q_proj.weight", torch.zeros(4, 4).bfloat16()),
            ("model.norm.weight", norm),
        ]
    )
    worker.config = {"policy": {"model_name": _fp8_checkpoint(tmp_path)}}
    worker.update_weights_ipc_send(fp8_quantize=True, is_atom=True)
    sent = _Sender.tensors["model.norm.weight"]
    assert sent.dtype == torch.float32
    assert torch.equal(sent, norm)


@pytest.mark.parametrize("fp8_quantize", [False, True])
def test_a_sync_not_in_checkpoint_format_reads_no_checkpoint(
    worker, monkeypatch, fp8_quantize
) -> None:
    """ATOM BF16, or a vLLM FP8 sync (its quantizer replaced here)."""
    monkeypatch.setattr(
        AtomActorWorker,
        "_rollout_fp8_checkpoint_layout",
        lambda self: pytest.fail("read the checkpoint layout"),
    )
    fake_quantizer = ModuleType("atomrl.engine.inference.fp8_weight_quantizer")
    fake_quantizer.quantize_weights_fp8_per_block = lambda stream, **kwargs: stream
    monkeypatch.setitem(sys.modules, fake_quantizer.__name__, fake_quantizer)
    worker.config = {}
    worker.update_weights_ipc_send(fp8_quantize=fp8_quantize, is_atom=not fp8_quantize)
    assert len(_Sender.captured) == 2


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
