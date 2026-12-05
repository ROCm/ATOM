# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import asyncio
import contextlib
import gc
import sys
import weakref
from types import ModuleType, SimpleNamespace
from typing import ClassVar

import pytest
import torch
from torch import nn

try:
    import resource  # noqa: F401
except ModuleNotFoundError:
    sys.modules["resource"] = SimpleNamespace(
        RUSAGE_SELF=0,
        getrusage=lambda _: SimpleNamespace(ru_maxrss=0),
    )

from atomrl.core.config import WeightSyncConfig
from atomrl.draft_trainer import DraftTrainer, PolicyWeightProvider
from atomrl.engine.inference.atom_ray_server import ATOMRayServer
from atomrl.engine.inference.bucketed_weight_transfer import ensure_async_iterator
from atomrl.trainer.rl_trainer import RLTrainer
from atomrl.workers.actor_worker import AtomActorWorker


class _Policy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lm_head = nn.Linear(2, 3, bias=False)


class _Draft(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(2, elementwise_affine=True, bias=False)
        self.q_proj = nn.Linear(2, 2, bias=False)
        self.gate_proj = nn.Linear(2, 4, bias=False)


def _draft_trainer(model: nn.Module | None = None) -> DraftTrainer:
    model = model or _Draft()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    return DraftTrainer(
        model,
        optimizer,
        None,
        SimpleNamespace(loss_weight=1.0),
        PolicyWeightProvider(_Policy(), target_dtype=torch.bfloat16),
        max_grad_norm=1.0,
    )


def test_draft_export_uses_atom_source_names_bf16_values_and_no_shared_weights():
    trainer = _draft_trainer()
    with torch.no_grad():
        for index, parameter in enumerate(trainer.model.parameters(), 1):
            parameter.fill_(index)

    exported = dict(trainer.iter_export_parameters(world_size=1))

    assert set(exported) == {"norm.weight", "q_proj.weight", "gate_proj.weight"}
    assert all(tensor.dtype is torch.bfloat16 for tensor in exported.values())
    assert all(
        tensor.is_contiguous() and not tensor.requires_grad
        for tensor in exported.values()
    )
    assert exported["q_proj.weight"].float().eq(2).all()
    assert not any(name.startswith(("embed_tokens.", "lm_head.")) for name in exported)


def test_draft_export_names_do_not_convert_and_tensor_export_is_lazy(monkeypatch):
    trainer = _draft_trainer()
    conversions = []
    original_to = torch.Tensor.to

    def observed_to(tensor, *args, **kwargs):
        conversions.append((args, kwargs))
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", observed_to)
    names = trainer.export_parameter_names(world_size=1)
    stream = trainer.iter_export_parameters(world_size=1)

    assert names == ("norm.weight", "q_proj.weight", "gate_proj.weight")
    assert conversions == []
    first_name, first_tensor = next(stream)
    assert first_name == "norm.weight"
    assert first_tensor.dtype is torch.bfloat16
    assert len(conversions) == 1


def test_actor_sender_passes_lazy_draft_stream_without_materializing(monkeypatch):
    events = []
    tensors = [
        torch.ones(2, dtype=torch.bfloat16),
        torch.ones(3, dtype=torch.bfloat16),
    ]

    class Draft:
        joint_local_version = 4
        model = SimpleNamespace(named_parameters=lambda: iter(zip(("a", "b"), tensors)))

        @staticmethod
        def export_parameter_names(*, world_size):
            assert world_size == 1
            events.append("names")
            return ("a", "b")

        @staticmethod
        def iter_export_parameters(*, world_size):
            assert world_size == 1
            for name, tensor in zip(("a", "b"), tensors):
                events.append(f"yield:{name}")
                yield name, tensor

    class Sender:
        stats: ClassVar[dict] = {}

        def __init__(self, **kwargs):
            assert kwargs["expected_names"] == ("a", "b")
            assert events == ["names"]
            events.append("sender:init")

        async def async_send_weights(self, stream):
            for name, _tensor in stream:
                events.append(f"send:{name}")

    fake_ray = ModuleType("ray")
    fake_ray.get_runtime_context = lambda: SimpleNamespace(get_job_id=lambda: "job")
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    transfer = ModuleType("atomrl.engine.inference.bucketed_weight_transfer")
    transfer.BucketedWeightSender = Sender
    monkeypatch.setitem(
        sys.modules,
        "atomrl.engine.inference.bucketed_weight_transfer",
        transfer,
    )
    original_to = torch.Tensor.to

    def no_cuda_copy(tensor, *args, **kwargs):
        if args and args[0] == "cuda":
            return tensor
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", no_cuda_copy)
    worker = object.__new__(AtomActorWorker)
    worker.rank = 0
    worker.world_size = 1
    worker.config = {
        "policy": {
            "generation_backend": "atom",
            "generation": {"vllm_cfg": {"tensor_parallel_size": 1}},
        }
    }
    worker._engine = object()
    worker._draft_trainer = Draft()
    worker._peak_carry_alloc = 0.0
    worker._peak_carry_reserved = 0.0

    worker.update_draft_weights_ipc_send(version=3)

    assert events == [
        "names",
        "sender:init",
        "yield:a",
        "send:a",
        "yield:b",
        "send:b",
    ]


def test_atom_sender_uses_atom_tp1_endpoints_when_vllm_tp_is_larger(monkeypatch):
    handles = []
    tensor = torch.ones(1, dtype=torch.bfloat16)

    class Draft:
        joint_local_version = 1
        model = SimpleNamespace(named_parameters=lambda: iter([("a", tensor)]))

        @staticmethod
        def export_parameter_names(*, world_size):
            assert world_size == 8
            return ("a",)

        @staticmethod
        def iter_export_parameters(*, world_size):
            assert world_size == 8
            yield "a", tensor

    class Sender:
        stats: ClassVar[dict] = {}

        def __init__(self, **kwargs):
            handles.append(kwargs["zmq_handle"])

        async def async_send_weights(self, stream):
            list(stream)

    fake_ray = ModuleType("ray")
    fake_ray.get_runtime_context = lambda: SimpleNamespace(get_job_id=lambda: "job")
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    transfer = ModuleType("atomrl.engine.inference.bucketed_weight_transfer")
    transfer.BucketedWeightSender = Sender
    monkeypatch.setitem(
        sys.modules,
        "atomrl.engine.inference.bucketed_weight_transfer",
        transfer,
    )
    original_to = torch.Tensor.to

    def no_cuda_copy(value, *args, **kwargs):
        if args and args[0] == "cuda":
            return value
        return original_to(value, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", no_cuda_copy)
    for rank in range(8):
        worker = object.__new__(AtomActorWorker)
        worker.rank = rank
        worker.world_size = 8
        worker.config = {
            "policy": {
                "generation_backend": "atom",
                "generation": {
                    "atom_cfg": {"tensor_parallel_size": 1},
                    "vllm_cfg": {"tensor_parallel_size": 4},
                },
            }
        }
        worker._engine = object()
        worker._draft_trainer = Draft()
        worker._peak_carry_alloc = 0.0
        worker._peak_carry_reserved = 0.0

        worker.update_draft_weights_ipc_send(version=2)

    assert handles == [
        f"ipc:///tmp/lumen-colocate-zmq-job-replica-{rank}-rank-0.sock"
        for rank in range(8)
    ]

    class PolicyEngine:
        @staticmethod
        def get_per_tensor_param(*, stack_experts):
            assert stack_experts is True
            return iter([("a", tensor)]), None

    worker = object.__new__(AtomActorWorker)
    worker.rank = 7
    worker.world_size = 8
    worker.config = {
        "policy": {
            "generation_backend": "vllm",
            "generation": {
                "atom_cfg": {"tensor_parallel_size": 1},
                "vllm_cfg": {"tensor_parallel_size": 4},
            },
        }
    }
    worker._engine = PolicyEngine()
    worker._peak_carry_alloc = 0.0
    worker._peak_carry_reserved = 0.0

    worker.update_weights_ipc_send(version=2)

    assert handles[-1] == ("ipc:///tmp/lumen-colocate-zmq-job-replica-1-rank-3.sock")


def test_actor_sender_releases_previous_full_before_next_draft_gather(monkeypatch):
    previous_full = None
    events = []

    class FakeDTensor:
        dtype = torch.float32

        def __init__(self, name):
            self.name = name

        def element_size(self):
            return torch.float32.itemsize

        def numel(self):
            return 2

        def to(self, *, dtype):
            return FakeCastedDTensor(self.name, dtype)

    class FakeCastedDTensor:
        def __init__(self, name, dtype):
            self.name = name
            self.dtype = dtype

        def full_tensor(self):
            if self.name == "second":
                gc.collect()
                assert previous_full is not None
                assert previous_full() is None
            events.append(f"gather:{self.name}")
            return torch.ones(2, dtype=self.dtype)

    trainer = _draft_trainer()
    parameters = [
        ("first", FakeDTensor("first")),
        ("second", FakeDTensor("second")),
    ]
    trainer.model = SimpleNamespace(named_parameters=lambda: iter(parameters))

    class Sender:
        stats: ClassVar[dict] = {}

        def __init__(self, **_kwargs):
            pass

        async def async_send_weights(self, stream):
            nonlocal previous_full
            iterator = ensure_async_iterator(stream)
            first_name, first_full = await anext(iterator)
            assert first_name == "first"
            previous_full = weakref.ref(first_full)
            del first_name, first_full
            gc.collect()
            await anext(iterator)

    fake_ray = ModuleType("ray")
    fake_ray.get_runtime_context = lambda: SimpleNamespace(get_job_id=lambda: "job")
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    transfer = ModuleType("atomrl.engine.inference.bucketed_weight_transfer")
    transfer.BucketedWeightSender = Sender
    monkeypatch.setitem(
        sys.modules,
        "atomrl.engine.inference.bucketed_weight_transfer",
        transfer,
    )
    import torch.distributed.tensor as tensor_module

    monkeypatch.setattr(tensor_module, "DTensor", FakeDTensor)
    original_to = torch.Tensor.to

    def no_cuda_copy(value, *args, **kwargs):
        if args and args[0] == "cuda":
            return value
        return original_to(value, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", no_cuda_copy)
    worker = object.__new__(AtomActorWorker)
    worker.rank = 0
    worker.world_size = 8
    worker.config = {
        "policy": {
            "generation_backend": "atom",
            "generation": {
                "atom_cfg": {"tensor_parallel_size": 1},
                "vllm_cfg": {"tensor_parallel_size": 4},
            },
        }
    }
    worker._engine = object()
    worker._draft_trainer = trainer
    worker._peak_carry_alloc = 0.0
    worker._peak_carry_reserved = 0.0

    worker.update_draft_weights_ipc_send(version=2)

    assert events == ["gather:first", "gather:second"]


def test_draft_export_gathers_each_dtensor_after_cast_in_canonical_order():
    trainer = _draft_trainer()
    events = []

    class FakeDTensor:
        def __init__(self, name):
            self.name = name

        def to(self, *, dtype):
            events.append(("cast", self.name, dtype))
            return FakeCastedDTensor(self.name, dtype)

    class FakeCastedDTensor:
        def __init__(self, name, dtype):
            self.name = name
            self.dtype = dtype

        def full_tensor(self):
            events.append(("gather", self.name, self.dtype))
            return torch.arange(3, dtype=self.dtype)[::2]

    parameters = [
        ("norm.weight", FakeDTensor("norm.weight")),
        ("q_proj.weight", FakeDTensor("q_proj.weight")),
    ]
    trainer.model = SimpleNamespace(named_parameters=lambda: iter(parameters))

    stream = trainer.iter_export_parameters(world_size=8, dtensor_type=FakeDTensor)
    first_name, first = next(stream)
    assert first_name == "norm.weight"
    assert events == [
        ("cast", "norm.weight", torch.bfloat16),
        ("gather", "norm.weight", torch.bfloat16),
    ]
    assert first.dtype is torch.bfloat16 and first.is_contiguous()
    assert next(stream)[0] == "q_proj.weight"
    assert events[-2:] == [
        ("cast", "q_proj.weight", torch.bfloat16),
        ("gather", "q_proj.weight", torch.bfloat16),
    ]


def test_draft_export_names_for_dp8_never_gather_and_plain_params_fail_clearly():
    trainer = _draft_trainer()
    assert trainer.export_parameter_names(world_size=8) == (
        "norm.weight",
        "q_proj.weight",
        "gate_proj.weight",
    )

    with pytest.raises(TypeError, match="non-DTensor.*world_size=8"):
        list(trainer.iter_export_parameters(world_size=8, dtensor_type=()))


def test_draft_export_allows_explicitly_replicated_plain_parameter_under_dp():
    trainer = _draft_trainer()
    parameter = nn.Parameter(torch.ones(2))
    parameter._draft_replicated = True
    trainer.model = SimpleNamespace(
        named_parameters=lambda: iter([("replicated.weight", parameter)])
    )

    exported = list(trainer.iter_export_parameters(world_size=8, dtensor_type=()))

    assert exported[0][0] == "replicated.weight"
    assert exported[0][1].dtype is torch.bfloat16


class _Engine:
    @contextlib.contextmanager
    def weight_sync_session(self):
        yield


def _server(*, joint: bool) -> ATOMRayServer:
    server = ATOMRayServer(
        "model",
        {},
        0,
        draft_cotraining_enabled=joint,
    )
    server.engine = _Engine()
    server._update_weights_from_ipc_sync = lambda version, scope="policy": None
    server._update_weights_from_shm_sync = lambda version, scope="policy": None
    return server


@pytest.mark.parametrize("use_shm", [False, True])
def test_target_and_draft_publish_one_version_and_policy_only_is_unchanged(use_shm):
    joint = _server(joint=True)
    asyncio.run(joint.update_weights_from_ipc(use_shm, 1))
    assert joint.get_joint_weight_status() == {
        "target_version": 1,
        "draft_version": 0,
        "active_version": 0,
        "proposed_version": 1,
        "in_progress": True,
        "failed": False,
        "weights_residency_ready": True,
        "kv_residency_ready": True,
        "sleep_incomplete": False,
    }
    asyncio.run(joint.update_draft_weights_from_ipc(use_shm, 1))
    assert joint.get_joint_weight_status()["active_version"] == 1
    assert joint.get_joint_weight_status()["in_progress"] is False

    policy_only = _server(joint=False)
    asyncio.run(policy_only.update_weights_from_ipc(use_shm, 1))
    assert policy_only.get_joint_weight_status()["active_version"] == 1


def test_server_starts_from_resume_baseline():
    server = ATOMRayServer(
        "model",
        {},
        0,
        draft_cotraining_enabled=True,
        initial_weight_version=6,
    )

    assert server.get_joint_weight_status() == {
        "target_version": 6,
        "draft_version": 6,
        "active_version": 6,
        "proposed_version": None,
        "in_progress": False,
        "failed": False,
        "weights_residency_ready": True,
        "kv_residency_ready": True,
        "sleep_incomplete": False,
    }


def test_generation_is_guarded_until_resume_refit():
    trainer = object.__new__(RLTrainer)
    trainer._joint_resume_refit_required = True

    with pytest.raises(RuntimeError, match="resumed joint rollout refit"):
        trainer._rollout_with_ray_vllm(["prompt"], 1)


def test_draft_failure_stays_inactive_and_same_version_retry_completes():
    server = _server(joint=True)
    asyncio.run(server.update_weights_from_ipc(False, 1))

    def fail(_version, scope="policy"):
        raise RuntimeError("draft load failed")

    server._update_weights_from_ipc_sync = fail
    with pytest.raises(RuntimeError, match="draft load failed"):
        asyncio.run(server.update_draft_weights_from_ipc(False, 1))
    status = server.get_joint_weight_status()
    assert status["active_version"] == 0
    assert status["failed"] is True
    with pytest.raises(RuntimeError, match="joint weight update"):
        server._assert_generation_ready()

    server._update_weights_from_ipc_sync = lambda version, scope="policy": None
    asyncio.run(server.update_draft_weights_from_ipc(False, 1))
    assert server.get_joint_weight_status()["active_version"] == 1


def test_stale_skipped_and_scope_order_versions_are_rejected():
    server = _server(joint=True)
    with pytest.raises(RuntimeError, match="skipped"):
        asyncio.run(server.update_weights_from_ipc(False, 2))
    with pytest.raises(RuntimeError, match="target"):
        asyncio.run(server.update_draft_weights_from_ipc(False, 1))

    asyncio.run(server.update_weights_from_ipc(False, 1))
    asyncio.run(server.update_draft_weights_from_ipc(False, 1))
    with pytest.raises(RuntimeError, match="stale"):
        asyncio.run(server.update_weights_from_ipc(False, 1))


@pytest.mark.parametrize("backend", ["rdma", "shared_folder"])
def test_online_draft_rejects_unsupported_weight_transport(backend):
    with pytest.raises(ValueError, match="online draft"):
        WeightSyncConfig(backend=backend).validate_online_draft_transport(True)


def test_online_draft_accepts_ipc_or_shm_auto_transport():
    WeightSyncConfig(backend="auto").validate_online_draft_transport(True)


class _Ref:
    def __init__(self, name, action):
        self.name = name
        self.action = action


class _Ray:
    prefer_name = None
    drained: ClassVar[list[str]] = []
    cancelled: ClassVar[list[tuple[str, bool]]] = []

    @staticmethod
    def wait(refs, num_returns=1, timeout=None):
        del num_returns, timeout
        index = next(
            (index for index, ref in enumerate(refs) if ref.name == _Ray.prefer_name),
            0,
        )
        return [refs[index]], refs[:index] + refs[index + 1 :]

    @staticmethod
    def get(value):
        if isinstance(value, list):
            return [_Ray.get(item) for item in value]
        _Ray.drained.append(value.name)
        return value.action()

    @staticmethod
    def cancel(ref, force=False):
        _Ray.cancelled.append((ref.name, force))


class _Remote:
    def __init__(self, name, action):
        self.name = name
        self.action = action

    def remote(self, *args, **kwargs):
        return _Ref(self.name, lambda: self.action(*args, **kwargs))


def _controller(
    *,
    fail_once=None,
    sleeping=True,
    topology=None,
    record_wakes=False,
    record_status=False,
    initially_sleeping=False,
    fail_sleep=False,
):
    events = []
    state = {
        "target": 0,
        "draft": 0,
        "active": 0,
        "in_progress": False,
        "failed": False,
        "fail_once": fail_once,
    }

    def record(name, version):
        events.append((name, version))
        if state["fail_once"] == name:
            state["fail_once"] = None
            raise RuntimeError(f"{name} failed")

    def target(_use_shm, version):
        record("target_recv", version)
        state["target"] = version
        state["in_progress"] = True
        state["failed"] = False
        return True

    def draft(_use_shm, version):
        record("draft_recv", version)
        state["draft"] = version
        state["active"] = version
        state["in_progress"] = False
        state["failed"] = False
        return True

    def status():
        if record_status:
            events.append(("status", -1))
        return {
            "target_version": state["target"],
            "draft_version": state["draft"],
            "active_version": state["active"],
            "in_progress": state["in_progress"],
            "failed": state["failed"],
        }

    server = SimpleNamespace(
        update_weights_from_ipc=_Remote("target_recv", target),
        update_draft_weights_from_ipc=_Remote("draft_recv", draft),
        get_joint_weight_status=_Remote("status", status),
    )

    class Actors:
        num_workers = 1

        def execute_all_async(self, method, **kwargs):
            return [
                _Ref(
                    method,
                    lambda: record(method, kwargs["version"]) or {"total_s": 0.0},
                )
                for _ in range(self.num_workers)
            ]

    topology = topology or {}
    trainer = object.__new__(RLTrainer)
    trainer.config = SimpleNamespace(
        policy=SimpleNamespace(
            draft=SimpleNamespace(enabled=True),
            generation=SimpleNamespace(
                vllm_cfg=SimpleNamespace(
                    update_weights_bucket_megabytes=1,
                    use_shm=False,
                    sleep_level=2,
                )
            ),
        ),
        weight_sync=WeightSyncConfig(backend="auto"),
    )
    replicas = topology.get("replicas", 1)
    trainer._ray_rollout_mgr = SimpleNamespace(
        servers=[server] * replicas,
        num_replicas=replicas,
        tensor_parallel_size=topology.get("tp", 1),
        data_parallel_size=topology.get("dp", 1),
    )
    trainer._actor_wg = Actors()
    trainer._actor_wg.num_workers = topology.get("actors", 1)
    trainer._rollout_wg = None
    rollout_engine = SimpleNamespace(
        enable_sleep=sleeping,
        is_sleeping=initially_sleeping,
        wake=lambda tags: (
            events.append((f"wake:{'+'.join(tags)}", -1)) if record_wakes else None
        ),
    )

    def sleep():
        events.append(("sleep", -1))
        if fail_sleep:
            raise RuntimeError("resume sleep failed")
        rollout_engine.is_sleeping = True

    rollout_engine.sleep = sleep
    trainer._ray_vllm_engine = rollout_engine
    trainer._ray_use_vllm = False
    trainer._rollout_weight_version = 0
    trainer._pending_rollout_weight_version = None
    trainer._joint_weight_sync_fail_stop = False
    trainer._resume_rollout_refit_completed = False
    trainer._last_weight_sync_metrics = {}
    trainer._test_joint_state = state
    trainer._test_server = server
    return trainer, events


def test_controller_sends_target_then_draft_and_commits_after_both(monkeypatch):
    monkeypatch.setitem(sys.modules, "ray", _Ray)
    _Ray.prefer_name = None
    _Ray.drained = []
    _Ray.cancelled = []
    trainer, events = _controller()

    trainer._sync_weights_ipc()

    assert [name for name, _ in events] == [
        "update_weights_ipc_send",
        "target_recv",
        "update_draft_weights_ipc_send",
        "draft_recv",
    ]
    assert trainer._rollout_weight_version == 1
    assert trainer._pending_rollout_weight_version is None


def test_controller_drains_eight_target_pairs_then_eight_draft_pairs(monkeypatch):
    monkeypatch.setitem(sys.modules, "ray", _Ray)
    _Ray.prefer_name = None
    _Ray.drained = []
    _Ray.cancelled = []
    trainer, events = _controller(topology={"actors": 8, "replicas": 8})

    trainer._sync_weights_ipc()

    names = [name for name, _ in events]
    assert len(names) == 32
    assert names[:16].count("update_weights_ipc_send") == 8
    assert names[:16].count("target_recv") == 8
    assert names[16:].count("update_draft_weights_ipc_send") == 8
    assert names[16:].count("draft_recv") == 8
    assert {version for _, version in events} == {1}
    assert trainer._rollout_weight_version == 1


@pytest.mark.parametrize(
    ("failed_peer", "peer"),
    [
        ("target_recv", "update_weights_ipc_send"),
        ("update_weights_ipc_send", "target_recv"),
    ],
)
def test_controller_failure_drains_peers_and_retries_same_version(
    monkeypatch, failed_peer, peer
):
    monkeypatch.setitem(sys.modules, "ray", _Ray)
    _Ray.prefer_name = failed_peer
    _Ray.drained = []
    _Ray.cancelled = []
    trainer, events = _controller(fail_once=failed_peer)
    original_target = trainer._test_server.update_weights_from_ipc
    if failed_peer == "update_weights_ipc_send":
        trainer._test_server.update_weights_from_ipc = _Remote(
            "target_recv",
            lambda _use_shm, version: events.append(("target_recv", version)) or True,
        )

    with pytest.raises(RuntimeError, match=f"{failed_peer} failed"):
        trainer._sync_weights_ipc()
    assert failed_peer in _Ray.drained
    assert peer in _Ray.drained
    assert _Ray.cancelled == []
    assert trainer._rollout_weight_version == 0
    assert trainer._pending_rollout_weight_version == 1

    _Ray.prefer_name = None
    trainer._test_server.update_weights_from_ipc = original_target
    trainer._sync_weights_ipc()
    assert trainer._rollout_weight_version == 1
    assert [version for _, version in events] == [1] * len(events)
    assert [name for name, _ in events].count("update_weights_ipc_send") == 2


def test_target_error_reconciles_committed_target_and_continues_draft(monkeypatch):
    monkeypatch.setitem(sys.modules, "ray", _Ray)
    trainer, events = _controller()
    state = trainer._test_joint_state

    def committed_then_error(_use_shm, version):
        events.append(("target_recv", version))
        state["target"] = version
        raise RuntimeError("ambiguous target reply")

    trainer._test_server.update_weights_from_ipc = _Remote(
        "target_recv", committed_then_error
    )

    trainer._sync_weights_ipc()

    assert trainer._rollout_weight_version == 1
    assert [name for name, _ in events].count("update_weights_ipc_send") == 1
    assert [name for name, _ in events].count("update_draft_weights_ipc_send") == 1


def test_draft_error_reconciles_active_version_as_success(monkeypatch):
    monkeypatch.setitem(sys.modules, "ray", _Ray)
    trainer, events = _controller()
    state = trainer._test_joint_state

    def committed_then_error(_use_shm, version):
        events.append(("draft_recv", version))
        state.update(
            target=version,
            draft=version,
            active=version,
            in_progress=False,
            failed=False,
        )
        raise RuntimeError("ambiguous draft reply")

    trainer._test_server.update_draft_weights_from_ipc = _Remote(
        "draft_recv", committed_then_error
    )

    trainer._sync_weights_ipc()

    assert trainer._rollout_weight_version == 1
    assert trainer._pending_rollout_weight_version is None


def test_pending_retry_reconciles_active_without_resend(monkeypatch):
    monkeypatch.setitem(sys.modules, "ray", _Ray)
    trainer, events = _controller()
    trainer._pending_rollout_weight_version = 1
    trainer._test_joint_state.update(target=1, draft=1, active=1)

    trainer._sync_weights_ipc()

    assert events == []
    assert trainer._rollout_weight_version == 1
    assert trainer._pending_rollout_weight_version is None


def test_pending_retry_with_target_committed_runs_draft_only(monkeypatch):
    monkeypatch.setitem(sys.modules, "ray", _Ray)
    trainer, events = _controller()
    trainer._pending_rollout_weight_version = 1
    trainer._test_joint_state.update(
        target=1, draft=0, active=0, in_progress=True, failed=True
    )

    trainer._sync_weights_ipc()

    assert [name for name, _ in events] == [
        "update_draft_weights_ipc_send",
        "draft_recv",
    ]
    assert trainer._rollout_weight_version == 1


def test_join_cancels_only_refs_still_pending_at_timeout(monkeypatch):
    monkeypatch.setitem(sys.modules, "ray", _Ray)
    _Ray.cancelled = []
    trainer, _events = _controller()
    trainer.config.weight_sync.timeout_s = 0
    refs = [
        ("sender", _Ref("stuck-sender", lambda: None)),
        ("receiver", _Ref("stuck-receiver", lambda: None)),
    ]

    with pytest.raises(TimeoutError, match="target weight sync timed out"):
        trainer._join_weight_sync_refs(refs, phase="target")

    assert _Ray.cancelled == [
        ("stuck-sender", False),
        ("stuck-receiver", False),
    ]
    assert trainer._joint_weight_sync_fail_stop is False


def test_undrainable_timeout_sets_fail_stop_and_blocks_new_refs(monkeypatch):
    class StuckRay:
        cancelled: ClassVar[list[tuple[str, bool]]] = []

        @staticmethod
        def wait(refs, num_returns=1, timeout=None):
            del refs, num_returns, timeout
            return [], []

        @staticmethod
        def cancel(ref, force=False):
            StuckRay.cancelled.append((ref.name, force))

    monkeypatch.setitem(sys.modules, "ray", StuckRay)
    trainer, events = _controller()
    trainer.config.weight_sync.timeout_s = 0
    refs = [
        ("sender", _Ref("stuck-sender", lambda: None)),
        ("receiver", _Ref("stuck-receiver", lambda: None)),
    ]

    with pytest.raises(RuntimeError, match="fail-stop"):
        trainer._join_weight_sync_refs(refs, phase="target")
    assert trainer._joint_weight_sync_fail_stop is True
    assert ("stuck-sender", True) in StuckRay.cancelled
    assert ("stuck-receiver", True) in StuckRay.cancelled

    with pytest.raises(RuntimeError, match="restart"):
        trainer._sync_weights_ipc()
    assert events == []


def test_mixed_server_statuses_fail_stop_instead_of_guessing(monkeypatch):
    monkeypatch.setitem(sys.modules, "ray", _Ray)
    trainer, _events = _controller()
    complete = SimpleNamespace(
        get_joint_weight_status=_Remote(
            "status-complete",
            lambda: {
                "target_version": 1,
                "draft_version": 1,
                "active_version": 1,
                "in_progress": False,
                "failed": False,
            },
        )
    )
    partial = SimpleNamespace(
        get_joint_weight_status=_Remote(
            "status-partial",
            lambda: {
                "target_version": 1,
                "draft_version": 0,
                "active_version": 0,
                "in_progress": False,
                "failed": True,
            },
        )
    )
    manager = SimpleNamespace(servers=[complete, partial])

    with pytest.raises(RuntimeError, match="mixed joint weight states"):
        trainer._reconcile_joint_weight_status(manager, 1)

    assert trainer._joint_weight_sync_fail_stop is True


@pytest.mark.parametrize(
    ("baseline", "pending", "published"),
    [(0, 1, 1), (6, 7, 7)],
)
def test_resume_refit_runs_once_and_publishes_pending_version(
    monkeypatch, baseline, pending, published
):
    monkeypatch.setitem(sys.modules, "ray", _Ray)
    trainer, events = _controller()
    trainer._rollout_weight_version = baseline
    trainer._pending_rollout_weight_version = pending
    trainer._joint_resume_refit_required = True
    trainer._test_joint_state.update(target=baseline, draft=baseline, active=baseline)

    trainer._ensure_resumed_rollout_refit()
    trainer._ensure_resumed_rollout_refit()

    assert trainer._rollout_weight_version == published
    assert trainer._pending_rollout_weight_version is None
    assert [name for name, _ in events].count("update_weights_ipc_send") == 1
    assert [name for name, _ in events].count("update_draft_weights_ipc_send") == 1


@pytest.mark.parametrize(
    ("baseline", "pending"),
    [(0, 1), (6, 7)],
)
def test_resume_refit_sleeps_before_exactly_one_joint_sync(
    monkeypatch, baseline, pending
):
    monkeypatch.setitem(sys.modules, "ray", _Ray)
    trainer, events = _controller(record_wakes=True, record_status=True)
    trainer._rollout_weight_version = baseline
    trainer._pending_rollout_weight_version = pending
    trainer._joint_resume_refit_required = True
    trainer._test_joint_state.update(target=baseline, draft=baseline, active=baseline)

    trainer._ensure_resumed_rollout_refit()
    trainer._ensure_resumed_rollout_refit()

    lifecycle = [
        name
        for name, _ in events
        if name
        in {
            "sleep",
            "wake:weights",
            "target_recv",
            "draft_recv",
            "status",
            "wake:kv_cache",
        }
    ]
    assert lifecycle == [
        "sleep",
        "wake:weights",
        "target_recv",
        "draft_recv",
        "status",
        "wake:kv_cache",
    ]
    assert trainer._rollout_weight_version == pending
    assert trainer._joint_resume_refit_required is False


def test_resume_sleep_failure_starts_no_transfer_and_keeps_generation_fenced(
    monkeypatch,
):
    monkeypatch.setitem(sys.modules, "ray", _Ray)
    trainer, events = _controller(
        fail_sleep=True, record_wakes=True, record_status=True
    )
    trainer._pending_rollout_weight_version = 1
    trainer._joint_resume_refit_required = True

    with pytest.raises(RuntimeError, match="resume sleep failed"):
        trainer._ensure_resumed_rollout_refit()

    assert events == [("sleep", -1)]
    assert trainer._resume_rollout_refit_completed is False
    assert trainer._joint_resume_refit_required is True
    with pytest.raises(RuntimeError, match="generation is guarded"):
        trainer._rollout_with_ray_vllm(["prompt"], 1)


def test_resume_refit_does_not_sleep_rollout_twice(monkeypatch):
    monkeypatch.setitem(sys.modules, "ray", _Ray)
    trainer, events = _controller(
        initially_sleeping=True, record_wakes=True, record_status=True
    )
    trainer._pending_rollout_weight_version = 1
    trainer._joint_resume_refit_required = True

    trainer._ensure_resumed_rollout_refit()

    assert "sleep" not in [name for name, _ in events]
    assert trainer._rollout_weight_version == 1


def test_joint_sync_sleep_wraps_transaction_with_weight_and_kv_wakes(monkeypatch):
    monkeypatch.setitem(sys.modules, "ray", _Ray)
    trainer, events = _controller(sleeping=True, record_wakes=True)

    trainer._sync_weights_ipc()

    assert [name for name, _ in events] == [
        "wake:weights",
        "update_weights_ipc_send",
        "target_recv",
        "update_draft_weights_ipc_send",
        "draft_recv",
        "wake:kv_cache",
    ]


def test_joint_sync_rejects_non_sleep_rollout_before_refs(monkeypatch):
    monkeypatch.setitem(sys.modules, "ray", _Ray)
    trainer, events = _controller(sleeping=False)

    with pytest.raises(ValueError, match="enable_sleep_mode=true.*sleep_level=2"):
        trainer._sync_weights_ipc()

    assert events == []


@pytest.mark.parametrize(
    "topology",
    [
        {"actors": 8, "replicas": 7},
        {"actors": 7, "replicas": 8},
        {"tp": 2},
        {"dp": 2},
    ],
)
def test_joint_sync_rejects_unsupported_topology_before_refs(monkeypatch, topology):
    monkeypatch.setitem(sys.modules, "ray", _Ray)
    trainer, events = _controller(topology=topology)

    with pytest.raises(ValueError, match="one actor per ATOM replica"):
        trainer._sync_weights_ipc()

    assert events == []


def test_joint_sync_rejects_separated_rollout_before_refs(monkeypatch):
    monkeypatch.setitem(sys.modules, "ray", _Ray)
    trainer, events = _controller()
    trainer._rollout_wg = object()

    with pytest.raises(ValueError, match="colocated"):
        trainer._sync_weights_ipc()

    assert events == []
