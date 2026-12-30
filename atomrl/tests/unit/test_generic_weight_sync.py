# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The generic weight-sync entry: the actor's sender sets up one transport
config per replica, and every version is a send and a receive run together;
a failed sync rebuilds the group and runs once more."""

from __future__ import annotations

import asyncio
import sys
from types import ModuleType, SimpleNamespace

import pytest
import ray
from atomrl.engine.inference.vllm_ray_server import VLLMRayServer, VLLMReplicaManager
from atomrl.trainer.rl_trainer import RLTrainer
from atomrl.workers.actor_worker import AtomActorWorker


class _Ref:
    def __init__(self, value=None, error=None):
        self.value, self.error = value, error


def _get(refs, timeout=None):
    if isinstance(refs, list):
        return [_get(ref) for ref in refs]
    if isinstance(refs, _Ref):
        if refs.error is not None:
            raise refs.error
        return refs.value
    return refs


@pytest.fixture(autouse=True)
def fake_ray(monkeypatch):
    monkeypatch.setattr(ray, "get", _get)
    monkeypatch.setattr(
        ray, "wait", lambda refs, num_returns=1, timeout=None: (refs[:1], refs[1:])
    )


class _Actor:
    """The actor group, with one worker that holds the sender."""

    def __init__(self, failed_sends: int = 0):
        self.calls: list[tuple] = []
        self.failed_sends = failed_sends

    def call_single(self, rank, method, *args):
        self.calls.append((method, *args))
        if method == "weight_sync_setup":
            _, replicas, _ = args
            offsets, start = [], 1
            for replica in replicas:
                offsets.append({"rank_offset": start})
                start += replica["ranks"]
            return offsets
        if method == "weight_sync_prepare":
            return {"names": ["w"], "staged": args[0]}
        return True

    def call_single_async(self, rank, method, *args):
        self.calls.append((method, *args))
        if method != "weight_sync_send":
            return _Ref(True)
        if self.failed_sends:
            self.failed_sends -= 1
            return _Ref(error=RuntimeError("broadcast failed"))
        stats = {"writer": True, "bytes": 2e9, "seconds": 1.0, "gbps": 16.0}
        return _Ref({**stats, "version": args[0]})


class _Replicas:
    num_replicas = 2
    tensor_parallel_size = 2

    def __init__(self, commits_ahead: int = 0):
        self.events: list[tuple] = []
        self.commits_ahead = commits_ahead

    def start_init_weight_transfer(self, configs):
        self.events.append(("init", configs))
        return [_Ref(True) for _ in configs]

    def start_receive_weight_transfer(self, info, version):
        self.events.append(("receive", info, version))
        committed = version + self.commits_ahead
        return [
            _Ref({"replica": r, "version": committed, "total_s": 0.5 + r})
            for r in range(self.num_replicas)
        ]


class _JaxLike:
    capabilities = frozenset({"loss:grpo", "weight_sync:generic"})


def _trainer(backend: str = "vllm_nccl", actor=None, **weight_sync) -> RLTrainer:
    t = object.__new__(RLTrainer)
    settings = {
        "options": {"device_index": 0},
        "timeout_s": 60,
        "verify_with_files": False,
    }
    t.config = SimpleNamespace(
        weight_sync=SimpleNamespace(
            enabled=True,
            backend=backend,
            resolve_fp8_quantize=lambda: False,
            **{**settings, **weight_sync},
        ),
        policy=SimpleNamespace(draft=SimpleNamespace(enabled=False)),
    )
    t._actor_wg = actor or _Actor()
    t._ray_vllm_engine = SimpleNamespace(enable_sleep=False)
    t._rollout_wg = object()
    t.global_step = 4
    # Four syncs committed: the next version is 5.
    t._rollout_weight_version = 4
    t._last_weight_sync_metrics = {}
    return t


def test_setup_hands_each_replica_its_own_transport_config() -> None:
    t, mgr = _trainer(), _Replicas()
    t._setup_generic_weight_sync(mgr)
    assert t._actor_wg.calls == [
        (
            "weight_sync_setup",
            "vllm_nccl",
            [{"ranks": 2}, {"ranks": 2}],
            {"device_index": 0},
        ),
        ("weight_sync_connect",),
    ]
    assert mgr.events == [("init", [{"rank_offset": 1}, {"rank_offset": 3}])]


def test_setup_refuses_a_config_count_that_is_not_the_replica_count() -> None:
    class _Short(_Actor):
        def call_single(self, rank, method, *args):
            return [{}] if method == "weight_sync_setup" else True

    with pytest.raises(RuntimeError, match="1 transport configs for 2 replicas"):
        _trainer(actor=_Short())._setup_generic_weight_sync(_Replicas())


def test_a_version_is_a_send_and_every_receive_together() -> None:
    t, mgr = _trainer(), _Replicas()
    t._sync_weights_generic(mgr)
    assert t._actor_wg.calls == [("weight_sync_prepare", 5), ("weight_sync_send", 5)]
    assert mgr.events == [("receive", {"names": ["w"], "staged": 5}, 5)]
    metrics = t._last_weight_sync_metrics
    assert metrics["weight_sync/version"] == 5.0
    assert metrics["weight_sync/bytes"] == 2e9
    assert metrics["weight_sync/backend_vllm_nccl"] == 1.0
    assert metrics["timing/weight_sync_recv_s"] == 1.5


def test_two_syncs_in_one_step_publish_two_versions() -> None:
    """The refit before the first rollout and the first update's sync both run at
    step 0: versions count syncs, so they differ."""
    t, mgr = _trainer(), _Replicas()
    t.global_step = 0
    t._sync_weights_generic(mgr)
    t._sync_weights_generic(mgr)
    assert [event[2] for event in mgr.events] == [5, 6]
    assert t._rollout_weight_version == 6
    assert t._pending_rollout_weight_version is None


def test_a_failed_sync_rebuilds_the_group_and_runs_again() -> None:
    t, mgr = _trainer(actor=_Actor(failed_sends=1)), _Replicas()
    t._sync_weights_generic(mgr)
    methods = [call[0] for call in t._actor_wg.calls]
    assert methods == [
        "weight_sync_prepare",
        "weight_sync_send",
        "weight_sync_close",
        "weight_sync_setup",
        "weight_sync_connect",
        "weight_sync_prepare",
        "weight_sync_send",
    ]
    assert [event[0] for event in mgr.events] == ["receive", "init", "receive"]
    assert t._last_weight_sync_metrics["weight_sync/version"] == 5.0


def test_a_replica_that_commits_another_version_fails_the_sync() -> None:
    t = _trainer()
    with pytest.raises(RuntimeError, match=r"committed versions \[6\], not 5"):
        t._sync_weights_generic(_Replicas(commits_ahead=1))


def test_a_generic_backend_goes_through_the_generic_entry(monkeypatch) -> None:
    seen = []
    monkeypatch.setattr(
        RLTrainer, "_sync_weights_generic", lambda self, mgr: seen.append(mgr)
    )
    t = _trainer()
    t._ray_rollout_mgr = mgr = _Replicas()
    t._sync_weights_ipc()
    assert seen == [mgr]


def test_auto_syncs_files_for_an_actor_without_an_ipc_sender(monkeypatch) -> None:
    """A replica on each actor's GPU would take CUDA IPC from the built-in actor."""
    seen = []
    monkeypatch.setattr(
        RLTrainer, "_ipc_endpoints_match_actors", lambda self, mgr: True
    )
    monkeypatch.setattr(
        RLTrainer, "_sync_weights_safetensors", lambda self, mgr: seen.append("files")
    )
    t = _trainer("auto")
    t._actor_cls = type(
        "Actor", (), {"capabilities": frozenset({"weight_sync:shared_folder"})}
    )
    t._rollout_wg = None
    t._ray_rollout_mgr = _Replicas()
    t._sync_weights_ipc()
    assert seen == ["files"]


@pytest.mark.parametrize(
    ("backend", "actor", "first"),
    [
        ("auto", AtomActorWorker, False),
        ("rdma", AtomActorWorker, False),
        ("auto", _JaxLike, True),
        ("vllm_nccl", AtomActorWorker, True),
    ],
)
def test_who_syncs_before_the_first_rollout(backend, actor, first) -> None:
    t = _trainer(backend)
    t._actor_cls = actor
    calls: list[str] = []
    t._ensure_resumed_rollout_refit = lambda: calls.append("refit")
    t._sync_rollout_weights = lambda: calls.append("fifo sync")
    t._sync_before_first_step(0, use_ray_rollout=True)
    assert calls == (["refit"] if first else [])


def test_the_actor_class_comes_from_the_role_key() -> None:
    t = _trainer()
    t.config.assembly = SimpleNamespace(role_impl_keys={})
    assert t._actor_cls is AtomActorWorker
    t = _trainer()
    t.config.assembly = SimpleNamespace(
        role_impl_keys={"actor": f"{__name__}:_JaxLike"}
    )
    assert t._actor_cls is _JaxLike
    assert t._actor_capabilities == _JaxLike.capabilities


class _HashedReplicas(_Replicas):
    def __init__(self, differ: bool):
        super().__init__()
        self.loaded = "wire"
        self.differ = differ

    def parameter_hashes(self):
        value = "b" if self.differ and self.loaded == "files" else "a"
        return [[{"w": "a", "v": value}, {"w": "a"}], [{"w": "a"}, {"w": "a"}]]


@pytest.mark.parametrize("differ", [False, True])
def test_the_first_sync_can_be_checked_against_a_reload_from_files(
    monkeypatch, differ
) -> None:
    def reload(self, mgr):
        mgr.loaded = "files"
        self._last_weight_sync_metrics = {"weight_sync/backend_shared_folder": 0.0}

    monkeypatch.setattr(RLTrainer, "_sync_weights_safetensors", reload)
    t, mgr = _trainer(verify_with_files=True), _HashedReplicas(differ)
    if differ:
        with pytest.raises(RuntimeError, match=r"1 parameters .*replica 0 worker 0: v"):
            t._sync_weights_generic(mgr)
        return
    t._sync_weights_generic(mgr)
    assert t._last_weight_sync_metrics["weight_sync/backend_vllm_nccl"] == 1.0
    t._sync_weights_generic(mgr)  # checked once
    assert mgr.loaded == "files"


def test_vllm_receives_through_its_weight_transfer_calls_in_order(monkeypatch) -> None:
    # vLLM is optional in CPU CI; its request types only carry the dicts.
    base = ModuleType("vllm.distributed.weight_transfer.base")
    base.WeightTransferInitRequest = base.WeightTransferUpdateRequest = SimpleNamespace
    monkeypatch.setitem(sys.modules, base.__name__, base)
    events = []

    class _Engine:
        async def init_weight_transfer_engine(self, request):
            events.append(("init", request.init_info))

        async def start_weight_update(self):
            events.append(("start",))

        async def update_weights(self, request):
            events.append(("update", request.update_info))

        async def finish_weight_update(self, weight_version=None):
            events.append(("finish", weight_version))

        async def reset_prefix_cache(self):
            events.append(("reset",))

    server = VLLMRayServer("model", {}, replica_rank=1)
    server.engine = _Engine()
    assert asyncio.run(server.init_weight_transfer_engine({"rank_offset": 3}))
    out = asyncio.run(server.receive_weight_transfer({"names": ["w"]}, 7))
    assert events == [
        ("init", {"rank_offset": 3}),
        ("start",),
        ("update", {"names": ["w"]}),
        ("finish", "7"),
        ("reset",),
    ]
    assert (out["replica"], out["version"]) == (1, 7)


def test_the_replica_manager_fans_out_in_replica_order() -> None:
    class _Method:
        def __init__(self, log, name):
            self.log, self.name = log, name

        def remote(self, *args):
            self.log.append((self.name, *args))
            return args

    log: list = []
    mgr = object.__new__(VLLMReplicaManager)
    mgr.servers = [
        SimpleNamespace(
            init_weight_transfer_engine=_Method(log, f"init{r}"),
            receive_weight_transfer=_Method(log, f"receive{r}"),
        )
        for r in range(2)
    ]
    mgr.start_init_weight_transfer([{"a": 0}, {"a": 1}])
    mgr.start_receive_weight_transfer({"names": []}, 3)
    assert log == [
        ("init0", {"a": 0}),
        ("init1", {"a": 1}),
        ("receive0", {"names": []}, 3),
        ("receive1", {"names": []}, 3),
    ]
    with pytest.raises(ValueError, match="1 transport configs for 2 replicas"):
        mgr.start_init_weight_transfer([{}])
