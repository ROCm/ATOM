# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace
from typing import ClassVar

import pytest

try:
    import resource  # noqa: F401
except ModuleNotFoundError:
    sys.modules["resource"] = SimpleNamespace(
        RUSAGE_SELF=0,
        getrusage=lambda _: SimpleNamespace(ru_maxrss=0),
    )

from atomrl.core.config import (
    AtomRLConfig,
    ClusterConfig,
    ControllerConfig,
    PolicyConfig,
    PolicyDraftConfig,
    RayControllerConfig,
    RayWorkerRoleConfig,
    WeightSyncConfig,
)
from atomrl.engine.inference.atom_ray_server import ATOMRayServer, ATOMReplicaManager
from atomrl.engine.inference.vllm_http_engine import VLLMHttpEngine
from atomrl.trainer.rl_trainer import RLTrainer


class _MemoryManager:
    def __init__(self, events: list[str], *, fail_tag: str | None = None) -> None:
        self.events = events
        self.fail_tag = fail_tag
        self.servers = []

    def drain_all(self) -> None:
        self.events.append("drain")

    def sleep_all(self, level: int) -> None:
        self.events.append(f"sleep:{level}")

    def wake_all(self, tags: list[str] | None) -> None:
        tag = "full" if tags is None else "+".join(tags)
        self.events.append(f"wake:{tag}")
        if tag == self.fail_tag:
            raise RuntimeError(f"{tag} wake failed")

    def shutdown(self) -> None:
        pass


def test_residency_tracks_weights_awake_kv_asleep_and_weight_wake_is_idempotent():
    events: list[str] = []
    engine = VLLMHttpEngine(_MemoryManager(events), sleep_level=2, enable_sleep=True)

    engine.sleep()
    engine.wake(["weights"])
    engine.wake(["weights"])

    assert engine.residency_state == "weights_awake_kv_asleep"
    assert engine.is_sleeping is True
    assert events == ["drain", "sleep:2", "wake:weights"]

    engine.wake(["kv_cache"])
    engine.wake(["kv_cache"])
    assert engine.residency_state == "awake"
    assert engine.is_sleeping is False
    assert events == [
        "drain",
        "sleep:2",
        "wake:weights",
        "wake:kv_cache",
    ]


def test_failed_kv_wake_keeps_generation_fenced():
    events: list[str] = []
    manager = _MemoryManager(events, fail_tag="kv_cache")
    engine = VLLMHttpEngine(manager, sleep_level=2, enable_sleep=True)
    engine.sleep()
    engine.wake(["weights"])

    with pytest.raises(RuntimeError, match="kv_cache wake failed"):
        engine.wake(["kv_cache"])
    with pytest.raises(RuntimeError, match="not generation-ready"):
        engine.generate_tokens([[1]], {})

    assert engine.residency_state == "weights_awake_kv_asleep"
    assert engine.is_sleeping is True


def test_external_atom_server_stays_fenced_until_kv_wake():
    server = ATOMRayServer("model", {}, 0, draft_cotraining_enabled=True)
    server.engine = SimpleNamespace(
        sleep=lambda level: None,
        wake_up=lambda tags: None,
    )

    asyncio.run(server.sleep(level=2))
    asyncio.run(server.wake_up(tags=["weights"]))
    with pytest.raises(RuntimeError, match="residency"):
        server._assert_generation_ready()

    asyncio.run(server.wake_up(tags=["kv_cache"]))
    server._assert_generation_ready()


class _ResidencyBackend:
    def __init__(
        self, *, fail_sleep_once: bool = False, fail_weights_once: bool = False
    ) -> None:
        self.sleep_calls: list[int] = []
        self.wake_calls: list[tuple[str, ...]] = []
        self.fail_sleep_once = fail_sleep_once
        self.fail_weights_once = fail_weights_once

    def sleep(self, level: int) -> None:
        self.sleep_calls.append(level)
        if self.fail_sleep_once:
            self.fail_sleep_once = False
            raise RuntimeError("sleep failed")

    def wake_up(self, tags: list[str]) -> None:
        tag_tuple = tuple(tags)
        self.wake_calls.append(tag_tuple)
        if self.fail_weights_once and tag_tuple == ("weights",):
            self.fail_weights_once = False
            raise RuntimeError("weights wake failed")


def _residency_server(
    *, fail_sleep_once: bool = False, fail_weights_once: bool = False
):
    server = ATOMRayServer("model", {}, 0, draft_cotraining_enabled=True)
    backend = _ResidencyBackend(
        fail_sleep_once=fail_sleep_once,
        fail_weights_once=fail_weights_once,
    )
    server.engine = backend
    return server, backend


def test_server_rejects_kv_only_wake_before_weights_then_accepts_ordered_wakes():
    server, backend = _residency_server()
    asyncio.run(server.sleep(level=2))

    with pytest.raises(RuntimeError, match="weights"):
        asyncio.run(server.wake_up(tags=["kv_cache"]))
    assert backend.wake_calls == []

    asyncio.run(server.wake_up(tags=["weights"]))
    asyncio.run(server.wake_up(tags=["kv_cache"]))

    status = server.get_joint_weight_status()
    assert status["weights_residency_ready"] is True
    assert status["kv_residency_ready"] is True
    server._assert_generation_ready()


def test_server_sleep_and_wake_are_idempotent_per_resource():
    server, backend = _residency_server()

    asyncio.run(server.sleep(level=2))
    asyncio.run(server.sleep(level=2))
    asyncio.run(server.wake_up(tags=["weights"]))
    asyncio.run(server.wake_up(tags=["weights"]))
    asyncio.run(server.wake_up(tags=["kv_cache"]))
    asyncio.run(server.wake_up(tags=["kv_cache"]))

    assert backend.sleep_calls == [2]
    assert backend.wake_calls == [("weights",), ("kv_cache",)]


@pytest.mark.parametrize(
    ("level", "weights_ready", "kv_ready"),
    [
        (0, True, True),
        (1, True, False),
        (2, False, False),
        (3, False, False),
    ],
)
def test_server_sleep_level_thresholds(level, weights_ready, kv_ready):
    server, backend = _residency_server()

    asyncio.run(server.sleep(level=level))

    status = server.get_joint_weight_status()
    assert status["weights_residency_ready"] is weights_ready
    assert status["kv_residency_ready"] is kv_ready
    assert status["sleep_incomplete"] is False
    assert backend.sleep_calls == [level]


@pytest.mark.parametrize("level", [1, 2, 3])
def test_server_failed_sleep_stays_incomplete_and_retries_backend(level):
    server, backend = _residency_server(fail_sleep_once=True)

    with pytest.raises(RuntimeError, match="sleep failed"):
        asyncio.run(server.sleep(level=level))
    status = server.get_joint_weight_status()
    assert status["weights_residency_ready"] is (level < 2)
    assert status["kv_residency_ready"] is False
    assert status["sleep_incomplete"] is True
    with pytest.raises(RuntimeError, match="residency"):
        server._assert_generation_ready()

    asyncio.run(server.sleep(level=level))
    asyncio.run(server.sleep(level=level))

    assert backend.sleep_calls == [level, level]
    assert server.get_joint_weight_status()["sleep_incomplete"] is False


def test_server_can_wake_weights_and_kv_in_one_successful_call():
    server, backend = _residency_server()
    asyncio.run(server.sleep(level=2))

    asyncio.run(server.wake_up(tags=["kv_cache", "weights"]))

    assert backend.wake_calls == [("weights", "kv_cache")]
    server._assert_generation_ready()


class _Outcome:
    def __init__(self, value=None, error: Exception | None = None) -> None:
        self.value = value
        self.error = error


class _ServerRemote:
    def __init__(self, server: ATOMRayServer) -> None:
        self.server = server
        self.sleep = SimpleNamespace(remote=self._sleep)
        self.wake_up = SimpleNamespace(remote=self._wake)
        self.wait_for_requests_to_drain = SimpleNamespace(remote=lambda: _Outcome(True))

    def _sleep(self, level):
        try:
            return _Outcome(asyncio.run(self.server.sleep(level)))
        except Exception as exc:  # noqa: BLE001 - model a failed Ray task
            return _Outcome(error=exc)

    def _wake(self, tags):
        try:
            return _Outcome(asyncio.run(self.server.wake_up(tags)))
        except Exception as exc:  # noqa: BLE001 - model a failed Ray task
            return _Outcome(error=exc)


class _OutcomeRay:
    @staticmethod
    def get(outcomes):
        values = []
        first_error = None
        for outcome in outcomes:
            if outcome.error is not None and first_error is None:
                first_error = outcome.error
            values.append(outcome.value)
        if first_error is not None:
            raise first_error
        return values


def test_partial_manager_wake_retry_only_calls_missing_server_backend(monkeypatch):
    monkeypatch.setitem(sys.modules, "ray", _OutcomeRay)
    ready_server, ready_backend = _residency_server()
    missing_server, missing_backend = _residency_server(fail_weights_once=True)
    asyncio.run(ready_server.sleep(level=2))
    asyncio.run(missing_server.sleep(level=2))

    manager = object.__new__(ATOMReplicaManager)
    manager.servers = [_ServerRemote(ready_server), _ServerRemote(missing_server)]
    engine = VLLMHttpEngine(manager, sleep_level=2, enable_sleep=True)
    engine._weights_awake = False
    engine._kv_cache_awake = False

    with pytest.raises(RuntimeError, match="weights wake failed"):
        engine.wake(["weights"])
    assert ready_server.get_joint_weight_status()["weights_residency_ready"] is True
    assert missing_server.get_joint_weight_status()["weights_residency_ready"] is False
    with pytest.raises(RuntimeError, match="not generation-ready"):
        engine.generate_tokens([[1]], {})
    assert engine.weights_awake is False

    engine.wake(["weights"])

    assert ready_backend.wake_calls == [("weights",)]
    assert missing_backend.wake_calls == [("weights",), ("weights",)]
    assert engine.residency_state == "weights_awake_kv_asleep"


@pytest.mark.parametrize("level", [1, 2, 3])
def test_partial_manager_sleep_retry_only_calls_incomplete_server_backend(
    monkeypatch, level
):
    monkeypatch.setitem(sys.modules, "ray", _OutcomeRay)
    complete_server, complete_backend = _residency_server()
    failed_server, failed_backend = _residency_server(fail_sleep_once=True)
    manager = object.__new__(ATOMReplicaManager)
    manager.servers = [_ServerRemote(complete_server), _ServerRemote(failed_server)]
    engine = VLLMHttpEngine(manager, sleep_level=level, enable_sleep=True)

    with pytest.raises(RuntimeError, match="sleep failed"):
        engine.sleep()
    assert engine.sleep_incomplete is True
    with pytest.raises(RuntimeError, match="not generation-ready"):
        engine.generate_tokens([[1]], {})

    engine.sleep()
    engine.sleep()

    assert complete_backend.sleep_calls == [level]
    assert failed_backend.sleep_calls == [level, level]
    assert engine.sleep_incomplete is False


@pytest.mark.parametrize(
    ("level", "state"),
    [
        (0, "awake"),
        (1, "weights_awake_kv_asleep"),
        (2, "asleep"),
        (3, "asleep"),
    ],
)
def test_client_sleep_level_thresholds(level, state):
    events: list[str] = []
    engine = VLLMHttpEngine(
        _MemoryManager(events), sleep_level=level, enable_sleep=True
    )

    engine.sleep()

    assert engine.residency_state == state
    assert engine.sleep_incomplete is False
    assert events == ["drain", f"sleep:{level}"]


def test_client_repeated_sleep_is_idempotent():
    events: list[str] = []
    engine = VLLMHttpEngine(_MemoryManager(events), sleep_level=2, enable_sleep=True)

    engine.sleep()
    engine.sleep()

    assert events == ["drain", "sleep:2"]


def _online_draft_config(
    *,
    sleep: bool = True,
    level: int = 2,
    actors: int = 1,
    rollout_workers: int = 0,
    tp: int = 1,
    dp: int = 1,
    nodes: int = 1,
    one_step: bool = False,
    fully_async: bool = False,
) -> AtomRLConfig:
    policy = PolicyConfig(
        generation_backend="atom",
        draft=PolicyDraftConfig(enabled=True, model_name="draft"),
    )
    policy.generation.vllm_cfg.enable_sleep_mode = sleep
    policy.generation.vllm_cfg.sleep_level = level
    policy.generation.atom_cfg.tensor_parallel_size = tp
    policy.generation.atom_cfg.data_parallel_size = dp
    ray = RayControllerConfig(
        enabled=True,
        actor=RayWorkerRoleConfig(num_workers=actors),
        rollout=RayWorkerRoleConfig(num_workers=rollout_workers),
        one_step_off_policy=one_step,
    )
    ray.fully_async.enabled = fully_async
    return AtomRLConfig(
        cluster=ClusterConfig(num_nodes=nodes, gpus_per_node=max(actors, 1)),
        controller=ControllerConfig(ray=ray),
        policy=policy,
    )


def test_online_draft_sleep_accepts_sync_single_node_dp_level_two():
    cfg = _online_draft_config()
    assert cfg.policy.generation.vllm_cfg.enable_sleep_mode is True
    assert cfg.policy.generation.vllm_cfg.sleep_level == 2
    dp8 = _online_draft_config(actors=8)
    assert dp8.controller.ray.actor.num_workers == 8

    for kwargs in (
        {"level": 1},
        {"level": 3},
        {"actors": 0},
        {"rollout_workers": 1},
        {"tp": 2},
        {"dp": 2},
        {"nodes": 2},
        {"one_step": True},
        {"fully_async": True},
    ):
        with pytest.raises(ValueError, match="online draft"):
            _online_draft_config(**kwargs)


@pytest.mark.parametrize(
    ("sleep", "level"),
    [(False, 2), (False, 1), (True, 1), (True, 3)],
)
def test_online_draft_requires_sleep_level_two(sleep, level):
    with pytest.raises(ValueError, match="enable_sleep_mode=true.*sleep_level=2"):
        _online_draft_config(sleep=sleep, level=level)


@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_policy_only_config_does_not_restrict_sleep_level(level):
    policy = PolicyConfig()
    policy.generation.vllm_cfg.enable_sleep_mode = True
    policy.generation.vllm_cfg.sleep_level = level

    config = AtomRLConfig(policy=policy)

    assert config.policy.generation.vllm_cfg.sleep_level == level


@pytest.mark.parametrize(
    "kwargs",
    [
        {"actors": 0},
        {"rollout_workers": 1},
        {"tp": 2},
        {"dp": 2},
    ],
)
def test_online_draft_non_sleep_still_rejects_unsupported_topology(kwargs):
    with pytest.raises(ValueError, match="online draft"):
        _online_draft_config(sleep=False, **kwargs)


class _Ref:
    def __init__(self, name: str, action) -> None:
        self.name = name
        self.action = action


class _Ray:
    drained: ClassVar[list[str]] = []

    @staticmethod
    def wait(refs, num_returns=1, timeout=None):
        del num_returns, timeout
        return [refs[0]], refs[1:]

    @staticmethod
    def get(value):
        if isinstance(value, list):
            return [_Ray.get(item) for item in value]
        _Ray.drained.append(value.name)
        return value.action()

    @staticmethod
    def cancel(ref, force=False):
        del ref, force


class _Remote:
    def __init__(self, name: str, action) -> None:
        self.name = name
        self.action = action

    def remote(self, *args, **kwargs):
        return _Ref(self.name, lambda: self.action(*args, **kwargs))


def _sleeping_controller(
    events: list[str], *, fail: str | None = None
) -> tuple[RLTrainer, dict[str, int | bool]]:
    state: dict[str, int | bool] = {
        "target": 0,
        "draft": 0,
        "active": 0,
        "in_progress": False,
        "failed": False,
    }

    def target(_use_shm, version, **_kwargs):
        events.append("target")
        if fail == "target":
            raise RuntimeError("target failed")
        state.update(target=version, in_progress=True)

    def draft(_use_shm, version):
        events.append("draft")
        if fail == "draft":
            state.update(in_progress=False, failed=True)
            raise RuntimeError("draft failed")
        state.update(draft=version, active=version, in_progress=False, failed=False)

    def status():
        events.append("status")
        if fail == "status":
            raise RuntimeError("status failed")
        active = int(state["active"])
        if fail == "mismatch":
            active = 99
        return {
            "target_version": state["target"],
            "draft_version": state["draft"],
            "active_version": active,
            "in_progress": state["in_progress"],
            "failed": state["failed"],
        }

    server = SimpleNamespace(
        update_weights_from_ipc=_Remote("target", target),
        update_draft_weights_from_ipc=_Remote("draft", draft),
        get_joint_weight_status=_Remote("status", status),
    )

    class Actors:
        num_workers = 1

        @staticmethod
        def execute_all_async(method, **kwargs):
            name = (
                "target_send" if method == "update_weights_ipc_send" else "draft_send"
            )
            return [_Ref(name, lambda: {"total_s": 0.0})]

        @staticmethod
        def execute_all_sync(method, **_kwargs):
            assert method == "free_cached_memory"
            return [{}]

    manager = _MemoryManager(events, fail_tag="kv_cache" if fail == "kv" else None)
    manager.servers = [server]
    manager.num_replicas = 1
    manager.tensor_parallel_size = 1
    manager.data_parallel_size = 1
    engine = VLLMHttpEngine(manager, sleep_level=2, enable_sleep=True)
    engine.sleep()
    events.clear()

    trainer = object.__new__(RLTrainer)
    trainer.config = SimpleNamespace(
        policy=SimpleNamespace(
            training_backend="fsdp2",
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
    trainer._ray_rollout_mgr = manager
    trainer._ray_vllm_engine = engine
    trainer._actor_wg = Actors()
    trainer._rollout_wg = None
    trainer._rollout_weight_version = 0
    trainer._pending_rollout_weight_version = None
    trainer._joint_weight_sync_fail_stop = False
    trainer._joint_weight_sync_fail_stop_reason = ""
    trainer._joint_resume_refit_required = False
    trainer._last_weight_sync_metrics = {}
    return trainer, state


def test_joint_sleep_sync_order(monkeypatch):
    monkeypatch.setitem(sys.modules, "ray", _Ray)
    events: list[str] = []
    trainer, _state = _sleeping_controller(events)

    trainer._sync_weights_ipc()

    assert events == ["wake:weights", "target", "draft", "status", "wake:kv_cache"]
    assert trainer._rollout_weight_version == 1
    assert trainer._ray_vllm_engine.residency_state == "awake"


def test_kv_wake_failure_is_not_retried_in_process(monkeypatch):
    # train() does not retry a failed sync: the run exits and resumes through
    # the refit. A re-entry with the uncommitted version is refused, not resent.
    monkeypatch.setitem(sys.modules, "ray", _Ray)
    events: list[str] = []
    trainer, _state = _sleeping_controller(events, fail="kv")

    with pytest.raises(RuntimeError, match="kv_cache wake failed"):
        trainer._sync_weights_ipc()
    assert trainer._pending_rollout_weight_version == 1

    events.clear()
    trainer._ray_rollout_mgr.fail_tag = None
    with pytest.raises(RuntimeError, match="version 1 never committed"):
        trainer._sync_weights_ipc()

    assert events == []
    assert trainer._rollout_weight_version == 0


@pytest.mark.parametrize("failure", ["target", "draft", "status", "mismatch", "kv"])
def test_joint_sync_failure_stays_sleeping_and_generation_blocked(monkeypatch, failure):
    monkeypatch.setitem(sys.modules, "ray", _Ray)
    events: list[str] = []
    trainer, _state = _sleeping_controller(events, fail=failure)

    with pytest.raises(RuntimeError):
        trainer._sync_weights_ipc()

    assert "wake:kv_cache" not in events or failure == "kv"
    assert trainer._ray_vllm_engine.is_sleeping is True
    assert trainer._pending_rollout_weight_version == 1
    with pytest.raises(RuntimeError, match="not generation-ready"):
        trainer._ray_vllm_engine.generate_tokens([[1]], {})


def test_lifecycle_helper_releases_actor_cache_before_rollout_and_sleeps_after():
    events: list[str] = []
    trainer = object.__new__(RLTrainer)
    trainer.config = SimpleNamespace(
        policy=SimpleNamespace(
            training_backend="fsdp2", draft=SimpleNamespace(enabled=True)
        )
    )
    trainer._release_actor_cached_memory = lambda **_kw: events.append(
        "release_actor_cache"
    )
    trainer._collect_rollout_batch = lambda *_: events.append("rollout") or ("batch",)
    trainer._ray_vllm_engine = SimpleNamespace(sleep=lambda: events.append("sleep"))

    assert trainer._collect_sync_rollout_and_sleep(0, 1) == ("batch",)
    assert events == ["release_actor_cache", "rollout", "sleep"]


def test_lifecycle_helper_does_not_return_to_training_when_sleep_fails():
    events: list[str] = []
    trainer = object.__new__(RLTrainer)
    trainer.config = SimpleNamespace(
        policy=SimpleNamespace(
            training_backend="fsdp2", draft=SimpleNamespace(enabled=True)
        )
    )
    trainer._release_actor_cached_memory = lambda **_kw: events.append(
        "release_actor_cache"
    )
    trainer._collect_rollout_batch = lambda *_: events.append("rollout") or ("batch",)

    def failed_sleep():
        events.append("sleep")
        raise RuntimeError("sleep failed")

    trainer._ray_vllm_engine = SimpleNamespace(sleep=failed_sleep)

    with pytest.raises(RuntimeError, match="sleep failed"):
        trainer._collect_sync_rollout_and_sleep(0, 1)
        events.append("train")

    assert events == ["release_actor_cache", "rollout", "sleep"]


def test_policy_only_rollout_does_not_add_actor_cache_release():
    events: list[str] = []
    trainer = object.__new__(RLTrainer)
    trainer.config = SimpleNamespace(
        policy=SimpleNamespace(
            training_backend="fsdp2", draft=SimpleNamespace(enabled=False)
        )
    )
    trainer._release_actor_cached_memory = lambda **_kw: events.append(
        "release_actor_cache"
    )
    trainer._collect_rollout_batch = lambda *_: events.append("rollout") or ("batch",)
    trainer._ray_vllm_engine = SimpleNamespace(sleep=lambda: events.append("sleep"))

    trainer._collect_sync_rollout_and_sleep(0, 1)

    assert events == ["rollout", "sleep"]


def test_non_sleep_lifecycle_order_has_no_memory_transitions():
    events: list[str] = []
    engine = VLLMHttpEngine(_MemoryManager(events), sleep_level=2, enable_sleep=False)
    engine.sleep()
    engine.wake(["weights"])
    engine.wake(["kv_cache"])

    assert events == []
    assert engine.residency_state == "awake"
