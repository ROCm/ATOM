# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""AtomRL's side: configuration, bootstrap, the callback and process identity."""

from __future__ import annotations

import json
import os
import threading
import time
from types import SimpleNamespace

import pytest
import ray
from atomrl.core.config import AtomRLConfig
from atomrl.insight.api.launch import NULL_LAUNCH_HOOK
from atomrl.insight.api.observer import NULL_OBSERVER
from atomrl.insight.core.manifest import process_identity
from atomrl.insight.core.schema import read_events_file
from atomrl.insight.integration.bootstrap import bootstrap
from atomrl.insight.integration.callback import scalar_metrics
from atomrl.insight.plugins.sinks.jsonl import events_file_name
from atomrl.utils.process_info import process_info
from atomrl.workers.base_worker import BaseWorker


@pytest.fixture
def config_file(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("policy:\n  model_name: tiny\n")
    return path


def _config(config_file, tmp_path, *overrides: str) -> AtomRLConfig:
    return AtomRLConfig.from_yaml(
        config_file, [f"insight.output_dir={tmp_path / 'insight'}", *overrides]
    )


def test_plugin_sections_are_keyed_by_name(config_file, tmp_path) -> None:
    config = _config(
        config_file,
        tmp_path,
        "insight.enabled=true",
        "insight.collectors.engine.interval_s=0.5",
        "insight.profilers.rtl.enabled=true",
        "insight.profilers.rtl.ranks=[0,1]",
        "insight.event_bus.max_queue_mb=8",
    )
    assert config.insight.enabled is True
    assert config.insight.collectors["engine"]["interval_s"] == 0.5
    assert config.insight.profilers["rtl"]["enabled"] is True
    assert config.insight.profilers["rtl"]["ranks"] == [0, 1]
    assert config.insight.event_bus.max_queue_mb == 8.0
    assert AtomRLConfig.from_yaml(config_file).insight.enabled is False


def test_disabled_insight_is_inert(config_file, tmp_path) -> None:
    threads = threading.active_count()
    session = bootstrap(_config(config_file, tmp_path))
    assert session.observer is NULL_OBSERVER and session.launch_hook is NULL_LAUNCH_HOOK
    assert session.callback is None and not session.enabled
    session.stop_collectors()
    session.close("complete")
    assert not (tmp_path / "insight").exists()
    assert threading.active_count() == threads


def test_enabled_insight_writes_the_attempt(config_file, tmp_path) -> None:
    config = _config(config_file, tmp_path, "insight.enabled=true", "seed=7")
    session = bootstrap(config)
    assert session.enabled and session.observer.enabled
    session.observer.emit("step", step=0, metrics={"loss": 1.0})
    session.close("complete")
    attempt = session.manager.attempt_dir
    manifest = json.loads((attempt / "manifest.json").read_text())
    assert manifest["state"] == "complete"
    assert manifest["config"]["snapshot"]["policy.model_name"] == "tiny"
    assert len(manifest["config"]["hash"]) == 64
    assert manifest["provenance"]["seeds"]["seed"] == 7
    assert manifest["provenance"]["versions"]["torch"]
    events, _ = read_events_file(attempt / events_file_name("controller"))
    assert [e.kind for e in events] == ["run", "step", "run"]


def test_a_failure_while_opening_disables_insight(config_file, tmp_path) -> None:
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("")
    config = AtomRLConfig.from_yaml(
        config_file, ["insight.enabled=true", f"insight.output_dir={blocker}"]
    )
    session = bootstrap(config)
    assert not session.enabled and session.observer is NULL_OBSERVER


class Group:
    """A worker group's process infos and clock, with ``ray.get`` patched away."""

    def __init__(self, infos, role=None, actors=None) -> None:
        self.infos = infos
        self.actors = actors if actors is not None else [object() for _ in infos]
        self.info_calls = 0
        self.clock_reads: list[int] = []
        if role is not None:
            self.role = role

    def execute_all_async(self, method, *args):
        assert method == "get_process_info"
        self.info_calls += 1
        return self.infos

    def call_single_async(self, rank, method):
        assert method == "wall_time_ns"
        self.clock_reads.append(rank)
        return time.time_ns()


class Server:
    def __init__(self, info) -> None:
        self.clock_reads = 0
        self.get_process_info = SimpleNamespace(remote=lambda d: info)
        self.wall_time_ns = SimpleNamespace(remote=self._read)

    def _read(self) -> int:
        self.clock_reads += 1
        return time.time_ns()


class RolloutManager:
    def __init__(self, *infos) -> None:
        infos = infos or ({"pid": 9, "host": "b", "attempt_dir_visible": False},)
        self.servers = [Server(info) for info in infos]

    def poll(self, timeout_s):
        return [
            {"replica": 0, "instance": "x", "preemptions": 4, "kv_cache_usage": 0.6}
        ]

    def outstanding(self):
        return {}


@pytest.fixture
def no_ray(monkeypatch):
    """``ray.get`` that returns what the fakes hand it."""
    monkeypatch.setattr(
        ray,
        "get",
        lambda refs, timeout=None: list(refs) if isinstance(refs, list) else refs,
    )


def _manifest(session) -> dict:
    return json.loads((session.manager.attempt_dir / "manifest.json").read_text())


def _wait(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "condition not reached"
        time.sleep(0.02)


def test_callback_records_workers_starts_collectors_and_publishes_steps(
    config_file, tmp_path, no_ray
) -> None:
    config = _config(
        config_file,
        tmp_path,
        "insight.enabled=true",
        "insight.collectors.engine.interval_s=0.05",
    )
    session = bootstrap(config)
    actor = Group(
        [{"pid": 1, "host": "a", "attempt_dir_visible": True}, {"pid": 2, "host": "a"}]
    )
    trainer = SimpleNamespace(
        _actor_wg=actor, _ref_wg=actor, _ray_rollout_mgr=RolloutManager()
    )
    session.callback.on_train_begin(trainer)
    collector = session.manager.collector("engine")
    assert collector is not None
    deadline = time.monotonic() + 5
    while collector.health()["snapshots"] < 2:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    metrics = {"loss": 0.5, "not_a_scalar": [1, 2]}
    session.callback.on_step_end(trainer, 3, metrics)
    assert metrics["rollout/engine/kv_usage_max"] == 0.6
    session.close("complete")
    attempt = session.manager.attempt_dir
    manifest = json.loads((attempt / "manifest.json").read_text())
    assert set(manifest["sources"]) == {"actor-r0", "actor-r1", "rollout-r0"}
    assert manifest["storage"]["unshared_hosts"] == ["b"]
    assert actor.info_calls == 1
    events, _ = read_events_file(attempt / events_file_name("controller"))
    step = next(e for e in events if e.kind == "step")
    assert step.step == 3 and step.attrs["metrics"]["loss"] == 0.5
    assert step.attrs["skipped_metrics"] == 1
    assert any(e.kind == "engine" for e in events)


def test_callback_serves_trainers_without_worker_groups(
    config_file, tmp_path, no_ray
) -> None:
    session = bootstrap(_config(config_file, tmp_path, "insight.enabled=true"))
    trainer = SimpleNamespace()  # like AsyncRLTrainer, OPDTrainer, SpecDistillTrainer
    session.callback.on_train_begin(trainer)
    session.callback.on_step_end(trainer, 1, {"loss": 0.1})
    session.close("complete")
    assert _manifest(session).get("sources", {}) == {}
    events, _ = read_events_file(
        session.manager.attempt_dir / events_file_name("controller")
    )
    assert [e.step for e in events if e.kind == "step"] == [1]


def test_fused_views_are_recorded_once_under_their_launch_role(
    config_file, tmp_path, no_ray
) -> None:
    session = bootstrap(_config(config_file, tmp_path, "insight.enabled=true"))
    shared = [object(), object()]
    infos = [{"pid": 1, "host": "a"}, {"pid": 2, "host": "a"}]
    actor = Group(infos, role="actor+ref", actors=shared)
    ref = Group(infos, role="actor+ref", actors=shared)
    session.callback.on_train_begin(SimpleNamespace(_actor_wg=actor, _ref_wg=ref))
    session.close("complete")
    assert set(_manifest(session)["sources"]) == {"actor+ref-r0", "actor+ref-r1"}
    assert actor.info_calls + ref.info_calls == 1


def test_one_clock_probe_per_remote_machine_preferring_rollout_servers(
    config_file, tmp_path, no_ray
) -> None:
    local = process_identity()
    session = bootstrap(_config(config_file, tmp_path, "insight.enabled=true"))
    workers = Group(
        [
            {"pid": 1, "host": local["host"], "boot_id": local.get("boot_id")},
            {"pid": 2, "host": "a", "boot_id": "boot-a"},
            {"pid": 3, "host": "c", "boot_id": "boot-c"},
        ]
    )
    rollout = RolloutManager(
        {"pid": 8, "host": "a", "boot_id": "boot-a"},
        {"pid": 9, "host": "b", "boot_id": "boot-b"},
    )
    trainer = SimpleNamespace(_actor_wg=workers, _ref_wg=None, _ray_rollout_mgr=rollout)
    session.callback.on_train_begin(trainer)
    _wait(lambda: set(_manifest(session).get("clocks", {})) == {"a", "b", "c"})
    session.close("complete")
    assert set(workers.clock_reads) == {2}  # host c has no rollout server
    assert all(server.clock_reads > 0 for server in rollout.servers)
    assert all(
        abs(clock["offset_ns"]) < 1e9 for clock in _manifest(session)["clocks"].values()
    )


def test_a_failing_group_never_stops_train_begin(
    config_file, tmp_path, no_ray, caplog
) -> None:
    class Broken(Group):
        def execute_all_async(self, method, *args):
            raise RuntimeError("actor died")

    session = bootstrap(_config(config_file, tmp_path, "insight.enabled=true"))
    trainer = SimpleNamespace(_actor_wg=Broken([]), _ray_rollout_mgr=RolloutManager())
    session.callback.on_train_begin(trainer)
    session.close("complete")
    assert "actor died" in caplog.text
    assert set(_manifest(session)["sources"]) == {"rollout-r0"}


def test_scalar_metrics_keep_only_what_an_event_carries() -> None:
    kept, skipped = scalar_metrics({"a": 1.0, "b": "x", "c": [1], "d": None})
    assert kept == {"a": 1.0, "b": "x", "d": None} and skipped == 1


class Worker(BaseWorker):
    def init_model(self) -> None:
        pass


def test_process_info(tmp_path) -> None:
    info = process_info(str(tmp_path))
    assert info["pid"] == os.getpid() and info["attempt_dir_visible"] is True
    assert process_info(str(tmp_path / "missing"))["attempt_dir_visible"] is False
    assert "attempt_dir_visible" not in process_info()
    assert isinstance(info["gpus"], list)
    worker = Worker(rank=3, world_size=4)
    assert worker.get_process_info(str(tmp_path))["rank"] == 3
    assert abs(worker.wall_time_ns() - time.time_ns()) < 1e9
