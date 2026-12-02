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
from atomrl.core.config import AtomRLConfig
from atomrl.insight.api.launch import NULL_LAUNCH_HOOK
from atomrl.insight.api.observer import NULL_OBSERVER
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
    def __init__(self, infos) -> None:
        self.infos = infos

    def execute_all_sync(self, method, *args):
        assert method == "get_process_info"
        return self.infos


class RolloutManager:
    def __init__(self) -> None:
        self.servers = [
            SimpleNamespace(
                get_process_info=SimpleNamespace(
                    remote=lambda d: {
                        "pid": 9,
                        "host": "b",
                        "attempt_dir_visible": False,
                    }
                )
            )
        ]

    def poll(self, timeout_s):
        return [
            {"replica": 0, "instance": "x", "preemptions": 4, "kv_cache_usage": 0.6}
        ]

    def outstanding(self):
        return {}


def test_callback_records_workers_starts_collectors_and_publishes_steps(
    config_file, tmp_path, monkeypatch
) -> None:
    import ray

    monkeypatch.setattr(ray, "get", lambda refs, timeout=None: list(refs))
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
    events, _ = read_events_file(attempt / events_file_name("controller"))
    step = next(e for e in events if e.kind == "step")
    assert step.step == 3 and step.attrs["metrics"]["loss"] == 0.5
    assert step.attrs["skipped_metrics"] == 1
    assert any(e.kind == "engine" for e in events)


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
