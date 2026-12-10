# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""AtomRL's side: configuration, bootstrap, the callback and process identity."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import ray
from atomrl.core.config import AtomRLConfig
from atomrl.insight.api.context import ATTEMPT_MARKER
from atomrl.insight.api.launch import NULL_LAUNCH_HOOK
from atomrl.insight.api.observer import NULL_OBSERVER
from atomrl.insight.core.manifest import process_identity
from atomrl.insight.core.schema import read_events_file
from atomrl.insight.integration.bootstrap import bootstrap, distributed_rank
from atomrl.insight.integration.callback import scalar_metrics
from atomrl.insight.plugins.sinks.jsonl import events_file_name
from atomrl.trainer.callbacks import LoggingCallback
from atomrl.trainer.main import _install_insight, _teardown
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
        self.info_args: tuple = ()
        self.clock_reads: list[int] = []
        if role is not None:
            self.role = role

    def execute_all_async(self, method, *args):
        assert method == "get_process_info"
        self.info_calls += 1
        self.info_args = args
        return self.infos

    def call_single_async(self, rank, method):
        assert method == "wall_time_ns"
        self.clock_reads.append(rank)
        return time.time_ns()


class Server:
    def __init__(self, info) -> None:
        self.clock_reads = 0
        self.info_args: tuple = ()
        self.get_process_info = SimpleNamespace(remote=self._info(info))
        self.wall_time_ns = SimpleNamespace(remote=self._read)

    def _info(self, info):
        def remote(*args):
            self.info_args = args
            return info

        return remote

    def _read(self) -> int:
        self.clock_reads += 1
        return time.time_ns()


class RolloutManager:
    def __init__(self, *infos) -> None:
        infos = infos or ({"pid": 9, "host": "b", "attempt_dir_visible": False},)
        self.servers = [Server(info) for info in infos]

    def poll(self):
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
    token = session.manager.attempt_token
    assert actor.info_args == (str(attempt), token)
    assert trainer._ray_rollout_mgr.servers[0].info_args == (str(attempt), token)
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


def test_a_profiler_the_worker_never_loaded_is_reported(
    config_file, tmp_path, no_ray, caplog
) -> None:
    session = bootstrap(_config(config_file, tmp_path, "insight.enabled=true"))
    lib = "/opt/rtl/lib/librtl.so"
    workers = Group(
        [
            {"pid": 1, "host": "a", "hsa_tools_lib": lib, "hsa_tools_lib_loaded": True},
            {
                "pid": 2,
                "host": "a",
                "hsa_tools_lib": lib,
                "hsa_tools_lib_loaded": False,
            },
            {
                "pid": 3,
                "host": "a",
                "hsa_tools_lib": None,
                "hsa_tools_lib_loaded": None,
            },
        ]
    )
    session.callback.on_train_begin(SimpleNamespace(_actor_wg=workers))
    session.close("complete")
    assert _manifest(session)["hsa_tools_not_loaded"] == ["actor-r1"]
    assert "actor-r1" in caplog.text and "HSA_TOOLS_LIB" in caplog.text


@pytest.mark.parametrize(("env", "rank"), [("1", 1), ("", 0), ("x", 0), (None, 0)])
def test_the_distributed_rank_comes_from_rank(monkeypatch, env, rank) -> None:
    if env is None:
        monkeypatch.delenv("RANK", raising=False)
    else:
        monkeypatch.setenv("RANK", env)
    assert distributed_rank() == rank


def test_only_rank_zero_opens_the_attempt(config_file, tmp_path, monkeypatch) -> None:
    config = _config(config_file, tmp_path, "insight.enabled=true")
    monkeypatch.setenv("RANK", "3")
    session = bootstrap(config)
    assert not session.enabled and session.observer is NULL_OBSERVER
    assert not (tmp_path / "insight").exists()
    monkeypatch.setenv("RANK", "0")
    session = bootstrap(config)
    assert session.enabled
    session.close("complete")


def test_insight_callback_goes_first(config_file, tmp_path) -> None:
    on = bootstrap(_config(config_file, tmp_path, "insight.enabled=true"))
    logging_callback, other = LoggingCallback(), object()
    trainer = SimpleNamespace(callbacks=[logging_callback, other])
    _install_insight(trainer, on)
    on.close("complete")
    assert trainer.callbacks == [on.callback, logging_callback, other]
    assert trainer.observer is on.observer and trainer.launch_hook is on.launch_hook
    off = bootstrap(_config(config_file, tmp_path))
    trainer = SimpleNamespace(callbacks=[logging_callback])
    _install_insight(trainer, off)
    assert trainer.callbacks == [logging_callback]


class Teardown:
    def __init__(self, error: BaseException | None = None) -> None:
        self.error = error
        self.closed: list[str] = []
        self.stopped = False

    def stop_collectors(self) -> None:
        self.stopped = True

    def cleanup(self) -> None:
        if self.error is not None:
            raise self.error

    def close(self, state: str) -> None:
        self.closed.append(state)


@pytest.mark.parametrize(
    ("run_state", "error", "closed"),
    [
        ("complete", None, "complete"),
        ("complete", RuntimeError("cleanup"), "failed"),
        ("complete", KeyboardInterrupt(), "interrupted"),
        ("failed", RuntimeError("cleanup"), "failed"),
        ("interrupted", None, "interrupted"),
    ],
)
def test_teardown_always_closes_insight_with_the_true_state(
    run_state, error, closed
) -> None:
    fake = Teardown(error)
    if error is None:
        _teardown(fake, fake, run_state)
    else:
        with pytest.raises(type(error)):
            _teardown(fake, fake, run_state)
    assert fake.stopped and fake.closed == [closed]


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


def test_a_local_directory_without_the_token_isnt_shared_storage(tmp_path) -> None:
    attempt = tmp_path / "attempt"
    attempt.mkdir()  # as a profiler creates its output's parents on any host
    assert process_info(str(attempt), "t0k3n")["attempt_dir_visible"] is False
    (attempt / ATTEMPT_MARKER).write_text("another attempt")
    assert process_info(str(attempt), "t0k3n")["attempt_dir_visible"] is False
    (attempt / ATTEMPT_MARKER).write_text("t0k3n")
    assert process_info(str(attempt), "t0k3n")["attempt_dir_visible"] is True
    worker = Worker(rank=0, world_size=1)
    assert worker.get_process_info(str(attempt), "t0k3n")["attempt_dir_visible"]


def _a_mapped_library() -> str:
    for line in Path("/proc/self/maps").read_text().splitlines():
        path = line.split()[-1]
        if path.startswith("/") and (path.endswith(".so") or ".so." in path):
            return path
    pytest.skip("no shared library is mapped")


def test_process_info_says_whether_hsa_tools_lib_is_loaded(monkeypatch, tmp_path):
    monkeypatch.delenv("HSA_TOOLS_LIB", raising=False)
    info = process_info()
    assert info["hsa_tools_lib"] is None and info["hsa_tools_lib_loaded"] is None
    monkeypatch.setenv("HSA_TOOLS_LIB", _a_mapped_library())
    assert process_info()["hsa_tools_lib_loaded"] is True
    monkeypatch.setenv("HSA_TOOLS_LIB", str(tmp_path / "librtl.so"))
    assert process_info()["hsa_tools_lib_loaded"] is False
