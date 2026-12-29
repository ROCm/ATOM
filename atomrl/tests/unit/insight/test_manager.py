# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The manager's lifecycle, and new plugins that need no AtomRL change."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import ClassVar

import pytest
from atomrl.insight.api.artifacts import TraceArtifact
from atomrl.insight.api.capabilities import ProfilerCapabilities
from atomrl.insight.api.launch import EMPTY_PATCH, LaunchPatch, WorkerSpec, apply_patch
from atomrl.insight.api.plugins import PreflightResult, StillRunning
from atomrl.insight.api.services import ENGINE_STATS_SOURCE
from atomrl.insight.core.config import InsightSettings
from atomrl.insight.core.manager import InsightManager
from atomrl.insight.core.registry import PluginRegistry, builtin_registry
from atomrl.insight.core.schema import read_events_file
from atomrl.insight.plugins.sinks.jsonl import events_file_name


class MemorySink:
    """A third-party sink: registered and enabled by configuration alone."""

    instances: ClassVar[list[MemorySink]] = []

    def __init__(self, options) -> None:
        self.events = []
        MemorySink.instances.append(self)

    def open(self, context) -> None:
        self.context = context

    def write_batch(self, events) -> None:
        self.events.extend(events)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass


class CloseFailingSink(MemorySink):
    def close(self) -> None:
        raise OSError("disk full")


class FakeCollector:
    def __init__(self, options) -> None:
        self.options = options
        self.stopped = False

    def start(self, context, services) -> None:
        self.source = services.require(ENGINE_STATS_SOURCE)
        services.observer.emit("engine", "poll", replica=0)

    def stop(self) -> None:
        self.stopped = True

    def health(self):
        return {"polls": 1}


class StuckCollector(FakeCollector):
    def stop(self) -> None:
        raise StillRunning("polling thread still running after 1 s; no final drain")


class FakeProfiler:
    """A profiler whose patch reaches the launch options without launcher changes."""

    def __init__(self, options) -> None:
        self.options = options
        self.ok = options.get("ok", True)

    def capabilities(self):
        return ProfilerCapabilities(requires_preload=True, supports_kernel_trace=True)

    def preflight(self, context):
        self.context = context
        return PreflightResult(ok=self.ok, reason="" if self.ok else "no GPU")

    def prepare_worker(self, spec):
        if spec.role != "actor":
            return None
        return LaunchPatch(
            env={"TRACE_OUT": f"{self.context.attempt_dir}/{spec.launch_id}.db"},
            env_prepend={"LD_PRELOAD": "/opt/trace/libtrace.so"},
            graceful_exit_s=30.0,
        )

    def artifacts(self):
        return [TraceArtifact(path="trace.db", producer="fake", role="actor", rank=0)]


class TracingProfiler(FakeProfiler):
    """Leaves one trace per launch, except for the ranks in ``silent_ranks``."""

    artifact_dir = "profilers/tracing"

    def __init__(self, options) -> None:
        super().__init__(options)
        self.launches: dict[str, int] = {}

    def prepare_worker(self, spec):
        self.launches[spec.launch_id] = spec.rank
        return super().prepare_worker(spec)

    def artifacts(self):
        silent = set(self.options.get("silent_ranks", ()))
        return [
            TraceArtifact(
                path=f"{self.artifact_dir}/{launch_id}.db",
                producer="tracing",
                role="actor",
                rank=rank,
                launch_id=launch_id,
            )
            for launch_id, rank in self.launches.items()
            if rank not in silent
        ]


def _registry() -> PluginRegistry:
    registry = builtin_registry()
    registry.register("sink", "memory", MemorySink)
    registry.register("sink", "close-failing", CloseFailingSink)
    registry.register("collector", "fake", FakeCollector)
    registry.register("collector", "stuck", StuckCollector)
    registry.register("profiler", "fake", FakeProfiler)
    registry.register("profiler", "tracing", TracingProfiler)
    registry.register("analyzer", "fake", lambda options: object())
    return registry


def _manager(tmp_path, **sections) -> InsightManager:
    settings = InsightSettings.from_mapping(
        {
            "output_dir": str(tmp_path),
            "sinks": {"jsonl": {"enabled": True, "flush_interval_s": 0.01}},
            **sections,
        }
    )
    manager = InsightManager(
        settings, run_id_prefix="test", registry=_registry(), health_interval_s=0.05
    )
    manager.open()
    return manager


def test_open_and_close_write_the_attempt(tmp_path) -> None:
    manager = _manager(tmp_path)
    manager.observer.emit("step", step=0, loss=1.0)
    manager.close("complete")
    attempt = manager.attempt_dir
    events, _ = read_events_file(attempt / events_file_name("controller"))
    assert [(e.kind, e.name) for e in events] == [
        ("run", "started"),
        ("step", ""),
        ("run", "ended"),
    ]
    assert events[-1].attrs["state"] == "complete"
    manifest = json.loads((attempt / "manifest.json").read_text())
    assert manifest["state"] == "complete" and manifest["controller"]["pid"] > 0
    assert json.loads((attempt / "health.json").read_text())["state"] == "complete"
    run = json.loads((attempt.parent.parent / "run.json").read_text())
    assert run["attempts"][0]["state"] == "complete"


def test_close_is_idempotent_and_later_events_are_ignored(tmp_path) -> None:
    manager = _manager(tmp_path)
    manager.close("interrupted")
    manager.observer.emit("step", step=1)
    manager.close("complete")
    events, _ = read_events_file(manager.attempt_dir / events_file_name("controller"))
    assert events[-1].attrs["state"] == "interrupted"
    with pytest.raises(ValueError):
        _manager(tmp_path).close("exploded")


def test_stage_in_progress_reaches_the_health_record(tmp_path) -> None:
    manager = _manager(tmp_path)
    manager.observer.mark_stage("rl.stage.update_actor", step=4)
    time.sleep(0.3)
    health = json.loads((manager.attempt_dir / "health.json").read_text())
    assert health["stage_in_progress"]["name"] == "rl.stage.update_actor"
    assert health["stage_in_progress"]["step"] == 4
    manager.close("complete")


def test_invalid_events_are_counted_not_raised(tmp_path) -> None:
    manager = _manager(tmp_path)
    manager.observer.emit("step", text=object())
    manager.observer.record_span("rl.stage.gen", 10, 5)
    manager.observer.record_span("rl.stage.gen", 1, 2, clock="gpu")
    assert manager.observer.invalid_events == 3
    manager.close("complete")


def test_a_new_sink_needs_only_registration_and_configuration(tmp_path) -> None:
    MemorySink.instances.clear()
    manager = _manager(
        tmp_path, sinks={"memory": {"enabled": True}, "missing": {"enabled": True}}
    )
    manager.observer.emit("step", step=0)
    manager.close("complete")
    assert [e.kind for e in MemorySink.instances[0].events] == ["run", "step", "run"]
    states = {p["name"]: p["state"] for p in manager.plugin_states}
    assert states == {"memory": "stopped", "missing": "failed"}


def test_a_sink_that_fails_to_close_is_recorded_as_failed(tmp_path) -> None:
    manager = _manager(tmp_path, sinks={"close-failing": {"enabled": True}})
    manager.close("complete")
    [sink] = [p for p in manager.plugin_states if p["name"] == "close-failing"]
    assert sink["state"] == "failed"
    assert sink["reason"] == "close failed: OSError: disk full"


def test_collectors_get_runtime_services_and_are_stopped(tmp_path) -> None:
    manager = _manager(tmp_path, collectors={"fake": {"enabled": True}})
    source = object()
    manager.start_collectors({ENGINE_STATS_SOURCE: source})
    collector = manager.collector("fake")
    assert collector.source is source
    time.sleep(0.2)
    health = json.loads((manager.attempt_dir / "health.json").read_text())
    assert health["collectors"] == {"fake": {"polls": 1}}
    manager.close("complete")
    assert collector.stopped


def test_a_collector_whose_thread_outlives_stop_is_abandoned(tmp_path) -> None:
    manager = _manager(tmp_path, collectors={"stuck": {"enabled": True}})
    manager.start_collectors({ENGINE_STATS_SOURCE: object()})
    manager.close("complete")
    manifest = json.loads((manager.attempt_dir / "manifest.json").read_text())
    [stuck] = [p for p in manifest["plugins"] if p["name"] == "stuck"]
    assert stuck["state"] == "abandoned"
    assert stuck["reason"].endswith("no final drain")


def test_profiler_patches_compose_and_respect_the_launcher(tmp_path) -> None:
    manager = _manager(tmp_path, profilers={"fake": {"enabled": True}})
    hook = manager.launch_hook
    patch = hook.prepare_worker(WorkerSpec(role="actor", rank=0))
    assert patch.launch_id == "a0l0" and patch.graceful_exit_s == 30.0
    assert patch.env["TRACE_OUT"].endswith("a0l0.db")
    runtime_env = apply_patch(
        {"env_vars": {"LD_PRELOAD": "/usr/lib/libjemalloc.so"}}, patch
    )
    assert (
        runtime_env["env_vars"]["LD_PRELOAD"]
        == "/opt/trace/libtrace.so:/usr/lib/libjemalloc.so"
    )
    assert hook.prepare_worker(WorkerSpec(role="rollout", rank=0)) is EMPTY_PATCH
    clash = hook.prepare_worker(
        WorkerSpec(role="actor", rank=1, env={"TRACE_OUT": "/elsewhere"})
    )
    assert clash is EMPTY_PATCH
    (manager.attempt_dir / "trace.db").write_bytes(b"trace")
    manager.close("complete")
    manifest = json.loads((manager.attempt_dir / "manifest.json").read_text())
    launches = manifest["launches"]
    assert launches["a0l0"]["plugins"] == ["fake"]
    assert launches["a0l2"]["conflicts"] == [
        {"plugin": "fake", "variables": "TRACE_OUT"}
    ]
    assert (
        manifest["artifacts"][0]["size_bytes"] == 5
        and manifest["artifacts"][0]["sha256"]
    )
    assert manifest["profilers"]["fake"]["capabilities"]["requires_preload"] is True


def test_a_failed_preflight_disables_the_profiler(tmp_path) -> None:
    manager = _manager(tmp_path, profilers={"fake": {"enabled": True, "ok": False}})
    assert (
        manager.launch_hook.prepare_worker(WorkerSpec(role="actor", rank=0))
        is EMPTY_PATCH
    )
    manager.close("complete")
    state = {p["name"]: p for p in manager.plugin_states}["fake"]
    assert state["state"] == "disabled" and state["reason"] == "no GPU"


def test_a_new_analyzer_is_created_through_the_registry() -> None:
    assert _registry().create("analyzer", "fake", {}) is not None


def test_clock_probes_emit_calibrations(tmp_path) -> None:
    manager = _manager(tmp_path)
    manager.add_clock_probe("host-b", lambda: time.time_ns() + 5_000_000)
    deadline = time.monotonic() + 5
    while "host-b" not in json.loads(
        (manager.attempt_dir / "manifest.json").read_text()
    ).get("clocks", {}):
        assert time.monotonic() < deadline
        time.sleep(0.02)
    manager.close("complete")
    events, _ = read_events_file(manager.attempt_dir / events_file_name("controller"))
    clock = next(e for e in events if e.kind == "clock")
    assert clock.attrs["host"] == "host-b"
    assert abs(clock.attrs["offset_ns"] - 5_000_000) < 1_000_000


def _manifest_of(manager) -> dict:
    return json.loads((manager.attempt_dir / "manifest.json").read_text())


def _until(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "condition not reached"
        time.sleep(0.02)


def test_a_host_added_during_a_calibration_is_calibrated_promptly(tmp_path) -> None:
    manager = _manager(tmp_path)
    calibrating = threading.Event()

    def slow() -> int:
        calibrating.set()
        time.sleep(0.05)
        return time.time_ns()

    manager.add_clock_probe("host-a", slow)
    assert calibrating.wait(5.0)
    manager.add_clock_probe("host-b", time.time_ns)
    _until(lambda: set(_manifest_of(manager).get("clocks", {})) == {"host-a", "host-b"})
    started = time.monotonic()
    manager.close("complete")
    assert time.monotonic() - started < 5.0


def test_a_failing_clock_probe_is_counted_and_warned_about_once(
    tmp_path, caplog
) -> None:
    caplog.set_level(logging.DEBUG, logger="atomrl.insight.core.manager")
    manager = _manager(tmp_path)

    def busy() -> int:
        raise TimeoutError("worker busy")

    manager.add_clock_probe("host-x", busy)
    _until(lambda: _manifest_of(manager).get("clock_probe_failures", {}).get("host-x"))
    manager._calibrate_all()
    manager.close("complete")
    assert _manifest_of(manager)["clock_probe_failures"]["host-x"] == 2
    warnings = [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING and "host-x" in r.getMessage()
    ]
    assert len(warnings) == 1


def test_a_profiler_skipped_for_a_conflict_is_warned_about_once(
    tmp_path, caplog
) -> None:
    manager = _manager(tmp_path, profilers={"fake": {"enabled": True}})
    for rank in range(3):
        spec = WorkerSpec(role="actor", rank=rank, env={"TRACE_OUT": "/elsewhere.db"})
        assert manager.launch_hook.prepare_worker(spec).empty
    manager.close("complete")
    warnings = [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and "TRACE_OUT" in r.getMessage()
    ]
    assert len(warnings) == 1 and "actor rank 0" in warnings[0]
    launches = _manifest_of(manager)["launches"].values()
    assert [launch["conflicts"] for launch in launches] == [
        [{"plugin": "fake", "variables": "TRACE_OUT"}]
    ] * 3


def test_launches_that_left_no_trace_are_reported(tmp_path, caplog) -> None:
    manager = _manager(
        tmp_path, profilers={"tracing": {"enabled": True, "silent_ranks": [1, 2]}}
    )
    for rank in range(3):
        manager.launch_hook.prepare_worker(WorkerSpec(role="actor", rank=rank))
    # Rank 2's host can't see the attempt, so its trace is "not gathered" instead.
    manager.add_source("actor-r2", {"host": "far", "attempt_dir_visible": False})
    manager.close("complete")
    assert _manifest_of(manager)["missing_artifacts"] == {"tracing": ["a0l1"]}
    assert "a0l1" in caplog.text


def test_a_relative_output_dir_is_made_absolute(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    manager = InsightManager(
        InsightSettings.from_mapping({"output_dir": "rel/insight", "sinks": {}})
    )
    manager.open()
    manager.close("complete")
    attempt = manager.context.attempt_dir
    assert os.path.isabs(attempt)
    assert Path(attempt).resolve().is_relative_to(tmp_path.resolve())


def test_dataset_hashes_are_recorded(tmp_path) -> None:
    data = tmp_path / "train.parquet"
    data.write_bytes(b"rows")
    manager = _manager(tmp_path / "out")
    manager.hash_datasets_in_background({"train": str(data), "hub": "org/dataset"})
    deadline = time.monotonic() + 5
    while "dataset_hashes" not in json.loads(
        (manager.attempt_dir / "manifest.json").read_text()
    ):
        assert time.monotonic() < deadline
        time.sleep(0.02)
    manager.close("complete")
    hashes = json.loads((manager.attempt_dir / "manifest.json").read_text())[
        "dataset_hashes"
    ]
    assert hashes["train"] and hashes["hub"] is None
