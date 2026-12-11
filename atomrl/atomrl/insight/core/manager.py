# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The Insight manager: an attempt's lifecycle, its plugins, observer and launch hook."""

from __future__ import annotations

import dataclasses
import itertools
import logging
import os
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from atomrl.insight.api.context import RunContext
from atomrl.insight.api.events import (
    CLOCK_MONO,
    CLOCK_WALL,
    KIND_CLOCK,
    KIND_RUN,
    NAME_ENDED,
    NAME_STARTED,
    SCHEMA_VERSION,
    InsightEvent,
)
from atomrl.insight.api.launch import EMPTY_PATCH, LaunchPatch, WorkerSpec
from atomrl.insight.api.plugins import (
    CATEGORY_COLLECTOR,
    CATEGORY_PROFILER,
    CATEGORY_SINK,
    StillRunning,
)
from atomrl.insight.api.services import RuntimeServices
from atomrl.insight.core.artifact_store import (
    launches_without_artifacts,
    not_gathered,
)
from atomrl.insight.core.clock import CALIBRATION_INTERVAL_S, calibrate
from atomrl.insight.core.config import InsightSettings
from atomrl.insight.core.event_bus import EventBus, SinkChannel
from atomrl.insight.core.health import (
    HEALTH_INTERVAL_S,
    StageInProgress,
    health_record,
    write_health,
)
from atomrl.insight.core.lifecycle import (
    STATE_ABANDONED,
    STATE_DISABLED,
    STATE_FAILED,
    STATE_RUNNING,
    STATE_STOPPED,
    PluginHandle,
    call_with_deadline,
)
from atomrl.insight.core.manifest import (
    AttemptPaths,
    Manifest,
    close_attempt,
    dataset_hash,
    generate_run_id,
    open_attempt,
    process_identity,
    sha256_file,
)
from atomrl.insight.core.registry import PluginRegistry, builtin_registry
from atomrl.insight.core.schema import freeze_and_measure

logger = logging.getLogger(__name__)

RUN_COMPLETE = "complete"
RUN_FAILED = "failed"
RUN_INTERRUPTED = "interrupted"
RUN_STATES = (RUN_COMPLETE, RUN_FAILED, RUN_INTERRUPTED)

DEFAULT_FLUSH_INTERVAL_S = 2.0
# Long enough for a collector's own bounded final drain (the engine
# collector's is 2 s); a collector still stopping after it is abandoned.
COLLECTOR_STOP_TIMEOUT_S = 5.0


class EmittingObserver:
    """The observer of an open attempt. Never blocks and never raises.

    Args:
        context: The attempt and source the events belong to.
        publish: Delivers an event and its size estimate to the sinks.
    """

    enabled = True

    def __init__(
        self, context: RunContext, publish: Callable[[InsightEvent, int], None]
    ) -> None:
        self._context = context
        self._publish = publish
        self._sequence = itertools.count()
        self._closed = False
        self._stage: StageInProgress | None = None
        self._last: tuple[str, str, int | None, int] | None = None
        self.invalid_events = 0
        self.emitted_events = 0

    def _make(
        self,
        kind: str,
        name: str,
        step: int | None,
        start_ns: int | None,
        end_ns: int | None,
        clock: str | None,
        attrs: Mapping[str, Any],
    ) -> None:
        if self._closed:
            return
        try:
            frozen, size = freeze_and_measure(attrs)
            if not kind:
                raise ValueError("an event needs a kind")
            wall, mono = time.time_ns(), time.monotonic_ns()
            event = InsightEvent(
                schema_version=SCHEMA_VERSION,
                kind=kind,
                name=name,
                run_id=self._context.run_id,
                attempt_id=self._context.attempt_id,
                source_id=self._context.source_id,
                sequence_id=next(self._sequence),
                wall_time_ns=wall,
                monotonic_time_ns=mono,
                step=None if step is None else int(step),
                start_ns=start_ns,
                end_ns=end_ns,
                clock=clock,
                attrs=frozen,
            )
            self.emitted_events += 1
            self._last = (kind, name, event.step, wall)
            self._publish(event, size)
        except Exception as exc:  # noqa: BLE001 -- emit never raises
            self.invalid_events += 1
            if self.invalid_events == 1:
                logger.warning("Insight dropped an invalid %s event: %s", kind, exc)

    def emit(
        self, kind: str, name: str = "", *, step: int | None = None, **attrs: Any
    ) -> None:
        """Publish one event."""
        self._make(kind, name, step, None, None, None, attrs)

    def record_span(
        self,
        name: str,
        start_ns: int,
        end_ns: int,
        *,
        clock: str = CLOCK_WALL,
        step: int | None = None,
        **attrs: Any,
    ) -> None:
        """Publish an interval the caller measured."""
        if clock not in (CLOCK_WALL, CLOCK_MONO) or end_ns < start_ns:
            self.invalid_events += 1
            return
        self._make("span", name, step, int(start_ns), int(end_ns), clock, attrs)

    def mark_stage(self, name: str | None, *, step: int | None = None) -> None:
        """Note the stage now running, for the health record."""
        self._stage = (
            None if name is None else StageInProgress(name, step, time.time_ns())
        )

    @property
    def stage_in_progress(self) -> StageInProgress | None:
        """What ``mark_stage`` last recorded."""
        return self._stage

    @property
    def last_event(self) -> dict[str, Any] | None:
        """The last event's kind, name, step and wall time."""
        if self._last is None:
            return None
        kind, name, step, wall = self._last
        return {"kind": kind, "name": name, "step": step, "wall_time_ns": wall}

    def close(self) -> None:
        """Stop accepting events."""
        self._closed = True


class _ManagerLaunchHook:
    def __init__(self, manager: InsightManager) -> None:
        self._manager = manager

    def prepare_worker(self, spec: WorkerSpec) -> LaunchPatch:
        return self._manager.prepare_worker(spec)


class InsightManager:
    """Owns one attempt: its directory, sinks, collectors, profilers and health.

    Args:
        settings: Normalized settings.
        run_id_prefix: Used when ``settings.run_id`` is empty.
        registry: Where plugins come from; the built-ins by default.
        manifest_base: Sections the integration layer adds to the manifest,
            such as the configuration snapshot and provenance.
        context_options: Plain facts about the run that plugins may read
            from their ``RunContext``, such as ``num_training_steps``.
        health_interval_s: How often the health record is rewritten.
    """

    def __init__(
        self,
        settings: InsightSettings,
        *,
        run_id_prefix: str = "atomrl",
        registry: PluginRegistry | None = None,
        manifest_base: Mapping[str, Any] | None = None,
        context_options: Mapping[str, Any] | None = None,
        health_interval_s: float = HEALTH_INTERVAL_S,
    ) -> None:
        self._settings = settings
        self._registry = registry or builtin_registry()
        self._run_id = settings.run_id or generate_run_id(run_id_prefix)
        self._manifest_base = dict(manifest_base or {})
        self._context_options = dict(context_options or {})
        self._health_interval_s = health_interval_s
        self._bus = EventBus()
        self._handles: list[PluginHandle] = []
        self._collectors: list[PluginHandle] = []
        self._profilers: list[PluginHandle] = []
        self._periodic: list[tuple[str, float, Callable[[], None], list[float]]] = []
        self._extra_health: dict[str, Callable[[], Any]] = {}
        self._launch_counter = itertools.count()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._housekeeping: threading.Thread | None = None
        self._clock_thread: threading.Thread | None = None
        self._clock_probes: dict[str, Callable[[], int]] = {}
        self._clock_pending: set[str] = set()
        self._clock_wake = threading.Event()
        self._clock_failures: dict[str, int] = {}
        self._warned: set[tuple[str, ...]] = set()
        self._background: list[threading.Thread] = []
        self._paths: AttemptPaths | None = None
        self._context: RunContext | None = None
        self._observer: EmittingObserver | None = None
        self._manifest: Manifest | None = None
        self._state = "created"
        self._closed = False

    # -- opening --------------------------------------------------------

    def open(self) -> None:
        """Create the attempt, start the sinks and the health record.

        A sink that can't be created or opened is recorded as failed; the
        others still run.
        """
        # Absolute, because a worker resolves a relative path against its own
        # working directory. Symlinks are kept, as shared mounts are named.
        output_dir = os.path.abspath(os.path.expanduser(self._settings.output_dir))
        self._paths = open_attempt(output_dir, self._run_id)
        self._context = RunContext(
            run_id=self._run_id,
            attempt_id=self._paths.attempt_id,
            attempt_dir=str(self._paths.attempt_dir),
            options=self._context_options,
        )
        self._observer = EmittingObserver(self._context, self._bus.publish)
        for name, options in self._settings.sinks.items():
            handle = PluginHandle(CATEGORY_SINK, name, None)
            self._handles.append(handle)
            try:
                options = dict(options)
                flush_interval_s = float(
                    options.get("flush_interval_s", DEFAULT_FLUSH_INTERVAL_S)
                )
                sink = self._registry.create(CATEGORY_SINK, name, options)
                sink.open(self._context)
                channel = SinkChannel(
                    name,
                    sink,
                    max_events=self._settings.queue_size,
                    max_bytes=max(1, int(self._settings.max_queue_mb * 1_000_000)),
                    flush_interval_s=flush_interval_s,
                )
                channel.start()
                self._bus.add(channel)
                handle.plugin = sink
                handle.set_state(STATE_RUNNING)
            except Exception as exc:  # noqa: BLE001 -- isolate the sink
                handle.set_state(STATE_FAILED, f"{type(exc).__name__}: {exc}")
                logger.warning("Insight sink %s not started: %s", name, exc)
        self._manifest = Manifest(
            self._paths.attempt_dir,
            {
                "run_id": self._run_id,
                "attempt_id": self._paths.attempt_id,
                "created_wall_ns": time.time_ns(),
                "state": "running",
                "controller": process_identity(),
                "clocks": {},
                "launches": {},
                **self._manifest_base,
            },
        )
        self._open_profilers()
        self._state = STATE_RUNNING
        self._write_manifest()
        self._write_health()
        self._housekeeping = threading.Thread(
            target=self._housekeeping_loop, name="insight-housekeeping", daemon=True
        )
        self._housekeeping.start()
        self._observer.emit(KIND_RUN, NAME_STARTED)

    def _open_profilers(self) -> None:
        assert self._context is not None
        for name, options in self._settings.profilers.items():
            handle = PluginHandle(CATEGORY_PROFILER, name, None)
            self._handles.append(handle)
            self._profilers.append(handle)
            try:
                profiler = self._registry.create(CATEGORY_PROFILER, name, options)
                handle.plugin = profiler
                result = profiler.preflight(self._context)
            except Exception as exc:  # noqa: BLE001
                handle.set_state(STATE_FAILED, f"{type(exc).__name__}: {exc}")
                logger.warning("Insight profiler %s disabled: %s", name, exc)
                continue
            if result.ok:
                handle.set_state(STATE_RUNNING)
                self._manifest_set(
                    "profilers",
                    name,
                    {
                        "capabilities": profiler.capabilities().to_dict(),
                        "preflight": dict(result.details),
                    },
                )
            else:
                handle.set_state(STATE_DISABLED, result.reason)
                logger.warning("Insight profiler %s disabled: %s", name, result.reason)

    # -- accessors ------------------------------------------------------

    @property
    def observer(self) -> EmittingObserver:
        """The observer for the controller process."""
        if self._observer is None:
            raise RuntimeError("open() the manager first")
        return self._observer

    @property
    def context(self) -> RunContext:
        """The controller's run context."""
        if self._context is None:
            raise RuntimeError("open() the manager first")
        return self._context

    @property
    def attempt_dir(self) -> Path:
        """The attempt directory."""
        if self._paths is None:
            raise RuntimeError("open() the manager first")
        return self._paths.attempt_dir

    @property
    def attempt_token(self) -> str:
        """The token in the attempt's marker file, for workers to check against."""
        if self._paths is None:
            raise RuntimeError("open() the manager first")
        return self._paths.token

    @property
    def launch_hook(self) -> _ManagerLaunchHook:
        """The hook launchers call for each worker."""
        return _ManagerLaunchHook(self)

    @property
    def plugin_states(self) -> list[dict[str, str]]:
        """Every plugin's state, for the manifest and the health record."""
        return [handle.describe() for handle in self._handles]

    def _warn_once(self, key: tuple[str, ...], message: str, *args: Any) -> None:
        if key not in self._warned:
            self._warned.add(key)
            logger.warning(message, *args)

    # -- manifest helpers -----------------------------------------------

    def _manifest_set(self, section: str, key: str, value: Any) -> None:
        if self._manifest is not None:
            self._manifest.set_in(section, key, value)

    def _write_manifest(self) -> None:
        if self._manifest is None:
            return
        self._manifest.update(plugins=self.plugin_states)
        try:
            self._manifest.write()
        except OSError as exc:
            logger.warning("Insight couldn't write the manifest: %s", exc)

    def add_source(self, source_id: str, info: Mapping[str, Any]) -> None:
        """Describe a source in the manifest: role, rank, host, PID, GPUs."""
        if self._manifest is not None:
            self._manifest.add_source(source_id, info)
            self._write_manifest()

    def update_manifest(self, **sections: Any) -> None:
        """Set top-level manifest sections and rewrite it."""
        if self._manifest is not None:
            self._manifest.update(**sections)
            self._write_manifest()

    def hash_datasets_in_background(self, datasets: Mapping[str, str]) -> None:
        """Compute content hashes of local datasets on a daemon thread.

        Args:
            datasets: Dataset location by manifest name, such as
                ``{"train": "/data/dapo.parquet"}``.
        """

        def work() -> None:
            for name, location in datasets.items():
                try:
                    digest = dataset_hash(location)
                except OSError as exc:
                    digest = None
                    logger.warning(
                        "Insight couldn't hash dataset %s: %s", location, exc
                    )
                self._manifest_set("dataset_hashes", name, digest)
            self._write_manifest()

        thread = threading.Thread(target=work, name="insight-dataset-hash", daemon=True)
        thread.start()
        self._background.append(thread)

    # -- health and periodic work ---------------------------------------

    def add_periodic(
        self, name: str, interval_s: float, func: Callable[[], None]
    ) -> None:
        """Run ``func`` from the housekeeping thread every ``interval_s``."""
        with self._lock:
            self._periodic.append((name, interval_s, func, [0.0]))

    def add_health_section(self, name: str, func: Callable[[], Any]) -> None:
        """Add a section to every health record, computed by ``func``."""
        with self._lock:
            self._extra_health[name] = func

    def _health_extra(self) -> dict[str, Any]:
        extra: dict[str, Any] = {}
        with self._lock:
            sections = dict(self._extra_health)
        for name, func in sections.items():
            try:
                extra[name] = func()
            except Exception as exc:  # noqa: BLE001
                extra[name] = {"error": f"{type(exc).__name__}: {exc}"}
        for section, handles in (
            ("collectors", self._collectors),
            ("profilers", self._profilers),
        ):
            reports = {}
            for handle in handles:
                health = getattr(handle.plugin, "health", None)
                if handle.state in (STATE_RUNNING, STATE_STOPPED) and callable(health):
                    try:
                        reports[handle.name] = health()
                    except Exception as exc:  # noqa: BLE001
                        reports[handle.name] = {"error": str(exc)}
            if reports:
                extra[section] = reports
        return extra

    def _write_health(self) -> None:
        if self._paths is None or self._observer is None:
            return
        record = health_record(
            state=self._state,
            events_emitted=self._observer.emitted_events,
            invalid_events=self._observer.invalid_events,
            last_event=self._observer.last_event,
            stage=self._observer.stage_in_progress,
            sinks=self._bus.snapshot(),
            plugins=self.plugin_states,
            extra=self._health_extra(),
        )
        try:
            write_health(self._paths.attempt_dir, record)
        except OSError as exc:
            logger.warning("Insight couldn't write the health record: %s", exc)

    def _housekeeping_loop(self) -> None:
        last_health = time.monotonic()
        while not self._stop.wait(min(1.0, self._health_interval_s)):
            now = time.monotonic()
            with self._lock:
                periodic = list(self._periodic)
            for name, interval_s, func, last in periodic:
                if now - last[0] >= interval_s:
                    last[0] = now
                    try:
                        func()
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Insight periodic task %s failed: %s", name, exc)
            if now - last_health >= self._health_interval_s:
                last_health = now
                self._write_health()

    # -- clocks ---------------------------------------------------------

    def add_clock_probe(self, host: str, probe: Callable[[], int]) -> None:
        """Calibrate a remote host's wall clock now and then periodically.

        ``probe`` returns the remote host's wall time in nanoseconds. Probes
        run on their own thread, so a slow one never delays the health record.
        A host added while that thread runs is calibrated straight away.
        """
        with self._lock:
            self._clock_probes[host] = probe
            self._clock_pending.add(host)
            start = self._clock_thread is None
            if start:
                self._clock_thread = threading.Thread(
                    target=self._clock_loop, name="insight-clock", daemon=True
                )
        self._clock_wake.set()
        if start:
            assert self._clock_thread is not None
            self._clock_thread.start()

    def _calibrate_all(self) -> None:
        with self._lock:
            hosts = list(self._clock_probes)
        self._calibrate(hosts)

    def _calibrate(self, hosts: list[str]) -> None:
        with self._lock:
            probes = {host: self._clock_probes[host] for host in hosts}
        for host, probe in probes.items():
            try:
                estimate = calibrate(probe)
            except Exception as exc:  # noqa: BLE001
                # A busy worker can miss every recalibration; say so once.
                failures = self._clock_failures.get(host, 0) + 1
                self._clock_failures[host] = failures
                self._manifest_set("clock_probe_failures", host, failures)
                log = logger.warning if failures == 1 else logger.debug
                log("Insight clock probe of %s failed: %s", host, exc)
                continue
            record = dataclasses.asdict(estimate)
            self.observer.emit(KIND_CLOCK, host=host, **record)
            self._manifest_set("clocks", host, record)
        if probes:
            self._write_manifest()

    def _clock_loop(self) -> None:
        next_round = time.monotonic()
        while not self._stop.is_set():
            self._clock_wake.clear()
            with self._lock:
                hosts = sorted(self._clock_pending)
                self._clock_pending.clear()
                if time.monotonic() >= next_round:
                    hosts = sorted(self._clock_probes)
                    next_round = time.monotonic() + CALIBRATION_INTERVAL_S
            self._calibrate(hosts)
            self._clock_wake.wait(max(0.0, next_round - time.monotonic()))

    # -- collectors -----------------------------------------------------

    def start_collectors(self, named_services: Mapping[str, Any]) -> None:
        """Create and start every enabled collector.

        Args:
            named_services: Process-local services for ``RuntimeServices``.
        """
        services = RuntimeServices(observer=self.observer, named=dict(named_services))
        for name, options in self._settings.collectors.items():
            handle = PluginHandle(CATEGORY_COLLECTOR, name, None)
            self._handles.append(handle)
            self._collectors.append(handle)
            try:
                collector = self._registry.create(CATEGORY_COLLECTOR, name, options)
                handle.plugin = collector
                collector.start(self.context, services)
                handle.set_state(STATE_RUNNING)
            except Exception as exc:  # noqa: BLE001 -- isolate the collector
                handle.set_state(STATE_FAILED, f"{type(exc).__name__}: {exc}")
                logger.warning("Insight collector %s not started: %s", name, exc)
        self._write_manifest()

    def collector(self, name: str) -> Any | None:
        """A running collector by name, for the integration layer."""
        for handle in self._collectors:
            if handle.name == name and handle.state == STATE_RUNNING:
                return handle.plugin
        return None

    def stop_collectors(self) -> None:
        """Stop the collectors, each within a bounded time."""
        for handle in self._collectors:
            if handle.state != STATE_RUNNING:
                continue
            outcome = call_with_deadline(
                handle.plugin.stop, COLLECTOR_STOP_TIMEOUT_S, f"collector-{handle.name}"
            )
            if outcome.abandoned:
                handle.set_state(STATE_ABANDONED, "still stopping at the deadline")
            elif isinstance(outcome.error, StillRunning):
                handle.set_state(STATE_ABANDONED, str(outcome.error))
            elif outcome.error is not None:
                handle.set_state(STATE_FAILED, f"stop raised {outcome.error!r}")
            else:
                handle.set_state(STATE_STOPPED)

    # -- launch hook ----------------------------------------------------

    def prepare_worker(self, spec: WorkerSpec) -> LaunchPatch:
        """Compose the running profilers' launch settings for one worker.

        A profiler whose patch would change a variable the launcher already
        sets to a different value is skipped for that worker, and the
        conflict is recorded.
        """
        active = [h for h in self._profilers if h.state == STATE_RUNNING]
        if not active or self._closed:
            return EMPTY_PATCH
        launch_id = f"a{self.context.attempt_id}l{next(self._launch_counter)}"
        spec = dataclasses.replace(spec, launch_id=launch_id)
        env: dict[str, str] = {}
        prepend: dict[str, str] = {}
        graceful_exit_s = 0.0
        applied: list[str] = []
        conflicts: list[dict[str, str]] = []
        for handle in active:
            try:
                patch = handle.plugin.prepare_worker(spec)
            except Exception as exc:  # noqa: BLE001
                conflicts.append({"plugin": handle.name, "error": str(exc)})
                self._warn_once(
                    (handle.name, "error"),
                    "Insight: %s failed to prepare %s rank %d: %s",
                    handle.name,
                    spec.role,
                    spec.rank,
                    exc,
                )
                continue
            if patch is None or patch.empty:
                continue
            clash = sorted(
                key
                for key, value in patch.env.items()
                if (key in spec.env and spec.env[key] != value)
                or (key in env and env[key] != value)
            )
            if clash:
                variables = ",".join(clash)
                conflicts.append({"plugin": handle.name, "variables": variables})
                self._warn_once(
                    (handle.name, variables),
                    "Insight: %s isn't applied where the launcher already sets %s, "
                    "first at %s rank %d; the manifest's launches list every case",
                    handle.name,
                    variables,
                    spec.role,
                    spec.rank,
                )
                continue
            env.update(patch.env)
            for key, value in patch.env_prepend.items():
                prepend[key] = f"{prepend[key]}:{value}" if key in prepend else value
            graceful_exit_s = max(graceful_exit_s, patch.graceful_exit_s)
            applied.append(handle.name)
        self._manifest_set(
            "launches",
            launch_id,
            {
                "role": spec.role,
                "rank": spec.rank,
                "engine": spec.engine,
                "plugins": applied,
                "conflicts": conflicts,
            },
        )
        self._write_manifest()
        if not applied:
            return EMPTY_PATCH
        return LaunchPatch(
            launch_id=launch_id,
            env=env,
            env_prepend=prepend,
            graceful_exit_s=graceful_exit_s,
        )

    # -- closing --------------------------------------------------------

    def close(self, state: str) -> None:
        """End the attempt: stop collectors, drain sinks, finish the manifest.

        Idempotent. Bounded by ``shutdown_timeout_s`` for the sinks.

        Args:
            state: ``complete``, ``failed`` or ``interrupted``.
        """
        if self._closed or self._paths is None:
            return
        if state not in RUN_STATES:
            raise ValueError(f"state must be one of {RUN_STATES}")
        self._closed = True
        self.stop_collectors()
        self._collect_artifacts()
        observer = self.observer
        observer.emit(KIND_RUN, NAME_ENDED, state=state)
        observer.close()
        self._stop.set()
        self._clock_wake.set()
        if self._housekeeping is not None:
            self._housekeeping.join(timeout=2.0)
        finished = self._bus.close(self._settings.shutdown_timeout_s)
        channels = self._bus.snapshot()
        for handle in self._handles:
            if handle.category == CATEGORY_SINK and handle.state == STATE_RUNNING:
                channel = channels.get(handle.name, {})
                if not finished.get(handle.name, True):
                    handle.set_state(STATE_ABANDONED)
                elif channel.get("state") == STATE_FAILED:
                    handle.set_state(STATE_FAILED, channel.get("reason", ""))
                else:
                    handle.set_state(STATE_STOPPED)
        self._state = state
        if self._manifest is not None:
            self._manifest.update(
                state=state,
                ended_wall_ns=time.time_ns(),
                sinks=self._bus.snapshot(),
                events_emitted=observer.emitted_events,
                invalid_events=observer.invalid_events,
            )
            for thread in self._background:
                if thread.is_alive():
                    self._manifest_set("dataset_hashes", "_incomplete", True)
        self._write_manifest()
        self._write_health()
        try:
            close_attempt(self._paths, state)
        except OSError as exc:
            logger.warning("Insight couldn't update run.json: %s", exc)

    def _collect_artifacts(self) -> None:
        if self._manifest is None or self._paths is None:
            return
        for handle in self._profilers:
            if handle.plugin is None or handle.state not in (
                STATE_RUNNING,
                STATE_STOPPED,
            ):
                continue
            try:
                artifacts = list(handle.plugin.artifacts())
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Insight profiler %s artifacts failed: %s", handle.name, exc
                )
                continue
            for artifact in artifacts:
                record = artifact.to_dict()
                path = Path(artifact.path)
                full = path if path.is_absolute() else self._paths.attempt_dir / path
                if artifact.gathered and full.is_file():
                    try:
                        record["size_bytes"] = full.stat().st_size
                        record["sha256"] = sha256_file(full)
                    except OSError as exc:
                        record["error"] = str(exc)
                self._manifest.add_artifact(record)
            subdir = getattr(handle.plugin, "artifact_dir", None)
            if subdir:
                snapshot = self._manifest.snapshot()
                for artifact in not_gathered(snapshot, handle.name, subdir):
                    self._manifest.add_artifact(artifact.to_dict())
                missing = launches_without_artifacts(snapshot, handle.name, artifacts)
                if missing:
                    self._manifest_set("missing_artifacts", handle.name, missing)
                    logger.warning(
                        "Insight: %s found nothing from launches %s it was applied "
                        "to; they may not have loaded it, or died before writing",
                        handle.name,
                        missing,
                    )
