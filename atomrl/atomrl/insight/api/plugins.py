# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The plugin interfaces. They're small and separate, because a sink, a
profiler and an analyzer have different lifecycles."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

from atomrl.insight.api.artifacts import TraceArtifact
from atomrl.insight.api.capabilities import ProfilerCapabilities
from atomrl.insight.api.context import RunContext
from atomrl.insight.api.dataset import Annotation, KernelInterval
from atomrl.insight.api.events import InsightEvent
from atomrl.insight.api.launch import LaunchPatch, WorkerSpec
from atomrl.insight.api.services import RuntimeServices

# The plugin interfaces' own version, separate from the event schema's.
PLUGIN_API_VERSION = 1

CATEGORY_SINK = "sink"
CATEGORY_COLLECTOR = "collector"
CATEGORY_PROFILER = "profiler"
CATEGORY_READER = "reader"
CATEGORY_ANALYZER = "analyzer"
CATEGORY_REPORTER = "reporter"
CATEGORIES = (
    CATEGORY_SINK,
    CATEGORY_COLLECTOR,
    CATEGORY_PROFILER,
    CATEGORY_READER,
    CATEGORY_ANALYZER,
    CATEGORY_REPORTER,
)


@runtime_checkable
class EventSink(Protocol):
    """Persists or exports canonical events. Runs on its own delivery thread."""

    def open(self, context: RunContext) -> None:
        """Prepare to write."""

    def write_batch(self, events: Sequence[InsightEvent]) -> None:
        """Write events, in order."""

    def flush(self) -> None:
        """Make what was written durable enough to survive the process."""

    def close(self) -> None:
        """Flush and release resources."""


class StillRunning(RuntimeError):
    """Raised by a plugin's ``stop`` when its own thread is still running.

    The manager then records the plugin as abandoned, not stopped.
    """


@runtime_checkable
class Collector(Protocol):
    """Fetches statistics from a component and publishes them as events.

    A collector may also define ``health() -> dict``; the manager adds its
    result to every health record.
    """

    def start(self, context: RunContext, services: RuntimeServices) -> None:
        """Start collecting, on the collector's own thread."""

    def stop(self) -> None:
        """Stop collecting, within a bounded time.

        Raises ``StillRunning`` if the collector's thread outlives that time.
        """


@dataclass(frozen=True)
class PreflightResult:
    """The outcome of a profiler's preflight."""

    ok: bool
    reason: str = ""
    details: dict[str, str] = field(default_factory=dict)


@runtime_checkable
class Profiler(Protocol):
    """Arranges kernel or execution capture and describes its artifacts.

    Two optional members: ``health() -> dict``, added to every health record,
    and ``artifact_dir``, the attempt subdirectory the profiler writes. With
    ``artifact_dir`` set, launches on hosts that can't see the attempt
    directory are listed at close as artifacts that weren't gathered.
    """

    def capabilities(self) -> ProfilerCapabilities:
        """Return the capabilities of the configured mode."""

    def preflight(self, context: RunContext) -> PreflightResult:
        """Check, before any worker launches, that capture is safe here."""

    def prepare_worker(self, spec: WorkerSpec) -> LaunchPatch | None:
        """Return this worker's launch settings, or ``None`` to skip it."""

    def artifacts(self) -> Sequence[TraceArtifact]:
        """Describe the artifacts the profiler produced."""


@dataclass(frozen=True)
class CaptureRequest:
    """A capture window, for profilers that support them."""

    start_step: int
    end_step: int
    reason: str = ""


@runtime_checkable
class RuntimeCapture(Protocol):
    """Implemented only by profilers that support capture windows."""

    def start_capture(self, request: CaptureRequest) -> None:
        """Begin capturing."""

    def stop_capture(self) -> None:
        """End capturing."""


@runtime_checkable
class EventReader(Protocol):
    """Turns stored events into canonical records."""

    def read(self, attempt_dir: Path) -> Iterator[InsightEvent]:
        """Yield the attempt's events."""


@runtime_checkable
class TraceReader(Protocol):
    """Turns profiler artifacts into canonical records."""

    def read(self, artifact: TraceArtifact) -> Iterator[KernelInterval | Annotation]:
        """Yield the artifact's kernel intervals and annotations."""
