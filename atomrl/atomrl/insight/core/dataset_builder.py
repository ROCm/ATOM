# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Build an attempt dataset without importing training or plugin modules."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from atomrl.insight.api.artifacts import TraceArtifact
from atomrl.insight.api.dataset import Annotation, KernelInterval
from atomrl.insight.api.events import InsightEvent
from atomrl.insight.core.alignment import ClockAlignment
from atomrl.insight.core.correlation import correlate
from atomrl.insight.core.numeric import number
from atomrl.insight.core.registry import PluginRegistry


@dataclass(frozen=True)
class Window:
    """Controller wall-clock window, inclusive step selection and half-open time."""

    start_ns: int
    end_ns: int
    start_step: int | None = None
    end_step: int | None = None

    @property
    def wall_time_s(self) -> float:
        """The elapsed wall time, not summed per-rank execution time."""
        return max(0, self.end_ns - self.start_ns) / 1e9

    def contains(self, event: InsightEvent) -> bool:
        """Whether an instantaneous event falls in this time window."""
        return self.start_ns <= event.wall_time_ns < self.end_ns

    def to_dict(self) -> dict[str, Any]:
        """Stable window metadata for all reporters."""
        return {
            "start_step": self.start_step,
            "end_step": self.end_step,
            "end_inclusive": True,
            "start_ns": self.start_ns,
            "end_ns": self.end_ns,
            "wall_time_s": self.wall_time_s,
        }


class IndexedDataset:
    """RunDataset implementation with shared indexes; no new protocol requirements."""

    def __init__(
        self,
        attempt_dir: Path,
        manifest: Mapping[str, Any],
        health: Mapping[str, Any],
        events: Sequence[InsightEvent],
        steps: tuple[int, int] | None = None,
    ) -> None:
        self.attempt_dir = str(attempt_dir)
        self.manifest, self.health = manifest, health
        self.raw_records = tuple(
            sorted(events, key=lambda e: (e.source_id, e.sequence_id))
        )
        self.alignment = ClockAlignment(manifest, self.raw_records)
        # An engine snapshot's read time is the rollout server's clock.
        replica_sources = {
            info.get("replica"): name
            for name, info in (manifest.get("sources") or {}).items()
            if isinstance(info, Mapping)
            and info.get("role") == "rollout"
            and type(info.get("replica")) is int
        }
        normalized, alignment_issues = [], []
        self.unaligned_events = []
        for event in self.raw_records:
            wall = self.alignment.convert(event.source_id, event.wall_time_ns, "wall")
            start = (
                self.alignment.convert(event.source_id, event.start_ns, event.clock)
                if event.start_ns is not None
                else None
            )
            end = (
                self.alignment.convert(event.source_id, event.end_ns, event.clock)
                if event.end_ns is not None
                else None
            )
            if (
                wall is None
                or event.start_ns is not None
                and (start is None or end is None)
            ):
                self.unaligned_events.append(event)
                continue
            attrs = dict(event.attrs)
            for key in ("submitted_wall_ns", "finished_wall_ns"):
                if type(attrs.get(key)) is int:
                    converted = self.alignment.convert(
                        event.source_id, attrs[key], "wall"
                    )
                    attrs[key] = converted[0] if converted else None
            if event.kind == "engine" and type(attrs.get("read_wall_ns")) is int:
                server = replica_sources.get(attrs.get("replica"))
                converted = (
                    self.alignment.convert(server, attrs["read_wall_ns"], "wall")
                    if server
                    else None
                )
                # Unaligned: fall back to when the controller recorded it.
                attrs["read_wall_ns"] = converted[0] if converted else None
            normalized.append(
                replace(
                    event,
                    wall_time_ns=wall[0],
                    start_ns=start[0] if start else None,
                    end_ns=end[0] if end else None,
                    clock="wall" if start else event.clock,
                    attrs=attrs,
                )
            )
            if wall[1] or wall[2]:
                alignment_issues.append(
                    {
                        "source_id": event.source_id,
                        "reason": "clock_uncertainty",
                        "uncertainty_ns": wall[1],
                        "extrapolated": wall[2],
                    }
                )
        self.records = tuple(normalized)
        self._events: dict[str, list[InsightEvent]] = defaultdict(list)
        for event in self.records:
            self._events[event.kind].append(event)
        self.correlation = correlate(self.records)
        self.diagnostics: list[dict[str, Any]] = list(self.correlation.diagnostics)
        for host in self.alignment.nonmonotonic_hosts:
            self.diagnostics.append(
                {"reason": "nonmonotonic_clock_calibration", "host": host}
            )
        if self.unaligned_events:
            self.diagnostics.append(
                {
                    "reason": "unaligned_events",
                    "count": len(self.unaligned_events),
                    "sources": sorted({e.source_id for e in self.unaligned_events}),
                }
            )
        for source in sorted({item["source_id"] for item in alignment_issues}):
            items = [item for item in alignment_issues if item["source_id"] == source]
            self.diagnostics.append(
                {
                    "source_id": source,
                    "reason": "clock_uncertainty",
                    "max_uncertainty_ns": max(item["uncertainty_ns"] for item in items),
                    "extrapolated_records": sum(item["extrapolated"] for item in items),
                }
            )
        self._kernels: list[KernelInterval] = []
        self._annotations: list[Annotation] = []
        self.window = self._window(steps)

    def events(self, kind: str) -> Sequence[InsightEvent]:
        """All records of a kind, including context outside the selected window."""
        return tuple(self._events.get(kind, ()))

    def selected(self, kind: str) -> list[InsightEvent]:
        """Records by event time, with step events selected by their native index."""
        return [
            event
            for event in self.events(kind)
            if (
                self.window.start_step <= event.step <= self.window.end_step
                if kind == "step"
                and self.window.start_step is not None
                and event.step is not None
                else self.window.contains(event)
            )
        ]

    def kernel_intervals(self) -> Sequence[KernelInterval]:
        """Canonical trace records, retaining their original clocks."""
        return self._kernels

    def annotations(self) -> Sequence[Annotation]:
        """Canonical profiler stage annotations."""
        return self._annotations

    def _window(self, steps: tuple[int, int] | None) -> Window:
        if not self.records:
            return Window(0, 0, *(steps or (None, None)))
        if steps is None:
            # The whole attempt; still say which steps it holds.
            seen = [e.step for e in self._events.get("step", ()) if e.step is not None]
            return Window(
                min(
                    (
                        e.start_ns
                        if e.clock == "wall" and e.start_ns is not None
                        else e.wall_time_ns
                    )
                    for e in self.records
                ),
                max(e.wall_time_ns for e in self.records) + 1,
                min(seen) if seen else None,
                max(seen) if seen else None,
            )
        if steps[0] < 0 or steps[1] < steps[0]:
            raise ValueError("steps must be nonnegative and ordered")
        selected = [
            e
            for e in self.records
            if e.step is not None and steps[0] <= e.step <= steps[1]
        ]
        if not selected:
            raise ValueError("no events in selected steps")
        starts = [
            e.start_ns for e in selected if e.clock == "wall" and e.start_ns is not None
        ]
        for event in selected:
            value = (
                event.attrs.get("metrics", {}).get("timing_s/step")
                if event.kind == "step"
                else None
            )
            if number(value) and value >= 0:
                starts.append(event.wall_time_ns - round(value * 1e9))
        return Window(
            min(starts + [e.wall_time_ns for e in selected]),
            max(e.wall_time_ns for e in selected) + 1,
            *steps,
        )


def resolve_attempt(path: Path, attempt: int | None = None) -> Path:
    """Accept a run root or an attempt directory; default to latest numeric attempt."""
    path = path.resolve()
    if (path / "attempts").is_dir():
        candidates = [
            p for p in (path / "attempts").iterdir() if p.is_dir() and p.name.isdigit()
        ]
        if attempt is not None:
            path = path / "attempts" / str(attempt)
        elif candidates:
            path = max(candidates, key=lambda p: int(p.name))
        else:
            raise ValueError("run has no attempts")
    elif attempt is not None and path.name != str(attempt):
        raise ValueError("attempt argument conflicts with directory")
    if not path.is_dir():
        raise ValueError(f"attempt directory does not exist: {path}")
    return path


def read_object(path: Path) -> dict[str, Any]:
    """Read a JSON object; missing/partial snapshots are explicitly handled by caller."""
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object in {path}")
    return value


def build_dataset(
    path: Path,
    registry: PluginRegistry,
    *,
    attempt: int | None = None,
    steps: tuple[int, int] | None = None,
    traces: bool = True,
) -> IndexedDataset:
    """Read inputs through registered readers and associate every artifact once."""
    directory = resolve_attempt(path, attempt)
    diagnostics = []
    snapshots = {}
    for name in ("manifest", "health"):
        try:
            snapshots[name] = read_object(directory / f"{name}.json")
        except (OSError, ValueError, TypeError) as exc:
            snapshots[name] = {}
            diagnostics.append({"reason": f"{name}_unavailable", "detail": str(exc)})
    reader = registry.create("reader", "jsonl", {})
    records = list(reader.read(directory))
    manifest = snapshots["manifest"]
    for event in records:
        if ("run_id" in manifest and manifest["run_id"] != event.run_id) or (
            "attempt_id" in manifest and manifest["attempt_id"] != event.attempt_id
        ):
            raise ValueError("manifest and event identities disagree")
    dataset = IndexedDataset(directory, manifest, snapshots["health"], records, steps)
    if snapshots["health"].get("invalid_events", 0):
        dataset.diagnostics.append(
            {
                "reason": "producer_invalid_events",
                "count": snapshots["health"]["invalid_events"],
            }
        )
    for name, sink in snapshots["health"].get("sinks", {}).items():
        if any(sink.get("dropped", {}).values()) or any(
            sink.get("dropped_by_kind", {}).values()
        ):
            dataset.diagnostics.append(
                {
                    "reason": "sink_record_loss",
                    "sink": name,
                    "dropped_by_kind": sink.get("dropped_by_kind", {}),
                }
            )
    if not records:
        dataset.diagnostics.append({"reason": "no_events"})
    dataset.diagnostics.extend(
        diagnostics
        + list(getattr(reader, "diagnostics", [{"reason": "reader_coverage_unknown"}]))
    )
    artifacts = manifest.get("artifacts", [])
    if traces:
        trace_reader = registry.create(
            "reader",
            "rtl",
            {
                "attempt_dir": str(directory),
                "artifacts": artifacts,
                "sources": manifest.get("sources", {}),
            },
        )
        for raw in artifacts:
            if raw.get("producer") != "rtl" or raw.get("metadata", {}).get(
                "sidecar_of"
            ):
                continue
            try:
                artifact = TraceArtifact(
                    **{
                        k: v
                        for k, v in raw.items()
                        if k in TraceArtifact.__dataclass_fields__
                    }
                )
            except TypeError as exc:
                dataset.diagnostics.append(
                    {"reason": "invalid_artifact", "detail": str(exc)}
                )
                continue
            for record in trace_reader.read(artifact):
                if isinstance(record, KernelInterval):
                    dataset._kernels.append(record)
                else:
                    dataset._annotations.append(record)
        dataset.diagnostics.extend(trace_reader.diagnostics)
    return dataset
