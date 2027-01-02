# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Canonical sync phases retain their backend-specific overlap semantics."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from atomrl.insight.api.analysis import AnalysisResult, DataRequirements
from atomrl.insight.api.dataset import RunDataset
from atomrl.insight.core.analysis_utils import (
    indexed,
    is_terminal,
    metric,
    number,
    options_checked,
    percentile,
    result,
)
from atomrl.insight.core.semconv import PHASES, map_weight_sync


class WeightSync:
    """Describe successful, failed and unfinished sync attempts independently."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        options_checked(options, set())

    def requirements(self) -> DataRequirements:
        """Require explicit sync events instead of interpreting step presence."""
        return DataRequirements(event_kinds=("weight_sync",))

    def analyze(
        self, dataset: RunDataset, upstream: Mapping[str, AnalysisResult]
    ) -> AnalysisResult:
        """Use measured total duration; phase sums are not a critical path."""
        data = indexed(dataset)
        rows = []
        for event in data.selected("weight_sync"):
            if event.name != "completed":
                continue
            mapped = map_weight_sync(event.attrs.get("metrics", {}))
            rows.append(
                {
                    "sync_id": event.attrs.get("sync_id"),
                    "retry": event.attrs.get("sync_retry"),
                    "version": event.attrs.get("activated_version"),
                    "duration_s": event.attrs.get("duration_s"),
                    "wall_time_ns": event.wall_time_ns,
                    **mapped,
                }
            )
        # Every attempt, by (sync_id, sync_retry) and its last event: a sync
        # that started and never completed (a killed run) counts as unfinished.
        # P1 records no ``failed`` event, so a sync that raised is unfinished
        # too; ``failed`` stays 0 until a recorder emits one.
        attempts: dict[tuple, list] = {}
        for event in sorted(data.selected("weight_sync"), key=lambda e: e.wall_time_ns):
            key = (event.attrs.get("sync_id"), event.attrs.get("sync_retry"))
            attempts.setdefault(key, []).append(event.name)
        outcomes = {
            "completed": 0,
            "failed": 0,
            "unfinished": 0,
        }
        attempt_rows = []
        for (sync_id, retry), names in attempts.items():
            last = names[-1]
            outcome = (
                "completed"
                if "completed" in names
                else "unfinished" if last == "started" else "failed"
            )
            outcomes[outcome] += 1
            attempt_rows.append(
                {"sync_id": sync_id, "retry": retry, "outcome": outcome, "last": last}
            )
        terminal_run = is_terminal(dataset.health)
        values = [r["duration_s"] for r in rows if number(r["duration_s"])]
        metrics = {
            "rl.sync.attempts": metric(len(attempts), "syncs", "count", len(attempts)),
            "rl.sync.failed": metric(
                outcomes["failed"], "syncs", "count", len(attempts)
            ),
            "rl.sync.unfinished": metric(
                outcomes["unfinished"],
                "syncs",
                "count",
                len(attempts),
                # In a live run the last sync may simply be in progress.
                None if terminal_run else "attempt_not_terminal",
            ),
            "rl.sync.duration": metric(
                sum(values) / len(values) if values else None, "s", "mean", len(values)
            ),
            "rl.sync.duration_p95": metric(
                percentile(values, 0.95), "s", "nearest_rank_p95", len(values)
            ),
        }
        for phase in PHASES:
            values = [
                r["phases"][phase] for r in rows if number(r["phases"].get(phase))
            ]
            metrics[f"rl.sync.{phase}.duration"] = metric(
                sum(values) / len(values) if values else None,
                "s",
                "mean",
                len(values),
                (
                    "partial_phase_coverage"
                    if values and len(values) < len(rows)
                    else None
                ),
                {
                    "fraction": len(values) / len(rows) if rows else 0,
                    "denominator": len(rows),
                    "basis": "completed_syncs",
                },
            )
        return result(
            "weight_sync",
            metrics,
            tables={"weight_sync": rows, "weight_sync_attempts": attempt_rows},
            details={
                "outcomes": outcomes,
                "phase_overlap": "backend timers may overlap; do not sum as elapsed time",
                "terminal_names": [
                    e.name for e in data.selected("weight_sync") if e.name != "started"
                ],
            },
        )
