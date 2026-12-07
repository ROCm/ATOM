# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Existing stage timers, exclusive drain time, and untracked residuals."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from typing import Any

from atomrl.insight.api.analysis import AnalysisResult, DataRequirements
from atomrl.insight.api.dataset import RunDataset
from atomrl.insight.api.stages import TIMING_TO_STAGE
from atomrl.insight.core.analysis_utils import (
    indexed,
    metric,
    number,
    options_checked,
    percentile,
    result,
)
from atomrl.insight.core.intervals import duration, intersection


class StageTiming:
    """Attribute controller wall time without adding nested pause spans twice."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        options_checked(options, set())

    def requirements(self) -> DataRequirements:
        """Full stage attribution needs step timers and stage spans."""
        return DataRequirements(event_kinds=("step", "span"))

    def analyze(
        self, dataset: RunDataset, upstream: Mapping[str, AnalysisResult]
    ) -> AnalysisResult:
        """Produce per-step and window totals with explicit unexplained time."""
        data = indexed(dataset)
        steps = data.selected("step")
        totals = []
        rows = []
        spans: dict[str, list[tuple[int, int]]] = defaultdict(list)
        boundaries = (data.window.start_ns, data.window.end_ns)
        blocked = 0.0
        for event in data.events("span"):
            if event.clock != "wall" or event.start_ns is None or event.end_ns is None:
                continue
            clips = intersection([(event.start_ns, event.end_ns)], [boundaries])
            if not clips:
                continue
            if event.name.startswith("rl.stage.") or event.name == "rl.sync.drain":
                spans[
                    event.name.removeprefix("rl.stage.").removeprefix("rl.sync.")
                ].extend(clips)
            if event.name == "rl.stage.validation" and number(
                event.attrs.get("blocked_s")
            ):
                blocked += event.attrs["blocked_s"]
        for event in steps:
            values = event.attrs.get("metrics", {})
            value = values.get("timing_s/step")
            if number(value) and value >= 0:
                totals.append(value)
                rows.append(
                    {
                        "step": event.step,
                        "duration_s": value,
                        "stages_s": {
                            key.removeprefix("timing_s/"): val
                            for key, val in values.items()
                            if key.removeprefix("timing_s/") in TIMING_TO_STAGE
                            and key.startswith("timing_s/")
                            and number(val)
                        },
                    }
                )
        n = len(totals)
        stage_seconds = {
            name: duration(intervals) / 1e9 for name, intervals in spans.items()
        }
        if "drain" in stage_seconds:
            stage_seconds["sync_drain"] = stage_seconds.pop("drain")
        if blocked:
            stage_seconds["blocked_validation"] = blocked
        summed = sum(totals)
        residual = summed - sum(stage_seconds.values())
        issues = None
        if n != len(steps) or data.diagnostics:
            issues = "incomplete_timing_inputs"
        if residual < -1e-6:
            issues = "overlapping_or_inconsistent_stage_times"
        coverage = {"fraction": n / len(steps) if steps else 0, "basis": "step_timers"}
        metrics = {
            "rl.step.duration": metric(
                summed / n if n else None, "s", "mean", n, issues, coverage
            ),
            "rl.step.duration_p95": metric(
                percentile(totals, 0.95), "s", "nearest_rank_p95", n, issues, coverage
            ),
            "rl.step.untracked": metric(
                residual / n if n else None, "s", "mean", n, issues, coverage
            ),
        }
        for name, seconds in sorted(stage_seconds.items()):
            metrics[f"rl.stage.{name}.duration"] = metric(
                seconds / n if n else None, "s", "mean", n, issues, coverage
            )
        wait = stage_seconds.get("wait_rollout", 0) + stage_seconds.get("sync_drain", 0)
        metrics["rl.trainer.wait_share"] = metric(
            wait / summed if summed else None,
            "ratio",
            "ratio_of_sums",
            n,
            issues,
            coverage,
        )
        return result(
            "stage_timing",
            metrics,
            tables={"step_timing": rows},
            details={
                "stage_totals_s": stage_seconds,
                "step_total_s": summed,
                "untracked_s": residual,
                "step_count": n,
                "wall_time_s": data.window.wall_time_s,
            },
        )
