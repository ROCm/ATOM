# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Explicit window and budget alignment before the single-run DAG executes."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

from atomrl.insight.api.analysis import AnalysisResult, CompareOptions
from atomrl.insight.api.dataset import RunDataset
from atomrl.insight.api.events import KIND_STEP, InsightEvent
from atomrl.insight.core.analysis_runner import run_analysis
from atomrl.insight.core.analysis_utils import gpu_count, indexed, number
from atomrl.insight.core.dataset_builder import IndexedDataset, Window
from atomrl.insight.core.registry import PluginRegistry


def _trained_ns(data: IndexedDataset, batch: InsightEvent, limit_ns: int) -> int:
    """When the step that consumed ``batch`` had finished, at most ``limit_ns``.

    A batch is recorded at admission, before its log-probabilities, update and
    weight sync. A batch whose step never finished is charged up to the limit.
    """
    finished = [
        event.wall_time_ns + 1
        for event in data.events(KIND_STEP)
        if event.step is not None
        and event.step == batch.step
        and event.wall_time_ns >= batch.wall_time_ns
    ]
    return min([limit_ns, *finished])


def compare_runs(
    datasets: Sequence[RunDataset],
    registry: PluginRegistry,
    options: CompareOptions,
    analyzer_options: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[list[RunDataset], AnalysisResult]:
    """Align only on explicit request and compute each run's accounting once."""
    if len(datasets) < 2:
        raise ValueError("comparison requires at least two runs")
    if options.mode not in ("steps", "wall", "gpu_hours", "tokens", "quality"):
        raise ValueError("unsupported comparison mode")
    if options.mode == "quality" and (options.metric is None or options.target is None):
        raise ValueError("quality comparison requires metric and target")
    if options.budget is not None and (
        not number(options.budget) or options.budget <= 0 or options.mode == "quality"
    ):
        raise ValueError("budget must be positive and cannot be used with quality")
    selected = [copy.copy(indexed(data)) for data in datasets]
    if options.common_steps:
        common = set.intersection(
            *[
                {e.step for e in data.selected("step") if e.step is not None}
                for data in selected
            ]
        )
        if not common:
            raise ValueError("runs have no common steps")
        if common != set(range(min(common), max(common) + 1)):
            raise ValueError(
                "common steps are discontinuous; select a contiguous window"
            )
        for data in selected:
            data.window = data._window((min(common), max(common)))
    budget_info = []
    for data in selected:
        target = options.budget
        actual, censored = None, False
        if target is not None:
            start, end = data.window.start_ns, data.window.end_ns
            if options.mode in ("wall", "gpu_hours"):
                devices = gpu_count(data)
                if options.mode == "gpu_hours" and not devices:
                    raise ValueError(
                        "GPU-hour alignment requires known physical allocation"
                    )
                seconds = target if options.mode == "wall" else target * 3600 / devices
                requested = start + round(seconds * 1e9)
                end = min(end, requested)
                censored = requested > data.window.end_ns
                actual = (
                    (end - start)
                    / 1e9
                    * (devices / 3600 if options.mode == "gpu_hours" else 1)
                )
            elif options.mode in ("steps", "tokens"):
                population = sorted(
                    data.selected("step" if options.mode == "steps" else "batch"),
                    key=lambda e: e.wall_time_ns,
                )
                actual, limit, end = 0, end, start
                for i, event in enumerate(population):
                    increment = (
                        1
                        if options.mode == "steps"
                        else event.attrs.get("admitted_tokens")
                    )
                    if type(increment) is not int or increment < 0:
                        raise ValueError("budget alignment has missing token counts")
                    if actual + increment > target:
                        break
                    actual += increment
                    if options.mode == "steps":
                        end = event.wall_time_ns + 1
                    else:
                        following = population[i + 1 : i + 2]
                        end = _trained_ns(
                            data,
                            event,
                            following[0].wall_time_ns if following else limit,
                        )
                censored = actual < target
            data.window = Window(start, end)
        budget_info.append(
            {"requested": target, "actual": actual, "censored_or_remainder": censored}
        )
    opts = dict(analyzer_options or {})
    opts["learning"] = {
        "metric": options.metric,
        "target": options.target,
        "smoothing": options.smoothing,
        "direction": options.direction,
    }
    per_run = [run_analysis(data, registry, options=opts) for data in selected]
    plugin = registry.create(
        "analyzer",
        "comparison",
        {"per_run_results": per_run, "budget_info": budget_info},
    )
    return selected, plugin.compare(selected, options)
