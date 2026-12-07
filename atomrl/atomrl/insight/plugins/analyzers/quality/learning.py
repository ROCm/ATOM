# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Learning diagnostics and censored time-to-quality on recorded evaluation points."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from atomrl.insight.api.analysis import AnalysisResult, DataRequirements
from atomrl.insight.api.dataset import RunDataset
from atomrl.insight.core.analysis_utils import (
    gpu_count,
    indexed,
    metric,
    number,
    options_checked,
    result,
)

QUALITY_KEYS = {
    "reward": ("critic/rewards/mean", "reward/mean", "reward"),
    "entropy": ("entropy", "actor/entropy"),
    "pg_clipfrac": ("pg_clipfrac", "actor/pg_clipfrac"),
    "grad_norm": ("grad_norm", "actor/grad_norm"),
    "is_ess": ("rollout_is_eff_sample_size", "rollout_corr/rollout_is_eff_sample_size"),
    "is_max": ("rollout_is_max", "rollout_corr/rollout_is_max"),
    "is_std": ("rollout_is_std", "rollout_corr/rollout_is_std"),
    "is_fraction_high": (
        "rollout_is_fraction_high",
        "rollout_corr/rollout_is_ratio_fraction_high",
        "rollout_corr/rollout_is_fraction_high",
    ),
    "is_fraction_low": (
        "rollout_is_fraction_low",
        "rollout_corr/rollout_is_ratio_fraction_low",
        "rollout_corr/rollout_is_fraction_low",
    ),
    "ppo_kl": ("ppo_kl", "actor/ppo_kl"),
    "k3_kl": ("mismatch/k3_kl", "rollout_corr/k3_kl"),
    "response_length": ("response_length/mean",),
    "response_clip_ratio": ("response_length/clip_ratio",),
}


class Learning:
    """Quality uses actual observations; absent evaluation steps are not zeros."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        self.options = options_checked(
            options, {"metric", "target", "smoothing", "direction"}
        )
        self.smoothing = options.get("smoothing", 1)
        if type(self.smoothing) is not int or self.smoothing < 1:
            raise ValueError("smoothing must be a positive integer")
        if options.get("direction", "max") not in ("min", "max"):
            raise ValueError("direction must be min or max")
        if options.get("target") is not None and (
            not options.get("metric") or not number(options["target"])
        ):
            raise ValueError("target requires a metric and finite numeric value")

    def requirements(self) -> DataRequirements:
        """Step records contain both training and sparse validation metrics."""
        return DataRequirements(event_kinds=("step",))

    def analyze(
        self, dataset: RunDataset, upstream: Mapping[str, AnalysisResult]
    ) -> AnalysisResult:
        """Retain evaluation visibility time and finished-version attribution."""
        data = indexed(dataset)
        steps = sorted(data.selected("step"), key=lambda e: e.wall_time_ns)
        metrics, series = {}, []
        for name, aliases in QUALITY_KEYS.items():
            values = []
            for event in steps:
                observed = event.attrs.get("metrics", {})
                value = next(
                    (observed[k] for k in aliases if number(observed.get(k))), None
                )
                if value is not None:
                    values.append(value)
                    series.append(
                        {
                            "name": f"rl.learning.{name}",
                            "dimensions": {"step": event.step},
                            **metric(
                                value,
                                "tokens" if name == "response_length" else "scalar",
                                "observation",
                                1,
                            ),
                        }
                    )
            metrics[f"rl.learning.{name}"] = metric(
                (
                    (max(values) if name == "is_max" else sum(values) / len(values))
                    if values
                    else None
                ),
                "tokens" if name == "response_length" else "scalar",
                "max_of_step_maxima" if name == "is_max" else "step_mean",
                len(values),
                "missing_step_metrics" if values and len(values) < len(steps) else None,
                {
                    "fraction": len(values) / len(steps) if steps else 0,
                    "denominator": len(steps),
                    "basis": "selected_steps",
                },
            )
        name, target = self.options.get("metric"), self.options.get("target")
        histograms = [event.attrs.get("lengths") for event in data.selected("batch")]
        histograms = [item for item in histograms if isinstance(item, Mapping)]
        if histograms:
            candidates = [
                item
                for item in histograms
                if isinstance(item.get("edges"), (list, tuple))
                and all(type(edge) is int and edge >= 0 for edge in item["edges"])
                and all(a < b for a, b in zip(item["edges"], item["edges"][1:]))
            ]
            edges = list(candidates[0]["edges"]) if candidates else []
            valid = [
                item
                for item in candidates
                if list(item["edges"]) == edges
                and isinstance(item.get("counts"), (list, tuple))
                and len(item["counts"]) == len(edges) + 1
                and all(type(count) is int and count >= 0 for count in item["counts"])
            ]
            counts = [
                sum(item["counts"][i] for item in valid) for i in range(len(edges) + 1)
            ]
            population = sum(counts)
            for label, quantile in (("p50", 0.5), ("p95", 0.95)):
                rank, cumulative, bounds = math.ceil(population * quantile), 0, None
                for i, count in enumerate(counts):
                    cumulative += count
                    if population and cumulative >= rank:
                        bounds = {
                            "lower": edges[i - 1] + 1 if i else 0,
                            "upper": edges[i] if i < len(edges) else None,
                        }
                        break
                metrics[f"rl.learning.response_length_{label}"] = metric(
                    bounds,
                    "tokens",
                    "histogram_bounds",
                    population,
                    (
                        "bucketed_response_lengths"
                        if bounds
                        else "length_histogram_unavailable"
                    ),
                    {
                        "fraction": len(valid) / len(histograms),
                        "denominator": len(histograms),
                        "basis": "batch_histograms",
                    },
                )
        else:
            for label in ("p50", "p95"):
                metrics[f"rl.learning.response_length_{label}"] = metric(
                    None, "tokens", reason="length_histogram_unavailable"
                )
        points, seen = [], []
        reached = None
        for event in steps:
            observed = event.attrs.get("metrics", {})
            value = observed.get(name) if name else None
            if not number(value):
                continue
            seen.append(value)
            smooth = (
                sum(seen[-self.smoothing :]) / self.smoothing
                if len(seen) >= self.smoothing
                else None
            )
            point = {
                "step": event.step,
                "visible_wall_ns": event.wall_time_ns,
                "finished_version": observed.get("val/finished_version", event.step),
                "started_version": observed.get("val/started_version"),
                "value": value,
                "smoothed": smooth,
            }
            points.append(point)
            if (
                reached is None
                and smooth is not None
                and target is not None
                and (
                    smooth >= target
                    if self.options.get("direction", "max") == "max"
                    else smooth <= target
                )
            ):
                reached = point
        elapsed = (
            (reached["visible_wall_ns"] - data.window.start_ns) / 1e9
            if reached
            else None
        )
        reason = (
            None
            if reached
            else (
                "target_not_supplied"
                if target is None
                else "not_reached" if points else "metric_not_recorded"
            )
        )
        metrics["rl.quality.time_to_target"] = metric(
            elapsed, "s", "first_smoothed_crossing", len(points), reason
        )
        devices = gpu_count(data)
        metrics["rl.quality.gpu_hours_to_target"] = metric(
            elapsed * devices / 3600 if elapsed is not None and devices else None,
            "GPU-hour",
            "allocation_integral",
            len(points),
            reason,
        )
        admitted = [
            e.attrs.get("admitted_tokens")
            for e in data.selected("batch")
            if reached and e.wall_time_ns <= reached["visible_wall_ns"]
        ]
        metrics["rl.quality.tokens_to_target"] = metric(
            (
                sum(admitted)
                if reached and admitted and all(type(v) is int for v in admitted)
                else None
            ),
            "tokens",
            "admission_time_sum",
            len(admitted),
            reason,
        )
        return result(
            "learning",
            metrics,
            tables={"quality": points},
            details={
                "series": series,
                "target": target,
                "metric": name,
                "smoothing": self.smoothing,
                "direction": self.options.get("direction", "max"),
                "censored": target is not None and reached is None,
                "observation_s": data.window.wall_time_s,
                "attribution": "finished_version",
                "caveats": [
                    "mixed-version evaluations retain bounds",
                    "quality becomes visible after evaluation completion",
                    "k3_kl alone does not distinguish staleness from numerical mismatch",
                ],
            },
        )
