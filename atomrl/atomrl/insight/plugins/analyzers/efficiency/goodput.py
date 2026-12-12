# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Admitted, completed and first-published response-token throughput."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from atomrl.insight.api.analysis import AnalysisResult, DataRequirements
from atomrl.insight.api.dataset import RunDataset
from atomrl.insight.core.analysis_utils import (
    gpu_count,
    indexed,
    metric,
    options_checked,
    record_loss,
    result,
)


class Goodput:
    """Assign each lifecycle transition to its occurrence time, not batch time."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        options_checked(options, set())

    def requirements(self) -> DataRequirements:
        """Reuse token flow; update and sync records refine available metrics."""
        return DataRequirements(analyzers=("token_flow",))

    def analyze(
        self, dataset: RunDataset, upstream: Mapping[str, AnalysisResult]
    ) -> AnalysisResult:
        """Failed syncs leave committed tokens intact and never publish them."""
        data = indexed(dataset)
        window = data.window
        links = data.correlation
        values = upstream["token_flow"].values.get("metrics", {})
        totals = {"admitted": values.get("rl.token.admitted", {}).get("value")}
        counts = {"admitted": len(data.selected("batch"))}
        issues = {}
        if values.get("rl.token.admitted", {}).get("status") == "partial":
            issues["admitted"] = "incomplete_admission_records"
        for name, transitions, supported in (
            ("committed", links.updates, bool(data.events("update"))),
            ("published", links.published, bool(data.events("weight_sync"))),
        ):
            total = n = 0
            unknown = False
            for update_id, transition in transitions.items():
                if not window.contains(transition):
                    continue
                update = links.updates[update_id]
                batch = links.batches.get(update.attrs.get("batch_id"))
                tokens = batch.attrs.get("admitted_tokens") if batch else None
                n += 1
                if type(tokens) is int and tokens >= 0:
                    total += tokens
                else:
                    unknown = True
            totals[name] = None if not supported or unknown else total
            counts[name] = n
            if record_loss(data) or links.diagnostics:
                issues[name] = "incomplete_lifecycle"
        metrics = {}
        seconds = window.wall_time_s
        devices = gpu_count(data)
        for name, total in totals.items():
            metrics[f"rl.token.{name}_goodput"] = metric(
                total / seconds if total is not None and seconds > 0 else None,
                "tokens/s",
                "window_rate",
                counts[name],
                issues.get(name),
                {"fraction": None, "basis": "lifecycle_records"},
            )
            metrics[f"rl.token.{name}_per_gpu_hour"] = metric(
                (
                    total * 3600 / seconds / devices
                    if total is not None and seconds > 0 and devices
                    else None
                ),
                "tokens/GPU-hour",
                "window_rate",
                counts[name],
                issues.get(name),
                {"fraction": None, "basis": "lifecycle_records"},
            )
            if name != "admitted":
                metrics[f"rl.token.{name}"] = metric(
                    total,
                    "tokens",
                    "transition_time_sum",
                    counts[name],
                    issues.get(name),
                )
        metrics["rl.allocated.gpu_hours"] = metric(
            devices * seconds / 3600 if devices else None,
            "GPU-hour",
            "allocation_integral",
            1,
        )
        steps = len(data.selected("step"))
        metrics["rl.efficiency.steps_per_hour"] = metric(
            steps * 3600 / seconds if seconds and data.events("step") else None,
            "steps/hour",
            "window_rate",
            steps,
        )
        metrics["rl.efficiency.gpu_hours_per_step"] = metric(
            devices * seconds / 3600 / steps if devices and steps else None,
            "GPU-hour/step",
            "ratio_of_sums",
            steps,
        )
        admitted = totals["admitted"]
        metrics["rl.efficiency.gpu_hours_per_million_tokens"] = metric(
            devices * seconds / 3600 * 1e6 / admitted if devices and admitted else None,
            "GPU-hour/Mtokens",
            "ratio_of_sums",
            counts["admitted"],
        )
        cohort = data.selected("batch")
        committed_batches = {
            event.attrs.get("batch_id") for event in links.updates.values()
        }
        published_batches = {
            links.updates[key].attrs.get("batch_id") for key in links.published
        }
        terminal = data.health.get("state") in (
            "complete",
            "completed",
            "failed",
            "interrupted",
        )
        for name, population in (
            (
                "uncommitted",
                [
                    batch
                    for batch in cohort
                    if batch.attrs.get("batch_id") not in committed_batches
                ],
            ),
            (
                "unpublished",
                [
                    batch
                    for batch in cohort
                    if batch.attrs.get("batch_id") in committed_batches
                    and batch.attrs.get("batch_id") not in published_batches
                ],
            ),
        ):
            tokens = [event.attrs.get("admitted_tokens") for event in population]
            supported = bool(data.events("update")) and (
                name == "uncommitted" or bool(data.events("weight_sync"))
            )
            complete_links = not links.diagnostics
            total = (
                sum(tokens)
                if terminal
                and supported
                and complete_links
                and all(type(token) is int and token >= 0 for token in tokens)
                else None
            )
            metrics[f"rl.token.cohort_{name}"] = metric(
                total,
                "tokens",
                "admitted_in_window_final_outcome",
                len(population),
                (
                    "incomplete_lifecycle"
                    if total is not None and record_loss(data)
                    else (
                        None
                        if total is not None
                        else "attempt_not_terminal_or_incomplete_lifecycle"
                    )
                ),
            )
        return result(
            "goodput",
            metrics,
            details={"window_accounting": "transition_time", "physical_gpus": devices},
        )
