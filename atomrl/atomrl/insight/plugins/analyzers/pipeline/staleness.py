# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Consumed-response staleness bounds; groups are not token-weighted samples."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from atomrl.insight.api.analysis import AnalysisResult, DataRequirements
from atomrl.insight.api.dataset import RunDataset
from atomrl.insight.core.analysis_utils import (
    config,
    indexed,
    metric,
    options_checked,
    percentile,
    result,
)


class Staleness:
    """Use consuming learner version and generation start/finish versions."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        options_checked(options, set())

    def requirements(self) -> DataRequirements:
        """Batch metadata can also describe one-step lag without group events."""
        return DataRequirements(event_kinds=("batch",))

    def analyze(
        self, dataset: RunDataset, upstream: Mapping[str, AnalysisResult]
    ) -> AnalysisResult:
        """Weight bounds by consumed response tokens, never admitted masks."""
        data = indexed(dataset)
        if not data.events("group") and not any(
            type(event.attrs.get("generation_version")) is int
            for event in data.events("batch")
        ):
            return AnalysisResult("staleness", "unavailable", reason="not_applicable")
        rows, missing = [], 0
        for batch in data.selected("batch"):
            version = batch.step
            ids = batch.attrs.get("group_ids") or ()
            weights = batch.attrs.get("group_response_tokens") or ()
            if not ids and type(batch.attrs.get("generation_version")) is int:
                ids, weights = [None], [batch.attrs.get("response_tokens")]
            for i, group_id in enumerate(ids):
                group = data.correlation.groups.get(group_id)
                start = (
                    group.attrs.get("start_version")
                    if group
                    else batch.attrs.get("generation_version")
                )
                finish = group.attrs.get("finish_version") if group else start
                weight = weights[i] if i < len(weights) else None
                if (
                    not all(type(v) is int for v in (version, start, finish, weight))
                    or not 0 <= start <= finish <= version
                    or weight < 0
                ):
                    missing += 1
                    continue
                submitted = group.attrs.get("submitted_wall_ns") if group else None
                rows.append(
                    {
                        "batch_id": batch.attrs.get("batch_id"),
                        "group_id": group_id,
                        "s_max": version - start,
                        "s_min": version - finish,
                        "response_tokens": weight,
                        "mixed_version": start != finish,
                        # Wall-clock age from submission to consumption.
                        "age_s": (
                            (batch.wall_time_ns - submitted) / 1e9
                            if type(submitted) is int
                            and submitted <= batch.wall_time_ns
                            else None
                        ),
                    }
                )
        n, total = len(rows), sum(r["response_tokens"] for r in rows)
        maxima = [r["s_max"] for r in rows]
        reason = "missing_group_links" if missing else None
        coverage = {
            "fraction": n / (n + missing) if n + missing else 0,
            "denominator": n + missing,
            "basis": "consumed_groups",
        }
        metrics = {}
        for bound in ("s_min", "s_max"):
            metrics[f"rl.staleness.{bound}_token_mean"] = metric(
                (
                    sum(r[bound] * r["response_tokens"] for r in rows) / total
                    if total
                    else None
                ),
                "versions",
                "response_token_weighted_mean",
                n,
                (
                    reason
                    if n
                    else (
                        "not_applicable"
                        if not data.events("group")
                        else "missing_group_links"
                    )
                ),
                coverage,
            )
        for name, value in (
            ("mean", sum(maxima) / n if n else None),
            ("p50", percentile(maxima, 0.5)),
            ("p95", percentile(maxima, 0.95)),
            ("max", max(maxima) if n else None),
        ):
            metrics[f"rl.staleness.s_max_{name}"] = metric(
                value, "versions", f"group_{name}", n, reason, coverage
            )
        metrics["rl.staleness.mixed_group_fraction"] = metric(
            sum(r["mixed_version"] for r in rows) / n if n else None,
            "ratio",
            "group_mean",
            n,
            reason,
            coverage,
        )
        ages = [r["age_s"] for r in rows if r["age_s"] is not None]
        age_reason = (
            "group_submission_time_not_recorded"
            if n and len(ages) < n and data.events("group")
            else reason
        )
        if not data.events("group"):
            # One-step batches carry a version, not a submission time.
            age_reason = "not_applicable"
        for name, fraction in (("p50", 0.5), ("p95", 0.95)):
            metrics[f"rl.staleness.age_{name}"] = metric(
                percentile(ages, fraction),
                "s",
                f"group_{name}",
                len(ages),
                age_reason,
                {
                    "fraction": len(ages) / n if n else 0,
                    "denominator": n,
                    "basis": "consumed_groups",
                },
            )
        return result(
            "staleness",
            metrics,
            tables={"staleness": rows},
            details={
                "weight": "consumed_response_tokens",
                "exact_token_versions": False,
                # A budget the rollout plans with, not a bound on what's observed.
                "staleness_threshold": (
                    config(data, "controller.ray.fully_async", {}) or {}
                ).get("staleness_threshold"),
                "partial_rollout": (
                    config(data, "controller.ray.fully_async", {}) or {}
                ).get("partial_rollout"),
            },
        )
