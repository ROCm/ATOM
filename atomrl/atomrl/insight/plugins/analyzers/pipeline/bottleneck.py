# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Rank measured pipeline evidence and show conditional opportunity bounds."""

from __future__ import annotations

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


class Bottleneck:
    """A large stage is evidence about time, not proof of hardware saturation."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        options_checked(options, {"untracked_threshold"})
        self.untracked_threshold = options.get("untracked_threshold", 0.03)
        if (
            not number(self.untracked_threshold)
            or not 0 <= self.untracked_threshold <= 1
        ):
            raise ValueError("untracked_threshold must be between zero and one")

    def requirements(self) -> DataRequirements:
        """Consume existing analysis; never recompute token accounting."""
        return DataRequirements(
            analyzers=("stage_timing", "rollout", "goodput", "token_flow")
        )

    def analyze(
        self, dataset: RunDataset, upstream: Mapping[str, AnalysisResult]
    ) -> AnalysisResult:
        """Keep Amdahl upper bounds separate from measured improvement."""
        timing = upstream["stage_timing"].values
        stages = timing.get("details", {}).get("stage_totals_s", {})
        total = timing.get("details", {}).get("step_total_s")
        evidence = [
            {
                "kind": "rollout_starved" if name == "wait_rollout" else name,
                "seconds": seconds,
            }
            for name, seconds in stages.items()
            if number(seconds) and seconds > 0
        ]
        evidence.sort(key=lambda row: (-row["seconds"], row["kind"]))
        estimates = []
        data = indexed(dataset)
        step_count = timing.get("details", {}).get("step_count", 0)
        async_mode = bool(
            data.events("group")
            or data.events("rollout_state")
            or any("generation_version" in e.attrs for e in data.events("batch"))
        )
        rollout = upstream["rollout"].values
        replicas = rollout.get("tables", {}).get("rollout_replicas", [])
        capacity = (
            rollout.get("metrics", {}).get("rl.rollout.capacity", {}).get("value")
        )
        generated = (
            upstream["token_flow"]
            .values.get("metrics", {})
            .get("rl.token.generated", {})
            .get("value")
        )
        observed = [
            row["metrics"].get("busy_generation_rate", {}).get("value")
            for row in replicas
        ]
        rate = (
            sum(observed)
            if observed and all(number(value) and value > 0 for value in observed)
            else None
        )
        if capacity and replicas:
            rate = capacity * len(replicas)
        production = (
            generated / step_count / rate
            if number(generated) and step_count and rate
            else None
        )
        learner_gpus, rollout_gpus, all_gpus = (
            gpu_count(data, "actor"),
            gpu_count(data, "rollout"),
            gpu_count(data),
        )
        separated = (
            all(value is not None for value in (learner_gpus, rollout_gpus, all_gpus))
            and learner_gpus + rollout_gpus == all_gpus
        )
        for name, seconds in stages.items():
            if (
                not number(total)
                or total <= 0
                or not 0 <= seconds <= total
                or not step_count
            ):
                continue
            for reduction in (0.25, 0.5, 1.0):
                reason = None
                if not async_mode:
                    lower = upper = (total - reduction * seconds) / step_count
                    model = "serial_stage_reduction"
                elif separated and name not in ("wait_rollout", "sync_drain"):
                    sync = stages.get("update_weights", 0) / step_count
                    learner = (
                        total
                        - stages.get("wait_rollout", 0)
                        - stages.get("sync_drain", 0)
                    ) / step_count - sync
                    if name == "update_weights":
                        sync *= 1 - reduction
                    else:
                        learner -= reduction * seconds / step_count
                    lower = max(0, learner) + sync
                    upper = (
                        max(max(0, learner), production) + sync
                        if production is not None
                        else None
                    )
                    if capacity and upper is not None:
                        lower = upper
                    model = (
                        "ideal_overlap_capacity_estimate"
                        if capacity
                        else "ideal_overlap_opportunity_range"
                    )
                    reason = (
                        None if upper is not None else "rollout_production_rate_unknown"
                    )
                else:
                    lower = upper = None
                    model, reason = (
                        "unavailable",
                        "wait_dependency_or_unverified_layout",
                    )
                estimates.append(
                    {
                        "stage": name,
                        "fraction_reduction": reduction,
                        "step_seconds_lower": lower,
                        "step_seconds_upper": upper,
                        "model": model,
                        "reason": reason,
                        "assumptions": "unchanged token needs, staleness and quality; ideal overlap outside exposed sync",
                    }
                )
        unexplained = timing.get("details", {}).get("untracked_s")
        if (
            number(unexplained)
            and number(total)
            and total > 0
            and abs(unexplained) / total > self.untracked_threshold
        ):
            evidence.insert(0, {"kind": "unknown", "seconds": unexplained})
        primary = evidence[0] if evidence else None
        return result(
            "bottleneck",
            {
                "rl.bottleneck.primary_seconds": metric(
                    primary["seconds"] if primary else None,
                    "s",
                    "observed_stage_total",
                    1,
                )
            },
            tables={"pipeline_evidence": evidence, "opportunities": estimates},
            details={
                "primary": primary,
                "secondary": evidence[1] if len(evidence) > 1 else None,
                "capacity_claim": "no saturation or allocation conclusion from activity",
            },
        )
