# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Rank measured pipeline evidence and show conditional opportunity bounds."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from atomrl.insight.api.analysis import AnalysisResult, DataRequirements
from atomrl.insight.api.dataset import RunDataset
from atomrl.insight.core.analysis_utils import metric, number, options_checked, result


class Bottleneck:
    """A large stage is evidence about time, not proof of hardware saturation."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        options_checked(options, set())

    def requirements(self) -> DataRequirements:
        """Consume existing analysis; never recompute token accounting."""
        return DataRequirements(analyzers=("stage_timing", "rollout", "goodput"))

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
        for name, seconds in stages.items():
            if not number(total) or total <= 0 or not 0 <= seconds < total:
                continue
            estimates.append(
                {
                    "stage": name,
                    "speedup_lower": 1.0,
                    "speedup_upper": total / (total - seconds),
                    "kind": "ideal_stage_elimination_upper_bound",
                    "assumptions": "unchanged tokens and quality; no extra contention; no capacity prediction",
                }
            )
        unexplained = timing.get("details", {}).get("untracked_s")
        if (
            number(unexplained)
            and number(total)
            and total > 0
            and abs(unexplained) / total > 0.03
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
