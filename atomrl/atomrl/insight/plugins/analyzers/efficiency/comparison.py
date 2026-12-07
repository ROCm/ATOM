# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Cross-run deltas with visible comparability and seed limitations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from atomrl.insight.api.analysis import AnalysisResult, CompareOptions, DataRequirements
from atomrl.insight.api.dataset import RunDataset
from atomrl.insight.core.analysis_utils import (
    config,
    gpu_count,
    indexed,
    metric,
    options_checked,
    result,
)


class Comparison:
    """Consume precomputed per-run results without re-running token flow."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        options_checked(options, {"per_run_results", "budget_info"})
        self.results = options.get("per_run_results", ())
        self.budgets = options.get("budget_info", ())

    def requirements(self) -> DataRequirements:
        """The executor supplies the single-run DAG results."""
        return DataRequirements(
            analyzers=("goodput", "learning", "stage_timing", "staleness")
        )

    def compare(
        self, datasets: Sequence[RunDataset], options: CompareOptions
    ) -> AnalysisResult:
        """Single-seed differences are descriptive, never confidence intervals."""
        if len(self.results) != len(datasets):
            raise ValueError("comparison requires one precomputed result set per run")
        rows, warnings = [], []
        for i, (dataset, results) in enumerate(zip(datasets, self.results)):
            metrics = {
                key: value
                for analysis in results.values()
                for key, value in analysis.values.get("metrics", {}).items()
            }
            rows.append(
                {
                    "run_id": dataset.manifest.get("run_id"),
                    "attempt_id": dataset.manifest.get("attempt_id"),
                    "window": indexed(dataset).window.to_dict(),
                    "metrics": metrics,
                    "config": dataset.manifest.get("config", {}),
                    "gpu_count": gpu_count(dataset),
                    "seed": config(dataset, "seed", config(dataset, "trainer.seed")),
                    "budget": self.budgets[i] if i < len(self.budgets) else None,
                }
            )
        baseline = rows[0]
        for i, row in enumerate(rows[1:], 1):
            differences = [
                name for name in ("config", "gpu_count") if row[name] != baseline[name]
            ]
            # Absolute timestamps always differ; compare duration and native steps.
            if any(
                row["window"][k] != baseline["window"][k]
                for k in ("start_step", "end_step", "wall_time_s")
            ):
                differences.append("window")
            if differences:
                warnings.append({"run_index": i, "differences": differences})
        seeds = {row["seed"] for row in rows if row["seed"] is not None}
        delta_rows = []
        for i, row in enumerate(rows[1:], 1):
            for name, item in sorted(row["metrics"].items()):
                base = baseline["metrics"].get(name, {}).get("value")
                value = item.get("value")
                if isinstance(base, (int, float)) and isinstance(value, (int, float)):
                    delta_rows.append(
                        {
                            "run_index": i,
                            "metric": name,
                            "baseline": base,
                            "value": value,
                            "difference": value - base,
                            "relative_change": (
                                (value - base) / abs(base) if base else None
                            ),
                            "status": (
                                "partial"
                                if warnings or item["status"] != "ok"
                                else "ok"
                            ),
                        }
                    )
        return result(
            "comparison",
            {
                "rl.comparison.runs": metric(
                    len(rows),
                    "runs",
                    "count",
                    len(rows),
                    "comparability_requires_review" if warnings else None,
                    {"fraction": 1, "denominator": len(rows), "basis": "loaded_runs"},
                )
            },
            tables={"runs": rows, "comparison": delta_rows},
            details={
                "mode": options.mode,
                "warnings": warnings,
                "known_seeds": len(seeds),
                "inference": "descriptive comparison; steps are not independent seeds",
                "alignment": (
                    "explicit_budget"
                    if options.budget
                    else (
                        "common_steps"
                        if options.common_steps
                        else "input_windows_preserved"
                    )
                ),
            },
        )
