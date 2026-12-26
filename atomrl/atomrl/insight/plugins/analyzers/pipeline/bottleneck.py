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
    MODE_FULLY_ASYNC,
    MODE_SYNC,
    gpu_count,
    indexed,
    metric,
    number,
    options_checked,
    result,
    run_mode,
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
        timing_result = upstream["stage_timing"]
        timing = timing_result.values
        stages = timing.get("details", {}).get("stage_totals_s", {})
        total = timing.get("details", {}).get("step_total_s")
        step_count = timing.get("details", {}).get("step_count", 0)

        def per_step(seconds: float) -> float | None:
            return seconds / step_count if step_count else None

        data = indexed(dataset)
        hints = dict(_HINTS)
        mode = run_mode(data)
        if mode == MODE_FULLY_ASYNC:
            hints["sync_drain"] = _FULLY_ASYNC_DRAIN_HINT

        # Where the learner's step time goes; overheads and waits are evidence
        # of their own kind, not stages to speed up.
        evidence = [
            {
                "kind": _EVIDENCE_KIND.get(name, name),
                "stage": name,
                "seconds": seconds,
                "seconds_per_step": per_step(seconds),
                "share": seconds / total if number(total) and total > 0 else None,
                "hint": hints.get(_EVIDENCE_KIND.get(name, name)),
            }
            for name, seconds in stages.items()
            if number(seconds) and seconds > 0
        ]
        budget = (
            upstream["rollout"]
            .values.get("details", {})
            .get("state_seconds", {})
            .get("budget_blocked")
            if "rollout" in upstream
            else None
        )
        if number(budget) and budget > 0:
            evidence.append(
                {
                    "kind": "staleness_budget",
                    "stage": None,
                    "seconds": budget,
                    "seconds_per_step": per_step(budget),
                    "share": None,
                    "hint": _HINTS["staleness_budget"],
                }
            )
        # Time no stage explains, or stages adding up to more than the step,
        # says how far to trust the attribution. It isn't something to speed
        # up, so it is a data-quality finding and never primary or secondary.
        data_quality = None
        unexplained = timing.get("details", {}).get("untracked_s")
        if (
            number(unexplained)
            and number(total)
            and total > 0
            and abs(unexplained) / total > self.untracked_threshold
        ):
            kind = "unknown" if unexplained > 0 else "overlapping_stage_times"
            data_quality = {
                "kind": kind,
                "stage": None,
                "seconds": unexplained,
                "seconds_per_step": per_step(unexplained),
                "share": unexplained / total,
                "hint": _HINTS[kind],
            }
            if unexplained > 0:
                evidence.append(data_quality)
        evidence.sort(key=lambda row: (-row["seconds"], row["kind"]))
        estimates = []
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
                if mode == MODE_SYNC:
                    lower = upper = (total - reduction * seconds) / step_count
                    model = "serial_stage_reduction"
                elif separated and name not in _WAITS:
                    sync = stages.get("update_weights", 0) / step_count
                    learner = (
                        total
                        - stages.get("wait_rollout", 0)
                        - stages.get("sync_drain", 0)
                        - stages.get("sync_pause", 0)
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
        # Primary and secondary rank the measured work and waits in a step.
        # Overheads (sync, validation), rollout-side states and untracked time
        # stay in the evidence table.
        ranked = [
            row
            for row in evidence
            if row["stage"] is not None and row["stage"] not in _OVERHEADS
        ]
        primary = ranked[0] if ranked else None
        reason = None
        if timing_result.status != "ok":
            reason = timing_result.reason or "stage_timing_" + timing_result.status
        return result(
            "bottleneck",
            {
                "rl.bottleneck.primary_seconds": metric(
                    primary["seconds"] if primary else None,
                    "s",
                    "observed_stage_total",
                    1,
                    reason if primary else "no_stage_evidence",
                )
            },
            tables={"pipeline_evidence": evidence, "opportunities": estimates},
            details={
                "primary": primary,
                "secondary": ranked[1] if len(ranked) > 1 else None,
                "data_quality": data_quality,
                "capacity_claim": "no saturation or allocation conclusion from activity",
            },
        )


_EVIDENCE_KIND = {
    "wait_rollout": "rollout_starved",
    "sync_drain": "sync_drain",
    "sync_pause": "sync_pause",
}
_WAITS = ("wait_rollout", "sync_drain", "sync_pause")
_OVERHEADS = ("update_weights", "blocked_validation", "sync_pause")
_FULLY_ASYNC_DRAIN_HINT = (
    "learner waits for in-flight groups before syncing: consider partial rollout"
)
_HINTS = {
    "rollout_starved": "learner waits for groups: more rollout capacity or a "
    "larger staleness budget",
    "sync_drain": "learner waits for in-flight groups before syncing: fully "
    "async mode with partial rollout avoids this wait",
    "sync_pause": "learner waits for the engine to pause before syncing",
    "staleness_budget": "rollout blocked by the staleness budget: the learner "
    "is the limit",
    "update_actor": "the learner's update dominates; its time alone doesn't say "
    "whether compute, communication, memory or scheduling limits it: see L3 kernels",
    "old_log_prob": "learner forward recompute: see L3 kernels",
    "gen": "generation on the step's critical path (synchronous rollout)",
    "update_weights": "weight sync on the critical path",
    "unknown": "time outside any recorded stage; add spans before tuning",
    "overlapping_stage_times": "recorded stages add up to more than the step; "
    "check the spans and timers before trusting the shares",
}
