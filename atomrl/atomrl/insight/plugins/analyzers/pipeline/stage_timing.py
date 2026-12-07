# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Existing stage timers, the learner's waits, and untracked residuals.

``step = sum(stages) + untracked``, per step and over the window. In async
modes the learner's wait splits three ways, and the parts add up to
``async/trainer_wait_s``:

- ``starvation``: ``rl.stage.wait_rollout``, waiting for groups;
- ``sync_drain``: ``rl.sync.drain``, waiting for in-flight groups before a
  sync without partial rollout;
- ``sync_pause``: pausing the engine before a sync with partial rollout. It
  has no span of its own (``rl.sync.pause`` covers the time the engine stays
  paused, which overlaps the sync), so it is the recorded wait minus the
  other two.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from typing import Any

from atomrl.insight.api.analysis import AnalysisResult, DataRequirements
from atomrl.insight.api.dataset import RunDataset
from atomrl.insight.api.stages import TIMING_TO_STAGE
from atomrl.insight.core.analysis_utils import (
    gpu_count,
    indexed,
    metric,
    number,
    options_checked,
    percentile,
    record_loss,
    result,
)
from atomrl.insight.core.intervals import exclusive_durations, intersection

# The learner's own stage spans plus the blocking part of a sync.
_SPAN_STAGES = {"rl.sync.drain": "sync_drain"}
# Tolerance for the trainer-wait identity: timer rounding and span clipping.
_WAIT_TOLERANCE_S = 0.05


def _stage_name(span_name: str) -> str | None:
    if span_name.startswith("rl.stage."):
        return span_name.removeprefix("rl.stage.")
    return _SPAN_STAGES.get(span_name)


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
        steps = sorted(
            data.selected("step"), key=lambda e: e.step if e.step is not None else -1
        )
        boundaries = (data.window.start_ns, data.window.end_ns)

        # Each step's own interval, from its timer back from when it ended.
        intervals: dict[int, tuple[int, int]] = {}
        durations: dict[int, float] = {}
        trainer_wait: dict[int, float] = {}
        for event in steps:
            values = event.attrs.get("metrics", {})
            value = values.get("timing_s/step")
            if event.step is None or not number(value) or value < 0:
                continue
            durations[event.step] = value
            intervals[event.step] = (
                event.wall_time_ns - round(value * 1e9),
                event.wall_time_ns,
            )
            wait = values.get("async/trainer_wait_s")
            if number(wait) and wait >= 0:
                trainer_wait[event.step] = wait

        def owner(event) -> int | None:
            """The step a span belongs to: its own step, else the one containing it."""
            if event.step is not None and event.step in intervals:
                return event.step
            middle = (event.start_ns + event.end_ns) // 2
            for step, (start, end) in intervals.items():
                if start <= middle <= end:
                    return step
            return None

        window_spans: dict[str, list[tuple[int, int]]] = defaultdict(list)
        step_spans: dict[int, dict[str, list[tuple[int, int]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        blocked = 0.0
        unowned = 0
        for event in data.events("span"):
            if event.source_id != "controller":
                continue
            if event.clock != "wall" or event.start_ns is None or event.end_ns is None:
                continue
            name = _stage_name(event.name)
            if name is None:
                continue
            clips = intersection([(event.start_ns, event.end_ns)], [boundaries])
            if not clips:
                continue
            window_spans[name].extend(clips)
            step = owner(event)
            if step is None:
                unowned += 1
            else:
                step_spans[step][name].extend(clips)
            if name == "validation" and number(event.attrs.get("blocked_s")):
                blocked += event.attrs["blocked_s"]

        exclusive, ambiguous = exclusive_durations(window_spans)
        stage_seconds = {name: ns / 1e9 for name, ns in exclusive.items()}

        # Per step: exclusive stage time, the trainer-wait split and the residual.
        rows = []
        pause_total = 0.0
        wait_mismatch = []
        for event in steps:
            step = event.step
            if step not in durations:
                continue
            own, _ = exclusive_durations(step_spans.get(step, {}))
            stages = {name: ns / 1e9 for name, ns in own.items() if ns}
            starvation = stages.get("wait_rollout", 0.0)
            drain = stages.get("sync_drain", 0.0)
            pause = None
            if step in trainer_wait:
                pause = trainer_wait[step] - starvation - drain
                if pause < -_WAIT_TOLERANCE_S:
                    wait_mismatch.append(step)
                pause = max(0.0, pause)
                if pause:
                    stages["sync_pause"] = pause
                pause_total += pause
            reported = {
                key.removeprefix("timing_s/"): val
                for key, val in event.attrs.get("metrics", {}).items()
                if key.startswith("timing_s/")
                and key.removeprefix("timing_s/") in TIMING_TO_STAGE
                and number(val)
            }
            rows.append(
                {
                    "step": step,
                    "duration_s": durations[step],
                    "stages_s": stages,
                    "untracked_s": durations[step] - sum(stages.values()),
                    "trainer_wait_s": trainer_wait.get(step),
                    "reported_timers_s": reported,
                }
            )
        if pause_total:
            stage_seconds["sync_pause"] = pause_total
        if blocked:
            stage_seconds["blocked_validation"] = blocked

        n = len(durations)
        totals = list(durations.values())
        summed = sum(totals)
        residual = summed - sum(stage_seconds.values())
        issues = None
        if n != len(steps) or record_loss(data):
            issues = "incomplete_timing_inputs"
        if residual < -1e-6 or ambiguous:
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

        # The learner's wait: starvation + sync drain + sync pause.
        starvation = stage_seconds.get("wait_rollout", 0.0)
        drain = stage_seconds.get("sync_drain", 0.0)
        async_mode = bool(trainer_wait) or "wait_rollout" in stage_seconds
        wait_reason = issues
        if trainer_wait and len(trainer_wait) != n:
            wait_reason = "trainer_wait_not_recorded_every_step"
        if wait_mismatch:
            wait_reason = "trainer_wait_below_recorded_spans"
        wait = (
            sum(trainer_wait.values())
            if trainer_wait
            else (starvation + drain if async_mode else 0.0)
        )
        for name, seconds, aggregation in (
            ("wait", wait, "mean_of_async_trainer_wait_s"),
            ("starvation", starvation, "mean_of_wait_rollout_spans"),
            ("sync_drain", drain, "mean_of_sync_drain_spans"),
            ("sync_pause", pause_total, "trainer_wait_minus_recorded_spans"),
        ):
            metrics[f"rl.trainer.{name}"] = metric(
                seconds / n if n else None,
                "s",
                aggregation,
                n,
                wait_reason,
                coverage,
            )
        metrics["rl.trainer.wait_share"] = metric(
            wait / summed if summed else None,
            "ratio",
            "ratio_of_sums",
            n,
            wait_reason,
            coverage,
        )

        old_seconds = stage_seconds.get("old_log_prob")
        learner_gpus = gpu_count(data, "actor")
        lengths = [
            (event.attrs.get("prompt_tokens"), event.attrs.get("response_tokens"))
            for event in data.selected("batch")
        ]
        forward_tokens = (
            sum(prompt + response for prompt, response in lengths)
            if lengths
            and all(
                type(prompt) is int and type(response) is int
                for prompt, response in lengths
            )
            else None
        )
        metrics["rl.old_log_prob.share"] = metric(
            old_seconds / summed if old_seconds is not None and summed else None,
            "ratio",
            "ratio_of_sums",
            n,
        )
        metrics["rl.old_log_prob.allocated_gpu_seconds"] = metric(
            (
                old_seconds * learner_gpus
                if old_seconds is not None and learner_gpus
                else None
            ),
            "GPU-s",
            "stage_allocation_integral",
            n,
        )
        metrics["rl.old_log_prob.forward_tokens_per_second"] = metric(
            (
                forward_tokens / old_seconds
                if forward_tokens is not None and old_seconds
                else None
            ),
            "tokens/s",
            "unpadded_forward_tokens_per_stage_second",
            len(lengths),
            (
                "batch_counts_not_kernel_work"
                if forward_tokens is not None and old_seconds
                else None
            ),
            {
                "fraction": 1,
                "denominator": len(lengths),
                "basis": "batch_prompt_and_response_counts",
            },
        )
        return result(
            "stage_timing",
            metrics,
            tables={"step_timing": rows},
            details={
                "stage_totals_s": stage_seconds,
                "step_total_s": summed,
                "untracked_s": residual,
                "ambiguous_overlap_s": ambiguous / 1e9,
                "step_count": n,
                "wall_time_s": data.window.wall_time_s,
                "trainer_wait_s": {
                    "total": wait,
                    "starvation": starvation,
                    "sync_drain": drain,
                    "sync_pause": pause_total,
                },
                "async": async_mode,
                "spans_outside_steps": unowned,
            },
        )
