# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Window token flows and separately resolved generation cohorts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from atomrl.insight.api.analysis import AnalysisResult, DataRequirements
from atomrl.insight.api.dataset import RunDataset
from atomrl.insight.core.analysis_utils import (
    indexed,
    metric,
    number,
    options_checked,
    result,
)


def _sum_known(records, key: str) -> tuple[int | None, int, int]:
    values = [event.attrs.get(key) for event in records]
    known = [value for value in values if type(value) is int and value >= 0]
    return (
        sum(known) if len(known) == len(values) and values else None,
        len(known),
        len(values),
    )


class TokenFlow:
    """Count each response population once, independent of optimizer epochs."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        options_checked(options, set())

    def requirements(self) -> DataRequirements:
        """A batch is the minimum evidence for admitted and masked tokens."""
        return DataRequirements(event_kinds=("batch",))

    def analyze(
        self, dataset: RunDataset, upstream: Mapping[str, AnalysisResult]
    ) -> AnalysisResult:
        """Keep unknown terminal work distinct from measured zero tokens."""
        data = indexed(dataset)
        batches = data.selected("batch")
        groups = data.selected("group")
        rounds = [e for e in data.selected("rollout_round") if e.name == "round"]
        trims = [e for e in data.selected("rollout_round") if e.name == "trim"]
        async_mode = bool(data.events("group") or data.events("rollout_state"))
        consumed, known, count = _sum_known(batches, "response_tokens")
        admitted, _, _ = _sum_known(batches, "admitted_tokens")
        if async_mode:
            generated, _, _ = _sum_known(groups, "response_tokens")
            retained, _, _ = _sum_known(
                [e for e in groups if e.attrs.get("kept") is True], "response_tokens"
            )
            if groups and all(e.attrs.get("kept") is False for e in groups):
                retained = 0
        else:
            generated, _, _ = _sum_known(rounds, "tokens_generated")
            retained, _, _ = _sum_known(rounds, "tokens_kept")
        masked = (
            consumed - admitted
            if consumed is not None and admitted is not None
            else None
        )
        rejected = (
            generated - retained
            if generated is not None and retained is not None
            else None
        )
        closed = [e for e in data.selected("rollout_state") if e.name == "closed"]
        expired, _, _ = _sum_known(closed, "tokens_expired")
        cancelled_groups, _, _ = _sum_known(closed, "groups_cancelled")
        unresolved_groups, _, _ = _sum_known(closed, "groups_unresolved")
        truncated, _, _ = _sum_known(trims, "tokens_truncated")
        if not async_mode and rounds and not trims:
            truncated = 0 if generated == retained == consumed else None
        values = {
            "generated": generated,
            "retained": retained,
            "rejected": rejected,
            "consumed": consumed,
            "admitted": admitted,
            "masked": masked,
            "truncated": truncated if not async_mode else 0,
            "expired": expired if async_mode else 0,
        }
        metrics = {}
        generated_samples = len(groups) if async_mode else len(rounds)
        for name, value in values.items():
            reason = "record_loss" if data.diagnostics and value is not None else None
            if value is not None and value < 0:
                value, reason = None, "inconsistent_token_counts"
            metrics[f"rl.token.{name}"] = metric(
                value,
                "tokens",
                "window_sum",
                (
                    generated_samples
                    if name in ("generated", "retained", "rejected")
                    else count
                ),
                reason,
                {
                    "fraction": known / count if count else 0,
                    "basis": "batch_response_counts",
                },
            )
        metrics["rl.token.cancelled"] = metric(
            0 if cancelled_groups == 0 else None,
            "tokens",
            "terminal_sum",
            len(closed),
            (
                None
                if cancelled_groups == 0
                else "cancelled_generation_tokens_not_recorded"
            ),
        )
        metrics["rl.group.cancelled"] = metric(
            cancelled_groups, "groups", "terminal_sum", len(closed)
        )
        metrics["rl.group.unresolved"] = metric(
            unresolved_groups, "groups", "terminal_sum", len(closed)
        )
        resolved_generated = resolved_admitted = resolved = pending = 0
        if async_mode:
            cohort = [
                e
                for e in data.events("group")
                if type(e.attrs.get("submitted_wall_ns")) is int
                and data.window.start_ns
                <= e.attrs["submitted_wall_ns"]
                < data.window.end_ns
            ]
            for group in cohort:
                group_id = group.attrs.get("group_id")
                generated_count = group.attrs.get("response_tokens")
                group_admitted = 0
                group_consumed = 0
                consumed_group = False
                valid = type(generated_count) is int
                for batch_id in data.correlation.group_batches.get(group_id, []):
                    batch = data.correlation.batches[batch_id]
                    ids = list(batch.attrs.get("group_ids", ()))
                    counts = batch.attrs.get("group_admitted_tokens") or ()
                    response_counts = batch.attrs.get("group_response_tokens") or ()
                    if group_id not in ids or len(ids) != len(counts):
                        valid = False
                    else:
                        value = counts[ids.index(group_id)]
                        if type(value) is int:
                            group_admitted += value
                            position = ids.index(group_id)
                            if (
                                len(response_counts) == len(ids)
                                and type(response_counts[position]) is int
                            ):
                                group_consumed += response_counts[position]
                                consumed_group = group_consumed == generated_count
                            else:
                                valid = False
                        else:
                            valid = False
                if valid and (group.attrs.get("kept") is False or consumed_group):
                    resolved += 1
                    resolved_generated += generated_count
                    resolved_admitted += group_admitted
                else:
                    pending += 1
        else:
            by_step = {e.step: e for e in data.events("batch")}
            cohorts = {}
            for event in rounds:
                cohorts.setdefault(event.step, []).append(event)
            for step, events in cohorts.items():
                generation, _, _ = _sum_known(events, "tokens_generated")
                batch = by_step.get(step)
                admission = batch.attrs.get("admitted_tokens") if batch else None
                if generation is not None and type(admission) is int:
                    resolved += 1
                    resolved_generated += generation
                    resolved_admitted += admission
                else:
                    pending += 1
        valid_yield = (
            resolved_generated > 0 and 0 <= resolved_admitted <= resolved_generated
        )
        fraction = resolved / (resolved + pending) if resolved + pending else 0
        metrics["rl.token.cohort_yield"] = metric(
            resolved_admitted / resolved_generated if valid_yield else None,
            "ratio",
            "resolved_cohort",
            resolved,
            (
                "pending_groups"
                if pending
                else None if valid_yield else "unresolved_or_inconsistent_cohort"
            ),
            {"fraction": fraction, "basis": "known_started_cohorts"},
        )
        queue_events = sorted(
            data.events("rollout_state"), key=lambda e: e.wall_time_ns
        )
        before = [e for e in queue_events if e.wall_time_ns < data.window.start_ns]
        through = [e for e in queue_events if e.wall_time_ns < data.window.end_ns]
        queue_start = before[-1].attrs.get("tokens_queued") if before else None
        queue_end = through[-1].attrs.get("tokens_queued") if through else None
        if through and through[-1].name == "closed" and number(queue_end):
            # P1 records the ready queue before marking those tokens expired.
            queue_end = 0
        queue_delta = (
            queue_end - queue_start
            if number(queue_start) and number(queue_end)
            else None
        )
        if not async_mode:
            queue_delta = 0
        conservation = None
        if all(
            value is not None
            for value in (
                retained,
                consumed,
                values["truncated"],
                values["expired"],
                queue_delta,
            )
        ):
            conservation = (
                retained
                - consumed
                - values["truncated"]
                - values["expired"]
                - queue_delta
            )
        metrics["rl.token.queue_delta"] = metric(
            queue_delta,
            "tokens",
            "boundary_difference",
            2 if queue_delta is not None else 0,
        )
        metrics["rl.token.retained_residual"] = metric(
            conservation, "tokens", "conservation_residual", count
        )
        return result(
            "token_flow",
            metrics,
            details={
                "cohort": {
                    "definition": (
                        "groups_started_in_window" if async_mode else "step_batch"
                    ),
                    "resolved": resolved,
                    "pending": pending,
                    "generated": resolved_generated,
                    "admitted": resolved_admitted,
                    "unobserved_starts_possible": bool(async_mode),
                },
                "population": "response_mask_positions",
                "values": values,
                "loss_classes": {
                    "algorithmic": ["rejected", "masked"],
                    "execution": ["truncated", "expired", "cancelled", "uncommitted"],
                },
            },
        )
