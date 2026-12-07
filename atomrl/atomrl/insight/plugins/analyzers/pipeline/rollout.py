# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Time-weighted engine observations, submission states and calibrated capacity."""

from __future__ import annotations

import itertools
from collections import defaultdict
from collections.abc import Mapping
from typing import Any

from atomrl.insight.api.analysis import AnalysisResult, DataRequirements
from atomrl.insight.api.dataset import RunDataset
from atomrl.insight.core.analysis_utils import (
    config,
    indexed,
    metric,
    number,
    options_checked,
    result,
)
from atomrl.insight.core.intervals import intersection


class Rollout:
    """Keep activity, occupancy and sustainable throughput distinct."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        options_checked(options, {"rollout_capacity"})
        self.capacity = options.get("rollout_capacity")
        if self.capacity is not None and (
            not number(self.capacity) or self.capacity <= 0
        ):
            raise ValueError("rollout_capacity must be positive")

    def requirements(self) -> DataRequirements:
        """Either engine or submission records can provide partial evidence."""
        return DataRequirements()

    def analyze(
        self, dataset: RunDataset, upstream: Mapping[str, AnalysisResult]
    ) -> AnalysisResult:
        """Drop reset deltas and retain long polling gaps as unknown time."""
        data = indexed(dataset)
        bounds = [(data.window.start_ns, data.window.end_ns)]
        grouped = defaultdict(list)
        for event in data.events("engine"):
            grouped[event.attrs.get("replica")].append(event)
        rows, series = [], []
        limit = config(data, "policy.generation.vllm_cfg.max_num_seqs")
        for replica, events in sorted(grouped.items(), key=lambda item: str(item[0])):
            events.sort(key=lambda e: e.wall_time_ns)
            observed = active = running = waiting = kv = 0.0
            tokens = delta_time = 0.0
            busy_tokens = busy_token_time = 0.0
            reset_count = 0
            kv_time = waiting_time = 0.0
            for previous, current in itertools.pairwise(events):
                width = (current.wall_time_ns - previous.wall_time_ns) / 1e9
                resolution = previous.attrs.get("resolution_s")
                if width <= 0 or not number(resolution) or resolution <= 0:
                    continue
                clips = intersection(
                    [(previous.wall_time_ns, current.wall_time_ns)], bounds
                )
                if not clips:
                    continue
                clipped = sum(b - a for a, b in clips) / 1e9
                same = previous.attrs.get("instance") == current.attrs.get("instance")
                reset_count += int(bool(current.attrs.get("reset")) or not same)
                if not same or width > max(3 * resolution, 3.0):
                    continue
                gauges = previous.attrs.get("gauges", {})
                count = gauges.get("requests_running")
                if number(count):
                    observed += clipped
                    active += clipped * (count > 0)
                    running += clipped * count
                if number(gauges.get("requests_waiting")):
                    waiting += clipped * gauges["requests_waiting"]
                    waiting_time += clipped
                if number(gauges.get("kv_cache_usage")):
                    kv += clipped * gauges["kv_cache_usage"]
                    kv_time += clipped
                delta = current.attrs.get("deltas", {}).get("generation_tokens")
                # A counter delta spanning a window edge cannot be prorated.
                if (
                    clipped == width
                    and not current.attrs.get("reset")
                    and number(delta)
                    and delta >= 0
                ):
                    tokens += delta
                    delta_time += width
                    if number(count) and count > 0:
                        busy_tokens += delta
                        busy_token_time += width
            coverage = {
                "fraction": (
                    observed / data.window.wall_time_s if data.window.wall_time_s else 0
                ),
                "denominator": data.window.wall_time_s,
                "basis": "replica_wall_seconds",
            }
            reason = "snapshot_resolution_and_gaps"
            rates = {
                "busy_generation_rate": metric(
                    busy_tokens / busy_token_time if busy_token_time else None,
                    "tokens/s",
                    "observed_active_interval_rate",
                    len(events),
                    reason,
                    coverage,
                ),
                "activity": metric(
                    active / observed if observed else None,
                    "ratio",
                    "time_weighted",
                    len(events),
                    reason,
                    coverage,
                ),
                "running": metric(
                    running / observed if observed else None,
                    "requests",
                    "time_weighted",
                    len(events),
                    reason,
                    coverage,
                ),
                "waiting": metric(
                    waiting / waiting_time if waiting_time else None,
                    "requests",
                    "time_weighted",
                    len(events),
                    reason,
                    coverage,
                ),
                "kv_usage": metric(
                    kv / kv_time if kv_time else None,
                    "ratio",
                    "time_weighted",
                    len(events),
                    reason,
                    coverage,
                ),
                "occupancy": metric(
                    (
                        running / observed / limit
                        if observed and number(limit) and limit > 0
                        else None
                    ),
                    "ratio",
                    "time_weighted",
                    len(events),
                    reason,
                    coverage,
                ),
                "generation_rate": metric(
                    tokens / delta_time if delta_time else None,
                    "tokens/s",
                    "observed_interval_rate",
                    len(events),
                    reason,
                    coverage,
                ),
                "capacity_utilization": metric(
                    (
                        tokens / delta_time / self.capacity
                        if delta_time and self.capacity
                        else None
                    ),
                    "ratio",
                    "calibrated_rate_ratio",
                    len(events),
                    reason if self.capacity else "capacity_not_calibrated",
                    coverage,
                ),
            }
            rows.append(
                {
                    "replica": replica,
                    "metrics": rates,
                    "observed_s": observed,
                    "unknown_s": max(0, data.window.wall_time_s - observed),
                    "resets": reset_count,
                    "counter_tokens": tokens if delta_time else None,
                    "counter_interval_s": delta_time,
                }
            )
            for name, value in rates.items():
                series.append(
                    {
                        "name": f"rl.rollout.{name}",
                        "dimensions": {"replica": replica},
                        **value,
                    }
                )
        states = defaultdict(float)
        events = sorted(data.events("rollout_state"), key=lambda e: e.wall_time_ns)
        for i, event in enumerate(events):
            end = (
                events[i + 1].wall_time_ns
                if i + 1 < len(events)
                else data.window.end_ns
            )
            for a, b in intersection([(event.wall_time_ns, end)], bounds):
                states[event.name] += (b - a) / 1e9
        metrics = {
            f"rl.rollout.state.{name}": metric(
                seconds, "s", "state_integral", len(events)
            )
            for name, seconds in sorted(states.items())
        }
        metrics["rl.rollout.capacity"] = metric(
            self.capacity,
            "tokens/s/replica",
            "supplied_calibration",
            int(self.capacity is not None),
            None if self.capacity else "capacity_not_calibrated",
        )
        metrics["rl.rollout.observed_seconds"] = metric(
            sum(row["observed_s"] for row in rows) if rows else None,
            "replica-s",
            "observation_integral",
            len(rows),
            "snapshot_resolution_and_gaps" if rows else None,
            {
                "fraction": (
                    sum(row["observed_s"] for row in rows)
                    / (len(rows) * data.window.wall_time_s)
                    if rows and data.window.wall_time_s
                    else 0
                ),
                "denominator": len(rows) * data.window.wall_time_s,
                "basis": "allocated_replica_seconds",
            },
        )
        populations = (
            data.selected("group")
            if data.events("group")
            else [
                event
                for event in data.selected("rollout_round")
                if event.name == "round"
            ]
        )
        token_key = "response_tokens" if data.events("group") else "tokens_generated"
        training_counts = [event.attrs.get(token_key) for event in populations]
        training_tokens = (
            sum(training_counts)
            if training_counts
            and all(type(count) is int and count >= 0 for count in training_counts)
            else None
        )
        engine_tokens = (
            sum(row["counter_tokens"] for row in rows)
            if rows and all(row["counter_tokens"] is not None for row in rows)
            else None
        )
        reconciliation = [
            {
                "engine_observed_tokens": engine_tokens,
                "training_generated_tokens": training_tokens,
                "engine_minus_training": (
                    engine_tokens - training_tokens
                    if engine_tokens is not None and training_tokens is not None
                    else None
                ),
                "validation_tokens": None,
                "aborted_tokens": None,
                "boundary_or_reset_tokens": None,
                "unexplained_residual": None,
                "counter_interval_s": sum(row["counter_interval_s"] for row in rows),
                "possible_replica_interval_s": len(rows) * data.window.wall_time_s,
                "status": (
                    "partial"
                    if engine_tokens is not None and training_tokens is not None
                    else "unavailable"
                ),
                "reason": "validation_aborted_and_boundary_counts_unavailable; raw difference is not loss",
            }
        ]
        return result(
            "rollout",
            metrics,
            tables={
                "rollout_replicas": rows,
                "engine_token_reconciliation": reconciliation,
            },
            details={
                "series": series,
                "state_seconds": dict(states),
                "counter_reconciliation": "validation, aborted requests and boundary deltas require separate counts",
            },
        )
