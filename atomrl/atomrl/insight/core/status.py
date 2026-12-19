# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Read-only status with stale remote health treated as unknown."""

from __future__ import annotations

import time
from typing import Any

from atomrl.insight.api.dataset import RunDataset
from atomrl.insight.core.analysis_utils import number, percentile


def inspect_status(
    dataset: RunDataset,
    *,
    now_ns: int | None = None,
    stale_s: float = 30,
    stall_s: float | None = None,
) -> dict[str, Any]:
    """Use terminal evidence or fresh heartbeat; never probe a remote PID locally."""
    now = time.time_ns() if now_ns is None else now_ns
    health = dataset.health
    updated = health.get("updated_wall_ns")
    age = max(0, (now - updated) / 1e9) if type(updated) is int else None
    terminal = health.get("state") in ("complete", "completed", "failed", "interrupted")
    steps = sorted(dataset.events("step"), key=lambda e: e.wall_time_ns)
    values = [e.attrs.get("metrics", {}).get("timing_s/step") for e in steps]
    values = [v for v in values if number(v) and v >= 0]
    p95 = percentile(values, 0.95) if len(values) >= 20 else None
    stage = health.get("stage_in_progress") or {}
    history = [
        (event.end_ns - event.start_ns) / 1e9
        for event in dataset.events("span")
        if event.name == stage.get("name")
        and event.start_ns is not None
        and event.end_ns is not None
    ]
    stage_p95 = percentile(history, 0.95) if len(history) >= 20 else None
    started = stage.get("started_wall_ns")
    stage_age = max(0, (now - started) / 1e9) if type(started) is int else None
    threshold = (
        stall_s
        if stall_s is not None
        else max(300, 3 * stage_p95 if stage_p95 is not None else 300)
    )
    state = (
        health.get("state")
        if terminal
        else "unknown" if age is None or age > stale_s else "running"
    )
    if state == "running" and stage_age is not None and stage_age > threshold:
        state = "suspected_stalled"
    return {
        "run_id": dataset.manifest.get("run_id"),
        "attempt_id": dataset.manifest.get("attempt_id"),
        "state": state,
        "health_age_s": age,
        "last_completed_step": steps[-1].step if steps else None,
        "stage": stage,
        "stage_age_s": stage_age,
        "step_p95_s": p95,
        "stage_p95_s": stage_p95,
        "stage_p95_reason": (
            None if stage_p95 is not None else "fewer_than_20_matching_spans"
        ),
        "p95_reason": None if p95 is not None else "fewer_than_20_steps",
        "stall_threshold_s": threshold,
        "plugins": health.get("plugins", []),
        "collectors": health.get("collectors", {}),
        "progress_age_s": {
            kind: (
                max(0, (now - max(e.wall_time_ns for e in dataset.events(kind))) / 1e9)
                if dataset.events(kind)
                else None
            )
            for kind in ("step", "group", "engine", "weight_sync")
        },
        "process_check": "not_performed; offline or remote PID is not local failure evidence",
    }
