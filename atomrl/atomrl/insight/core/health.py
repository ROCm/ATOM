# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The health record, rewritten atomically every few seconds.

It doesn't go through the event queues, so it can't be dropped along with
the events it describes. A stale record means the attempt's state is
unknown, not that it died.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from atomrl.insight.core.manifest import write_json_atomic

HEALTH_FILE = "health.json"
HEALTH_INTERVAL_S = 5.0


@dataclass(frozen=True)
class StageInProgress:
    """What ``mark_stage`` last recorded."""

    name: str
    step: int | None
    started_wall_ns: int


def health_record(
    *,
    state: str,
    events_emitted: int,
    invalid_events: int,
    last_event: Mapping[str, Any] | None,
    stage: StageInProgress | None,
    sinks: Mapping[str, Any],
    plugins: list[Mapping[str, Any]],
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble one health record."""
    record: dict[str, Any] = {
        "state": state,
        "updated_wall_ns": time.time_ns(),
        "events_emitted": events_emitted,
        "invalid_events": invalid_events,
        "last_event": dict(last_event) if last_event else None,
        "stage_in_progress": (
            {
                "name": stage.name,
                "step": stage.step,
                "started_wall_ns": stage.started_wall_ns,
            }
            if stage
            else None
        ),
        "sinks": dict(sinks),
        "plugins": [dict(p) for p in plugins],
    }
    if extra:
        record.update(extra)
    return record


def write_health(attempt_dir: Path, record: Mapping[str, Any]) -> None:
    """Rewrite the health record atomically."""
    write_json_atomic(attempt_dir / HEALTH_FILE, dict(record))
