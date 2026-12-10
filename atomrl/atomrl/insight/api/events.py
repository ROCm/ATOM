# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The canonical event, its kinds, its schema version and its payload limits."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

# A breaking change raises this. Readers accept every version up to their own
# and reject a newer one; a new optional field or kind doesn't change it.
SCHEMA_VERSION = 1

KIND_RUN = "run"
KIND_STEP = "step"
KIND_SPAN = "span"
KIND_GROUP = "group"
KIND_ROLLOUT_ROUND = "rollout_round"
KIND_BATCH = "batch"
KIND_UPDATE = "update"
KIND_ROLLOUT_STATE = "rollout_state"
KIND_WEIGHT_SYNC = "weight_sync"
KIND_ENGINE = "engine"
KIND_CLOCK = "clock"

KNOWN_KINDS = frozenset(
    {
        KIND_RUN,
        KIND_STEP,
        KIND_SPAN,
        KIND_GROUP,
        KIND_ROLLOUT_ROUND,
        KIND_BATCH,
        KIND_UPDATE,
        KIND_ROLLOUT_STATE,
        KIND_WEIGHT_SYNC,
        KIND_ENGINE,
        KIND_CLOCK,
    }
)

# These may use the last tenth of a sink's queue; other kinds are refused
# once the queue is nine-tenths full.
CRITICAL_KINDS = frozenset(
    {KIND_RUN, KIND_STEP, KIND_BATCH, KIND_UPDATE, KIND_WEIGHT_SYNC}
)

NAME_STARTED = "started"
NAME_COMPLETED = "completed"
NAME_ENDED = "ended"

CLOCK_WALL = "wall"
CLOCK_MONO = "mono"

# Payload limits. Values are numbers, booleans, None, short strings, or flat
# lists and dictionaries of those. Events carry counts and identifiers, never
# prompt or response text.
MAX_ATTRS = 128
MAX_STRING_LENGTH = 1024
MAX_SEQUENCE_LENGTH = 4096


@dataclass(frozen=True, slots=True)
class InsightEvent:
    """One record. ``attrs`` is frozen when the event is created."""

    schema_version: int
    kind: str
    name: str
    run_id: str
    attempt_id: int
    source_id: str
    sequence_id: int
    wall_time_ns: int
    monotonic_time_ns: int
    step: int | None
    start_ns: int | None
    end_ns: int | None
    clock: str | None
    attrs: Mapping[str, Any]
