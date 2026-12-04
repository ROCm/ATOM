# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The backend-neutral engine-statistics contract.

A snapshot is a plain dictionary. A value the engine can't report is
``None``; a provider never substitutes zero.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

REPLICA = "replica"
INSTANCE = "instance"  # changes when the engine process restarts
READ_WALL_NS = "read_wall_ns"  # when the server read the snapshot
RESOLUTION_S = "resolution_s"  # how much older than that its contents may be
BOUNDARY = "boundary"  # set on a snapshot the server took at a boundary
BOUNDARIES = "boundaries"  # boundary snapshots taken since the last poll

COUNTER_KEYS = (
    "generation_tokens",
    "prompt_tokens",
    "finished_requests",
    "preemptions",
)
GAUGE_KEYS = ("requests_running", "requests_waiting", "kv_cache_usage")

BOUNDARY_PAUSE = "pause"
BOUNDARY_RESUME = "resume"
BOUNDARY_WEIGHTS_LOADED = "weights_loaded"


@runtime_checkable
class EngineStatsProvider(Protocol):
    """Implemented by each rollout server."""

    def engine_stats(self) -> dict[str, Any]:
        """Return the current snapshot plus the boundary snapshots since the last call."""


@runtime_checkable
class EngineStatsSource(Protocol):
    """Implemented by each replica manager; hides Ray from the collector."""

    def poll(self) -> list[dict[str, Any]]:
        """Return the snapshots that completed since the last call. Never waits.

        At most one request per replica is outstanding, including one that
        runs long, until it completes or the replica's actor is replaced.
        Whether a request runs too long is the caller's call, from
        ``outstanding()``.
        """

    def outstanding(self) -> dict[int, float]:
        """Seconds each replica's outstanding request has been waiting."""

    def drain(self, timeout_s: float) -> list[dict[str, Any]]:
        """At shutdown: what's outstanding, then one fresh snapshot per replica.

        A fresh snapshot is one requested during the drain, so it includes
        everything the replica recorded before the drain began. Waits at
        most ``timeout_s`` and sends nothing afterwards. A request that
        hasn't completed by then stays in ``outstanding()``.
        """
