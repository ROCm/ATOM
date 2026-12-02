# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Non-blocking engine-statistics polling for the replica managers.

Implements Insight's ``EngineStatsSource`` over a manager's ``servers``.
At most one request per replica is outstanding, including one that timed
out: a replica whose actor hangs gets no new request until that one
completes or the actor is replaced, so requests can't pile up behind it.
"""

from __future__ import annotations

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)


class EngineStatsPollMixin:
    """Adds ``poll`` and ``outstanding`` to a manager that has ``servers``."""

    servers: list

    def _stats_pending(self) -> dict[int, tuple[Any, float, Any]]:
        pending = getattr(self, "_engine_stats_pending", None)
        if pending is None:
            pending = {}
            self._engine_stats_pending = pending
        return pending

    def poll(self, timeout_s: float) -> list[dict[str, Any]]:
        """Return the snapshots that completed since the last call. Never waits.

        Args:
            timeout_s: Age past which an outstanding request counts as timed
                out; it still blocks a new request to the same replica.
        """
        import ray

        del timeout_s  # timed-out requests are reported by outstanding()
        pending = self._stats_pending()
        results: list[dict[str, Any]] = []
        now = time.monotonic()
        for replica, server in enumerate(list(self.servers)):
            entry = pending.get(replica)
            if entry is not None and entry[2] is not server:
                pending.pop(replica)  # the actor was replaced
                entry = None
            if entry is not None:
                ref = entry[0]
                ready, _ = ray.wait([ref], timeout=0)
                if not ready:
                    continue
                pending.pop(replica)
                try:
                    results.append(ray.get(ref))
                except Exception as exc:  # noqa: BLE001 -- report, don't raise
                    results.append(
                        {"replica": replica, "error": f"{type(exc).__name__}: {exc}"}
                    )
            pending[replica] = (server.engine_stats.remote(), now, server)
        return results

    def outstanding(self) -> dict[int, float]:
        """Seconds each replica's outstanding request has been waiting."""
        now = time.monotonic()
        return {
            replica: now - entry[1] for replica, entry in self._stats_pending().items()
        }
