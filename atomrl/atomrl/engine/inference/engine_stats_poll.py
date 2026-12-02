# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Non-blocking engine-statistics polling for the replica managers.

Implements Insight's ``EngineStatsSource`` over a manager's ``servers``.
At most one request per replica is outstanding, including one that runs
long: a replica whose actor hangs gets no new request until that one
completes or the actor is replaced, so requests can't pile up behind it.
``drain`` is the one call that waits, bounded, for the final collection.
"""

from __future__ import annotations

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)


class EngineStatsPollMixin:
    """Adds ``poll``, ``outstanding`` and ``drain`` to a manager with ``servers``."""

    servers: list

    def _stats_pending(self) -> dict[int, tuple[Any, float, Any]]:
        pending = getattr(self, "_engine_stats_pending", None)
        if pending is None:
            pending = {}
            self._engine_stats_pending = pending
        return pending

    @staticmethod
    def _harvest(replica: int, ref: Any) -> dict[str, Any]:
        import ray

        try:
            return ray.get(ref)
        except Exception as exc:  # noqa: BLE001 -- report, don't raise
            return {"replica": replica, "error": f"{type(exc).__name__}: {exc}"}

    def poll(self) -> list[dict[str, Any]]:
        """Return the snapshots that completed since the last call. Never waits.

        A replica whose request completed gets its next one straight away;
        one still outstanding gets none, however long it has been waiting.
        """
        import ray

        pending = self._stats_pending()
        results: list[dict[str, Any]] = []
        now = time.monotonic()
        for replica, server in enumerate(list(self.servers)):
            entry = pending.get(replica)
            if entry is not None and entry[2] is not server:
                pending.pop(replica)  # the actor was replaced
                entry = None
            if entry is not None:
                ready, _ = ray.wait([entry[0]], timeout=0)
                if not ready:
                    continue
                pending.pop(replica)
                results.append(self._harvest(replica, entry[0]))
            pending[replica] = (server.engine_stats.remote(), now, server)
        return results

    def drain(self, timeout_s: float) -> list[dict[str, Any]]:
        """At shutdown: what's outstanding, then one fresh snapshot per replica.

        The fresh request picks up boundary snapshots taken since the last
        poll, such as a final weight load. A replica whose request was sent
        before the drain gets its fresh one when that answers. Waits at most
        ``timeout_s`` and sends nothing afterwards; a request that hasn't
        completed by then stays in ``outstanding()``.
        """
        import ray

        started = time.monotonic()
        deadline = started + max(0.0, timeout_s)
        results = self.poll()
        pending = self._stats_pending()
        # request -> (replica, whether it was sent during the drain)
        waiting = {
            entry[0]: (replica, entry[1] >= started)
            for replica, entry in pending.items()
        }
        while waiting:
            timeout = deadline - time.monotonic()
            if timeout <= 0:
                break
            ready, _ = ray.wait(list(waiting), num_returns=1, timeout=timeout)
            if not ready:
                break
            for ref in ready:
                replica, fresh = waiting.pop(ref)
                server = pending.pop(replica)[2]
                results.append(self._harvest(replica, ref))
                if fresh:
                    continue
                try:
                    request = server.engine_stats.remote()
                except Exception as exc:  # noqa: BLE001 -- report, don't raise
                    results.append(
                        {"replica": replica, "error": f"{type(exc).__name__}: {exc}"}
                    )
                    continue
                pending[replica] = (request, time.monotonic(), server)
                waiting[request] = (replica, True)
        return results

    def outstanding(self) -> dict[int, float]:
        """Seconds each replica's outstanding request has been waiting."""
        now = time.monotonic()
        return {
            replica: now - entry[1] for replica, entry in self._stats_pending().items()
        }
