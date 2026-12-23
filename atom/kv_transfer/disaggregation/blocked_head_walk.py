# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Admission past a blocked head, for a P/D prefill server only.

A waiting request Phase 2 cannot admit this pass -- its KV does not fit HBM
yet, or its chunk does not fit what is left of the step's prefill budget --
keeps its place while the requests behind it that fit are admitted, for at
most `MAX_S` from the first pass that walked past it. A P/D prefill server's
queue is fed by a router that already spreads load, and a head short of HBM
there waits on decode handoffs, not on its own requests. A prefill server's
P/D connector supplies one (`KVConnectorSchedulerBase.blocked_head_walk`);
every other role keeps FIFO admission (`Scheduler.blocked_heads` is None).
"""

from __future__ import annotations

#: Seconds a head is walked past (from the first pass) before it blocks the
#: queue again, as without the walk: requests that fit cannot keep a large one
#: out for good.
MAX_S = 5.0
#: Requests tracked before stale entries are dropped.
TRACKED = 4096


class BlockedHeadWalk:
    """Each walked-past request's first pass, by sequence id."""

    def __init__(self) -> None:
        self._since: dict[int, float] = {}

    def __contains__(self, seq_id: int) -> bool:
        return seq_id in self._since

    def skippable(self, seq_id: int, now: float) -> bool:
        """Whether the request may still be walked past at `now`."""
        return now - self._since.get(seq_id, now) < MAX_S

    def walk_past(self, seq_id: int, now: float) -> bool:
        """Phase 2's answer for a blocked head: True to keep its place and
        admit what follows, False to block the queue on it as before. Starts
        its window on the first pass."""
        if not self.skippable(seq_id, now):
            return False
        if len(self._since) >= TRACKED:
            # A safety net: every exit (admit, park, reject) forgets its entry.
            horizon = now - 2 * MAX_S
            self._since = {k: v for k, v in self._since.items() if v >= horizon}
        self._since.setdefault(seq_id, now)
        return True

    def forget(self, seq_id: int) -> None:
        """The request left the waiting queue (admitted, parked, rejected)."""
        self._since.pop(seq_id, None)
