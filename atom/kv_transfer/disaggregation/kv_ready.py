# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""When each finished prefill's KV writes are done on the GPU."""

from __future__ import annotations

from collections import deque
from typing import Any

# A final prefill's KV-ready event is replaced by a shared, long-complete one
# this long after it was recorded, if no finished transfer dropped it first
# (see `KVReadyEvents._drop_stale_kv_ready_events`).
KV_CACHE_READY_EVENT_TTL_S = 600.0
# Requests whose ready event aged out are remembered up to this many, oldest
# dropped first, so a late transfer still finds that its prefill is complete.
KV_CACHE_READY_EXPIRED_MAX = 1 << 16


class KVReadyEvents:
    """A producer's KV-ready event per request, recorded by the runner after
    each forward with a final prefill chunk (`record_kv_cache_ready`).

    A transfer reads its source blocks only once the event has completed. The
    connector owns the lock its callers hold around these.
    """

    def _init_kv_ready_events(self) -> None:
        self._kv_cache_ready_events: dict[Any, Any] = {}
        # (recorded at, event, req_ids) per prefill batch, oldest first.
        self._kv_cache_ready_batches: deque[tuple[float, Any, list[Any]]] = deque()
        # Stands in for every ready event past its TTL: long complete, so a
        # late transfer that waits on it waits on nothing.
        self._kv_ready_done_event: Any = None
        # Requests that hold the stand-in, oldest first (a dict as an ordered set).
        self._kv_ready_expired: dict[Any, None] = {}

    def _add_kv_ready_event(self, req_ids: list[Any], event: Any, now: float) -> None:
        """Record ``event`` for every request of one batch. Caller holds the lock."""
        for req_id in req_ids:
            self._kv_cache_ready_events[req_id] = event
        self._kv_cache_ready_batches.append((now, event, list(req_ids)))
        self._drop_stale_kv_ready_events(now)

    def _drop_stale_kv_ready_events(self, now: float) -> None:
        """Free ready events older than ``KV_CACHE_READY_EVENT_TTL_S``.

        A finished transfer drops its event, but the runner reports every
        final prefill chunk, and some never get one: requests without P/D,
        aborted requests, requests no decode pulls and failed transfers.
        Their events are freed here. Each such request keeps one shared,
        long-complete event instead, so a transfer that still comes waits on
        nothing rather than failing. The newest ``KV_CACHE_READY_EXPIRED_MAX``
        such requests are remembered. Caller holds the lock.
        """
        batches = self._kv_cache_ready_batches
        events, expired = self._kv_cache_ready_events, self._kv_ready_expired
        while batches and now - batches[0][0] > KV_CACHE_READY_EVENT_TTL_S:
            _, event, req_ids = batches.popleft()
            if self._kv_ready_done_event is None:
                # Recorded over a TTL ago, so it has completed.
                self._kv_ready_done_event = event
            for req_id in req_ids:
                if events.get(req_id) is event:
                    events[req_id] = self._kv_ready_done_event
                    expired[req_id] = None
        while len(expired) > KV_CACHE_READY_EXPIRED_MAX:
            req_id = next(iter(expired))
            del expired[req_id]
            if events.get(req_id) is self._kv_ready_done_event:
                del events[req_id]
