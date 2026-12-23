# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Small-launch coalescing, for a P/D prefill server's PP head only.

While the pipeline is already busy, the head holds a launch whose queued
prefill would make a small step, for a bounded time, so small requests share
one step instead of each taking a pipeline slot. Every other role launches as
before: the PP engine holds no `SmallLaunchCoalescing` there
(`PPEngineCoreProc.launch_hold` is None).
"""

from __future__ import annotations

import time

#: Batches in flight (and at least one per stage) before the head holds: the
#: pipeline must already be full, so no stage idles for the hold.
MIN_INFLIGHT = 4
#: Queued prefill tokens under which a launch counts as small: about one small
#: chunk (capped by the step's own token budget).
TOKENS = 2048
#: Longest hold, from the first held pass, in ms: well under a prefill step.
MAX_MS = 10.0


class SmallLaunchCoalescing:
    """The first held pass of the current hold, None while not holding."""

    def __init__(self) -> None:
        self._since: float | None = None

    def holds(self, num_in_flight: int, pp_size: int, scheduler) -> bool:
        """Whether the head holds its next launch: every stage has a batch and
        at least `MIN_INFLIGHT` are in flight, and the prefill work queued
        would make a step under `TOKENS` (or the step's token budget), for at
        most `MAX_MS` from the first held pass. Never holds with the pipeline
        short of that depth, so it engages only where the in-flight cap
        exceeds it (the IPC stage boundary, or `ATOM_PP_MAX_INFLIGHT`)."""
        if num_in_flight < max(MIN_INFLIGHT, pp_size):
            self._since = None
            return False
        pending = (
            scheduler._waiting_new_token_count()
            + scheduler._partial_prefill_remaining_tokens()
        )
        # A queue that already fills the next step (the step's own token
        # budget may be under `TOKENS`) gains nothing from waiting.
        target = min(TOKENS, scheduler.max_num_batched_tokens)
        if pending == 0 or pending >= target:
            self._since = None
            return False
        now = time.monotonic()
        since = self._since
        if since is None:
            self._since = since = now
        if (now - since) * 1e3 >= MAX_MS:
            self._since = None
            return False
        return True
