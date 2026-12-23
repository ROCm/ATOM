# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`ATOM_KV_FRESH_POLL_MS`: a P/D producer applies the send / save
completions of the last forward before it schedules, not one forward later.

The engine reads worker completions (`async_proc_aggregation`, each
connector's `get_finished`) through one query kept in flight: the
post-forward poll applies the answer and asks the next. A worker answers
only between forwards, so the answer applied after forward N was taken
before forward N started, and a send or save that finished during forward N
frees its request only after forward N+1. The query asked right after
forward N is answered within milliseconds of it, though.

`FreshCompletionPoll` is the engine step hook (`EngineCore.step_hooks`) that
waits, bounded by the flag, for that answer before `schedule()`, so this
schedule admits into the blocks and state slots it frees.
"""

from __future__ import annotations

import logging
import time

from atom.kv_transfer.disaggregation.types import kv_config_has_producer
from atom.utils import envs

logger = logging.getLogger("atom")


class FreshCompletionPoll:
    """Engine step hook (`EngineCore.step_hooks`) for `ATOM_KV_FRESH_POLL_MS`.

    Once per forward, and only while KV work is pending, `before_schedule`
    applies the completion answer to a query asked after that forward ended:
    an answer still out from before the forward (a TP rank had not answered
    by the post-forward poll) is applied first, then the hook waits for the
    next. The wait ends on the answer's arrival (the engine's wake event) or
    after `wait_s`. Runs ahead of the other hooks, so the load wait's tier
    loads see the freed blocks. Every apply stays on the engine thread
    (`EngineCore._collect_kv_transfer_progress`); nothing runs during a
    forward and no GPU work is waited on.
    """

    def __init__(self, engine, wait_s: float) -> None:
        self._engine = engine
        self.wait_s = wait_s
        self._forward_end = float("-inf")
        self._polled_for = float("-inf")

    def on_forward_done(self, seconds: float) -> None:
        self._forward_end = time.monotonic()

    def before_schedule(self) -> None:
        forward_end = self._forward_end
        if forward_end <= self._polled_for:
            return
        engine = self._engine
        if not engine.has_pending_kv_work():
            return
        # Once per forward, a missed bound included.
        self._polled_for = forward_end
        mgr = engine.runner_mgr
        event = engine._wake_event
        deadline = time.monotonic() + self.wait_s
        while True:
            asked_at = mgr.kv_aggregation_asked_at()
            # Cleared before the poll: an answer arriving after it wakes the wait.
            event.clear()
            if engine._collect_kv_transfer_progress() is not None:
                if asked_at is not None and asked_at >= forward_end:
                    return
                # A stale answer; the query that call sent is a fresh one.
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return
            event.wait(remaining)


def fresh_completion_poll_hook(engine, config) -> FreshCompletionPoll | None:
    """The `ATOM_KV_FRESH_POLL_MS` hook for `engine`, or None while the flag
    is 0, the engine is no P/D producer, or the DP engines step in lockstep.
    On a decode the wait would add to every step's ITL; under lockstep DP one
    rank's wait would hold the whole group's forward (unmeasured, so off).
    DWDP engines step alone and keep it. PP engines run no step hooks."""
    from atom.model_engine.capabilities import dp_lockstep

    poll_ms = envs.ATOM_KV_FRESH_POLL_MS
    if poll_ms <= 0.0:
        return None
    if not kv_config_has_producer(config.kv_transfer_config):
        why = "not a P/D producer"
    elif dp_lockstep(config):
        why = "the DP ranks step in lockstep (DP attention without DWDP)"
    else:
        logger.info(
            "%s: ATOM_KV_FRESH_POLL_MS=%g: completions answered after a forward "
            "apply before the next schedule()",
            engine.label,
            poll_ms,
        )
        return FreshCompletionPoll(engine, poll_ms / 1e3)
    logger.warning(
        "%s: ATOM_KV_FRESH_POLL_MS=%g is set but stays off: %s",
        engine.label,
        poll_ms,
        why,
    )
    return None
