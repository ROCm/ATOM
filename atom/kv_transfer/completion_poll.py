# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""P/D producer: how late send / save completions free their requests, and
`ATOM_KV_FRESH_POLL_MS`, which applies them one forward earlier.

The engine reads worker completions (`async_proc_aggregation`, each
connector's `get_finished`) through one query kept in flight: the
post-forward poll applies the answer and asks the next. A worker answers
only between forwards, so the answer applied after forward N was taken
before forward N started, and a send or save that finished during forward N
frees its request only after forward N+1. The query asked right after
forward N is answered within milliseconds of it, though.

`FreshCompletionPoll` is the engine step hook (`EngineCore.step_hooks`) that
waits, bounded by the flag, for that answer before `schedule()`, so this
schedule admits into the blocks and state slots it frees. `CompletionTiming`
measures the lag with or without the flag, in one `[KV-COMPLETION]` line per
interval.
"""

from __future__ import annotations

import logging
import time

from atom.kv_transfer.disaggregation.types import kv_config_has_producer
from atom.utils import envs

logger = logging.getLogger("atom")


class CompletionTiming:
    """How long finished requests stay deferred on their P/D send or Store
    save, summed per interval and logged as `[KV-COMPLETION]`.

    `freed`: requests a completion answer freed (not a stalled-save reclaim).
    `hold`: from when a finished request's free was deferred
    (`Scheduler.postprocess` stamps `_deferred_free_at`; a request deferred
    otherwise, an abort's, has none) to the answer that freed it.
    `apply_lag`: from the query that answer replied to (a worker takes its
    snapshot as soon as it is idle, and it is idle when asked) to the free;
    about one forward without `ATOM_KV_FRESH_POLL_MS`, one worker round trip
    with it. `fresh_*`: the flag's waits (`FreshCompletionPoll`), and how
    many found no fresh answer by their bound.
    """

    LOG_INTERVAL_S = 60.0

    def __init__(self, dp_rank: int) -> None:
        self.dp_rank = dp_rank
        self._last_log = time.monotonic()
        self._reset()

    def _reset(self) -> None:
        self.num_freed = 0
        self.num_held = 0  # frees with a deferral time
        self.hold_s = 0.0
        self.max_hold_s = 0.0
        self.num_lagged = 0  # frees whose answer's query time is known
        self.lag_s = 0.0
        self.max_lag_s = 0.0
        self.num_polls = 0
        self.num_missed = 0
        self.wait_s = 0.0
        self.max_wait_s = 0.0

    def note_applied(self, held: dict, still_held, asked_at: float | None) -> None:
        """One completion answer was applied: `held` maps the requests deferred
        before it, `still_held` holds those deferred after it, and the answer
        replied to the query asked at `asked_at` (None: not known)."""
        now = time.monotonic()
        for req_id, seq in held.items():
            if req_id in still_held:
                continue
            self.num_freed += 1
            # Unset on a request deferred without finishing (an abort's).
            deferred_at = getattr(seq, "_deferred_free_at", None)
            if deferred_at is not None:
                hold = now - deferred_at
                self.num_held += 1
                self.hold_s += hold
                self.max_hold_s = max(self.max_hold_s, hold)
            if asked_at is not None:
                lag = now - asked_at
                self.num_lagged += 1
                self.lag_s += lag
                self.max_lag_s = max(self.max_lag_s, lag)
        self.maybe_log(now)

    def note_poll(self, waited_s: float, fresh: bool) -> None:
        self.num_polls += 1
        self.num_missed += not fresh
        self.wait_s += waited_s
        self.max_wait_s = max(self.max_wait_s, waited_s)

    def maybe_log(self, now: float) -> None:
        if now - self._last_log < self.LOG_INTERVAL_S:
            return
        if self.num_freed or self.num_polls:
            logger.info(
                "[KV-COMPLETION] dp=%d last %.0fs: freed=%d hold_avg=%.0fms "
                "hold_max=%.0fms apply_lag_avg=%.0fms apply_lag_max=%.0fms "
                "fresh_polls=%d fresh_missed=%d fresh_wait_avg=%.2fms "
                "fresh_wait_max=%.1fms",
                self.dp_rank,
                now - self._last_log,
                self.num_freed,
                1e3 * self.hold_s / self.num_held if self.num_held else 0.0,
                1e3 * self.max_hold_s,
                1e3 * self.lag_s / self.num_lagged if self.num_lagged else 0.0,
                1e3 * self.max_lag_s,
                self.num_polls,
                self.num_missed,
                1e3 * self.wait_s / self.num_polls if self.num_polls else 0.0,
                1e3 * self.max_wait_s,
            )
        self._last_log = now
        self._reset()


def completion_timing(config) -> CompletionTiming | None:
    """The `CompletionTiming` of an engine that runs step hooks (so not
    `PPEngineCoreProc`, whose head polls in its own loop), or None unless it
    is a P/D producer: nothing else frees on a send."""
    if not kv_config_has_producer(config.kv_transfer_config):
        return None
    return CompletionTiming(config.parallel_config.data_parallel_rank)


class FreshCompletionPoll:
    """Engine step hook (`EngineCore.step_hooks`) for `ATOM_KV_FRESH_POLL_MS`.

    Once per forward (a DP dummy included), and only while KV work is
    pending, `before_schedule` applies the completion answer to a query asked
    after that forward ended: it takes a stale answer still out (asked before
    the forward, e.g. after a DP dummy, which no poll follows) and waits for
    the next. The wait ends on the answer's arrival (the engine's wake event)
    or after `wait_s`. Runs ahead of the other hooks, so the load wait's tier
    loads see the freed blocks. Every apply stays on the engine thread
    (`EngineCore._collect_kv_transfer_progress`); nothing runs during a
    forward and no GPU work is waited on.
    """

    def __init__(self, engine, wait_s: float, timing: CompletionTiming) -> None:
        self._engine = engine
        self.wait_s = wait_s
        self._timing = timing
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
        waited = 0.0
        fresh = False
        while True:
            asked_at = mgr.kv_aggregation_asked_at()
            # Cleared before the poll: an answer arriving after it wakes the wait.
            event.clear()
            if engine._collect_kv_transfer_progress() is not None:
                if asked_at is not None and asked_at >= forward_end:
                    fresh = True
                    break
                # A stale answer; the query that call sent is a fresh one.
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            t0 = time.monotonic()
            event.wait(remaining)
            waited += time.monotonic() - t0
        self._timing.note_poll(waited, fresh)


def fresh_completion_poll_hook(engine, config) -> FreshCompletionPoll | None:
    """The `ATOM_KV_FRESH_POLL_MS` hook for `engine`, or None while the flag
    is 0 or the engine times no completions (`EngineCore.kv_completion_timing`,
    set first: a P/D producer), or the DP engines step in lockstep. On a
    decode the wait would add to every step's ITL; under lockstep DP one
    rank's wait would hold the whole group's forward (unmeasured, so off).
    DWDP engines step alone and keep it."""
    from atom.model_engine.capabilities import dp_lockstep

    poll_ms = envs.ATOM_KV_FRESH_POLL_MS
    if poll_ms <= 0.0:
        return None
    timing = engine.kv_completion_timing
    if timing is None:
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
        return FreshCompletionPoll(engine, poll_ms / 1e3, timing)
    logger.warning(
        "%s: ATOM_KV_FRESH_POLL_MS=%g is set but stays off: %s",
        engine.label,
        poll_ms,
        why,
    )
    return None
