# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Bookkeeping of the scheduler's early tier loads.

`Scheduler._early_load_tier_prefixes` allocates blocks for a waiting request and
submits its tier load before the request's turn to prefill. This module keeps
what it needs to bound that (the requests holding such blocks) and to report on
it (one INFO line per interval).

It also decides when early loading stands down for a while (`observe`,
`loads_stalled`): early loads are an optimisation the engine never needs, so
whenever the engine looks like it is falling behind they stop, and loads start
from the admission pass alone, as with early loading off.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from typing import Any

logger = logging.getLogger("atom")

# Skips that are about pressure on blocks or slots (KV blocks, `max_num_seqs`
# slots, Active Slots, room kept for a request ahead); every other skip is a
# condition the request does not meet.
LIMIT_REASONS = (
    "watermark",
    "max_frac",
    "pool_full",
    "seq_slots",
    "state_watermark",
    "state_max_frac",
    "room_reserved",
)


#: Reasons a whole tick started no early load, before looking at any request.
TICK_REASONS = ("inflight_cap", "stalled", "backoff")


class EarlyLoadState:
    """Requests holding early-loaded blocks, per-request skip memory, counters,
    and the stand-down rules (`observe`, `loads_stalled`)."""

    LOG_INTERVAL_S = 60.0
    # Forget skip memory of requests that left `waiting` this often (in ticks).
    PRUNE_TICKS = 256

    def __init__(self, interval_s: float = 10.0, pipeline_depth: int = 1) -> None:
        # The engine's throughput interval: the back-off compares one interval
        # of prefill throughput and queue length with the one before.
        self.interval_s = max(1e-3, float(interval_s))
        # Steps a forward may queue behind before its own (the PP head's
        # micro-batches in flight; 1 without PP): a load's dispatch fence waits
        # out at most that many, so a load is late past that many steps and
        # one more.
        self.pipeline_depth = max(1, int(pipeline_depth))
        self._iv_start: float | None = None
        self._iv_tokens = 0
        self._iv_batches = 0
        self._iv_waiting = 0
        self._prev_rate: float | None = None
        # Mean time between prefill batches over the last full interval.
        self.step_s: float | None = None
        self.backing_off = False
        self.backoffs = 0
        self.tick_skips: Counter = Counter()
        # seq id -> (seq, monotonic time its load was submitted). A request
        # stays until it is scheduled for prefill, aborted or otherwise gone.
        self.entries: dict[Any, tuple[Any, float]] = {}
        # Requests never to try again (no load, unaligned, taken back, ...).
        self.settled: set[Any] = set()
        # Requests to retry only at this tick (a pressure skip).
        self.retry_at: dict[Any, int] = {}
        # Requests refused for room (the KV pool, or the early loads' share of
        # it): seq id -> [blocks it needs, blocks early loads behind it took
        # since]. A request behind one is loaded early only while the second is
        # below the first, so it cannot be passed for good.
        self.room_waiters: dict[Any, list[int]] = {}
        # (seq id, reason) pairs already counted: a request counts once per
        # reason however many ticks it is skipped for it.
        self._counted: set[tuple[Any, str]] = set()
        self.skips: Counter = Counter()
        self.submitted = 0
        self.submitted_total = 0
        self.aborted = 0
        self.wait_sum_s = 0.0
        self.wait_n = 0
        self.tick = 0
        self._last_log = time.monotonic()
        # This tick's pass (lookup prefetch + early tier load) already ran ahead
        # of `schedule()` (the offload load wait, `load_wait.prestart_tier_loads`).
        self._tick_pass_ran = False

    # -- once per tick ----------------------------------------------------------

    def mark_tick_pass_ran(self) -> None:
        """This tick's early-load pass runs ahead of `schedule()`: the
        `schedule()` that follows skips its own (`take_tick_pass`)."""
        self._tick_pass_ran = True

    def take_tick_pass(self) -> bool:
        """Whether `schedule()` still runs this tick's early-load pass: False
        once after `mark_tick_pass_ran`, True otherwise."""
        if self._tick_pass_ran:
            self._tick_pass_ran = False
            return False
        return True

    # -- counters -------------------------------------------------------------

    def skip(self, seq_id: Any, reason: str) -> None:
        key = (seq_id, reason)
        if key not in self._counted:
            self._counted.add(key)
            self.skips[reason] += 1

    def note_submitted(self, seq: Any) -> None:
        self.entries[seq.id] = (seq, time.monotonic())
        self.room_waiters.pop(seq.id, None)
        self.submitted += 1
        self.submitted_total += 1

    def wait_for_room(self, seq_id: Any, need: int) -> None:
        """`seq_id` was refused for room and needs `need` blocks; what early
        loads behind it took since its first refusal is kept."""
        waiter = self.room_waiters.get(seq_id)
        if waiter is None:
            self.room_waiters[seq_id] = [int(need), 0]
        else:
            waiter[0] = int(need)

    def note_prefill(self, seq_id: Any) -> None:
        """`seq_id` was put on a prefill batch: its early-load wait is over."""
        entry = self.entries.pop(seq_id, None)
        if entry is not None:
            self.wait_sum_s += time.monotonic() - entry[1]
            self.wait_n += 1

    def note_gone(self, seq_id: Any, *, aborted: bool = False) -> None:
        if self.entries.pop(seq_id, None) is not None and aborted:
            self.aborted += 1

    # -- standing down ----------------------------------------------------------

    def note_prefill_batch(self, tokens: int) -> None:
        """A prefill batch of `tokens` new tokens was scheduled."""
        self._iv_tokens += int(tokens)
        self._iv_batches += 1

    def observe(self, now: float, waiting: int) -> None:
        """Close the throughput interval once it has run, and decide the next.

        Early loading stands down for the next interval when, over the one just
        closed, the waiting queue grew while prefill throughput fell below the
        interval before: the engine is falling behind, and work early loads
        add (their allocations, their copies beside the forwards, the
        admissions they move) is the one part of it that is optional. It
        resumes once an interval no longer shows both.
        """
        if self._iv_start is None:
            self._iv_start, self._iv_waiting = now, int(waiting)
            return
        elapsed = now - self._iv_start
        if elapsed < self.interval_s:
            return
        rate = self._iv_tokens / elapsed
        grew = int(waiting) > self._iv_waiting
        fell = self._prev_rate is not None and rate < self._prev_rate
        self.step_s = elapsed / self._iv_batches if self._iv_batches else None
        was = self.backing_off
        self.backing_off = grew and fell
        if self.backing_off and not was:
            self.backoffs += 1
            logger.warning(
                "[EARLY-LOAD] standing down: waiting %d -> %d while prefill "
                "fell %.0f -> %.0f tok/s over the last %.0fs; loads start from "
                "the admission pass until that stops",
                self._iv_waiting,
                int(waiting),
                self._prev_rate,
                rate,
                elapsed,
            )
        elif was and not self.backing_off:
            logger.info(
                "[EARLY-LOAD] resuming: waiting %d -> %d, prefill %.0f tok/s",
                self._iv_waiting,
                int(waiting),
                rate,
            )
        self._prev_rate = rate
        self._iv_start, self._iv_tokens, self._iv_batches = now, 0, 0
        self._iv_waiting = int(waiting)

    def loads_stalled(self, now: float, oldest_submitted: float | None) -> bool:
        """Whether an early load in flight is late: older than the pipeline's
        depth of steps plus one, at the last interval's step time. Its fence
        waits out at most the forwards queued at its dispatch, so a load still
        out past that is not finishing within its step; more early loads would
        only add to what is not finishing."""
        if oldest_submitted is None or self.step_s is None:
            return False
        return now - oldest_submitted > (self.pipeline_depth + 1) * self.step_s

    def skip_tick(self, reason: str) -> None:
        self.tick_skips[reason] += 1

    def held_blocks(self) -> int:
        return sum(len(seq.block_table) for seq, _ in self.entries.values())

    def held_state_slots(self) -> int:
        """Active Slots the early-loaded requests hold (a hybrid's)."""
        return sum(
            len(getattr(seq, "state_slots", ())) for seq, _ in self.entries.values()
        )

    def prune(self, waiting_ids: set) -> None:
        self.settled &= waiting_ids
        self.retry_at = {k: v for k, v in self.retry_at.items() if k in waiting_ids}
        self.room_waiters = {
            k: v for k, v in self.room_waiters.items() if k in waiting_ids
        }
        self._counted = {k for k in self._counted if k[0] in waiting_ids}

    # -- reporting ------------------------------------------------------------

    def maybe_log(self, total_blocks: int, total_slots: int = 0) -> None:
        now = time.monotonic()
        if now - self._last_log < self.LOG_INTERVAL_S:
            return
        self._last_log = now
        if not (self.submitted or self.skips or self.entries or self.tick_skips):
            return
        limit = {r: self.skips[r] for r in LIMIT_REASONS}
        cond = {r: n for r, n in sorted(self.skips.items()) if r not in LIMIT_REASONS}
        ticks = {r: self.tick_skips[r] for r in TICK_REASONS}
        held = self.held_blocks()
        frac = held / total_blocks if total_blocks > 0 else 0.0
        wait_ms = 1e3 * self.wait_sum_s / self.wait_n if self.wait_n else 0.0
        logger.info(
            "[EARLY-LOAD] last %.0fs: submitted=%d (total %d) "
            "skipped_by_limit=%s skipped_by_condition=%s ticks_stood_down=%s "
            "standing_down=%d (total %d) aborted=%d "
            "| held_blocks=%d (%.1f%% of %d) held_slots=%d of %d "
            "held_requests=%d room_waiters=%d "
            "| to_prefill n=%d avg_wait=%.0fms",
            self.LOG_INTERVAL_S,
            self.submitted,
            self.submitted_total,
            limit,
            cond,
            ticks,
            int(self.backing_off),
            self.backoffs,
            self.aborted,
            held,
            100.0 * frac,
            total_blocks,
            self.held_state_slots(),
            total_slots,
            len(self.entries),
            len(self.room_waiters),
            self.wait_n,
            wait_ms,
        )
        self.tick_skips.clear()
        self.skips.clear()
        self.submitted = 0
        self.aborted = 0
        self.wait_sum_s = 0.0
        self.wait_n = 0
