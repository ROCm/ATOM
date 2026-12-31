# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Soft seat cap (ATOM_SCHED_SOFT_SEAT_CAP, 0 = off): new requests take a seat
only below the cap unless the waiting queue escapes it. The scheduler fixes
one seat limit per step (`start_step`) and reads it as `limit`; without the
cap every seat up to `max_num_seqs` is open."""

from __future__ import annotations

import dataclasses
import logging
import time
from collections.abc import Iterable
from itertools import islice
from typing import Any

from atom.model_engine.prefill_order import dp_or_pd_refusal
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.utils import envs

logger = logging.getLogger("atom")


@dataclasses.dataclass
class SoftSeatCapStats:
    """What the once-a-minute [soft seat cap] line reports."""

    last_log: float
    held_s: float = 0.0  # closed holds
    held_since: float | None = None  # the open hold's start
    held_passes: int = 0
    passes_escaped: int = 0
    seats_past_cap: int = 0
    seats_past_tier2: int = 0
    seats_by_decoded: int = 0  # of seats_past_cap, opened by the decoded escape


class SoftSeatCap:
    """The seat limit admission uses, its escapes and their counters."""

    def __init__(
        self,
        max_num_seqs: int,
        cap: int,
        escape_wait_ms: float,
        escape_depth: int,
        escape_decoded_tokens: int,
        tier2_cap: int,
        tier2_wait_ms: float,
    ) -> None:
        self.max_num_seqs = max_num_seqs
        self.cap = cap
        self.escape_wait_s = escape_wait_ms / 1000.0
        self.escape_depth = escape_depth
        self.escape_decoded_tokens = escape_decoded_tokens
        self.tier2_cap = tier2_cap
        self.tier2_wait_s = tier2_wait_ms / 1000.0
        self.stats = SoftSeatCapStats(last_log=time.time())
        # This step's seat limit, the escape that set it and the seats held
        # when it was fixed (`start_step`).
        self.limit = cap
        self._why: str | None = None
        self._seats_before = 0
        tier2 = ""
        if tier2_cap:
            tier2 = f"; an escape opens seats up to {tier2_cap}, the rest " + (
                f"once the oldest request has waited {tier2_wait_ms:.0f} ms"
                if tier2_wait_ms > 0
                else "never"
            )
        logger.info(
            "Soft seat cap: new requests admitted below %d seats (max_num_seqs "
            "%d) unless the oldest waiting request has waited >= %.0f ms, >= %d "
            "requests wait, or every running request decoded >= %d tokens "
            "(0 = that escape off)%s",
            cap,
            max_num_seqs,
            escape_wait_ms,
            escape_depth,
            escape_decoded_tokens,
            tier2,
        )

    def seat_cap(self, sched: Any) -> tuple[int, str | None]:
        """Seats new requests may fill now, and the escape that opened seats
        past the cap ("depth" / "age" / "decoded", None when held). The
        escapes read the scheduler's admittable waiting prefills
        (`_waiting_prefills`, `_oldest_waiting_prefill_age_ms`). With a second
        tier an escape opens seats up to it only; the rest open once the
        oldest waiting request has waited the tier-2 wait (0 = never). A
        preempted request keeps its arrival time, so back in the queue it
        usually trips the age escape. Pure: no state changes."""
        age_s = None
        if self.tier2_cap and self.tier2_wait_s > 0:
            age_s = sched._oldest_waiting_prefill_age_ms() / 1000.0
            if age_s >= self.tier2_wait_s:
                return self.max_num_seqs, "age"
        depth = self.escape_depth
        if depth and sum(1 for _ in islice(sched._waiting_prefills(), depth)) == depth:
            why = "depth"
        elif (
            self.escape_wait_s > 0
            and (
                sched._oldest_waiting_prefill_age_ms() / 1000.0
                if age_s is None
                else age_s
            )
            >= self.escape_wait_s
        ):
            why = "age"
        elif next(sched._waiting_prefills(), None) is not None and self.decoded_escape(
            sched.running
        ):
            why = "decoded"
        else:
            return self.cap, None
        return self.tier2_cap or self.max_num_seqs, why

    def decoded_escape(self, running: Iterable[Sequence]) -> bool:
        """Whether every running request has committed at least
        `escape_decoded_tokens` tokens, speculative placeholders not counted
        (False when off or none runs). An aborted request stays in `running`
        until reclaimed; it does not count."""
        need = self.escape_decoded_tokens
        if need <= 0:
            return False
        running = [s for s in running if s.status == SequenceStatus.RUNNING]
        return bool(running) and all(
            s.num_completion_tokens - s.num_placeholder_tokens >= need for s in running
        )

    def start_step(self, sched: Any) -> None:
        """Fix this step's seat limit (`limit`), before the step reads it."""
        self.limit, self._why = self.seat_cap(sched)
        self._seats_before = len(sched.running)

    def end_step(self, sched: Any) -> None:
        """Count the step: held when the limit was below `max_num_seqs`, the
        seats were full at it and an admittable request still waits (whether
        Phase 2 stopped at it or the admit policy held the pass), and only
        seats actually taken past the cap. One log line a minute."""
        st, now = self.stats, time.time()
        after = len(sched.running)
        held = (
            self.limit < self.max_num_seqs
            and after >= self.limit
            and next(sched._waiting_prefills(), None) is not None
        )
        if held:
            st.held_passes += 1
            if st.held_since is None:
                st.held_since = now
        elif st.held_since is not None:
            st.held_s += now - st.held_since
            st.held_since = None
        if self.limit > self.cap:
            st.passes_escaped += 1
        past = max(0, after - max(self.cap, self._seats_before))
        st.seats_past_cap += past
        if self._why == "decoded":
            st.seats_by_decoded += past
        if self.tier2_cap:
            st.seats_past_tier2 += max(
                0, after - max(self.tier2_cap, self._seats_before)
            )
        if now - st.last_log < 60.0:
            return
        st.last_log = now
        held_s = st.held_s + (now - st.held_since if st.held_since is not None else 0)
        logger.info(
            "[soft seat cap] cap %d / max %d: held %.1f s over %d passes, passes "
            "escaped %d, seats past the cap %d (past tier 2: %d, by decoded "
            "tokens only: %d)",
            self.cap,
            self.max_num_seqs,
            held_s,
            st.held_passes,
            st.passes_escaped,
            st.seats_past_cap,
            st.seats_past_tier2,
            st.seats_by_decoded,
        )


def choose_soft_seat_cap(config: Any, max_num_seqs: int) -> SoftSeatCap | None:
    """The soft seat cap ATOM_SCHED_SOFT_SEAT_CAP asks for, None when unset.
    Refuses at startup a value out of range and the servers it does not apply
    to."""
    cap = envs.ATOM_SCHED_SOFT_SEAT_CAP
    if cap == 0:
        return None
    if not 0 < cap < max_num_seqs:
        raise ValueError(
            f"ATOM_SCHED_SOFT_SEAT_CAP must be below --max-num-seqs "
            f"({max_num_seqs}) and positive, or 0 (off); got {cap}"
        )
    tier2 = envs.ATOM_SCHED_SOFT_SEAT_TIER2
    if tier2 and not cap < tier2 < max_num_seqs:
        raise ValueError(
            f"ATOM_SCHED_SOFT_SEAT_TIER2 must be above ATOM_SCHED_SOFT_SEAT_CAP "
            f"({cap}) and below --max-num-seqs ({max_num_seqs}), or 0 (off); "
            f"got {tier2}"
        )
    values = {
        "ATOM_SCHED_SOFT_SEAT_ESCAPE_WAIT_MS": envs.ATOM_SCHED_SOFT_SEAT_ESCAPE_WAIT_MS,
        "ATOM_SCHED_SOFT_SEAT_ESCAPE_DEPTH": envs.ATOM_SCHED_SOFT_SEAT_ESCAPE_DEPTH,
        "ATOM_SCHED_SOFT_SEAT_ESCAPE_DECODED_TOKENS": (
            envs.ATOM_SCHED_SOFT_SEAT_ESCAPE_DECODED_TOKENS
        ),
        "ATOM_SCHED_SOFT_SEAT_TIER2_WAIT_MS": envs.ATOM_SCHED_SOFT_SEAT_TIER2_WAIT_MS,
    }
    for name, value in values.items():
        if value < 0:
            raise ValueError(f"{name} must be 0 (off) or positive; got {value}")
    if config.enable_rapidserve:
        # Neither of its schedulers (`PrefillScheduler`, `DecodeScheduler`)
        # reads the admission seat limit.
        refusal = "--enable-rapidserve"
    elif config.pipeline_parallel_size > 1:
        # Not run with micro-batches in flight.
        refusal = "pipeline parallelism (PP > 1)"
    else:
        # DP: each rank's cap reads its own clock and queue, so ranks open
        # seats on different passes; not run. P/D: a landed receive stays
        # WAITING_FOR_REMOTE_KVS, which the escapes do not see, and mixed
        # batching promotes receives past any seat limit.
        refusal = dp_or_pd_refusal(config)
        if refusal is None:
            return SoftSeatCap(
                max_num_seqs,
                cap,
                escape_wait_ms=envs.ATOM_SCHED_SOFT_SEAT_ESCAPE_WAIT_MS,
                escape_depth=envs.ATOM_SCHED_SOFT_SEAT_ESCAPE_DEPTH,
                escape_decoded_tokens=envs.ATOM_SCHED_SOFT_SEAT_ESCAPE_DECODED_TOKENS,
                tier2_cap=tier2,
                tier2_wait_ms=envs.ATOM_SCHED_SOFT_SEAT_TIER2_WAIT_MS,
            )
    raise ValueError(
        f"ATOM_SCHED_SOFT_SEAT_CAP does not apply with {refusal}; unset it"
    )
