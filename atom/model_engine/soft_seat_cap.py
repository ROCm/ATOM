# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Soft seat cap (ATOM_MNS_SOFT, 0 = off): new requests take a seat only below
the cap unless the waiting queue escapes it. The scheduler reads it through
`Scheduler._admission_seat_cap`; without it every seat up to `max_num_seqs`
is open."""

from __future__ import annotations

import logging
import time
from collections.abc import Collection, Iterable, Iterator
from itertools import islice
from typing import Any

from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.utils import envs

logger = logging.getLogger("atom")


class SoftSeatCap:
    """The seat limit admission uses, its escapes and the [MNS soft] counters."""

    def __init__(self, max_num_seqs: int, soft: int) -> None:
        self.max_num_seqs = max_num_seqs
        self.soft = soft
        self.escape_s = max(0.0, envs.ATOM_MNS_ESCAPE_WAIT_MS) / 1000.0
        self.escape_depth = max(0, envs.ATOM_MNS_ESCAPE_DEPTH)
        self.escape_decoded = max(0, envs.ATOM_MNS_ESCAPE_DECODED_TOKENS)
        soft2 = envs.ATOM_MNS_SOFT2
        self.soft2 = soft2 if soft < soft2 < max_num_seqs else 0
        self.escape2_s = max(0.0, envs.ATOM_MNS_ESCAPE2_WAIT_MS) / 1000.0
        self.stats = {
            "held_s": 0.0,
            "since": None,
            "blocks": 0,
            "escapes": 0,
            "escapes2": 0,
            "decoded": 0,
            "passes_escaped": 0,
            "last_log": time.time(),
        }
        tier2 = ""
        if self.soft2:
            tier2 = f"; an escape opens seats up to {self.soft2}, the rest " + (
                f"once the oldest request has waited {self.escape2_s * 1e3:.0f} ms"
                if self.escape2_s > 0
                else "never"
            )
        logger.info(
            "Soft seat cap: new requests admitted below %d seats (max_num_seqs "
            "%d) unless the oldest waiting request has waited >= %.0f ms, >= %d "
            "requests wait, or every running request decoded >= %d tokens "
            "(0 = that escape off)%s",
            soft,
            max_num_seqs,
            self.escape_s * 1e3,
            self.escape_depth,
            self.escape_decoded,
            tier2,
        )

    def seat_cap(
        self, waiting: Collection[Sequence], running: Iterable[Sequence]
    ) -> tuple[int, str | None]:
        """Seats new requests may fill now, and the escape that opened seats
        past the soft cap ("depth" / "age" / "decoded", None when held). With a
        second tier an escape opens seats up to `ATOM_MNS_SOFT2` only; the rest
        open once the oldest waiting request has waited
        `ATOM_MNS_ESCAPE2_WAIT_MS` (0 = never). A preempted request keeps its
        arrival time, so back in the queue it usually trips the age escape and
        takes a seat again. Pure: no state changes. The depth escape stops at
        the `ATOM_MNS_ESCAPE_DEPTH`-th waiting request (status WAITING), so it
        reads the whole queue when fewer are waiting; the age escapes always
        read the whole queue."""

        def ready() -> Iterator[Sequence]:
            return (s for s in waiting if s.status == SequenceStatus.WAITING)

        def age() -> float:
            arrived = [s.arrive_time for s in ready() if s.arrive_time > 0]
            return time.time() - min(arrived) if arrived else 0.0

        age_s = None
        if self.soft2 and self.escape2_s > 0:
            age_s = age()
            if age_s >= self.escape2_s:
                return self.max_num_seqs, "age"
        depth = self.escape_depth
        if depth and sum(1 for _ in islice(ready(), depth)) == depth:
            why = "depth"
        elif self.escape_s > 0 and (age() if age_s is None else age_s) >= self.escape_s:
            why = "age"
        elif next(ready(), None) is not None and self.decoded_escape(running):
            why = "decoded"
        else:
            return self.soft, None
        return self.soft2 or self.max_num_seqs, why

    def decoded_escape(self, running: Iterable[Sequence]) -> bool:
        """Whether every running request has committed at least
        `ATOM_MNS_ESCAPE_DECODED_TOKENS` tokens, speculative placeholders not
        counted (False when off or none runs)."""
        n = self.escape_decoded
        if n <= 0:
            return False
        running = [s for s in running if s.status == SequenceStatus.RUNNING]
        return bool(running) and all(
            s.num_completion_tokens - s.num_placeholder_tokens >= n for s in running
        )

    def note_pass(
        self, held: bool, cap: int, why: str | None, before: int, after: int
    ) -> None:
        """One admission pass: `held` when a request stopped at the soft cap,
        `before` / `after` the requests holding a seat around it, so only seats
        actually taken past the cap count. One log line a minute."""
        st, now = self.stats, time.time()
        if held:
            st["blocks"] += 1
            if st["since"] is None:
                st["since"] = now
        elif st["since"] is not None:
            st["held_s"] += now - st["since"]
            st["since"] = None
        if cap > self.soft:
            st["passes_escaped"] += 1
        past = max(0, after - max(self.soft, before))
        st["escapes"] += past
        if why == "decoded":
            st["decoded"] += past
        if self.soft2:
            st["escapes2"] += max(0, after - max(self.soft2, before))
        if now - st["last_log"] < 60.0:
            return
        st["last_log"] = now
        held_s = st["held_s"] + (now - st["since"] if st["since"] is not None else 0)
        logger.info(
            "[MNS soft] cap %d / max %d: held %.1f s, stops %d, passes escaped %d, "
            "seats past the cap %d (past tier 2: %d, by decoded tokens only: %d)",
            self.soft,
            self.max_num_seqs,
            held_s,
            st["blocks"],
            st["passes_escaped"],
            st["escapes"],
            st["escapes2"],
            st["decoded"],
        )


def choose_soft_seat_cap(config: Any, max_num_seqs: int) -> SoftSeatCap | None:
    """The soft seat cap ATOM_MNS_SOFT asks for, None when off (unset, or not
    below `max_num_seqs`). Refuses at startup the servers it does not apply to."""
    soft = envs.ATOM_MNS_SOFT
    if not 0 < soft < max_num_seqs:
        return None
    if config.enable_rapidserve:
        # Neither of its schedulers (`PrefillScheduler`, `DecodeScheduler`)
        # reads the admission seat cap.
        refusal = "--enable-rapidserve"
    elif config.parallel_config.data_parallel_size > 1:
        # Each rank's cap reads its own clock and queue, so ranks open seats
        # on different passes; not run.
        refusal = "data parallelism (DP > 1)"
    elif config.pipeline_parallel_size > 1:
        # Not run with micro-batches in flight.
        refusal = "pipeline parallelism (PP > 1)"
    else:
        from atom.kv_transfer.disaggregation.factory import (
            PD_TRANSFER_BACKENDS,
            KVConnectorFactory,
        )

        # A landed receive stays WAITING_FOR_REMOTE_KVS, which the escapes do
        # not see, and mixed batching promotes receives past any seat cap.
        if not any(
            name in PD_TRANSFER_BACKENDS
            for name, _ in KVConnectorFactory.leaf_connectors(config) or ()
        ):
            return SoftSeatCap(max_num_seqs, soft)
        refusal = "prefill/decode disaggregation (a P/D transfer connector)"
    raise ValueError(f"ATOM_MNS_SOFT does not apply with {refusal}; unset it")
