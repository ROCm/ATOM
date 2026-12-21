# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Prefill pull: a rank tells its router how much prefill it can take.

With `ATOM_PREFILL_PULL` a rank reports, after every `schedule()` and while it
is idle, the prefill tokens it can take before its next steps are full
(`pull_room`). The report leaves while the step's forward runs, so the requests
it asks for arrive before the next `schedule()`.

The CoreManager keeps each rank's last report in a `PullLedger`, which takes out
what was sent to the rank after that report was made. A gRPC Session sends the
result to a router that pulls (atomesh `--prefill-policy pull`).

No torch, no zmq: the engine thread, the CoreManager and unit tests import it.
"""

from __future__ import annotations

import threading
from collections import deque
from typing import NamedTuple

from atom.model_engine.prefill_backlog import prefill_backlog


def pull_room(scheduler, scheduled: int, horizon: float) -> tuple[int, int, int]:
    """(room, slots, left) of a rank whose `scheduler` just scheduled a step of
    `scheduled` prefill tokens (0: no step runs).

    `left` is the rank's prefill backlog, the step about to run included. `room`
    is what `horizon` steps of `max_num_batched_tokens` leave once the backlog
    that follows this step is taken out: at 1.0 the rank asks for what fills its
    next step. `slots` is the requests it can still hold.
    """
    left = prefill_backlog(scheduler)
    after = max(0, left - scheduled)
    room = max(0, int(horizon * scheduler.max_num_batched_tokens) - after)
    held = len(scheduler.running) + len(scheduler.waiting)
    return room, max(0, scheduler.max_num_seqs - held), left


def scheduled_prefill_tokens(result) -> int:
    """Prefill tokens of the step `schedule()` returned as `result`: 0 for none,
    which the schedulers return as `None` or as `(None, {})`."""
    batch = result[0] if isinstance(result, tuple) else result
    return 0 if batch is None else int(batch.total_tokens_num_prefill)


def pull_charge(prompt_tokens: int, kv_transfer_params) -> int:
    """Prefill tokens a request counts for until its rank reports it: its prompt
    less the prefix its router expects the rank to reuse
    (`kv_transfer_params["est_cached_tokens"]`)."""
    est = None
    if isinstance(kv_transfer_params, dict):
        est = kv_transfer_params.get("est_cached_tokens")
    if isinstance(est, bool) or not isinstance(est, int) or est <= 0:
        return max(0, prompt_tokens)
    return max(0, prompt_tokens - est)


def seq_charge(seq) -> int:
    """`pull_charge` of a Sequence."""
    tokens = int(getattr(seq, "num_prompt_tokens", 0) or 0)
    return pull_charge(tokens, getattr(seq, "kv_transfer_params", None))


class RankPull(NamedTuple):
    """What one rank can take now."""

    rank: int
    want_tokens: int  # prefill tokens
    want_requests: int
    # Prefill tokens it has not computed, those on their way to it included.
    backlog_tokens: int


class PullLedger:
    """Each rank's last pull report, less what was sent to it since.

    A rank's report says how many requests it had ingested when it was made. The
    ledger counts the requests sent to each rank, in send order, which is the
    order the rank ingests them: the ones past the report's count are on their
    way, and their charges come off what the rank asked for.

    Its own lock: the CoreManager's output threads report, the threads that add
    requests send, and a gRPC Session reads.
    """

    def __init__(self, n_ranks: int) -> None:
        self._lock = threading.Lock()
        # (ingested, room, slots, left), or None until the rank reports.
        self._report: list[tuple[int, int, int, int] | None] = [None] * n_ranks
        self._sent = [0] * n_ranks
        # The charges of the requests sent after the rank's last report.
        self._unseen: list[deque[int]] = [deque() for _ in range(n_ranks)]
        self._unseen_tokens = [0] * n_ranks

    def note_sent(self, rank: int, seqs) -> None:
        """`seqs` were just sent to `rank`, in this order."""
        with self._lock:
            unseen = self._unseen[rank]
            for seq in seqs:
                charge = seq_charge(seq)
                unseen.append(charge)
                self._unseen_tokens[rank] += charge
            self._sent[rank] += len(seqs)
            self._pop_seen(rank)

    def on_report(
        self, rank: int, ingested: int, room: int, slots: int, left: int
    ) -> None:
        with self._lock:
            self._report[rank] = (int(ingested), int(room), int(slots), int(left))
            self._pop_seen(rank)

    def _pop_seen(self, rank: int) -> None:
        """Drop the sent requests the rank's last report already counts."""
        report = self._report[rank]
        if report is None:
            return
        unseen = self._unseen[rank]
        target = min(report[0], self._sent[rank])
        while unseen and self._sent[rank] - len(unseen) < target:
            self._unseen_tokens[rank] -= unseen.popleft()

    def snapshot(self) -> list[RankPull]:
        """What each rank that has reported can take now."""
        with self._lock:
            pulls = []
            for rank, report in enumerate(self._report):
                if report is None:
                    continue
                _, room, slots, left = report
                on_the_way = self._unseen_tokens[rank]
                pulls.append(
                    RankPull(
                        rank,
                        max(0, room - on_the_way),
                        max(0, slots - len(self._unseen[rank])),
                        left + on_the_way,
                    )
                )
            return pulls
