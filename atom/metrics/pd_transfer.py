# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""P/D producer send phases (`atom:pd_send_phase_seconds`): the Mooncake send
worker that runs a write request times it, the background observer observes it."""

from __future__ import annotations

import time
from collections.abc import Callable
from itertools import pairwise

from prometheus_client import CollectorRegistry, Histogram

from atom.metrics.background import BackgroundObserver
from atom.metrics.histogram import LATENCY_BUCKETS

# The shared bounds up to 10 s, made finer, then 30 s and the producer's transfer
# deadline (PD_TRANSFER_DEADLINE_S), after which it starts no write.
SEND_PHASE_BUCKETS = tuple(
    sorted(
        {bound for bound in LATENCY_BUCKETS if bound <= 10}
        | {0.0005, 0.015, 0.03, 0.075, 0.15, 0.3, 0.75, 30, 120}
    )
)

# Back to back from the listener's receipt; each ends where the next begins.
SEND_PHASES = ("queue", "lookup", "write", "notify")

_SEND_PHASE_HELP = (
    "One P/D producer write request by phase. queue: listener receipt to a send "
    "worker taking it. lookup: until the worker starts the transfer, including the "
    "wait for the saved prefill (at PP: for the stage to hold the source) and the "
    "KV-ready wait in a send process. write: "
    "the whole transfer: planning, every RDMA write and, for a staged send, the "
    "gathers, the slot and credit waits and, in process, the KV-ready wait. "
    "notify: the synchronous write-done. total: receipt to the end of notify, or, "
    "all that a failed send observes, to the failure. "
    "Chunked transfers, early handoff included, are not measured."
)


def _send_phase_histogram(registry: CollectorRegistry | None) -> Histogram:
    return Histogram(
        "atom:pd_send_phase_seconds",
        _SEND_PHASE_HELP,
        ["dp_rank", "pp_rank", "tp_rank", "phase", "outcome"],
        buckets=SEND_PHASE_BUCKETS,
        registry=registry,
    )


# One parent per process: two parents' children of one label set would each
# keep their own count and overwrite each other's multiprocess file.
_SEND_PHASE_SECONDS = _send_phase_histogram(None)


class SendTimer:
    """One write request's phase boundaries on the monotonic clock.

    ``received_at`` is the listener's receipt.
    Construction ends the queue phase and each `mark` ends the next one."""

    def __init__(
        self,
        received_at: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self.marks = [received_at, clock()]

    def mark(self) -> None:
        """End the next phase now."""
        self.marks.append(self._clock())


class PDSendMetrics:
    """One producer rank's `atom:pd_send_phase_seconds` series, observed by
    ``observer``; nothing is recorded without one.

    ``registry=None`` shares the process's one parent (native multiprocess
    storage); tests pass an isolated `CollectorRegistry`."""

    def __init__(
        self,
        observer: BackgroundObserver | None,
        *,
        dp_rank: int,
        pp_rank: int,
        tp_rank: int,
        registry: CollectorRegistry | None = None,
    ) -> None:
        self._observer = observer
        self._histogram = (
            _SEND_PHASE_SECONDS if registry is None else _send_phase_histogram(registry)
        )
        self.ranks = {
            "dp_rank": str(dp_rank),
            "pp_rank": str(pp_rank),
            "tp_rank": str(tp_rank),
        }
        self._children: dict[tuple[str, str], Histogram] = {}
        if observer is not None:
            self._child("total", "failed")  # from zero: a rate needs the baseline

    def _child(self, phase: str, outcome: str) -> Histogram:
        """One series, exported from its first use."""
        child = self._children.get((phase, outcome))
        if child is None:
            child = self._histogram.labels(**self.ranks, phase=phase, outcome=outcome)
            self._children[phase, outcome] = child
        return child

    def record(self, timer: SendTimer, ok: bool) -> None:
        """Queue a send that just ended: every phase of an ok one, the time to
        its failure of a failed one."""
        if self._observer is None:
            return
        if not ok:
            timer.mark()
        self._observer.later(self._observe, timer.marks, ok)

    def _observe(self, marks: list[float], ok: bool) -> None:
        outcome = "ok" if ok else "failed"
        self._child("total", outcome).observe(marks[-1] - marks[0])
        if ok:
            for phase, (start, end) in zip(SEND_PHASES, pairwise(marks), strict=True):
                self._child(phase, outcome).observe(end - start)
