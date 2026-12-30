# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""P/D producer send phases (`atom:pd_send_phase_seconds`), observed by the
Mooncake send worker that runs each write request, after its write-done."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from itertools import pairwise

from prometheus_client import CollectorRegistry, Histogram

logger = logging.getLogger("atom")

# Finer than LATENCY_BUCKETS from 15 to 75 ms; the top bound is the producer's
# transfer deadline (PD_TRANSFER_DEADLINE_S).
SEND_PHASE_BUCKETS = (
    0.0005,
    0.001,
    0.002,
    0.005,
    0.01,
    0.015,
    0.02,
    0.03,
    0.05,
    0.075,
    0.1,
    0.15,
    0.2,
    0.3,
    0.5,
    0.75,
    1.0,
    2.0,
    5.0,
    10.0,
    30.0,
    120.0,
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
    "notify: the synchronous write-done. total: receipt to the last phase that "
    "ended, or to the failure. "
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
        self._marks = [received_at, clock()]

    def mark(self) -> None:
        """End the next phase now."""
        self._marks.append(self._clock())

    def phases(self, ok: bool) -> dict[str, float]:
        """Seconds of each phase that ended, and ``total`` from receipt to the
        last of them, or, for a failed send, to now."""
        marks = self._marks
        seconds = dict(zip(SEND_PHASES, (b - a for a, b in pairwise(marks))))
        seconds["total"] = (marks[-1] if ok else self._clock()) - marks[0]
        return seconds


class PDSendMetrics:
    """One producer rank's `atom:pd_send_phase_seconds` series.

    ``registry=None`` shares the process's one parent (native multiprocess
    storage); tests pass an isolated `CollectorRegistry`."""

    def __init__(
        self,
        *,
        dp_rank: int,
        pp_rank: int,
        tp_rank: int,
        registry: CollectorRegistry | None = None,
    ) -> None:
        self._histogram = (
            _SEND_PHASE_SECONDS if registry is None else _send_phase_histogram(registry)
        )
        self.ranks = {
            "dp_rank": str(dp_rank),
            "pp_rank": str(pp_rank),
            "tp_rank": str(tp_rank),
        }
        self._children: dict[tuple[str, str], Histogram] = {}
        self._child("total", "failed")  # from zero: a rate needs the baseline
        self._warned = False

    def _child(self, phase: str, outcome: str) -> Histogram:
        """One series, exported from its first use."""
        child = self._children.get((phase, outcome))
        if child is None:
            child = self._histogram.labels(**self.ranks, phase=phase, outcome=outcome)
            self._children[(phase, outcome)] = child
        return child

    def record(self, timer: SendTimer, ok: bool) -> None:
        """Observe one send's phases. Never raises: a send outlives its metrics."""
        outcome = "ok" if ok else "failed"
        try:
            for phase, seconds in timer.phases(ok).items():
                self._child(phase, outcome).observe(seconds)
        except Exception:
            if not self._warned:
                self._warned = True
                logger.warning("P/D send phase metrics not recorded", exc_info=True)
