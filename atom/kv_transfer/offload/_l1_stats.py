# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Always-on, log-only timing aggregates of the host-tier load path.

A load's wall time has three parts that the scheduler's ``parked`` gauge lumps
together: the wait in the worker's single load thread's queue, the thread's
own work (gets + unpack enqueue), and the tail until the GPU has actually run
the unpacks (they sit behind the forward step in flight on the same stream)
and the engine has read the completion. Each process keeps one `Aggregate`
per quantity and logs ``n / mean / p50 / p90 / max`` once a minute, on the
next observation after the minute is over. No state is shared between
processes and nothing here can fail a request: `add` swallows its own errors.
"""

from __future__ import annotations

import logging
import threading
import time

logger = logging.getLogger("atom")

_INTERVAL_S = 60.0


class Aggregate:
    """Seconds (or any float) observed since the last log line."""

    def __init__(self, name: str, unit: str = "s") -> None:
        self.name = name
        self.unit = unit
        self._lock = threading.Lock()
        self._values: list[float] = []
        self._next_log = time.monotonic() + _INTERVAL_S
        self._total_n = 0

    def add(self, value: float) -> None:
        try:
            now = time.monotonic()
            with self._lock:
                self._values.append(float(value))
                if now < self._next_log:
                    return
                values, self._values = self._values, []
                self._next_log = now + _INTERVAL_S
                self._total_n += len(values)
                total = self._total_n
            values.sort()
            n = len(values)
            logger.info(
                "[L1-STAT] %s last %.0fs: n=%d (total %d) mean=%.3f%s p50=%.3f p90=%.3f max=%.3f",
                self.name,
                _INTERVAL_S,
                n,
                total,
                sum(values) / n,
                self.unit,
                values[n // 2],
                values[min(n - 1, int(n * 0.9))],
                values[-1],
            )
        except Exception:  # log-only; never touches a request
            logger.debug("[L1-STAT] %s: observation dropped", self.name, exc_info=True)


# Engine process: a request's time in the parked-for-load state (park -> resume).
PARKED = Aggregate("park")
# TP worker processes (rank 0 logs): submit -> load thread starts; the thread's work; thread end -> completion
# reported (unpacks run on the forward stream); submit -> completion reported.
LOAD_QUEUE = Aggregate("load_queue")
LOAD_WORK = Aggregate("load_work")
LOAD_TAIL = Aggregate("load_tail")
LOAD_TOTAL = Aggregate("load_total")


# Engine process: where the parked time of one load goes (same request id, this process's CLOCK_MONOTONIC).
# `park` -> the request was parked for its load; `quorum` -> the scheduler's connector saw every TP rank's completion
# (the load has landed); `resume` -> the request was SCHEDULED into a prefill batch (that is where the parked counter
# drops: a loaded request keeps counting as parked until a prefill admission takes it).
#   park_to_landed  = data path incl. dispatch, load queue and all ranks;  landed_to_admit = wait for a prefill admission.
SEG_PARK_LANDED = Aggregate("park_to_landed")
SEG_LANDED_ADMIT = Aggregate("landed_to_prefill_admit")
_MARK_LOCK = threading.Lock()
_MARKS: dict = {}


def mark(request_id, stage: str) -> None:
    """Stamp ``stage`` ('park' | 'quorum' | 'resume') of one load; on 'resume' fold the segments into the aggregates."""
    try:
        now = time.monotonic()
        key = str(request_id)
        with _MARK_LOCK:
            if len(_MARKS) > 8192:
                _MARKS.clear()
            d = _MARKS.setdefault(key, {})
            d[stage] = now
            if stage != "resume":
                return
            d = _MARKS.pop(key)
        if "park" in d and "quorum" in d:
            SEG_PARK_LANDED.add(d["quorum"] - d["park"])
        if "quorum" in d:
            SEG_LANDED_ADMIT.add(now - d["quorum"])
    except Exception:  # log-only
        logger.debug("[L1-STAT] mark(%s, %s) dropped", request_id, stage, exc_info=True)
