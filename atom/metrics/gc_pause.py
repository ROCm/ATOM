# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Garbage-collector pause time of an engine core or ModelRunner worker.

A collection can start while this process holds prometheus_client's
multiprocess lock, which is not reentrant. The ``gc.callbacks`` entry
therefore only queues each pause, and a daemon thread observes the queue
once a second. Kept free of torch imports: the callback runs inside any frame.
"""

import gc
import logging
import os
import threading
import time
from collections import deque

from prometheus_client import Histogram

logger = logging.getLogger("atom")

# Starts below 1 ms: young-generation pauses take tens of microseconds.
GC_PAUSE_BUCKETS = (0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0)
FLUSH_INTERVAL_S = 1.0

_installed = None


class GCPauseMetrics:
    """``atom:gc_pause_seconds`` of one process, as a ``gc.callbacks`` entry."""

    def __init__(self, process: str, *, registry=None, clock=time.perf_counter):
        pauses = Histogram(
            "atom:gc_pause_seconds",
            "Wall time of one garbage collection in an engine core or worker process, from the collector's start to its stop callback, finalizers included.",
            ["process", "generation"],
            buckets=GC_PAUSE_BUCKETS,
            registry=registry,
        )
        # One child per generation from the start, as a rate() baseline.
        self._by_generation = [
            pauses.labels(process=process, generation=str(generation))
            for generation in range(3)
        ]
        self._clock = clock
        self._started = None
        self._queued = deque()

    def __call__(self, phase: str, info: dict) -> None:
        if phase == "start":
            self._started = self._clock()
        elif self._started is not None:
            self._queued.append((info["generation"], self._clock() - self._started))
            self._started = None

    def flush(self) -> None:
        """Observe the queued pauses. Never call it from a collection."""
        while self._queued:
            generation, seconds = self._queued.popleft()
            self._by_generation[generation].observe(seconds)


def _flush_every(metrics: GCPauseMetrics, interval_s: float) -> None:
    while True:
        time.sleep(interval_s)
        try:
            metrics.flush()
        except Exception:
            logger.exception("GC pause metrics: flush failed")


def install_gc_pause_metrics(process: str) -> GCPauseMetrics | None:
    """Time this process's collections under the label ``process``.

    Once per process, and only where a multiprocess metrics directory exports
    the series (a server); without one nothing would read it. Never raises.
    """
    global _installed
    if _installed is not None:
        return _installed
    if not os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
        return None
    try:
        metrics = GCPauseMetrics(process)
        threading.Thread(
            target=_flush_every,
            args=(metrics, FLUSH_INTERVAL_S),
            name="gc-pause-metrics",
            daemon=True,
        ).start()
        gc.callbacks.append(metrics)
    except Exception as e:  # noqa: BLE001 - never fail startup over a metric
        logger.warning(f"{process}: GC pause metrics off: {e}")
        return None
    _installed = metrics
    return metrics
