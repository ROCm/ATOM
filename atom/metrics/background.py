# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Observations made off the thread that measured them.

With multiprocess storage an observation is several locked mmap stores, and
prometheus_client's lock is not reentrant: a garbage collection may start while
its thread holds it. A caller that must not wait, or runs inside a collection,
queues its observations here instead.
"""

import logging
import os
import threading
import time
from collections import deque

logger = logging.getLogger("atom")

FLUSH_INTERVAL_S = 1.0

_observer = None


class BackgroundObserver:
    """A queue of observations and the loop that makes them, once a second."""

    def __init__(self):
        self._queued = deque()
        self._has_warned = False

    def later(self, observe, *args) -> None:
        """Have the loop call ``observe(*args)``. One ``deque.append``."""
        self._queued.append((observe, args))

    def flush(self) -> None:
        """Make what is queued now; what an observation queues, by a collection it
        starts, waits for the next call. A failure loses its own observation only,
        and only the first is logged."""
        for _ in range(len(self._queued)):
            observe, args = self._queued.popleft()
            try:
                observe(*args)
            except Exception:
                if not self._has_warned:
                    self._has_warned = True
                    logger.warning("A metric was not recorded", exc_info=True)

    def run(self) -> None:
        while True:
            time.sleep(FLUSH_INTERVAL_S)
            self.flush()


def background_observer() -> BackgroundObserver | None:
    """This process's observer, its daemon thread started by the first call, or
    None without a metrics directory, where nothing could read a series."""
    global _observer
    if _observer is None and os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
        _observer = BackgroundObserver()
        threading.Thread(
            target=_observer.run, name="metrics-observer", daemon=True
        ).start()
    return _observer
