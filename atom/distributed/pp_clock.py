# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Bounds on what the PP head's CLOCK_MONOTONIC reads on its other hosts.

A KV store save is stamped with its dispatch time on the head's
CLOCK_MONOTONIC, and a worker must never count the save younger than the head
does (`KVStoreOffloadConnector._dispatch_time`). On one host every process
reads that clock. A stage on another host cannot read it, but every message
it sends the head arrives after it was sent, so at the moment it was sent

    head_clock - stage_clock <= head_received_at - stage_sent_at

with no assumption on transit time and no wall clock. The head keeps, per
foreign boot, the tightest such bound, widened by `RHO` per second since it
was sampled, and maps a dispatch time onto each such host's clock as the
earliest instant it can be there (`HeadClockBounds.translate`): a worker that
counts a save's age from that stamp never counts less than the head does.

The samples ride the kv_status channel every downstream stage reports to the
head on, with a beacon while a stage has nothing to report
(`PPStageTransport.send_clock_beacon`).
"""

from __future__ import annotations

import functools
import logging
import threading

logger = logging.getLogger("atom")

# Most the rates of two hosts' CLOCK_MONOTONIC differ by, per second of the
# head's: NTP slews each by at most 500 ppm, and an undisciplined crystal is
# off by about 100 ppm.
RHO = 1e-3
_BOOT_ID_PATH = "/proc/sys/kernel/random/boot_id"
# Seconds between two `[PP-CLOCK]` summaries.
_LOG_INTERVAL_S = 60.0


@functools.cache
def boot_id() -> str | None:
    """This host's boot ID, which names the CLOCK_MONOTONIC `time.monotonic()`
    reads; None when the kernel does not say."""
    try:
        with open(_BOOT_ID_PATH) as f:
            return f.read().strip() or None
    except OSError:
        return None


class HeadClockBounds:
    """Per foreign boot, an upper bound on this clock minus that host's.

    With ``theta(t)`` = this clock - that host's clock at instant t, a message
    read there at ``s`` and here at ``r`` gives ``theta <= r - s`` when it was
    sent; since the two clocks' rates differ by at most `RHO`, at this clock's
    reading ``d`` then ``theta <= (r - s) + RHO * |d - r|``. Of two samples,
    the one tighter at the later's receipt stays tighter: both widen alike.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # boot -> (bound, read here at, samples): this clock - that host's
        # <= bound at that reading of this clock.
        self._bounds: dict[str, tuple[float, float, int]] = {}
        self._next_log_at = 0.0

    def observe(
        self, boot: str | None, sent_at: float, received_at: float, source: str = ""
    ) -> None:
        """A message from host ``boot``, read there at ``sent_at`` before it
        was sent, and here at ``received_at`` after it arrived. ``source``
        names the sender in the log."""
        if boot is None or boot == boot_id():
            return
        bound, received_at = float(received_at) - float(sent_at), float(received_at)
        with self._lock:
            old = self._bounds.get(boot)
            samples = 1 if old is None else old[2] + 1
            if old is None or bound < old[0] + RHO * abs(received_at - old[1]):
                self._bounds[boot] = (bound, received_at, samples)
            else:
                self._bounds[boot] = (old[0], old[1], samples)
        if old is None:
            logger.info(
                "[PP-CLOCK] first bound on boot %s (%s): head clock - its clock "
                "<= %.6f s; saves dispatched from now on are stamped for it",
                boot,
                source or "a later stage",
                bound,
            )
        self._maybe_log(received_at)

    def translate(self, at: float) -> dict[str, float]:
        """``at`` (this clock) on the clock of every foreign host it holds a
        bound for, boot ID -> seconds, each never later than the instant this
        clock reads ``at`` there. This host's own clock is not listed."""
        with self._lock:
            return {
                boot: at - bound - RHO * abs(at - sampled_at)
                for boot, (bound, sampled_at, _) in self._bounds.items()
            }

    def bounds(self) -> dict[str, float]:
        """Per foreign boot, the tightest bound sampled (seconds)."""
        with self._lock:
            return {boot: entry[0] for boot, entry in self._bounds.items()}

    def _maybe_log(self, now: float) -> None:
        if now < self._next_log_at:
            return
        self._next_log_at = now + _LOG_INTERVAL_S
        with self._lock:
            entries = sorted(self._bounds.items())
        for boot, (bound, sampled_at, samples) in entries:
            age = max(0.0, now - sampled_at)
            logger.info(
                "[PP-CLOCK] boot %s: bound %.6f s, sampled %.1f s ago (widened "
                "%.3f ms since), %d samples",
                boot,
                bound,
                age,
                RHO * age * 1000,
                samples,
            )


# The head process's bounds, fed by `PPStageTransport` as it reads each
# downstream stage's kv_status messages.
BOUNDS = HeadClockBounds()


__all__ = ["BOUNDS", "RHO", "HeadClockBounds", "boot_id"]
