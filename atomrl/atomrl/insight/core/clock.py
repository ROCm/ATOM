# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Clock readings, cross-host offset estimates and interpolation between calibrations.

Every event records its process's wall and monotonic clocks, so each event is
a clock anchor for its host. A remote host's wall clock can differ from the
controller's and drift, so each remote host is calibrated at the start and
then periodically; analyzers interpolate between calibrations.
"""

from __future__ import annotations

import bisect
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

# How often a remote host is recalibrated, and with how many probes.
CALIBRATION_INTERVAL_S = 300.0
PROBES_PER_CALIBRATION = 5


def now_ns() -> tuple[int, int]:
    """Return this process's ``(wall, monotonic)`` clocks in nanoseconds."""
    return time.time_ns(), time.monotonic_ns()


@dataclass(frozen=True)
class OffsetEstimate:
    """A remote wall clock's offset from the local one.

    Attributes:
        offset_ns: ``remote - local``.
        uncertainty_ns: Half the probe's round trip.
        local_wall_ns: The local wall time at the probe's midpoint.
    """

    offset_ns: int
    uncertainty_ns: int
    local_wall_ns: int


def estimate_offset(sent_ns: int, remote_ns: int, received_ns: int) -> OffsetEstimate:
    """Estimate an offset from one probe: ``remote - (sent + received) / 2``.

    Args:
        sent_ns: Local wall time when the probe was sent.
        remote_ns: The remote host's wall time in its reply.
        received_ns: Local wall time when the reply arrived.
    """
    if received_ns < sent_ns:
        raise ValueError("a probe can't arrive before it was sent")
    midpoint = (sent_ns + received_ns) // 2
    return OffsetEstimate(
        offset_ns=remote_ns - midpoint,
        uncertainty_ns=(received_ns - sent_ns) // 2,
        local_wall_ns=midpoint,
    )


def calibrate(
    probe: Callable[[], int],
    probes: int = PROBES_PER_CALIBRATION,
    clock: Callable[[], int] = time.time_ns,
) -> OffsetEstimate:
    """Run several probes and keep the one with the smallest uncertainty.

    Args:
        probe: Returns the remote host's wall time in nanoseconds.
        probes: How many probes to send.
        clock: The local wall clock.
    """
    best: OffsetEstimate | None = None
    for _ in range(max(1, probes)):
        sent = clock()
        remote = probe()
        received = clock()
        estimate = estimate_offset(sent, int(remote), received)
        if best is None or estimate.uncertainty_ns < best.uncertainty_ns:
            best = estimate
    assert best is not None
    return best


class OffsetTimeline:
    """A host's calibrations over time, interpolated linearly between them."""

    def __init__(self, estimates: Sequence[OffsetEstimate] = ()) -> None:
        self._estimates = sorted(estimates, key=lambda e: e.local_wall_ns)

    def add(self, estimate: OffsetEstimate) -> None:
        """Add a calibration."""
        bisect.insort(self._estimates, estimate, key=lambda e: e.local_wall_ns)

    def __len__(self) -> int:
        return len(self._estimates)

    def at(self, local_wall_ns: int) -> OffsetEstimate | None:
        """The interpolated offset at a local wall time, or ``None`` without data.

        Outside the calibrated range the nearest calibration is used. The
        uncertainty is the larger of the two neighbours'.
        """
        estimates = self._estimates
        if not estimates:
            return None
        keys = [e.local_wall_ns for e in estimates]
        i = bisect.bisect_left(keys, local_wall_ns)
        if i == 0:
            return estimates[0]
        if i == len(estimates):
            return estimates[-1]
        before, after = estimates[i - 1], estimates[i]
        span = after.local_wall_ns - before.local_wall_ns
        fraction = (local_wall_ns - before.local_wall_ns) / span if span else 0.0
        return OffsetEstimate(
            offset_ns=round(
                before.offset_ns + fraction * (after.offset_ns - before.offset_ns)
            ),
            uncertainty_ns=max(before.uncertainty_ns, after.uncertainty_ns),
            local_wall_ns=local_wall_ns,
        )
