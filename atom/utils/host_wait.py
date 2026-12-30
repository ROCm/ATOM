# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Host waits on GPU work that do not spin a core: under HIP's defaults a thread in
``event.synchronize()`` on a plain ``Event()`` spins for the whole wait on gfx942
and on MI355X (gfx950), and on MI355X so does one on ``Event(blocking=True)`` (the
P/D send relay's; not measured on gfx942); one gfx950 CI host measured about 40%
of a core instead. Polling every 500 us takes the wait under 1% of a core, and
hipDeviceScheduleBlockingSync set before the first GPU queue about 4% (MI355X)."""

from __future__ import annotations

import ctypes
import logging
import time

from atom.utils import envs

logger = logging.getLogger("atom")

HIP_DEVICE_SCHEDULE_BLOCKING_SYNC = 0x4


def _hip_library():
    from atom.utils.hip_runtime import hip_runtime

    return hip_runtime()


def set_hip_blocking_sync(lib=None) -> bool:
    """Request hipDeviceScheduleBlockingSync on every visible device, keeping
    the current one. True if no device refused the call, which does not show
    the flag took effect: a process that already has a GPU queue keeps spinning.
    Raises if the current device cannot be selected again."""
    if lib is None:
        lib = _hip_library()
    count, current = ctypes.c_int(), ctypes.c_int()
    if (
        lib is None
        or lib.hipGetDeviceCount(ctypes.byref(count))
        or lib.hipGetDevice(ctypes.byref(current))
    ):
        logger.warning("ATOM_HIP_BLOCKING_SYNC: no HIP device; waits keep spinning")
        return False
    try:
        refused = [
            device
            for device in range(count.value)
            if lib.hipSetDevice(device)
            or lib.hipSetDeviceFlags(HIP_DEVICE_SCHEDULE_BLOCKING_SYNC)
        ]
    finally:
        restored = lib.hipSetDevice(current.value)
    if refused:
        # A refused call stays HIP's last error, which torch raises at its next launch.
        lib.hipGetLastError()
    if restored:
        raise RuntimeError(
            f"ATOM_HIP_BLOCKING_SYNC: hipSetDevice({current.value}) failed "
            f"with HIP error {restored}"
        )
    if refused:
        logger.warning(
            "ATOM_HIP_BLOCKING_SYNC: devices %s refused; their waits keep spinning",
            refused,
        )
    else:
        logger.info(
            "ATOM_HIP_BLOCKING_SYNC: flag requested on %d devices "
            "(no effect on a process that already has a GPU queue)",
            count.value,
        )
    return not refused


def maybe_set_hip_blocking_sync() -> None:
    """`set_hip_blocking_sync` under ATOM_HIP_BLOCKING_SYNC; call before the
    process's first GPU queue (stream, copy or kernel)."""
    if envs.ATOM_HIP_BLOCKING_SYNC:
        set_hip_blocking_sync()


def wait_event(event, poll_us: int | None = None) -> None:
    """Wait until `event` completed: `synchronize()`, or with `poll_us` > 0
    (default `ATOM_HOST_WAIT_POLL_US`) poll `query()` and sleep between polls."""
    if poll_us is None:
        poll_us = envs.ATOM_HOST_WAIT_POLL_US
    if poll_us <= 0:
        event.synchronize()
        return
    pause = poll_us / 1e6
    while not event.query():
        time.sleep(pause)
