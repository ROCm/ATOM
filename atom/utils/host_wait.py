# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Host waits on GPU work that do not spin a core: a `query()` poll for a
background thread's wait on an event, and HIP's blocking-sync device flag."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from atom.utils import envs, hip_runtime

logger = logging.getLogger("atom")

HIP_DEVICE_SCHEDULE_BLOCKING_SYNC = 0x4

# Sleep between `query()` polls of a background thread's event wait.
EVENT_POLL_S = 0.0002


def wait_event(event, stop: Callable[[], bool] | None = None) -> bool:
    """Poll `event.query()` until it completed, sleeping `EVENT_POLL_S` between
    polls, so the thread never sits in the HIP runtime. False once `stop()`
    is true, also when it turns true during the last poll."""
    while not event.query():
        if stop is not None and stop():
            return False
        time.sleep(EVENT_POLL_S)
    return stop is None or not stop()


def set_hip_blocking_sync(device: int) -> bool:
    """Select `device` and request hipDeviceScheduleBlockingSync on it. True if
    HIP accepted the call, which does not show the flag took effect: a process
    that already has a GPU queue keeps spinning."""
    lib = hip_runtime.hip_runtime()
    if lib is None:
        logger.warning("ATOM_HIP_BLOCKING_SYNC: no HIP runtime; waits keep spinning")
        return False
    error = lib.hipSetDevice(device) or lib.hipSetDeviceFlags(
        HIP_DEVICE_SCHEDULE_BLOCKING_SYNC
    )
    if error:
        # A refused call stays HIP's last error, which torch raises at its next launch.
        hip_runtime.clear_hip_last_error()
        logger.warning(
            "ATOM_HIP_BLOCKING_SYNC: device %d refused (HIP error %d); "
            "its waits keep spinning",
            device,
            error,
        )
        return False
    logger.info("ATOM_HIP_BLOCKING_SYNC: flag requested on device %d", device)
    return True


def maybe_set_hip_blocking_sync(device: int) -> None:
    """`set_hip_blocking_sync` under ATOM_HIP_BLOCKING_SYNC; call before the
    process's first GPU queue (stream, copy or kernel)."""
    if envs.ATOM_HIP_BLOCKING_SYNC:
        set_hip_blocking_sync(device)
