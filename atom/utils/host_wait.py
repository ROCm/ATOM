# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Host waits on GPU work that do not spin a core.

Under HIP's default device schedule a thread in ``event.synchronize()`` or
``stream.synchronize()`` spins its core for the whole wait, and an
``Event(blocking=True)`` does too. Two remedies, both off by default (from the
P/D fork):

* polling: ``wait_event`` / ``wait_stream`` query the event and sleep between
  queries, ``ATOM_HOST_WAIT_POLL_US`` at the background waits (the Store save
  and load fences, the state tier's staged copies, the last PP stage's sampled
  ids) and ``ATOM_GATE_WAIT_POLL_US`` at the PP stage gate (the model runner's
  ``forward_vars`` slot);
* ``ATOM_HIP_BLOCKING_SYNC``: ``hipDeviceScheduleBlockingSync`` on every
  visible device, set before the process's first GPU queue, so every wait of
  the queues created afterwards sleeps, critical-path ones included.

A sleeping wait wakes later than a spinning one: by up to one poll interval
(plus the timer slack) when polling. Off, each wait is the ``synchronize()`` it
replaced.
"""

from __future__ import annotations

import ctypes
import logging
import time

from atom.utils import envs

logger = logging.getLogger("atom")

HIP_DEVICE_SCHEDULE_BLOCKING_SYNC = 0x4


def _hip_library():
    # The runtime the PP IPC boundary already drives torch's streams with.
    from atom.mono.runtime.hip_ipc import load_runtime

    return load_runtime()


def set_hip_blocking_sync(lib=None) -> bool:
    """Set hipDeviceScheduleBlockingSync on every visible device, keeping the
    current one; it covers queues created afterwards. True if every device took it."""
    if lib is None:
        lib = _hip_library()
    count, current = ctypes.c_int(), ctypes.c_int()
    if lib.hipGetDeviceCount(ctypes.byref(count)) or lib.hipGetDevice(
        ctypes.byref(current)
    ):
        logger.warning("ATOM_HIP_BLOCKING_SYNC: no HIP device; waits keep spinning")
        return False
    refused = [
        device
        for device in range(count.value)
        if lib.hipSetDevice(device)
        or lib.hipSetDeviceFlags(HIP_DEVICE_SCHEDULE_BLOCKING_SYNC)
    ]
    lib.hipSetDevice(current.value)
    if refused:
        logger.warning(
            "ATOM_HIP_BLOCKING_SYNC: devices %s refused; their waits keep spinning",
            refused,
        )
    else:
        logger.info(
            "ATOM_HIP_BLOCKING_SYNC: flag set on %d devices; queues created "
            "before this call keep spinning",
            count.value,
        )
    return not refused


def maybe_set_hip_blocking_sync() -> None:
    """`set_hip_blocking_sync` under ATOM_HIP_BLOCKING_SYNC; call before the
    process's first GPU queue (stream, copy or kernel)."""
    if envs.ATOM_HIP_BLOCKING_SYNC:
        set_hip_blocking_sync()


def setup_worker_host_waits() -> None:
    """A model-runner worker's start, before its first GPU queue: read the
    poll knobs once, so a malformed one fails the start rather than the first
    Store fence of a serving worker, say which waits sleep, and apply
    ATOM_HIP_BLOCKING_SYNC."""
    poll_us = envs.ATOM_HOST_WAIT_POLL_US
    gate_us = envs.ATOM_GATE_WAIT_POLL_US
    blocking = envs.ATOM_HIP_BLOCKING_SYNC
    if poll_us > 0 or gate_us > 0 or blocking:
        logger.info(
            "host waits on GPU work: background waits %s, PP stage gate %s, "
            "HIP blocking sync %s",
            f"poll every {poll_us} us" if poll_us > 0 else "synchronize()",
            (
                f"polls every {gate_us} us (PP stages only)"
                if gate_us > 0
                else "synchronize()"
            ),
            "on" if blocking else "off",
        )
    if blocking:
        set_hip_blocking_sync()


def wait_event(event, poll_us: int | None = None) -> None:
    """Wait until `event` completed: `synchronize()`, or with `poll_us` > 0
    (default ATOM_HOST_WAIT_POLL_US) poll `query()` and sleep between polls.
    A query that raises propagates, as a failed `synchronize()` does."""
    if poll_us is None:
        poll_us = envs.ATOM_HOST_WAIT_POLL_US
    if poll_us <= 0:
        event.synchronize()
        return
    pause = poll_us / 1e6
    while not event.query():
        time.sleep(pause)


def wait_stream(stream, poll_us: int | None = None) -> None:
    """Wait for the work queued on `stream` before this call: `synchronize()`,
    or with `poll_us` > 0 (default ATOM_HOST_WAIT_POLL_US) an event recorded on
    it now, waited for by `wait_event`. Either way work queued on it later is
    not waited for."""
    if poll_us is None:
        poll_us = envs.ATOM_HOST_WAIT_POLL_US
    if poll_us <= 0:
        stream.synchronize()
        return
    import torch

    marker = torch.cuda.Event()
    marker.record(stream)
    wait_event(marker, poll_us)
