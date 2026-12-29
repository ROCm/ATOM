# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Host waits on GPU work that sleep between polls instead of synchronizing.

``synchronize()`` may spin a core for the whole wait. A polled wait leaves the
core free and returns up to one interval, plus the timer's slack, later. Both
intervals are in us and 0, a plain ``synchronize()``, by default:
``ATOM_HOST_WAIT_POLL_US`` for the waits of `wait_transfer_event` and
`wait_transfer_stream`, ``ATOM_GATE_WAIT_POLL_US`` for a PP stage's staging gate
(`ModelRunner._init_h2d_publication`).
"""

import logging
import time

import torch

from atom.utils import envs

logger = logging.getLogger("atom")


def wait_event(event, poll_us: int) -> None:
    """Wait until ``event`` completed. A failed ``query()`` raises, as a failed
    ``synchronize()`` does."""
    if not poll_us:
        event.synchronize()
        return
    while not event.query():
        time.sleep(poll_us / 1e6)


def wait_transfer_event(event) -> None:
    """`wait_event` at the interval of the waits off a forward's launch path."""
    wait_event(event, envs.ATOM_HOST_WAIT_POLL_US)


def wait_transfer_stream(stream) -> None:
    """The same wait for everything queued on ``stream`` so far."""
    if not envs.ATOM_HOST_WAIT_POLL_US:
        stream.synchronize()
        return
    queued = torch.cuda.Event()
    queued.record(stream)
    wait_transfer_event(queued)


def log_host_waits() -> None:
    """At a worker's start: say which waits poll. A malformed interval fails the
    start here, not a transfer later."""
    for name in ("ATOM_HOST_WAIT_POLL_US", "ATOM_GATE_WAIT_POLL_US"):
        if poll_us := getattr(envs, name):
            logger.info("%s: host waits poll every %d us", name, poll_us)
