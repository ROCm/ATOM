# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Wait for a state another thread, task or process reaches, instead of
sleeping a fixed time and assuming it got there: a fixed sleep is long enough
on an idle host and not on a loaded CI runner.

The bound only catches a hang: a wait returns as soon as its condition holds,
so it is generous, and it fails naming what never happened."""

import asyncio
import time

WAIT_S = 60.0
_POLL_S = 0.001


def wait_until(predicate, what: str, timeout: float = WAIT_S) -> None:
    """Return once ``predicate()`` is true; fail after ``timeout`` seconds."""
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError(f"timed out after {timeout} s waiting for {what}")
        time.sleep(_POLL_S)


async def until(predicate, what: str, timeout: float = WAIT_S) -> None:
    """`wait_until` inside an event loop: the loop's other tasks run meanwhile."""
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError(f"timed out after {timeout} s waiting for {what}")
        await asyncio.sleep(_POLL_S)
