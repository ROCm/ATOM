# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Diagnostics for the Session's latency inside the API process (ATOM_GRPC_HOP_LOG=1):
where a request waits between the wire and the engine, and an output between the engine
and the wire. Off by default; this is measurement code for an evaluation tree."""

import asyncio
import logging
import os
import threading
import time

ENABLED = os.environ.get("ATOM_GRPC_HOP_LOG") == "1"
PERIOD = 10.0  # seconds between summary lines
TICK = 0.01  # the loop-lag probe's sleep

logger = logging.getLogger("atom")
_lock = threading.Lock()
_stats: dict[str, list[float]] = {}


def add(name: str, ms: float) -> None:
    """One sample of `name`, in ms, for the next summary line."""
    if not ENABLED:
        return
    with _lock:
        stat = _stats.setdefault(name, [0, 0.0, 0.0])
        stat[0] += 1
        stat[1] += ms
        stat[2] = max(stat[2], ms)


async def probe() -> None:
    """Samples this loop's lag (how late a 10 ms sleep returns) and logs every stat's
    count, mean and maximum each PERIOD."""
    due = time.monotonic() + PERIOD
    while True:
        asked = time.monotonic()
        await asyncio.sleep(TICK)
        now = time.monotonic()
        add("loop_lag", (now - asked - TICK) * 1e3)
        if now < due:
            continue
        due += PERIOD
        with _lock:
            snapshot = dict(_stats)
            _stats.clear()
        logger.info(
            "[GRPC-HOP] %s",
            " | ".join(
                f"{name} n={int(s[0])} mean={s[1] / s[0]:.2f} max={s[2]:.1f}"
                for name, s in sorted(snapshot.items())
            ),
        )
