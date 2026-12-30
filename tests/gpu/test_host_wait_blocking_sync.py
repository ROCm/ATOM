# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Whether a host wait on GPU work spins a core (atom/utils/host_wait.py).

Each case runs in a fresh process, since hipDeviceScheduleBlockingSync only
reaches queues created after it: a thread waits on an event behind about half
a second of matmuls, and its CPU time is compared with the wait's wall time.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]

_SCRIPT = r"""
import importlib, json, sys, threading, time
import torch
from atom.utils.host_wait import maybe_set_hip_blocking_sync, set_hip_blocking_sync
from atom.utils.host_wait import wait_event

mode = sys.argv[1]
if mode == "worker":
    # AsyncIOProc's order: its imports (AITER included), then the flag, then
    # the runner's first queue.
    importlib.import_module("atom.model_engine.async_proc")
    maybe_set_hip_blocking_sync()
elif mode == "before":
    assert set_hip_blocking_sync()
a = torch.randn(4096, 4096, device="cuda")
out = torch.empty_like(a)
torch.cuda.synchronize()
if mode == "after":
    assert set_hip_blocking_sync()  # succeeds, yet the queue above stays spinning

torch.mm(a, a, out=out)  # kernel selection, outside the timing
torch.cuda.synchronize()
start = time.perf_counter()
for _ in range(10):
    torch.mm(a, a, out=out)
torch.cuda.synchronize()
per_mm = (time.perf_counter() - start) / 10
for _ in range(max(1, int(0.5 / per_mm))):
    torch.mm(a, a, out=out)
event = torch.cuda.Event()
event.record()
seen = {}

def wait():
    cpu, wall = time.thread_time(), time.perf_counter()
    if mode == "poll":
        wait_event(event, poll_us=500)
    else:
        event.synchronize()
    seen.update(cpu=time.thread_time() - cpu, wall=time.perf_counter() - wall)

waiter = threading.Thread(target=wait)
waiter.start()
waiter.join()
print(json.dumps(seen))
"""


def _wait(mode: str) -> dict:
    env = dict(os.environ, ATOM_HIP_BLOCKING_SYNC="1" if mode == "worker" else "0")
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(_REPO), env.get("PYTHONPATH")])
    )
    done = subprocess.run(
        [sys.executable, "-c", _SCRIPT, mode],
        cwd=_REPO,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    seen = json.loads(done.stdout.strip().splitlines()[-1])
    assert seen["wall"] > 0.1, seen  # the event was still pending when the wait began
    return seen


# gfx942 only for the gfx950 CI host, where a default wait used about 40% of its
# wall time in CPU; an MI355X (gfx950) spins 100% here, and an "after" process
# does not exit on gfx950 (HIP runtime teardown hangs, 5 of 5 runs).
_SPIN_SEEN = pytest.mark.arch("gfx942")


@pytest.mark.parametrize(
    "mode, sleeps",
    [
        pytest.param("default", False, marks=_SPIN_SEEN),
        ("before", True),
        ("worker", True),
        pytest.param("after", False, marks=_SPIN_SEEN),
        ("poll", True),
    ],
)
def test_a_host_wait_sleeps_only_when_the_flag_precedes_the_first_queue(mode, sleeps):
    """default: HIP spins (gfx942). before: the flag set before the first queue sleeps.
    worker: so does the runner worker's order (imports, flag, first queue).
    after: set once a queue exists, the call succeeds and the wait still spins
    (gfx942).
    poll: `wait_event` with a poll interval sleeps without the flag."""
    seen = _wait(mode)
    if sleeps:
        assert seen["cpu"] < 0.25 * seen["wall"], seen
    else:
        assert seen["cpu"] > 0.5 * seen["wall"], seen
