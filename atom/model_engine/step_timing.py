# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Per-step GPU timing of a rank's forwards, without synchronizing (``ATOM_STEP_TIMING``).

One JSON line per step: where this rank's stream spent the step, from events recorded around
``ModelRunner.run_model`` and read back once they have completed (``query``, never a sync), so
the run it measures keeps its pace.

- ``wait_ms``: from the step reaching the stream to its forward starting. On a PP stage this is
  the wait for the upstream stage's payload (the compute stream waits on the copy-in).
- ``fwd_ms``: the forward itself.
- ``gap_ms``: from the previous step's end to this step reaching the stream. The GPU idled that
  long because the host had not queued the step yet (or the step waited on the scheduler).
- ``host_ms``: the host time ``run_model`` took to queue the step.

Built for the PP8 prefill server's per-stage latency (where the torch profiler is a crash risk,
LLM-Booster #728) and usable on any rank.
"""

from __future__ import annotations

import json
import os
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class _Step:
    begin: Any
    end: Any = None
    fwd: Any = None
    host_begin: float = 0.0
    host_end: float = 0.0
    meta: dict = field(default_factory=dict)


class StepTimer:
    """Events around each forward of this rank, written as JSON lines as they complete.

    ``event_factory`` makes a timing event (``torch.cuda.Event(enable_timing=True)`` on a GPU);
    tests pass a fake with ``record``, ``query`` and ``elapsed_time``.
    """

    def __init__(
        self,
        path: str,
        every: int = 1,
        event_factory: Callable[[], Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
    ):
        self.path = path
        self.every = max(1, int(every))
        self._new_event = event_factory or _cuda_event
        self._clock = clock
        self._wall = wall
        self._pending: deque[_Step] = deque()
        self._prev_end = (
            None  # the last written step's end event, for the next step's gap
        )
        self._cur: _Step | None = None
        self._n = 0
        self._n_written = 0

    @classmethod
    def from_env(cls, tag: str) -> StepTimer | None:
        """A timer writing to ``<ATOM_STEP_TIMING>.<tag>.<pid>.jsonl``, or None when unset."""
        from atom.utils import envs

        prefix = envs.ATOM_STEP_TIMING
        if not prefix:
            return None
        return cls(
            f"{prefix}.{tag}.{os.getpid()}.jsonl", every=envs.ATOM_STEP_TIMING_EVERY
        )

    def begin(self) -> None:
        """At the start of ``run_model``, before anything of the step is queued."""
        self._n += 1
        if (self._n - 1) % self.every:
            self._cur = None
            return
        ev = self._new_event()
        ev.record()
        self._cur = _Step(begin=ev, host_begin=self._clock())

    def mark_forward(self) -> None:
        """Where the step's forward is queued: after a PP stage queued its receive."""
        if self._cur is not None and self._cur.fwd is None:
            ev = self._new_event()
            ev.record()
            self._cur.fwd = ev

    def end(self, meta: dict) -> None:
        """At the end of ``run_model``; ``meta`` describes the step."""
        cur, self._cur = self._cur, None
        if cur is not None:
            ev = self._new_event()
            ev.record()
            cur.end = ev
            cur.host_end = self._clock()
            cur.meta = dict(meta, t=round(self._wall(), 3))
            self._pending.append(cur)
        self._drain()

    def _drain(self) -> None:
        while self._pending and self._pending[0].end.query():
            step = self._pending.popleft()
            fwd = step.fwd or step.begin
            rec = dict(step.meta)
            rec["wait_ms"] = round(step.begin.elapsed_time(fwd), 3)
            rec["fwd_ms"] = round(fwd.elapsed_time(step.end), 3)
            rec["gap_ms"] = (
                None
                if self._prev_end is None
                else round(self._prev_end.elapsed_time(step.begin), 3)
            )
            rec["host_ms"] = round((step.host_end - step.host_begin) * 1e3, 3)
            self._prev_end = step.end if self.every == 1 else None
            self._write(rec)

    def _write(self, rec: dict) -> None:
        if self._n_written == 0:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        self._n_written += 1
        # Opened per line: a few a second, and nothing is left open if the rank dies.
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")


def _cuda_event():
    import torch

    return torch.cuda.Event(enable_timing=True)
