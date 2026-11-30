# SPDX-License-Identifier: MIT
"""Log-only: a P/D decode iteration that runs over `STALL_MS`, with where
its wall time went (round-5 instrumentation, next to the decode census).

A `PhaseClock` is a list of host timestamps: `mark(name)` closes the phase
since the previous mark, with one `time.perf_counter()` and no device sync,
so the fast path pays a few hundred nanoseconds an iteration. Only an
iteration over the threshold is formatted and logged. The engine thread
keeps one (busy loop, schedule, RPCs, KV poll, postprocess) and each model
runner another (its forward's phases and graph bucket); the two lines of a
stall carry the DP rank and the host clock, so they line up by time.
"""

from __future__ import annotations

import logging
import time

logger = logging.getLogger("atom")

# An iteration this long is a stall: ~3 decode steps at C192.
STALL_MS = 40.0
# The runner process's last forward RPC's block-table decode (set by
# `AsyncIOProc.get_func`, read by the runner's stall line).
BT_DECODE_S = [0.0]


class PhaseClock:
    __slots__ = ("facts", "last", "phases", "t0", "what")

    def __init__(self, what: str):
        self.what = what
        self.t0 = self.last = 0.0
        self.phases: dict[str, float] = {}
        self.facts: dict[str, object] = {}

    def start(self) -> None:
        self.t0 = self.last = time.perf_counter()
        self.phases = {}
        self.facts = {}

    def mark(self, name: str) -> None:
        """Close the phase since the previous mark; a phase met twice adds up."""
        now = time.perf_counter()
        self.phases[name] = self.phases.get(name, 0.0) + (now - self.last)
        self.last = now

    def note(self, **facts) -> None:
        self.facts.update(facts)

    def finish(self) -> float:
        """Close the iteration; log it if it ran over `STALL_MS`. Returns its
        wall time in ms."""
        self.mark("other")
        total = (self.last - self.t0) * 1e3
        if total > STALL_MS:
            phases = ", ".join(
                f"{name} {ms * 1e3:.1f}"
                for name, ms in sorted(self.phases.items(), key=lambda kv: -kv[1])
                if ms * 1e3 >= 0.05
            )
            facts = ", ".join(f"{k}={v}" for k, v in self.facts.items())
            logger.info(
                "iteration stall: %s %.1f ms [%s] {%s}", self.what, total, phases, facts
            )
        return total


def mark(clock: PhaseClock | None, name: str) -> None:
    if clock is not None:
        clock.mark(name)
