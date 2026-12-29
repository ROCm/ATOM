# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Each pipeline stage's device memory against its plan, as the head sees it.

A stage rank's report (`ModelRunner.memory_report`) gives its next step at
most, its allocated bytes plus the graph pools' free blocks plus non-torch
bytes plus its worst step's workspace (`next_step_peak`), against the peak its plan budgets (`planned_peak`); it
exceeds the plan while that headroom is negative (`exceeds_plan`). While any
rank does and work in flight can drain it, the head admits no new request
(`Scheduler`'s `stage_memory` stop). Blocks the allocator only caches are not
counted, so as admitted work drains the stage's allocated bytes fall and the
gate reopens. On a PP head under `ATOM_KV_MEMORY_PLAN` every stage rank sends
its report on each metrics push (`stage_memory_gate`).
"""

from __future__ import annotations

import logging
import math
import time

from atom.model_engine.memory_plan import StageMemoryReport
from atom.utils import envs

logger = logging.getLogger("atom")

_GIB = float(1 << 30)
# The channel is read at most this often, however often the gate is consulted.
_TAKE_EVERY_S = 0.05
# A rank is silent once its latest report is this many metrics pushes old,
# within these bounds, and never under two pushes.
_STALE_PUSHES = 5
_STALE_FLOOR_S = 5.0
_STALE_CEILING_S = 10.0
# A rank's closes, its reopens, and a stage nothing can drain: one log each per this.
_LOG_EVERY_S = 30.0

_Rank = tuple[int, int]


class StageMemoryGate:
    """The latest report of every stage rank, and which of them exceed their plan.

    ``receiver`` (`PPStageMemoryReceiver`) is where the reports arrive, None
    where `update` is fed directly; a report older than ``stale_s`` taken while
    nothing is in flight is waited out, not trusted (`_stuck`)."""

    def __init__(self, receiver=None, stale_s: float = math.inf):
        self._reports: dict[_Rank, object] = {}
        self._over: set[_Rank] = set()
        self._receiver = receiver
        self._taken_at = -math.inf
        self._stale_s = stale_s
        self._sent_at: dict[_Rank, float] = {}
        # Since when nothing in flight could drain a rank over its plan (`stops`).
        self._drained_at: float | None = None
        self._stuck_logged_at = -math.inf
        # (rank, closing) -> its last logged transition; transitions not logged since.
        self._logged_at: dict[tuple[_Rank, bool], float] = {}
        self._unlogged: dict[_Rank, int] = {}

    def update(self, report, sent_at: float | None = None) -> None:
        """Take `report` (a `StageMemoryReport`, or anything with its `pp_rank`,
        `tp_rank`, `next_step_peak`, `planned_peak`, `headroom` and
        `exceeds_plan`), sent at monotonic time `sent_at` (now if None), as its
        rank's current state, replacing the last one."""
        key = (report.pp_rank, report.tp_rank)
        sent_at = time.monotonic() if sent_at is None else sent_at
        self._sent_at[key] = sent_at
        self._reports[key] = report
        closing = bool(report.exceeds_plan)
        if closing == (key in self._over):
            return
        if closing:
            self._over.add(key)
        else:
            self._over.discard(key)
        unlogged = self._take_log_turn(key, closing)
        if unlogged is None:
            return
        since = (
            f" ({unlogged} transitions of this rank not logged since its last)"
            if unlogged
            else ""
        )
        if closing:
            logger.warning(
                "stage_memory: PP stage %d (TP rank %d) next step peak %.2f GiB "
                "exceeds its planned peak %.2f GiB by %.2f GiB; gate closed, no new "
                "request is admitted%s",
                *key,
                report.next_step_peak / _GIB,
                report.planned_peak / _GIB,
                -report.headroom / _GIB,
                since,
            )
            return
        still = self._lowest_over()
        logger.warning(
            "stage_memory: PP stage %d (TP rank %d) back under its plan, next "
            "step peak %.2f GiB of a planned %.2f GiB (%.2f GiB headroom); %s%s",
            *key,
            report.next_step_peak / _GIB,
            report.planned_peak / _GIB,
            report.headroom / _GIB,
            (
                "gate reopened"
                if still is None
                else f"gate stays closed for PP stage {still.pp_rank} "
                f"(TP rank {still.tp_rank})"
            ),
            since,
        )

    def over_plan(self):
        """The lowest stage rank's report that exceeds its plan, or None."""
        self._take()
        return self._lowest_over()

    def stops(self, drainable: bool) -> bool:
        """Whether a rank over its plan stops admission now: while work in flight
        (`drainable`) can lower its bytes; with none, see `_stuck`."""
        over = self.over_plan()
        if over is None or drainable:
            self._drained_at = None
            return over is not None
        return self._stuck(over)

    def _stuck(self, over) -> bool:
        """Nothing in flight can drain a rank over its plan: admit while each such
        rank's next step leaves its margin free, else fail on a post-drain report."""
        now = time.monotonic()
        if self._drained_at is None:
            self._drained_at = now
        past = [
            self._reports[key]
            for key in sorted(self._over)
            if self._reports[key].next_step_peak
            > self._reports[key].total - self._reports[key].margin
        ]
        for report in past:
            key = (report.pp_rank, report.tp_rank)
            sent_at = self._sent_at[key]
            if sent_at < self._drained_at and now - self._drained_at <= self._stale_s:
                continue  # sent while work was in flight: wait for the next one
            raise RuntimeError(
                f"stage_memory: PP stage {key[0]} (TP rank {key[1]}) next step peak "
                f"{report.next_step_peak / _GIB:.2f} GiB leaves less than its "
                f"{report.margin / _GIB:.2f} GiB margin of "
                f"{report.total / _GIB:.2f} GiB free with nothing in flight to "
                f"drain it (reported {now - sent_at:.1f} s ago); the stage cannot "
                "run its worst step"
            )
        if past:
            return True
        # This admission is work in flight: a later drain starts its own wait.
        self._drained_at = None
        if now - self._stuck_logged_at >= _LOG_EVERY_S:
            self._stuck_logged_at = now
            logger.error(
                "stage_memory: PP stage %d (TP rank %d) next step peak %.2f GiB "
                "exceeds its planned peak %.2f GiB with nothing in flight to "
                "drain it; one request is admitted whenever the pipeline is "
                "empty, while every such stage's step leaves its margin free",
                over.pp_rank,
                over.tp_rank,
                over.next_step_peak / _GIB,
                over.planned_peak / _GIB,
            )
        return False

    def close(self) -> None:
        """Close the channel's receiving end, if this gate has one."""
        if self._receiver is not None:
            self._receiver.close()

    def _lowest_over(self):
        if not self._over:
            return None
        return self._reports[min(self._over)]

    def _take_log_turn(self, key: _Rank, closing: bool) -> int | None:
        """The transitions of `key` not logged since its last logged one, or None
        while its last logged one of this kind is under `_LOG_EVERY_S` old."""
        now = time.monotonic()
        if now - self._logged_at.get((key, closing), -math.inf) < _LOG_EVERY_S:
            self._unlogged[key] = self._unlogged.get(key, 0) + 1
            return None
        self._logged_at[(key, closing)] = now
        return self._unlogged.pop(key, 0)

    def _take(self) -> None:
        if self._receiver is None:
            return
        now = time.monotonic()
        if now - self._taken_at < _TAKE_EVERY_S:
            return
        self._taken_at = now
        for sent_at, wire in self._receiver.take():
            self.update(StageMemoryReport.from_wire(wire), sent_at)


def stage_memory_gate(config) -> StageMemoryGate | None:
    """The scheduler's gate: on a PP head with a stage memory channel, one fed by
    every stage rank's reports; None elsewhere."""
    # The scheduler's config doubles carry no parallel_config, as at its other reads.
    pc = getattr(config, "parallel_config", None)
    addr = getattr(pc, "pp_stage_memory_addr", "")
    if not addr or pc.pipeline_parallel_rank != 0:
        return None
    from atom.distributed.pp_transport import PPStageMemoryReceiver

    interval = envs.ATOM_METRICS_UPDATE_INTERVAL_S
    stale_s = min(max(_STALE_FLOOR_S, _STALE_PUSHES * interval), _STALE_CEILING_S)
    # Never before a healthy rank's next push: one interval past it at least.
    return StageMemoryGate(PPStageMemoryReceiver(addr), max(stale_s, 2 * interval))


__all__ = ["StageMemoryGate", "stage_memory_gate"]
