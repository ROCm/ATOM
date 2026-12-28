# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Where a pipeline-parallel stage's time goes (`atom:pp_stage_seconds`), with
ATOM_ENABLE_METRICS_DEVICE_TIMER=1.

A stage's runner, on its TP rank 0, splits each real forward into host parts
and reads two device parts from completed events. A downstream stage's engine
loop splits its own wall time into loop parts.
"""

import logging
import math
import time
from collections import deque
from contextlib import contextmanager

from prometheus_client import Counter

from atom.metrics.summed_counters import SummedCounters

logger = logging.getLogger("atom")

# A forward's host parts in order; each runs from its mark to the next one.
HOST_PARTS = ("prepare", "recv_wait", "launch", "send", "post")
# Runner time outside a forward (`PPStageMetrics.timed`).
RUNNER_PARTS = ("connector", "out_wait")
# From device events, read once complete.
DEVICE_PARTS = ("gpu_recv_wait", "gpu_forward")
# A downstream stage's engine loop; together they are its wall time.
LOOP_PARTS = (
    "loop_util",
    "loop_held",
    "loop_meta",
    "loop_idle",
    "loop_connector",
    "loop_rpc",
    "loop_kv",
    "loop_report",
)

_SECONDS_HELP = (
    "Seconds a pipeline-parallel stage spent, by part. Host parts of each real "
    "forward on the stage's TP rank 0: prepare (step inputs, until the upstream "
    "receive or the model call), recv_wait (receiving the upstream hidden "
    "states), launch (issuing the model forward), send (handing the outputs to "
    "the next stage, including a wait for a free slot), post (the rest of the "
    "forward; on a last stage without the IPC boundary it includes the host "
    "wait for the sampled ids). Runner parts outside a forward: connector (KV "
    "connector metadata dispatch), out_wait (the last stage over the IPC "
    "boundary waiting for a step's sampled ids). Device parts: gpu_recv_wait "
    "(from the receive to the model forward), gpu_forward (the model forward). "
    "Loop parts of a downstream stage's engine loop, summing to its wall time: "
    "loop_util (utility and input queues, metrics push, hold check), loop_held (held "
    "ticks), loop_meta (a metadata receive that returned a batch), loop_idle "
    "(metadata time-outs, idle KV polls and send flushes), loop_connector (KV "
    "connector dispatch), loop_rpc (the forward RPC), loop_kv (the KV status "
    "poll after a batch), loop_report (the last stage's completions)."
)
_STEPS_HELP = (
    "Real forwards a pipeline-parallel stage's runner completed on its TP rank "
    "0; dummy and empty steps excluded."
)


def worker_engine_role(config) -> str:
    """The `engine_role` label of a model worker's metrics."""
    if not config.enable_rapidserve:
        return "default"
    return "decode" if config.disagg_is_decode else "prefill"


def _stage_labels(pp_rank, dp_rank, engine_role) -> dict:
    return {
        "dp_rank": str(dp_rank),
        "engine_role": engine_role,
        "pp_rank": str(pp_rank),
    }


def _seconds_by_part(labels: dict, parts, registry) -> dict:
    """Each part's `atom:pp_stage_seconds` child, created at zero so an unused
    part reads 0 rather than absent."""
    family = Counter(
        "atom:pp_stage_seconds", _SECONDS_HELP, [*labels, "part"], registry=registry
    )
    return {part: family.labels(**labels, part=part) for part in parts}


class PPStageMetrics:
    """A stage's runner, TP rank 0: a forward marks `step_begin`, `recv_begin`,
    `forward_begin`, `forward_end`, `send_end`, `step_end`; out of order, ignored."""

    def __init__(
        self,
        pp_rank,
        event_factory,
        *,
        dp_rank=0,
        engine_role="default",
        clock=time.perf_counter,
        max_pending=256,
        registry=None,
    ):
        labels = _stage_labels(pp_rank, dp_rank, engine_role)
        parts = HOST_PARTS + RUNNER_PARTS + DEVICE_PARTS
        self._seconds = _seconds_by_part(labels, parts, registry)
        self._steps = Counter(
            "atom:pp_stage_steps", _STEPS_HELP, list(labels), registry=registry
        ).labels(**labels)
        self._sums = SummedCounters()
        self.clock = clock
        self._event_factory = event_factory
        self._max_pending = max_pending
        # The host part accruing since `_since`; None outside a counted forward.
        self._part = None
        self._since = 0.0
        # This forward's [recv, start, end] events; None when it records none.
        self._events = None
        self._pending = deque()
        self._free = []

    @classmethod
    def for_runner(cls, config, tp_rank, event_factory, **kwargs):
        """A runner's metrics with the device timer on, on TP rank 0 of a
        pipeline stage, else None."""
        if event_factory is None or config.pipeline_parallel_size <= 1 or tp_rank != 0:
            return None
        parallel_config = config.parallel_config
        return cls(
            parallel_config.pipeline_parallel_rank,
            event_factory,
            dp_rank=parallel_config.data_parallel_rank,
            engine_role=worker_engine_role(config),
            **kwargs,
        )

    def step_begin(self, batch) -> None:
        self.poll()
        if self._events is not None:
            # The previous forward raised before `forward_end`: reuse its events.
            self._free.extend(e for e in self._events if e is not None)
            self._events = None
        if batch is None or batch.is_dummy_run or not batch.req_ids:
            self._part = None
            return
        self._part = "prepare"
        self._since = self.clock()
        if len(self._pending) < self._max_pending:
            self._events = [None, None, None]

    def recv_begin(self) -> None:
        if self._part == "prepare":
            self._enter("recv_wait")
            self._record(0)

    def forward_begin(self) -> None:
        if self._part in ("prepare", "recv_wait"):
            self._enter("launch")
            self._record(1)

    def forward_end(self) -> None:
        if self._part != "launch":
            return
        self._enter("send")
        if self._events is not None:
            self._record(2)
            self._pending.append(self._events)
            self._events = None

    def send_end(self) -> None:
        if self._part == "send":
            self._enter("post")

    def step_end(self) -> None:
        """Close the forward; one that never reached `forward_end` is not counted."""
        if self._part in ("send", "post"):
            # A last stage sends nothing: its post starts at the forward's end.
            self._part = "post"
            self._enter(None)
            self._sums.add(self._steps)
            self._sums.write_due(self._since)
        self._part = None

    @contextmanager
    def timed(self, part: str):
        """Charge the block's wall time to a runner part (`RUNNER_PARTS`)."""
        start = self.clock()
        try:
            yield
        finally:
            now = self.clock()
            self._sums.add(self._seconds[part], now - start)
            self._sums.write_due(now)

    def poll(self) -> None:
        """Count completed forwards' device parts, oldest first, never waiting,
        and write what an idle stage has left unwritten."""
        while self._pending and self._pending[0][2].query():
            recv, start, end = self._pending.popleft()
            forward = start.elapsed_time(end) / 1000
            recv_wait = 0.0 if recv is None else recv.elapsed_time(start) / 1000
            if math.isfinite(forward + recv_wait) and min(forward, recv_wait) >= 0:
                self._sums.add(self._seconds["gpu_forward"], forward)
                self._sums.add(self._seconds["gpu_recv_wait"], recv_wait)
            else:
                logger.warning(
                    "Invalid PP stage device timing: forward %r s, recv wait %r s",
                    forward,
                    recv_wait,
                )
            self._free.extend(e for e in (recv, start, end) if e is not None)
        if self._sums.unwritten:
            self._sums.write_due(self.clock())

    def _enter(self, part) -> None:
        now = self.clock()
        self._sums.add(self._seconds[self._part], now - self._since)
        self._part, self._since = part, now

    def _record(self, slot: int) -> None:
        if self._events is None:
            return
        event = self._free.pop() if self._free else self._event_factory()
        event.record()
        self._events[slot] = event


class PPLoopMetrics:
    """A downstream stage's engine loop: each `lap` charges the time since the
    previous one to its part, so the parts sum to the loop's wall time."""

    def __init__(
        self,
        pp_rank,
        *,
        dp_rank=0,
        engine_role="default",
        clock=time.perf_counter,
        registry=None,
    ):
        labels = _stage_labels(pp_rank, dp_rank, engine_role)
        self._seconds = _seconds_by_part(labels, LOOP_PARTS, registry)
        self._sums = SummedCounters()
        self._clock = clock
        self._since = clock()

    def start(self) -> None:
        self._since = self._clock()

    def lap(self, part: str) -> None:
        now = self._clock()
        self._sums.add(self._seconds[part], now - self._since)
        self._sums.write_due(now)
        self._since = now


class UntimedLoop:
    """A downstream stage's laps without the device timer: nothing."""

    def start(self) -> None: ...
    def lap(self, part: str) -> None: ...
