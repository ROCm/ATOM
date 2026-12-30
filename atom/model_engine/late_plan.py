# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The next pass is scheduled late, with the requests that follow the last outputs
(`ATOM_PREFILL_LATE_PLAN_MS`).

A forward call returns with the outputs of the pass before its own, as its own begins on
the device. Whoever got them sends the next request a few ms later. An engine that
schedules at once lays out the next pass without those requests: they wait one pass
more, and with few clients the pass is not full. There is time for them: the device has a
whole pass to run before it needs the next.
"""

from __future__ import annotations

import logging
import time

from atom.model_engine.sequence import get_exit_sequence
from atom.utils import envs

logger = logging.getLogger("atom")


class LatePlan:
    """Engine step hook (`EngineCore.step_hooks`), see the module doc."""

    # Prefill tokens of a pass that the next schedule waits behind in full; it waits less
    # in proportion behind a shorter one, for the device must not run dry meanwhile.
    FULL_PASS_TOKENS = 16384

    def __init__(self, engine, hold_s: float) -> None:
        self._engine = engine
        self._hold_s = hold_s
        self._share = 0.0  # of the hold, behind the pass that is out
        self._until = 0.0

    def on_scheduled(self, batch) -> None:
        self._share = min(1.0, batch.total_tokens_num_prefill / self.FULL_PASS_TOKENS)

    def on_forward_done(self, seconds: float) -> None:
        self._until = time.monotonic() + self._hold_s * self._share

    def before_schedule(self) -> None:
        left = self._until - time.monotonic()
        if left <= 0:
            return
        time.sleep(left)
        engine = self._engine
        if engine.pull_and_process_input_queue():
            # The exit request is the engine loop's to act on.
            engine.input_queue.put_nowait([get_exit_sequence()])


def late_plan_hook(engine, config) -> LatePlan | None:
    """`LatePlan` for ``engine``, or None: off, or not an engine it is for."""
    hold_ms = envs.ATOM_PREFILL_LATE_PLAN_MS
    if hold_ms <= 0:
        return None
    if config.parallel_config.data_parallel_size > 1:
        why = "the ranks of a DP group schedule together"
    elif not engine.runs_step_hooks:
        why = "it is for an engine of one stage that prefills and decodes"
    elif not engine.scheduler.is_deferred_out:
        why = "this P/D producer returns the ids of a pass with that pass, at its end"
    else:
        logger.info(
            "%s: ATOM_PREFILL_LATE_PLAN_MS: the next pass is scheduled up to %g ms "
            "behind the start of the last",
            engine.label,
            hold_ms,
        )
        return LatePlan(engine, hold_ms / 1e3)
    logger.warning(
        "%s: ATOM_PREFILL_LATE_PLAN_MS is set but stays off: %s", engine.label, why
    )
    return None
