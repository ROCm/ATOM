# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The shared pool's bookkeeping, done while a forward runs (`ATOM_POOL_MIDFORWARD`).

An engine whose steps are synchronous (a P/D producer that returns its sampled
token in the step, `ATOM_DSPARK_PD_IMMEDIATE_OUTPUT`) leaves its device idle for
everything the engine thread does between two forwards, and under DP lockstep
every rank idles for the slowest one. Most of that work does not depend on the
forward: taking requests in, freeing the blocks of prompts already sent, asking
other pools for prefixes, indexing the copies that landed, telling the pool's
service. `PoolMidForward` runs it on the engine thread while that thread only
waits for the forward's reply: once as the forward is sent, and again each time
an ask or a copy of the pool ends or a request arrives.

Nothing is scheduled and nothing the running batch holds is touched: the PP head
does the same bookkeeping while its batches are in flight. Rank-local, no
collective.
"""

from __future__ import annotations

import logging
import time
from itertools import islice

from atom.model_engine.sequence import SequenceStatus, get_exit_sequence
from atom.utils import envs

logger = logging.getLogger("atom")


class PoolMidForward:
    """Engine step hook (`EngineCore.step_hooks`), see the module doc."""

    LOG_INTERVAL_S = 10.0
    # Fresh blocks kept granted for the next pass's admissions, past what a
    # full batch computes: without a grant at hand each admission sends two RPCs.
    SPARE_BLOCKS = 64
    # The requests at the head of `waiting`, which the next pass admits: one asked
    # for too long ago is asked for again now (`rearm_shared_prefix`), so that its
    # admission does not ask, and hold it for the copy, between two forwards.
    REASK_HEAD = 4

    def __init__(self, engine, hold_asks: bool = True) -> None:
        self._engine = engine
        scheduler = engine.scheduler
        self._spare = (
            scheduler.max_num_batched_tokens
            // max(1, scheduler.block_manager.hash_block_size)
            + self.SPARE_BLOCKS
        )
        # Under DP a forward or a dummy follows every pass. One engine that has
        # nothing to schedule sends neither, and asks held for it would stay
        # unanswered for good, with whoever waits for what they bring
        # (ATOM_POOL_MIDFORWARD_HOLD_ASKS holds them there too).
        scheduler.asks_midforward = hold_asks
        self._replied_at = 0.0
        self._last_log = time.monotonic()
        self._reset()
        mgr = engine.runner_mgr
        mgr.forward_sent = self._forward_sent
        mgr.while_forward = self._pass
        engine.wake_forward = mgr.wake
        scheduler.block_manager.kv.on_async_done(mgr.wake)

    def _reset(self) -> None:
        self.forwards = 0
        self.passes = 0
        self.late = 0  # passes that ended after the forward's reply had arrived
        self.late_s = 0.0  # what those took at most past it: their whole time
        self.hidden_s = 0.0  # engine-thread time spent in passes
        self.gaps = 0
        self.gap_s = 0.0  # from a forward's reply to the next forward sent
        self.max_gap_s = 0.0

    # -- hooks ----------------------------------------------------------------

    def before_schedule(self) -> None:
        pass

    def on_scheduled(self, batch) -> None:
        pass

    def on_forward_done(self, seconds: float) -> None:
        now = self._replied_at = time.monotonic()
        if now - self._last_log < self.LOG_INTERVAL_S:
            return
        n, gaps = max(1, self.forwards), max(1, self.gaps)
        logger.info(
            "%s: [POOL-MIDFWD] last %.0fs: forwards=%d passes=%d late=%d "
            "(%.1f ms in all) hidden=%.1f ms a forward, reply to next forward "
            "sent: avg %.1f ms max %.1f ms",
            self._engine.label,
            now - self._last_log,
            self.forwards,
            self.passes,
            self.late,
            1e3 * self.late_s,
            1e3 * self.hidden_s / n,
            1e3 * self.gap_s / gaps,
            1e3 * self.max_gap_s,
        )
        self._last_log = now
        self._reset()

    def on_schedule_resumed(self) -> None:
        """The engine waited after a reply that came at its pass's launch
        (ATOM_DSPARK_PD_REPLY_AT_LAUNCH): not between two forwards."""
        if self._replied_at:
            self._replied_at = time.monotonic()

    # -- while a forward runs --------------------------------------------------

    def _forward_sent(self) -> None:
        """The forward (or DP dummy) has just gone out."""
        self.forwards += 1
        if self._replied_at:
            gap = time.monotonic() - self._replied_at
            self.gaps += 1
            self.gap_s += gap
            self.max_gap_s = max(self.max_gap_s, gap)
            self._replied_at = 0.0
        engine = self._engine
        # The answer taken here requests the next one, which the workers give
        # after this forward: it is for the next forward's pass, not for the
        # poll that follows this one, ahead of its batch's postprocess.
        # So is the very first one, which this call sends behind the forward: its
        # answer may already name a prompt of this batch as sent.
        first = engine.runner_mgr._pending_kv_aggregation is None
        engine._kv_polled_midforward = (
            engine._collect_kv_transfer_progress() is not None or first
        )
        self._pass()

    def _pass(self) -> None:
        started = time.monotonic()
        engine = self._engine
        scheduler = engine.scheduler
        mgr = engine.runner_mgr
        if engine.pull_and_process_input_queue():
            # The exit request is the engine loop's to act on.
            engine.input_queue.put_nowait([get_exit_sequence()])
        bm = scheduler.block_manager
        kv = bm.kv
        # Commit answered asks, index what landed.
        kv.poll_fetches(new_pass=False)
        if scheduler.waiting and not mgr.reply_arrived():
            for seq in islice(scheduler.waiting, self.REASK_HEAD):
                if seq.status == SequenceStatus.WAITING:
                    bm.rearm_shared_prefix(seq)
            scheduler._early_copy_shared_prefixes(stop=mgr.reply_arrived)
            # Not with the pool down to its admission headroom: a grant evicts.
            if not mgr.reply_arrived() and bm.has_admit_headroom():
                kv.prepare(self._spare)
        kv.flush()
        took = time.monotonic() - started
        self.passes += 1
        self.hidden_s += took
        if mgr.reply_arrived():
            self.late += 1
            self.late_s += took


def pool_midforward_hook(engine, config) -> PoolMidForward | None:
    """The hook for `engine`, or None: off, no pool that copies from others, or
    an engine that decodes (its running batch may need pages a pass takes)."""
    if not envs.ATOM_POOL_MIDFORWARD:
        return None
    from atom.kv_transfer.disaggregation import kv_config_has_producer

    kv = engine.scheduler.block_manager.kv
    if not getattr(kv, "async_fetch", False):
        why = "the KV pool copies nothing from other pools"
    elif not kv_config_has_producer(config.kv_transfer_config or {}):
        why = "the engine is not a P/D producer"
    elif engine.runner_mgr.while_forward is not None:
        why = "ATOM_OFFLOAD_MIDFORWARD_LOAD has the wait for the forward"
    else:
        logger.info("%s: ATOM_POOL_MIDFORWARD: on", engine.label)
        return PoolMidForward(
            engine,
            hold_asks=config.parallel_config.data_parallel_size > 1
            or envs.ATOM_POOL_MIDFORWARD_HOLD_ASKS,
        )
    logger.warning(
        "%s: ATOM_POOL_MIDFORWARD is set but stays off: %s", engine.label, why
    )
    return None
