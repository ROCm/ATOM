# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``ATOM_PP_HEAD_LOADS_BETWEEN``: the pipeline head works between two passes.

The head calls `Scheduler.schedule()` when it may launch a pass, and what needs no
pass goes in that rhythm too: a request's load starts in the first call after the tier
has answered for it, and a later call finds the load done. While the pipeline is full
no call comes at all. And with ``ATOM_PP_LAUNCH_LEAD`` the runner waits for its GPU
inside the forward RPC, up to a whole pass: the batch is put together that much before
its launch, and the head sees nothing of what happens meanwhile.

`LoadsBetween.step` takes the place of `PPEngineCoreProc._pp_head_step`:

- A batch is put together once its launch would not wait. The bounds stay what they
  are, `pipeline_has_room` and the lead; for the lead the head asks the runner
  (`ModelRunner.forward_would_wait`) where it used to wait in the RPC.
- Until then it takes turns without a pass (`start_due_loads`). Finished loads become
  ready, answers of the tier are read, old ones asked for anew, and the loads whose
  turn is near start. No prompt token is given out, and nothing that counts passes
  counts a turn. The connector's metadata then leaves as from an idle head, to every
  stage: the loads, and the saves, state stores and P/D sends of the passes launched
  so far. A stage takes metadata and batches in the order the head sent them, so what
  is saved or sent stays behind the pass that computed it.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from atom.kv_transfer import progress_doorbell
from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.offload.load_math import tier_load_tokens
from atom.utils import envs

if TYPE_CHECKING:
    from atom.config import Config
    from atom.model_engine.block_manager import AdmissionProbe
    from atom.model_engine.pp_engine_core import PPEngineCoreProc
    from atom.model_engine.scheduler import Scheduler
    from atom.model_engine.sequence import Sequence

logger = logging.getLogger("atom")

# The least time between two turns. The threads that look prefixes up, read requests
# and send outputs share the head's process, and its GIL.
TURN_EVERY_S = 0.005
_LOG_EVERY_S = 60.0


def check_loads_between(config: Config) -> None:
    """Refuse the switch, before any weight is read, on a server it is not for."""
    from atom.kv_transfer.disaggregation.pd_producer import disaggregated_kv_role

    connectors = [name for name, _ in KVConnectorFactory.leaf_connectors(config) or ()]
    reason = None
    if config.pipeline_parallel_size <= 1:
        reason = "pipeline_parallel_size is 1, there is no pipeline to wait for"
    elif envs.ATOM_PP_LAUNCH_LEAD < 1:
        reason = (
            "it needs ATOM_PP_LAUNCH_LEAD; without it the head cannot tell whether "
            "a forward would wait for the GPU"
        )
    elif envs.ATOM_PREFILL_SHORTEST_FIRST_CREDIT is None:
        reason = (
            "it needs ATOM_PREFILL_SHORTEST_FIRST_CREDIT, the prefill order that "
            "says whose load is due"
        )
    elif "mooncake_store" not in connectors:
        reason = (
            "it needs the Mooncake Store, whose lookups tell when they have answered"
        )
    elif disaggregated_kv_role(config) != "kv_producer":
        reason = (
            "it is for a P/D prefill server; a step that decodes is over before the "
            "next one could be put together behind it"
        )
    if reason is not None:
        raise ValueError(f"ATOM_PP_HEAD_LOADS_BETWEEN: {reason}")


def _would_load(sched: Scheduler, seq: Sequence, probe: AdmissionProbe) -> bool:
    """Whether the connector will start a load for `seq` once it is admitted on `probe`.

    The connector itself says so only when the blocks are allocated. A request taken
    back then has lost the tier's answer and waits a pass more for a new one; left
    alone, it is computed by the next pass."""
    blocks = sched.block_manager
    if seq.replay_kv_load:
        return True
    if blocks.state_offload is not None and seq.has_per_req_cache:
        # It carries a state of its own: it resumes from an image of one, which has to
        # lie between the HBM hit and the end of the KV the tier holds.
        return blocks.joint_decision(seq, probe).skip_reason is None
    # A load starts at a chunk's start; a hit that ends inside one is computed to the
    # chunk's end first.
    hit = probe.num_cached_blocks * blocks.hash_block_size
    chunk = sched.kv_connector.chunk_size
    return hit % chunk == 0 and 0 < tier_load_tokens(
        hit,
        seq.offload_joint.kv_prefix_tokens,
        chunk,
        sched.config.offload_min_load_tokens,
    )


def start_due_loads(sched: Scheduler) -> int:
    """A turn of the scheduler without a pass; returns how many loads it started.

    What of `Scheduler._schedule` takes no tokens, in the same order. A load is
    admitted as in Phase 2, through the same helpers (`_early_load_admit`), and parks.
    How many may load is the prefill order's to say, as in a pass (`loads_due`). A
    request that turns out to have no load is left to the passes, which compute it."""
    blocks, early = sched.block_manager, sched._early_load
    # The last batch is issued. Not `complete_previous_state_batch`: what a batch pins
    # for the next one (`StateSlotPool.release_pins`) is counted in passes.
    blocks.complete_previous_checkpoint_batch()
    sched._prioritize_ready_remote_kv_requests()
    if sched.waiting_retention is not None:
        sched.waiting_retention.refresh(sched.waiting)
    sched._prefetch_waiting_lookups()
    early.prune({seq.id for seq in sched.waiting})
    parked = sched._num_parked_remote_kv
    for seq in sched.prefill_order.loads_due(sched):
        if seq.id in early.settled or not sched.kv_connector.admission_ready(seq):
            continue
        needs_load = sched._query_connector_prefill_match(seq, skip=False)
        probe = sched._probe_hbm_prefix(seq)
        if probe.num_cached_blocks < 0:
            break  # no room; Phase 2 ends here too
        if not (needs_load or seq.replay_kv_load):
            continue
        sched._lower_hbm_hit_for_tier(seq, probe)
        if not _would_load(sched, seq, probe):
            continue
        if sched._early_load_admit(seq, probe, needs_load) is False:
            break
    blocks.kv.flush()
    return sched._num_parked_remote_kv - parked


class LoadsBetween:
    """The head's step with the switch on, and what it keeps from step to step."""

    def __init__(
        self,
        engine: PPEngineCoreProc,
        has_room: Callable[[PPEngineCoreProc], bool],
    ) -> None:
        from atom.kv_transfer.offload.mooncake_store import async_lookup

        self._engine = engine
        self._has_room = has_room
        self._head_step = engine._pp_head_step
        # Set by the threads of the tier's client: a lookup has answered, or a lease
        # renewal a load waits for has ended or timed out (ATOM_STORE_ASYNC_RENEW).
        # Nobody else listens here: `load_wait.OffloadLoadWait` is a step hook, and a
        # pipeline's engines run none (`runs_step_hooks`).
        self._tier_spoke = threading.Event()
        async_lookup.on_answer = self._tier_spoke.set
        progress_doorbell.install(self._tier_spoke.set, coalesce=False)
        # `_state` after the last turn, and when the next one may start.
        self._seen: tuple | None = None
        self._next_turn = 0.0
        self._logged_at = time.monotonic()
        self._turns = self._loads = 0
        self._turns_s = self._longest_s = 0.0
        logger.info(
            "ATOM_PP_HEAD_LOADS_BETWEEN: the head puts a batch together when its "
            "launch would not wait, and starts loads between the passes"
        )

    def step(self) -> None:
        engine = self._engine
        if self._has_room(engine) and not engine.runner_mgr.call_func(
            "forward_would_wait", wait_out=True
        ):
            self._head_step(max_launches=1)
            return
        now = time.monotonic()
        if now >= self._next_turn and (
            self._tier_spoke.is_set() or self._state() != self._seen
        ):
            self._turn(now)
        # Launches nothing: takes the transfers' reports and the finished batches.
        self._head_step(max_launches=0)

    def _state(self) -> tuple:
        """What the engine thread changes that gives a turn something to do."""
        engine, sched = self._engine, self._engine.scheduler
        return (
            engine._ingested_seqs,  # arrivals
            # Passes put together and retired: saves and P/D sends to hand out, room,
            # and less in front of the loads that wait for their turn.
            sched._schedule_tick,
            len(engine._in_flight),
            # Loads that ended.
            len(sched.finished_recving_kv_req_ids),
            len(sched.failed_recving_kv_req_ids),
            len(sched.deferred_free_blocks),  # blocks of finished requests given back
            len(sched._rejected),  # requests that ended while they waited
        )

    def _turn(self, start: float) -> None:
        engine = self._engine
        # First: what the tier says during the turn is for the next one.
        self._tier_spoke.clear()
        self._loads += start_due_loads(engine.scheduler)
        rejected = engine.scheduler.take_rejected()
        if rejected:
            engine.output_queue.put_nowait(rejected)
        engine._dispatch_idle_offload_work()
        self._seen = self._state()
        end = time.monotonic()
        # Turns take half of the engine thread's time at most.
        self._next_turn = end + max(TURN_EVERY_S, end - start)
        self._note(start, end)

    def _note(self, start: float, end: float) -> None:
        """One line a minute with OFFLOAD_PROFILE, as the tier's own counters."""
        self._turns += 1
        self._turns_s += end - start
        self._longest_s = max(self._longest_s, end - start)
        if end - self._logged_at < _LOG_EVERY_S:
            return
        if envs.OFFLOAD_PROFILE:
            logger.info(
                "[PP-LOADS-BETWEEN] last %.0fs: turns=%d loads=%d turn_ms=%.1f "
                "max_turn_ms=%.1f",
                end - self._logged_at,
                self._turns,
                self._loads,
                self._turns_s / self._turns * 1000,
                self._longest_s * 1000,
            )
        self._logged_at = end
        self._turns = self._loads = 0
        self._turns_s = self._longest_s = 0.0
