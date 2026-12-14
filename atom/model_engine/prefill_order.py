# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Who gets the prefill tokens of a step first.

A `Scheduler` chooses one order object when it is built (`choose_prefill_order`)
and hands it Phase 1 of `Scheduler._schedule` (`resume`): the partial prefills
in progress, before Phase 2 admits from `waiting`. That one call is all the
scheduler knows of it.

`ArrivalOrder`, the default, resumes the partial prefills in the order they run
in, ahead of every waiting request, and keeps no state.

`ShortFirstOrder` (ATOM_PREFILL_SHORT_FIRST_ROWS) puts the requests with little
prefill left ahead of the long prompts, inside a step the DP group has already
agreed on: the delayer's decision, the step's cost target and the long-prefill
cap are not its to change.
"""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

from atom.model_engine.block_manager import AdmissionProbe
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.utils import envs

if TYPE_CHECKING:
    from atom.config import Config
    from atom.model_engine.scheduler import Scheduler


class ArrivalOrder:
    """Partial prefills in the order they run in, then `waiting` as it stands."""

    def resume(
        self,
        sched: Scheduler,
        scheduled_seqs: dict[int, Sequence],
        num_scheduled_tokens: list[int],
        num_seqs_prefill: int,
        num_batched_tokens: int,
        budget: int,
    ) -> tuple[int, int]:
        """Give the partial prefills in progress their next chunks; returns the
        sequences and tokens in the step's prefill so far."""
        # The steady decode state has none: skip the scan of `running`.
        if sched._partial_prefill_count > 0:
            return sched._resume_partial_prefills(
                sched.running,
                scheduled_seqs,
                num_scheduled_tokens,
                num_seqs_prefill,
                num_batched_tokens,
                budget,
            )
        return num_seqs_prefill, num_batched_tokens


ARRIVAL_ORDER = ArrivalOrder()

# Before every request's arrival.
_NOBODY = (-math.inf, -1)

# A waiting request ahead of the long prompts: the request, where its forward
# starts, where it resumes (its prefix hit), the KV blocks it takes.
_Ask = tuple[Sequence, int, int, int]


def _arrival(seq: Sequence) -> tuple[float, int]:
    """When `seq` arrived. Its id is not that: every frontend worker numbers
    its own requests. It only orders two requests whose clocks tie."""
    return seq.arrive_time, seq.id


class ShortFirstOrder(ArrivalOrder):
    """Requests with at most `rows` new tokens left ("short") ahead of the
    longer prompts, on this rank, in every prefill step.

    A two-tier key. The front tier is not ordered by length: a preemption
    victim until it is admitted again, and a request that `max_skips` steps
    have overtaken until its prefill is done, which bounds how long a long
    prompt can be starved. The rest goes by the prefill work
    left, short ahead of long. Arrival order (`Sequence.arrive_time`) holds
    inside each group. "Left" is after prefix reuse: a waiting request is asked what the
    cache serves it now, a partial prefill has its own progress.

    A step overtakes a request when it gives prefill to a later arrival and
    none to the request, which had prefill left and could have been admitted.
    A step that gives it prefill, or gives none to anybody after it, does not
    count: a queue of short requests alone never reaches the bound.

    The long prompts in progress take what the requests ahead of them leave of
    the step, in tokens and in cost, and `long_rows` tokens of it at least.
    Ahead of them are the requests this step can admit: one a seat in
    `running`, as many as the KV pool has room for, the front tier first.

    All of its state is here, keyed by `Sequence.id`. What Phase 2 admitted and
    whom the scheduler preempted it reads off the requests themselves:
    `Sequence.num_forwards` counts the batches a request has been in, so a
    waiting request that has been in one is a preemption victim, and one whose
    count has grown since the last step was given prefill in it.
    """

    def __init__(self, rows: int, long_rows: int, max_skips: int) -> None:
        self.rows = rows
        self.long_rows = long_rows
        self.max_skips = max_skips
        # Steps that overtook each request still on its way.
        self._overtaken: dict[int, int] = {}
        # The last step, settled at the start of the next (`_settle`): the
        # requests it found waiting, each with the forwards it had had; the
        # partial prefills it resumed none of; and the latest arrival among
        # those it did resume.
        self._waited: list[tuple[Sequence, int]] = []
        self._idle: list[Sequence] = []
        self._latest_resumed = _NOBODY

    def skips(self, seq: Sequence) -> int:
        """Steps that have overtaken `seq`, the last one included."""
        latest, unserved = self._last_step()
        last = _arrival(seq) < latest and any(seq is other for other in unserved)
        return self._overtaken.get(seq.id, 0) + last

    def _last_step(self) -> tuple[tuple[float, int], list[Sequence]]:
        """The arrival of the latest request the last step gave prefill, and
        the requests with prefill left that it gave none."""
        latest = self._latest_resumed
        unserved = list(self._idle)
        for seq, forwards in self._waited:
            if seq.num_forwards > forwards:
                # Phase 2 admitted it: it has been in the step's batch.
                latest = max(latest, _arrival(seq))
            else:
                unserved.append(seq)
        return latest, unserved

    def _settle(self) -> None:
        """Charge the last step's overtakes: every request it left without
        prefill while a later arrival got some."""
        latest, unserved = self._last_step()
        overtaken = self._overtaken
        for seq in unserved:
            if _arrival(seq) < latest:
                overtaken[seq.id] = overtaken.get(seq.id, 0) + 1
        self._waited = []
        self._idle = []
        self._latest_resumed = _NOBODY

    def _aged(self, seq_id: int) -> bool:
        return 0 < self.max_skips <= self._overtaken.get(seq_id, 0)

    def resume(
        self,
        sched: Scheduler,
        scheduled_seqs: dict[int, Sequence],
        num_scheduled_tokens: list[int],
        num_seqs_prefill: int,
        num_batched_tokens: int,
        budget: int,
    ) -> tuple[int, int]:
        self._settle()
        front: list[Sequence] = []
        short: list[Sequence] = []
        long: list[Sequence] = []
        if sched._partial_prefill_count > 0:
            holds = sched._checkpoint_holds
            for seq in sched.running:
                if not seq.is_partial_prefill or seq.id in holds:
                    continue
                if seq.num_tokens - seq.num_cached_tokens <= self.rows:
                    short.append(seq)
                elif self._aged(seq.id):
                    front.append(seq)
                else:
                    long.append(seq)
        partials = front + short + long
        ahead = self._order_waiting(sched)
        counts = num_seqs_prefill, num_batched_tokens
        if front or short:
            counts = sched._resume_partial_prefills(
                front + short, scheduled_seqs, num_scheduled_tokens, *counts, budget
            )
        if long:
            counts = self._resume_long(
                sched,
                long,
                ahead,
                scheduled_seqs,
                num_scheduled_tokens,
                *counts,
                budget,
            )
        for seq in partials:
            if seq.id in scheduled_seqs:
                self._latest_resumed = max(self._latest_resumed, _arrival(seq))
            else:
                self._idle.append(seq)
        self._forget_finished(sched)
        return counts

    def _forget_finished(self, sched: Scheduler) -> None:
        """Drop the counts of requests that have left the scheduler, once they
        outnumber those still in it. A request keeps its count wherever it
        waits, behind the part of `waiting` a step walks too."""
        if len(self._overtaken) <= 4 * (len(sched.running) + len(sched.waiting)) + 256:
            return
        live = {seq.id for seq in itertools.chain(sched.running, sched.waiting)}
        self._overtaken = {k: v for k, v in self._overtaken.items() if k in live}

    def _order_waiting(self, sched: Scheduler) -> list[_Ask]:
        """Put the head of `waiting` in this step's order: front tier, short,
        long. Up to the first request that cannot be admitted now, which
        nothing overtakes, as in arrival order.

        Returns the requests of the front tier, then the short ones, in the
        order Phase 2 will try them, each with where its forward starts, where
        it resumes and the KV blocks it takes (`_ahead` counts what they get).
        """
        bm = sched.block_manager
        hbs = bm.hash_block_size
        front: list[_Ask] = []
        short: list[_Ask] = []
        late: list[Sequence] = []
        moved = False
        for seq in itertools.islice(sched.waiting, sched.max_num_seqs):
            if (
                seq.status
                in (SequenceStatus.ABORTED, SequenceStatus.WAITING_FOR_REMOTE_KVS)
                # A drain holds it: Phase 2 passes over it until the drain ends.
                or sched._held_back(seq)
                or sched._unschedulable_reason(seq) is not None
                # Its prefix is on its way from another rank's pool: Phase 2
                # parks it until the copy lands.
                or bm.shared_prefix_pending(seq)
            ):
                break
            # The exact probe's answer; the walk is memoised across steps.
            probe = AdmissionProbe()
            cached_blocks = bm.can_allocate_memoized(seq, probe)
            if cached_blocks < 0:
                break
            self._waited.append((seq, seq.num_forwards))
            resume = cached_blocks * hbs
            # Where its forward will start, as Phase 2 sizes it: a replayed
            # hit starts below itself, and those rows are work left too.
            start = bm.replay_start(seq, resume, hit=True)
            ask = seq, start, resume, probe.num_new_blocks
            # Waiting after a batch it has been in: `Scheduler.preempt` put it
            # back.
            if seq.num_forwards or self._aged(seq.id):
                front.append(ask)
                moved = moved or bool(short or late)
            elif seq.num_tokens - start <= self.rows:
                short.append(ask)
                moved = moved or bool(late)
            else:
                late.append(seq)
        ahead = front + short
        if moved:
            for _ in range(len(ahead) + len(late)):
                sched.waiting.popleft()
            sched.waiting.extendleft(reversed([ask[0] for ask in ahead] + late))
        return ahead

    def _ahead(
        self, sched: Scheduler, asks: list[_Ask], left: int
    ) -> tuple[int, float]:
        """The tokens and the cost of what Phase 2 will admit of `asks`, with
        `left` tokens of the step for them. Phase 2 admits one request after
        another and stops at the first it cannot take: one without a seat in
        `running`, without room in the KV pool beside those before it, one the
        local coalescer makes wait for an in-flight prefix, one that prefills
        in one piece and no longer fits, one whose chunk would not pass the
        point it resumed at. `Scheduler._probe_local_prefill_work` stops at the
        same requests, but for the pool's room, which it asks of each alone.

        Not foreseen: an allocation the state checkpoints refuse when Phase 2
        commits it. Such a step carries less than it could."""
        bm = sched.block_manager
        seats = sched.max_num_seqs - len(sched.running)
        tokens, cost = 0, 0.0
        # No decode reserve on top: the order does not start with mixed
        # prefill-decode, the one mode that holds pages back for the decodes.
        blocks = 0
        for seq, start, resume, new_blocks in asks[: max(seats, 0)]:
            blocks += new_blocks
            if not bm._has_page_units(blocks) or (
                sched._local_prefill_coalescing
                and sched._waits_for_inflight_prefix(
                    seq, max(resume, seq.offload_joint.kv_prefix_tokens)
                )
            ):
                break
            ask = sched._new_prefill_tokens(seq, start, resume)
            chunk = min(ask, left - tokens)
            if chunk < ask:
                if sched._requires_atomic_prefill(seq):
                    break
                # A chunk cut short lands on the chunk grid.
                chunk -= chunk % sched._chunk_alignment()
            if chunk <= 0 or sched._waits_below_resume(seq, start, chunk, resume):
                break
            tokens += chunk
            cost += sched._chunk_cost(start, chunk)
        return tokens, cost

    def _resume_long(
        self,
        sched: Scheduler,
        seqs: list[Sequence],
        ahead: list[_Ask],
        scheduled_seqs: dict[int, Sequence],
        num_scheduled_tokens: list[int],
        num_seqs_prefill: int,
        num_batched_tokens: int,
        budget: int,
    ) -> tuple[int, int]:
        """The next chunks of the long prompts in progress, sized before
        Phase 2 admits the requests that go ahead of them: what those leave of
        `budget` and of the step's cost target, and `long_rows` tokens at
        least, whatever they ask for. Without that floor a rank with a standing
        queue of short requests would leave its long prompts where they are.
        The floor comes out of the step, never on top of it: the requests
        ahead get that much less, and under a cost target below the floor's
        cost the long prompts get the target, as in arrival order."""
        # The requests ahead are counted inside what the held tokens leave of
        # the step: `long_rows` of it stay for the long prompts.
        ahead_tokens, ahead_cost = self._ahead(
            sched, ahead, budget - num_batched_tokens - self.long_rows
        )
        limit = sched._tick_cost_limit
        if limit < math.inf:
            spent = sched._tick_cost
            oldest = seqs[0]
            start = sched.block_manager.replay_start(
                oldest, oldest.num_cached_tokens, hit=False
            )
            # One token more: `Scheduler._prefill_room` rounds the room down.
            floor = sched._chunk_cost(start, self.long_rows + 1)
            share = max(limit - spent - ahead_cost, floor)
            sched._tick_cost_limit = min(limit, spent + share)
        counts = sched._resume_partial_prefills(
            seqs,
            scheduled_seqs,
            num_scheduled_tokens,
            num_seqs_prefill,
            num_batched_tokens,
            budget - ahead_tokens,
        )
        sched._tick_cost_limit = limit
        return counts


def choose_prefill_order(sched: Scheduler, config: Config) -> ArrivalOrder:
    """The order `sched` gives prefill out in: `ShortFirstOrder` with
    ATOM_PREFILL_SHORT_FIRST_ROWS set, `ARRIVAL_ORDER` otherwise. Refuses at
    startup a setting that cannot work, and a server the order is not for."""
    rows = envs.ATOM_PREFILL_SHORT_FIRST_ROWS
    if rows == 0:
        return ARRIVAL_ORDER
    long_rows = envs.ATOM_PREFILL_SHORT_FIRST_LONG_ROWS
    if not 0 < long_rows < sched.max_num_batched_tokens:
        raise ValueError(
            "ATOM_PREFILL_SHORT_FIRST_LONG_ROWS must be positive and below "
            f"--max-num-batched-tokens ({sched.max_num_batched_tokens}); "
            f"got {long_rows}"
        )
    if sched.kv_connector is not None:
        # A connector parks, promotes and re-queues requests in `waiting` by
        # its own rules; this order has not been written for them.
        refusal = "a KV connector (prefill/decode disaggregation, KV offload)"
    elif config.enable_rapidserve:
        # Both of its engines build a `Scheduler` first; neither of the
        # schedulers they run (`PrefillScheduler`, `DecodeScheduler`) asks an
        # order.
        refusal = "--enable-rapidserve"
    elif config.scheduler_delay_factor > 0:
        # Phase 2 then decides on its own clock whether it admits at all: what
        # a step holds for the requests ahead may be left to nobody.
        refusal = "--scheduler-delay-factor"
    elif config.enable_mixed_prefill_decode:
        # A step's prefill then shares its forward, and the KV pool's free
        # pages, with the decodes: the order has not been written or run for
        # it.
        refusal = "--enable-mixed-prefill-decode"
    else:
        refusal = None
    if refusal is not None:
        raise ValueError(
            f"ATOM_PREFILL_SHORT_FIRST_ROWS does not apply with {refusal}; unset it"
        )
    return ShortFirstOrder(rows, long_rows, envs.ATOM_PREFILL_SHORT_FIRST_MAX_SKIPS)
