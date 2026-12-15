# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Who gets the prefill tokens of a step first.

A `Scheduler` chooses one order object when it is built (`choose_prefill_order`)
and calls it twice in `Scheduler._schedule`: for Phase 1 (`resume`), the partial
prefills in progress, before Phase 2 admits from `waiting`; and once Phase 2 is
done (`after_admission`). Those two calls, and what the order sets for the
Phase 2 between them (`held`, `phase2_heads`), are all the scheduler knows of
it.

`ArrivalOrder`, the default, resumes the partial prefills in the order they run
in, ahead of every waiting request, bounds Phase 2 by nothing and keeps no
state.

`ShortFirstOrder` (ATOM_PREFILL_SHORT_FIRST_ROWS) puts the requests with little
prefill left ahead of the long prompts, inside a step the DP group has already
agreed on: the delayer's decision, the step's cost target and the long-prefill
cap are not its to change.
"""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.utils import envs

if TYPE_CHECKING:
    from atom.config import Config
    from atom.model_engine.scheduler import Scheduler


class ArrivalOrder:
    """Partial prefills in the order they run in, then `waiting` as it stands."""

    # Tokens of the step that `resume` keeps out of Phase 2, for
    # `after_admission`.
    held = 0
    # Heads of `waiting` that Phase 2 may take in the step.
    phase2_heads: float = math.inf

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

    def after_admission(
        self,
        sched: Scheduler,
        scheduled_seqs: dict[int, Sequence],
        num_scheduled_tokens: list[int],
        num_seqs_prefill: int,
        num_batched_tokens: int,
        budget: int,
    ) -> tuple[int, int]:
        """Phase 2 has admitted what it could of `waiting`: the turn of what
        `resume` left for after it, within the step's whole `budget`. Nothing,
        in arrival order."""
        return num_seqs_prefill, num_batched_tokens


ARRIVAL_ORDER = ArrivalOrder()

# Before every request's arrival.
_NOBODY = (-math.inf, -1)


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
    prompt can be starved. The rest goes by the prefill work left, short ahead
    of long. Arrival order (`Sequence.arrive_time`) holds inside each group.
    "Left" is after prefix reuse: a waiting request is asked what the cache
    serves it now, a partial prefill has its own progress.

    A step overtakes a request when it gives prefill to a later arrival and
    none to the request, which had prefill left and could have been admitted.
    A step that gives it prefill, or gives none to anybody after it, does not
    count: a queue of short requests alone never reaches the bound.

    The long prompts in progress take what is left of the step, in tokens and
    in cost. Nothing of Phase 2 is foreseen: with a request waiting to go
    ahead of them, `resume` resumes the front tier and the short prompts only,
    holds `long_rows` tokens and their cost out of Phase 2 and bounds it to
    the waiting requests that go ahead (`phase2_heads`), and `after_admission`
    gives the long prompts whatever is really left. The tokens are held back
    from admission, not from the prompts `resume` serves, so a step can still
    leave the long prompts nothing: the skip bound covers that. A long prompt
    still waiting is not admitted in such a step: it gets its first chunk
    after the ones in progress, as in arrival order. With nobody waiting to go
    ahead, the long prompts are resumed in `resume` and Phase 2 is not
    bounded, as in arrival order.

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
        # From `resume` to `after_admission` of one step, with `held` and
        # `phase2_heads`: the long prompts in progress left for after Phase 2,
        # and the group's cost target while Phase 2 runs under less.
        self._deferred: list[Sequence] = []
        self._cost_limit = math.inf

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
        ahead = self._order_waiting(sched)
        counts = num_seqs_prefill, num_batched_tokens
        if front or short:
            counts = sched._resume_partial_prefills(
                front + short, scheduled_seqs, num_scheduled_tokens, *counts, budget
            )
            self._note(front + short, scheduled_seqs)
        if long and ahead:
            self._hold(sched, long, ahead)
        elif long:
            # Nobody waits to go ahead of them: as in arrival order.
            counts = sched._resume_partial_prefills(
                long, scheduled_seqs, num_scheduled_tokens, *counts, budget
            )
            self._note(long, scheduled_seqs)
        self._forget_finished(sched)
        return counts

    def after_admission(
        self,
        sched: Scheduler,
        scheduled_seqs: dict[int, Sequence],
        num_scheduled_tokens: list[int],
        num_seqs_prefill: int,
        num_batched_tokens: int,
        budget: int,
    ) -> tuple[int, int]:
        """The long prompts in progress that `resume` left for now take what
        is left of the step: the `held` tokens Phase 2 ran without, unless the
        prompts resumed before it took them, and whatever it did not admit
        into."""
        counts = num_seqs_prefill, num_batched_tokens
        deferred = self._deferred
        if deferred:
            sched._tick_cost_limit = self._cost_limit
            counts = sched._resume_partial_prefills(
                deferred, scheduled_seqs, num_scheduled_tokens, *counts, budget
            )
            self._note(deferred, scheduled_seqs)
            self._deferred = []
            self.held = 0
            self.phase2_heads = math.inf
        return counts

    def _note(self, seqs: list[Sequence], scheduled_seqs: dict[int, Sequence]) -> None:
        """Keep, for `_settle`, which of the prompts in progress `seqs` this
        step resumed."""
        for seq in seqs:
            if seq.id in scheduled_seqs:
                self._latest_resumed = max(self._latest_resumed, _arrival(seq))
            else:
                self._idle.append(seq)

    def _hold(self, sched: Scheduler, long: list[Sequence], ahead: int) -> None:
        """Leave the long prompts in progress for after Phase 2, which takes
        the `ahead` waiting requests that go before them and no other, with
        `long_rows` tokens of the step, and their cost, held back. Without
        those a rank with a standing queue of short requests would leave its
        long prompts where they are. They come out of the step, never on top
        of it: admission gets that much less. Without the bound on its heads
        Phase 2 would go on to a long prompt still waiting, ahead of the ones
        in progress."""
        self._deferred = long
        self.held = self.long_rows
        self.phase2_heads = ahead
        self._cost_limit = limit = sched._tick_cost_limit
        if limit < math.inf:
            oldest = long[0]
            start = sched.block_manager.replay_start(
                oldest, oldest.num_cached_tokens, hit=False
            )
            # One token more: `Scheduler._prefill_room` rounds the room down.
            held_cost = sched._chunk_cost(start, self.long_rows + 1)
            sched._tick_cost_limit = limit - held_cost

    def _forget_finished(self, sched: Scheduler) -> None:
        """Drop the counts of requests that have left the scheduler, once they
        outnumber those still in it. A request keeps its count wherever it
        waits, behind the part of `waiting` a step walks too."""
        if len(self._overtaken) <= 4 * (len(sched.running) + len(sched.waiting)) + 256:
            return
        live = {seq.id for seq in itertools.chain(sched.running, sched.waiting)}
        self._overtaken = {k: v for k, v in self._overtaken.items() if k in live}

    def _order_waiting(self, sched: Scheduler) -> int:
        """Put the head of `waiting` in this step's order: front tier, short,
        long. Up to the first request that cannot be admitted now, which
        nothing overtakes, as in arrival order.

        Returns how many of them are of the front tier or short, now the
        first of `waiting`: those go ahead of the long prompts in progress."""
        bm = sched.block_manager
        hbs = bm.hash_block_size
        front: list[Sequence] = []
        short: list[Sequence] = []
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
            cached_blocks = bm.can_allocate_memoized(seq)
            if cached_blocks < 0:
                break
            self._waited.append((seq, seq.num_forwards))
            # Where its forward will start, as Phase 2 sizes it: a replayed
            # hit starts below itself, and those rows are work left too.
            start = bm.replay_start(seq, cached_blocks * hbs, hit=True)
            # Waiting after a batch it has been in: `Scheduler.preempt` put it
            # back.
            if seq.num_forwards or self._aged(seq.id):
                front.append(seq)
                moved = moved or bool(short or late)
            elif seq.num_tokens - start <= self.rows:
                short.append(seq)
                moved = moved or bool(late)
            else:
                late.append(seq)
        if moved:
            for _ in range(len(front) + len(short) + len(late)):
                sched.waiting.popleft()
            sched.waiting.extendleft(reversed(front + short + late))
        return len(front) + len(short)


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
        # Phase 2 then admits on a clock of its own: the order has not been
        # run with it.
        refusal = "--scheduler-delay-factor"
    elif config.enable_mixed_prefill_decode:
        # A step's prefill then shares its forward with the decodes: the
        # order has not been written or run for it.
        refusal = "--enable-mixed-prefill-decode"
    else:
        refusal = None
    if refusal is not None:
        raise ValueError(
            f"ATOM_PREFILL_SHORT_FIRST_ROWS does not apply with {refusal}; unset it"
        )
    return ShortFirstOrder(rows, long_rows, envs.ATOM_PREFILL_SHORT_FIRST_MAX_SKIPS)
