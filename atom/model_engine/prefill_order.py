# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Who gets the prefill tokens of a step first.

A `Scheduler` chooses one order object when it is built (`choose_prefill_order`)
and calls it three times in `Scheduler._schedule`: to arrange `waiting` before
the remote-KV pass (`arrange_waiting`); for Phase 1 (`resume`), the partial
prefills in progress, before Phase 2 admits from `waiting`; and once Phase 2 is
done (`after_admission`). Those calls, and what the order sets for the Phase 2
between them (`held`, `phase2_heads`, `passes_over`), are all the scheduler knows
of it.

`ArrivalOrder`, the default, leaves `waiting` as it stands, resumes the partial
prefills in the order they run in, ahead of every waiting request, bounds
Phase 2 by nothing and keeps no state.

`ShortestFirstAdmission` (ATOM_SCHED_SHORTEST_FIRST_AGE_S,
ATOM_SCHED_PARTIAL_RESERVE_TOKENS) sorts the head of `waiting` shortest prefill
first and leaves part of Phase 1's budget to the waiting requests; unlike the
order below it runs with a KV connector.

`ShortFirstOrder` (ATOM_PREFILL_SHORT_FIRST_ROWS) puts the requests with little
prefill left ahead of the long prompts, inside a step the DP group has already
agreed on: the delayer's decision, the step's cost target and the long-prefill
cap are not its to change.
"""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.utils import envs

if TYPE_CHECKING:
    from atom.config import Config
    from atom.model_engine.block_manager import BlockManager
    from atom.model_engine.scheduler import Scheduler


class ArrivalOrder:
    """Partial prefills in the order they run in, then `waiting` as it stands."""

    # Tokens of the step that `resume` keeps out of Phase 2, for
    # `after_admission`.
    held = 0
    # Heads of `waiting` that Phase 2 may take in the step.
    phase2_heads: float = math.inf
    # Whether Phase 2, with so many tokens of the step left, leaves a request in its
    # place for a later one and goes on behind it. None: it does not ask.
    passes_over: Callable[[Scheduler, Sequence, int], bool] | None = None

    def arrange_waiting(self, sched: Scheduler) -> None:
        """Order `waiting` for the step, before the remote-KV pass. Arrival
        order leaves it as it stands."""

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


def _hit_prefill_tokens(bm: BlockManager, seq: Sequence, resume: int) -> int:
    """Tokens a waiting `seq` whose HBM prefix hit ends at `resume` would
    compute: from where Phase 2 starts its forward, below the hit when a
    model's per-request state replays some of it (`replay_start`)."""
    return max(0, seq.num_tokens - bm.replay_start(seq, resume, hit=True))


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
            # Waiting after a batch it has been in: `Scheduler.preempt` put it
            # back.
            if seq.num_forwards or self._aged(seq.id):
                front.append(seq)
                moved = moved or bool(short or late)
            # A replayed hit starts below itself, and those rows are work left
            # too.
            elif _hit_prefill_tokens(bm, seq, cached_blocks * hbs) <= self.rows:
                short.append(seq)
                moved = moved or bool(late)
            else:
                late.append(seq)
        if moved:
            for _ in range(len(front) + len(short) + len(late)):
                sched.waiting.popleft()
            sched.waiting.extendleft(reversed(front + short + late))
        return len(front) + len(short)


class ShortestFirstAdmission(ArrivalOrder):
    """Shortest prefill first in `waiting` (`age_s`, ATOM_SCHED_SHORTEST_FIRST_AGE_S)
    and a reserve of the budget running chunked prefills leave to the waiting
    requests (`reserve_tokens`, ATOM_SCHED_PARTIAL_RESERVE_TOKENS); 0 turns
    either off. Partials still go first, in the order they run in.

    With `tier_hits` (ATOM_SCHED_SHORTEST_FIRST_TIER_HIT) a prefix that the
    offload tier has answered it holds is loaded, not computed, and does not
    count. With `skip_long` (ATOM_SCHED_PARTIAL_RESERVE_SKIP_LONG) Phase 2 passes
    over a request that would become one more partial. With either, tier loads
    start beside the partials (`reserve`)."""

    # How far into `waiting` the sort looks; the rest keeps its order.
    depth = 64

    def __init__(
        self,
        age_s: float,
        reserve_tokens: int,
        tier_hits: bool = False,
        skip_long: bool = False,
    ) -> None:
        self.age_s = age_s
        self.reserve_tokens = reserve_tokens
        self.tier_hits = tier_hits
        # The reserve is for those behind a request passed over, and the age bounds its
        # wait: without either nobody is.
        self.skip_long = skip_long and age_s > 0 and reserve_tokens > 0
        self.counts_loads = tier_hits or self.skip_long

    def _aged(self, seq: Sequence, now: float) -> bool:
        """Whether no shorter request goes before `seq`: it has waited at least the
        age cap, carries no arrival stamp or is a preemption victim."""
        # `num_forwards`: it has been in a batch, so `preempt` put it back.
        return (
            seq.num_forwards > 0
            or seq.arrive_time <= 0
            or now - seq.arrive_time >= self.age_s
        )

    def _tier_load(self, sched: Scheduler, seq: Sequence, resume: int) -> range | None:
        """The tokens a tier load would bring `seq`, whose HBM hit ends at `resume`.
        None where nobody knows. Empty when no load would run, or admission would not
        take `seq` to it: a prompt that prefills whole needs room for all that HBM
        lacks, load or not, and the long-prefill cap or a checkpoint can end the chunk
        before the load short of it, which costs `seq` the load."""
        conn = sched.kv_connector
        if conn is None or not self.counts_loads:
            return None
        if sched._requires_atomic_prefill(seq):
            return range(0)
        load = conn.loadable_tier_span(seq, resume)
        if load and load.start > resume:
            start = sched.block_manager.replay_start(seq, resume, hit=True)
            chunk = min(
                load.start - start, sched._new_prefill_tokens(seq, start, resume)
            )
            chunk = sched._preview_prefill_chunk(seq, start, resume, chunk)
            if start + chunk < load.start:
                return range(0)
        return load

    @staticmethod
    def _asks(
        sched: Scheduler, seq: Sequence, resume: int, load: range | None
    ) -> tuple[float, float]:
        """Tokens a step must have left to take `seq`, whose HBM hit ends at `resume`,
        to its tier `load`, or without one to the end of its prefill (no number where
        the long-prefill cap would cut it), and how many of them it computes."""
        bm = sched.block_manager
        if not load:
            if sched._new_prefill_tokens(seq, resume) < seq.num_tokens - resume:
                return math.inf, math.inf
            tokens = _hit_prefill_tokens(bm, seq, resume)
            return tokens, tokens
        # Admission cuts a chunk to whole units and admits none that ends at or below
        # the hit, for a load too.
        start, unit = bm.replay_start(seq, resume, hit=True), sched._chunk_alignment()
        asks = -(-(max(load.start, resume + 1) - start) // unit) * unit
        return asks, load.start - start if load.start > resume else 0

    def arrange_waiting(self, sched: Scheduler) -> None:
        """Reorder the head of `waiting` shortest prefill first.

        Four groups, in this order, each keeping its queue order: requests
        that own blocks (a tier resume: moving them back would hold their
        blocks longer), preemption victims (`Scheduler.preempt` put them back
        at the head after KV pressure freed their blocks: requests admitted
        ahead would take the KV they need) with the requests that have waited
        at least the age cap or carry no arrival stamp (so no request
        starves), the rest by the prefill tokens they would compute -- the
        prompt from where Phase 2 starts past the memoised HBM prefix probe,
        as the reserve counts it (with `tier_hits`, without what a tier load would
        bring), or the whole prompt when the probe refuses
        --, then requests parked for a remote/tier load, behind as Phase 2
        left them. Only the first `depth` entries are ordered. Admission
        rules are unchanged.
        """
        age = self.age_s
        if age <= 0 or len(sched.waiting) < 2:
            return
        depth = min(len(sched.waiting), self.depth)
        head = list(itertools.islice(sched.waiting, depth))
        now = time.time()
        owned, aged, rest, loading = [], [], [], []
        for seq in head:
            if seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS:
                loading.append(seq)
            elif seq.block_table:
                owned.append(seq)
            elif self._aged(seq, now):
                aged.append(seq)
            else:
                rest.append(seq)

        bm = sched.block_manager

        def new_tokens(seq: Sequence) -> int:
            if seq.status == SequenceStatus.ABORTED:
                return 0
            cached_blocks = bm.can_allocate_memoized(seq)
            if cached_blocks < 0:
                return seq.num_tokens
            resume, before = cached_blocks * bm.hash_block_size, 0
            if self.tier_hits and (load := self._tier_load(sched, seq, resume)):
                _, before = self._asks(sched, seq, resume, load)
                resume = load.stop
            return before + _hit_prefill_tokens(bm, seq, resume)

        ordered = (
            owned
            + aged
            + (sorted(rest, key=new_tokens) if len(rest) > 1 else rest)
            + loading
        )
        if ordered == head:
            return
        for _ in range(depth):
            sched.waiting.popleft()
        sched.waiting.extendleft(reversed(ordered))

    def resume(
        self,
        sched: Scheduler,
        scheduled_seqs: dict[int, Sequence],
        num_scheduled_tokens: list[int],
        num_seqs_prefill: int,
        num_batched_tokens: int,
        budget: int,
    ) -> tuple[int, int]:
        """As in arrival order, on the `budget` less the reserve."""
        if sched._partial_prefill_count > 0:
            budget -= self.reserve(sched, budget)
        counts = super().resume(
            sched,
            scheduled_seqs,
            num_scheduled_tokens,
            num_seqs_prefill,
            num_batched_tokens,
            budget,
        )
        fills = (
            self.counts_loads
            and sched._partial_prefill_count > 0
            and budget - counts[1] < sched._chunk_alignment()
        )
        if not fills:
            # The partials leave more than the reserve: one more starts in it.
            self.phase2_heads = math.inf
        self.passes_over = self._does_not_fit if fills and self.skip_long else None
        return counts

    def _does_not_fit(self, sched: Scheduler, seq: Sequence, left: int) -> bool:
        """`passes_over` beside partials that fill the step: a request that would
        only become one more waits."""
        bm = sched.block_manager
        cached_blocks = bm.can_allocate_memoized(seq)
        if cached_blocks < 0:
            return False  # admission stops at it
        resume = cached_blocks * bm.hash_block_size
        load = self._tier_load(sched, seq, resume)
        return self._asks(sched, seq, resume, load)[0] > left

    def reserve(self, sched: Scheduler, budget: int) -> int:
        """Tokens of this step's prefill `budget` running chunked prefills leave
        to waiting requests, so a long prefill does not hold short requests
        behind it until its last chunk: the whole prefill of the waiting heads,
        in order, while it fits the reserve -- a head that would not finish in
        it, or that the long-prefill cap would cut (a tier resume is never
        cut), ends the count, as it would only become one more partial. Heads
        Phase 2 walks past this step are not counted: up to its bypass limit,
        one with a tier load coming or a pending lookup or shared prefix
        (P/D, whose admission gate Phase 2 also walks past, is refused at
        startup). The count stops where
        admission's probe stops (an allocation refusal, the remote-KV slots,
        an in-flight prefix wait). 0 when off, when no slot is free, or when
        the partials would be left less than one aligned chunk unit. Probes
        without recording.

        With `tier_hits` or `skip_long` a head known to have a tier load coming counts
        with what it computes before that load; one whose load starts at once computes
        nothing, and only needs a step with room left. What is left is for the heads
        counted: Phase 2 goes no further than the count (`phase2_heads`). With
        `skip_long` a head that does not fit ends it only when `_aged`, which bounds
        its wait: Phase 2 passes over the others (`passes_over`), and so does the
        count."""
        cap, unit = self.reserve_tokens, sched._chunk_alignment()
        if self.counts_loads:
            self.phase2_heads = math.inf
            cap = min(cap, budget - unit)  # more than that the partials do not leave
        slots = sched.max_num_seqs - len(sched.running)
        if cap <= 0 or slots <= 0 or not sched.waiting:
            return 0
        # Tokens the heads counted so far compute, and the reserve with which each of
        # them has what it asks for at its turn.
        need = room = 0
        bm = sched.block_manager
        bypass = sched._prefix_bypass_limit()  # how far Phase 2 walks past parked heads
        for ahead, seq in enumerate(sched.waiting):
            if slots <= 0:
                break
            if not sched._is_admittable_prefill(seq):
                continue
            tier_waiter = sched._tier_waiter_resume(seq)
            if tier_waiter is not None:
                # From where the load left it; Phase 2 resumes it uncapped.
                asks = spends = max(0, seq.num_tokens - tier_waiter[1])
            else:
                if bm.shared_prefix_pending(seq) or sched._head_waits_on_tier_lookup(
                    seq
                ):
                    bypass -= 1
                    if bypass < 0:
                        break
                    continue
                cached_blocks = bm.can_allocate_memoized(seq)
                if cached_blocks < 0 or slots <= sched._num_parked_remote_kv:
                    break
                resume = cached_blocks * bm.hash_block_size
                load = self._tier_load(sched, seq, resume)
                if (
                    load is None
                    and not self.skip_long
                    and seq.offload_joint.kv_prefix_tokens > resume
                ):
                    continue  # Phase 2 loads it from the tier first
                asks, spends = self._asks(sched, seq, resume, load)
            # The whole prefill, not one long-prefill-capped chunk.
            if need + asks > cap:
                if (
                    self.skip_long
                    and tier_waiter is None
                    and not self._aged(seq, time.time())
                ):
                    continue
                break
            if (
                tier_waiter is None
                and sched._local_prefill_coalescing
                and sched._waits_for_inflight_prefix(seq, load.stop if load else resume)
            ):
                break
            room = max(room, need + asks)
            need += spends
            slots -= 1
        else:
            ahead = math.inf
        if self.counts_loads:
            self.phase2_heads = ahead
        # A partial's chunk is floored onto the grid: less room starves it.
        if budget - room < unit:
            return 0
        return room


def choose_prefill_order(sched: Scheduler, config: Config) -> ArrivalOrder:
    """The order `sched` gives prefill out in: `ShortFirstOrder` with
    ATOM_PREFILL_SHORT_FIRST_ROWS set, `ShortestFirstAdmission` with
    ATOM_SCHED_SHORTEST_FIRST_AGE_S or ATOM_SCHED_PARTIAL_RESERVE_TOKENS set,
    `ARRIVAL_ORDER` otherwise. Refuses at startup a setting that cannot work,
    and a server the order is not for."""
    rows = envs.ATOM_PREFILL_SHORT_FIRST_ROWS
    age_s = envs.ATOM_SCHED_SHORTEST_FIRST_AGE_S
    reserve_tokens = envs.ATOM_SCHED_PARTIAL_RESERVE_TOKENS
    switches = [
        name
        for name, value in (
            ("ATOM_PREFILL_SHORT_FIRST_ROWS", rows),
            ("ATOM_SCHED_SHORTEST_FIRST_AGE_S", age_s),
            ("ATOM_SCHED_PARTIAL_RESERVE_TOKENS", reserve_tokens),
        )
        if value
    ]
    if not switches:
        return ARRIVAL_ORDER
    if config.enable_rapidserve:
        # Both of its engines build a `Scheduler` first; neither of the
        # schedulers they run (`PrefillScheduler`, `DecodeScheduler`) asks an
        # order.
        refusal = "--enable-rapidserve"
    elif config.scheduler_delay_factor > 0:
        # Phase 2 then admits on a clock of its own: no order has been run
        # with it, and the reserve would be left for a Phase 2 it holds.
        refusal = "--scheduler-delay-factor"
    elif config.enable_mixed_prefill_decode:
        # A step's prefill then shares its forward with the decodes: no order
        # has been written or run for it.
        refusal = "--enable-mixed-prefill-decode"
    elif rows == 0:
        # Refused where it has not been run: it was measured only with DP=1
        # and an offload connector (whose tier resumes and parked remote-KV
        # requests the sort and the reserve handle).
        from atom.kv_transfer.disaggregation.factory import (
            PD_TRANSFER_BACKENDS,
            KVConnectorFactory,
        )

        if config.parallel_config.data_parallel_size > 1:
            # The sort runs before the delayer reads the queue, so it would
            # change what a rank reports to the group.
            refusal = "data parallelism (DP > 1)"
        # The factory's own walk (any role, `multi` at any depth); a config it
        # cannot walk (None) is the factory's error, raised building it.
        elif any(
            name in PD_TRANSFER_BACKENDS
            for name, _ in KVConnectorFactory.leaf_connectors(config) or ()
        ):
            refusal = "prefill/decode disaggregation (a P/D transfer connector)"
        else:
            return ShortestFirstAdmission(
                age_s,
                reserve_tokens,
                envs.ATOM_SCHED_SHORTEST_FIRST_TIER_HIT,
                envs.ATOM_SCHED_PARTIAL_RESERVE_SKIP_LONG,
            )
    else:
        if age_s > 0 or reserve_tokens > 0:
            # The short-first order splits the step between waiting requests
            # and partials by its own rules and bounds a long prompt's wait its
            # own way; mixed with these two, neither bound holds.
            raise ValueError(
                "ATOM_SCHED_SHORTEST_FIRST_AGE_S and "
                "ATOM_SCHED_PARTIAL_RESERVE_TOKENS do not apply with "
                "ATOM_PREFILL_SHORT_FIRST_ROWS; unset one"
            )
        long_rows = envs.ATOM_PREFILL_SHORT_FIRST_LONG_ROWS
        if not 0 < long_rows < sched.max_num_batched_tokens:
            raise ValueError(
                "ATOM_PREFILL_SHORT_FIRST_LONG_ROWS must be positive and below "
                f"--max-num-batched-tokens ({sched.max_num_batched_tokens}); "
                f"got {long_rows}"
            )
        if sched.kv_connector is None:
            return ShortFirstOrder(
                rows, long_rows, envs.ATOM_PREFILL_SHORT_FIRST_MAX_SKIPS
            )
        # A connector parks, promotes and re-queues requests in `waiting` by
        # its own rules; this order has not been written for them.
        refusal = "a KV connector (prefill/decode disaggregation, KV offload)"
    one = len(switches) == 1
    raise ValueError(
        f"{' and '.join(switches)} {'does' if one else 'do'} not apply with "
        f"{refusal}; unset {'it' if one else 'them'}"
    )
