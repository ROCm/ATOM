# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Who gets the prefill tokens of a step first.

A `Scheduler` chooses one order object when it is built (`choose_prefill_order`)
and calls it three times in `Scheduler._schedule`: to arrange `waiting` before
the remote-KV pass (`arrange_waiting`); for Phase 1 (`resume`), the partial
prefills in progress, before Phase 2 admits from `waiting`; and once Phase 2 is
done (`after_admission`). Phase 2 also asks it whether to leave a request for a
later step (`passes_over`), and the scheduler reports every answer of a KV tier to
it (`on_tier_answer`). Those calls, and what the order sets for the Phase 2
between them (`held`, `phase2_heads`), are all the scheduler knows of it.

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

`ShortestFirstOrder` (ATOM_PREFILL_SHORTEST_FIRST_CREDIT) orders the waiting
requests and the prompts in progress together, by the prefill each has left less
a credit for its wait, and gives out seats, state slots, blocks and tier loads by
the same key. It is for a P/D producer with a KV tier, which
`ShortestFirstAdmission` refuses. A server runs one of these orders: startup
refuses the switches of two.
"""

from __future__ import annotations

import itertools
import math
import time
import weakref
from typing import TYPE_CHECKING

from atom.kv_transfer.offload.load_math import tier_load_tokens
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

    def passes_over(
        self, sched: Scheduler, seq: Sequence, needs_remote_load: bool, start: int
    ) -> bool:
        """Whether Phase 2, about to compute `seq` from `start`, leaves it for a
        later step: never, in arrival order."""
        return False

    def on_tier_answer(self, seq: Sequence) -> None:
        """The connector has answered the tier lookup of `seq`."""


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
    either off. Partials still go first, in the order they run in."""

    # How far into `waiting` the sort looks; the rest keeps its order.
    depth = 64

    def __init__(self, age_s: float, reserve_tokens: int) -> None:
        self.age_s = age_s
        self.reserve_tokens = reserve_tokens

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
        as the reserve counts it, or the whole prompt when the probe refuses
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
            # `num_forwards`: it has been in a batch, so `preempt` put it back.
            elif (
                seq.num_forwards or seq.arrive_time <= 0 or now - seq.arrive_time >= age
            ):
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
            return _hit_prefill_tokens(bm, seq, cached_blocks * bm.hash_block_size)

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
        return super().resume(
            sched,
            scheduled_seqs,
            num_scheduled_tokens,
            num_seqs_prefill,
            num_batched_tokens,
            budget,
        )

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
        without recording."""
        cap = self.reserve_tokens
        slots = sched.max_num_seqs - len(sched.running)
        if cap <= 0 or slots <= 0 or not sched.waiting:
            return 0
        need = 0
        bm = sched.block_manager
        bypass = sched._prefix_bypass_limit()  # how far Phase 2 walks past parked heads
        for seq in sched._waiting_prefills():
            if slots <= 0:
                break
            tier_waiter = sched._tier_waiter_resume(seq)
            if tier_waiter is not None:
                # From where the load left it; Phase 2 resumes it uncapped.
                tokens = max(0, seq.num_tokens - tier_waiter[1])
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
                if seq.offload_joint.kv_prefix_tokens > resume:
                    continue  # Phase 2 loads it from the tier first
                if (
                    sched._local_prefill_coalescing
                    and sched._waits_for_inflight_prefix(seq, resume)
                ):
                    break
                # The long-prefill cap would cut it: one more partial.
                if sched._new_prefill_tokens(seq, resume) < seq.num_tokens - resume:
                    break
                tokens = _hit_prefill_tokens(bm, seq, resume)
            # The whole prefill, not one long-prefill-capped chunk.
            if need + tokens > cap:
                break
            need += tokens
            slots -= 1
        reserve = need
        # A partial's chunk is floored onto the grid: less room starves it.
        if budget - reserve < sched._chunk_alignment():
            return 0
        return reserve


class _Room:
    """The seats, state slots and blocks a step can still admit requests into.

    A hybrid model keeps the state at a prompt's end as an image in the pool the KV
    lives in. A pool filled with live KV has no room for it: the image is dropped, and
    the next turn computes again what this one did. So with others in the pool the
    room of `IMAGES` of them is not given out: as many as end while one is on its way
    through the pipeline and to the tier."""

    IMAGES = 24

    def __init__(self, sched: Scheduler) -> None:
        self._blocks = sched.block_manager
        # A request without a load needs only a place among the running ones.
        self._seats = sched.max_num_seqs - len(sched.running)
        self._loading = sched._num_parked_remote_kv
        self._slots = self._blocks.free_state_groups()
        # Kept back once another request is in the pool or has its place here.
        self._images = self._blocks.state_image_units(self.IMAGES)
        self._others = bool(
            sched.running
            or sched._num_parked_remote_kv
            # Finished, with KV a pending send or save still holds.
            or sched.deferred_free_blocks
        )
        # Promised in this step.
        self._pages = 0

    def has_seat(self, *, load: bool) -> bool:
        return self._seats > (self._loading if load else 0)

    def take(self, seq: Sequence, *, load: bool) -> bool:
        """Whether there is room for `seq` beside those that took theirs before."""
        if not self.has_seat(load=load):
            return False
        if seq.has_per_req_cache and self._slots <= 0:
            return False
        need = self._blocks.admission_need(seq)
        images = self._images if self._others else 0
        if need < 0 or not self._blocks.admission_fits(images + self._pages + need):
            return False
        self._others = True
        self._pages += need
        self._slots -= seq.has_per_req_cache
        if load:
            self._loading += 1
        else:
            self._seats -= 1
        return True


class ShortestFirstOrder(ArrivalOrder):
    """The request with the least prefill left first, waiting or in progress, on a
    server whose connector loads prefixes from a tier (a P/D producer with KV
    offload, which `ShortFirstOrder` refuses).

    The key is the tokens left less `credit` tokens for every second since
    arrival, so a long prompt goes before later short ones in the end; until then
    it runs in what they leave of a step. "Left" is what follows the prefix the
    request resumes from: a finished tier load's, or the HBM hit once the tier has
    answered that it holds nothing longer. Without that answer there is no such
    number, and with a longer tier hit the request needs no tokens yet. Answers are
    read as they come (`_ask_and_size`), and the loads they call for start before
    anybody takes tokens, while others compute. A request first asked in Phase 2
    waits a step for its place if it would take tokens from somebody who goes
    before it and has not had them yet (`passes_over`).

    Waiting requests that go before every prompt in progress are admitted first
    (`phase2_heads`), then the prompts in progress take the rest of the step in the
    same order (`after_admission`). When all of them fit into the step, or nobody
    goes before, the prompts in progress are resumed in `resume` and Phase 2 is not
    bounded. A waiting request is compared with the best prompt in
    progress only: one whose key lies between two of those goes after both. A step orders the first `SCAN` requests of `waiting`; those in flight
    from the tier go behind them, where Phase 2 leaves them anyway.

    Seats, state slots and blocks go out by the same key, to loads and to cold
    requests alike (`_Room`), and whoever finds none stands behind everybody who can
    run: Phase 2 ends at the first request it cannot admit.

    With `ahead` a load starts only once less than that many tokens of prefill go
    before its request. A load takes a fraction of a second and a loaded request
    keeps a seat, a state slot and its blocks for as long as it waits. What it
    loaded also ages: a turn that follows the one before it within seconds is
    answered while that one is still being stored, and would compute again what the
    tier holds long before its turn. So a request that near its turn whose answer
    is older than `stale` seconds is asked about once more first, loads and cold
    prompts alike."""

    SCAN = 256
    # Tier answers read in one step, by the order and by Phase 2 together, and
    # lookups sent anew in one.
    ASKS = 32
    AGAIN = 8
    # Tokens a new answer has to be able to save.
    WORTH = 1024

    def __init__(self, credit: float, ahead: int = 0, stale: float = 2.0) -> None:
        self.credit = credit
        self.ahead = ahead
        self.stale = stale
        # When the tier's answer for a request was first read.
        self._answered: weakref.WeakKeyDictionary[Sequence, float] = (
            weakref.WeakKeyDictionary()
        )
        # Requests whose tier lookup the connector has answered.
        self._answers: weakref.WeakSet[Sequence] = weakref.WeakSet()
        self._deferred: list[Sequence] = []
        # Of the step under way: its time, the best key among those who take their
        # tokens behind the requests Phase 2 asks, who has a place, and the tokens
        # nobody with a place needs.
        self._now = 0.0
        self._best: float | None = None
        self._placed: set[int] = set()
        # The loads this step's ordering let start.
        self._starts: set[int] = set()
        self._spare = 0
        self._asks = 0

    def on_tier_answer(self, seq: Sequence) -> None:
        self._answers.add(seq)
        # Whoever read it, the early-load pass among them. Not refreshed by a
        # later read of the same answer.
        self._answered.setdefault(seq, time.time())

    def _key(self, seq: Sequence, left: int) -> float:
        return left - self.credit * max(0.0, self._now - seq.arrive_time)

    def resume(
        self,
        sched: Scheduler,
        scheduled_seqs: dict[int, Sequence],
        num_scheduled_tokens: list[int],
        num_seqs_prefill: int,
        num_batched_tokens: int,
        budget: int,
    ) -> tuple[int, int]:
        self._now = time.time()
        self._deferred = []
        self.phase2_heads = math.inf
        partials: list[tuple[float, int, int, Sequence]] = []
        if sched._partial_prefill_count > 0:
            holds = sched._checkpoint_holds
            for i, seq in enumerate(sched.running):
                if seq.is_partial_prefill and seq.id not in holds:
                    left = seq.num_tokens - seq.num_cached_tokens
                    partials.append((self._key(seq, left), i, left, seq))
            partials.sort()
        ahead, self.phase2_heads, tokens, later = self._order_waiting(sched, partials)
        self._best = later[0][0] if later else None
        self._spare = (
            budget
            - num_batched_tokens
            - tokens
            - sum(left for _, _, left, _ in partials)
        )
        counts = num_seqs_prefill, num_batched_tokens
        if partials and ahead and self._spare < 0:
            self._deferred = [seq for _, _, _, seq in partials]
            self._best = partials[0][0]
            self.phase2_heads = ahead
            return counts
        self._spare -= sum(left for _, _, left, _ in later)
        if not partials:
            return counts
        ordered = [seq for _, _, _, seq in partials]
        return sched._resume_partial_prefills(
            ordered, scheduled_seqs, num_scheduled_tokens, *counts, budget
        )

    def after_admission(
        self,
        sched: Scheduler,
        scheduled_seqs: dict[int, Sequence],
        num_scheduled_tokens: list[int],
        num_seqs_prefill: int,
        num_batched_tokens: int,
        budget: int,
    ) -> tuple[int, int]:
        counts = num_seqs_prefill, num_batched_tokens
        deferred, self._deferred = self._deferred, []
        self.phase2_heads = math.inf
        if deferred and num_batched_tokens < budget:
            counts = sched._resume_partial_prefills(
                deferred, scheduled_seqs, num_scheduled_tokens, *counts, budget
            )
        return counts

    def passes_over(
        self, sched: Scheduler, seq: Sequence, needs_remote_load: bool, start: int
    ) -> bool:
        if seq.replay_kv_load or (
            # The connector has not seen HBM: a hit it covers is computed.
            needs_remote_load
            and self._left(sched, seq) is None
        ):
            # It parks for its load. With `ahead`, one whose answer came only now waits
            # a step for its distance.
            return bool(self.ahead) and seq.id not in self._starts
        if self._best is None or seq.id in self._placed:
            return False
        # Not `_left`: a request with a detached lookup computes without an answer.
        left = seq.num_tokens - start
        if left > self._spare and self._key(seq, left) > self._best:
            return True
        self._spare -= left
        return False

    def _ask_and_size(self, sched: Scheduler, seq: Sequence) -> int | None:
        """`_left`, once the tier's answer has been read if it is there: Phase 2 asks
        again when the request's turn comes, as for one it left without a seat."""
        if (
            self._asks > 0
            and seq not in self._answers
            and not sched._is_offload_prefill_resume(seq)
            # Advances the lookup first, without starting admission's defer clock.
            and not sched.kv_connector.lookup_would_defer(seq)
            and sched.kv_connector.lookup_ready(seq)
        ):
            self._asks -= 1
            sched._query_connector_prefill_match(seq, skip=False)
        return self._left(sched, seq)

    def _ask_again(self, sched: Scheduler, seq: Sequence, tokens: int) -> bool:
        """Send the lookup of `seq`, near its turn, anew if its answer is old and a
        longer one would save something; it then has no answer until that is in."""
        answered = self._answered.get(seq, -math.inf)
        if (
            self._again <= 0
            or tokens < self.WORTH
            or self._now - answered <= self.stale
            or not sched.kv_connector.ask_tier_again(seq)
        ):
            return False
        self._again -= 1
        self._answered.pop(seq, None)
        self._answers.discard(seq)
        return True

    def _left(self, sched: Scheduler, seq: Sequence) -> int | None:
        """Tokens `seq` will compute if it is admitted now; None while the tier may
        still serve more of it than HBM does, or when the pool has no room."""
        waiter = sched._tier_waiter_resume(seq)
        if waiter is not None:
            # From where the forward starts, below the load's end on a replay.
            return seq.num_tokens - waiter[1]
        if seq not in self._answers:
            return None
        bm = sched.block_manager
        blocks = bm.can_allocate_memoized(seq)
        if blocks < 0:
            return None
        hit = blocks * bm.hash_block_size
        # A hit too small for the connector to load is computed, not loaded.
        if tier_load_tokens(
            hit,
            seq.offload_joint.kv_prefix_tokens,
            sched.kv_connector.chunk_size,
            sched.config.offload_min_load_tokens or 0,
        ):
            return None
        return seq.num_tokens - bm.replay_start(seq, hit, hit=True)

    def _work_ahead(
        self, sched: Scheduler, entries: list[tuple[float, int, int, Sequence]]
    ) -> list[tuple[float, int, int]]:
        """What computes in key order before a load not yet started: `entries`, and
        the loads on their way, anywhere in `waiting`."""
        work = [entry[:3] for entry in entries]
        for seq in sched.waiting:
            if seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS:
                left = sched.pending_prefill_tokens(seq)
                work.append((self._key(seq, left), -1, left))
        return sorted(work)

    def _order_waiting(
        self, sched: Scheduler, partials: list[tuple[float, int, int, Sequence]]
    ) -> tuple[int, int, int, list[tuple[float, int, int, Sequence]]]:
        """Put the head of `waiting` in this step's order; `partials` are the prompts
        in progress, the best key first. Returns how many requests Phase 2 has to see
        before they run, how many it may see at all, the tokens of those among the
        first that have a number, and those with a number behind them.

        Phase 2 ends at the first request that finds no seat, no state slot or no
        blocks, and a request whose load is done holds all three until it runs. A
        request without them in front of it therefore costs the step the tokens of
        every finished load behind it, and with all of them held by finished loads
        nothing would run again. So what is free is given out here, the best key
        first, and those left without go last, out of Phase 2's reach. So do the
        loads whose turn is far (`ahead`): `partials`, the prompts in progress, and
        everybody of a better key count as going before."""
        ended: list[Sequence] = []
        # Each with its key, its place in `waiting` and the tokens it takes: now for
        # those that run, after its load (True) for those that need one first.
        runs: list[tuple[float, int, int, Sequence]] = []
        takers: list[tuple[float, int, int, bool, Sequence]] = []
        ask: list[Sequence] = []
        parked: list[Sequence] = []
        partial = partials[0][0] if partials else None
        head = list(itertools.islice(sched.waiting, self.SCAN))
        self._asks, self._again = self.ASKS, self.AGAIN
        for i, seq in enumerate(head):
            if (
                seq.status == SequenceStatus.ABORTED
                or sched._unschedulable_reason(seq) is not None
            ):
                ended.append(seq)  # Phase 2 finishes it, at no cost
            elif (
                seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
                or sched._held_back(seq)
                or sched.block_manager.shared_prefix_pending(seq)
            ):
                parked.append(seq)
            elif (left := self._ask_and_size(sched, seq)) is not None:
                key = self._key(seq, left)
                if sched._is_offload_prefill_resume(seq):
                    runs.append((key, i, left, seq))
                else:
                    # A replay that loads its KV first parks like any load.
                    takers.append((key, i, left, seq.replay_kv_load, seq))
            elif seq in self._answers:
                # What the tier holds is not to be computed; without room the
                # difference between a load and a cold request is not known yet.
                # From where the forward starts once loaded, below on a replay.
                boundary = seq.offload_joint.kv_prefix_tokens
                start = sched._resume_start_after_tier_load(seq, boundary)
                after = max(1, seq.num_tokens - start)
                takers.append((self._key(seq, after), i, after, True, seq))
            else:
                ask.append(seq)
        takers.sort(key=lambda entry: entry[:2])
        room = _Room(sched)
        starts: list[Sequence] = []
        blocked: list[Sequence] = []
        work = self._work_ahead(sched, [*partials, *runs]) if self.ahead else []
        done = before = 0
        for key, i, left, load, seq in takers:
            while done < len(work) and work[done][0] <= key:
                before += work[done][2]
                done += 1
            near = before < self.ahead
            if near and room.has_seat(load=load) and self._ask_again(sched, seq, left):
                ask.append(seq)
            elif load and self.ahead and not near:
                blocked.append(seq)  # its turn is far: nothing is taken for it yet
                continue
            elif not (
                # With any tier hit admission may still ask for a load's seat, and
                # stops there, even when HBM turns out to hold it all.
                room.has_seat(load=load or seq.offload_joint.kv_prefix_tokens > 0)
                and not sched._held_at_admission_gate(seq)
                and room.take(seq, load=load)
            ):
                blocked.append(seq)
                continue  # nobody waits for what cannot run
            elif load:
                starts.append(seq)  # takes no tokens: before those that do
            else:
                runs.append((key, i, left, seq))
            before += left
        runs.sort(key=lambda entry: entry[:2])
        first = [entry for entry in runs if partial is None or entry[0] < partial]
        later = runs[len(first) :]
        if ask:
            # Phase 2 waits, on this thread, for the answer to a lookup nobody sent.
            sched._prefetch_waiting_lookups(ask)
        over = ask[self._asks :]  # a later step asks for these
        order = ended + starts + [entry[3] for entry in first] + ask[: self._asks]
        ahead = len(order)
        order += [entry[3] for entry in later] + parked
        reach = len(order)
        order += blocked + over
        tokens = sum(entry[2] for entry in first)
        self._placed = {entry[3].id for entry in runs}
        self._starts = {seq.id for seq in starts}
        if any(a is not b for a, b in zip(head, order)):
            for _ in head:
                sched.waiting.popleft()
            sched.waiting.extendleft(reversed(order))
        return ahead, reach, tokens, later


def choose_prefill_order(sched: Scheduler, config: Config) -> ArrivalOrder:
    """The order `sched` gives prefill out in: `ShortFirstOrder` with
    ATOM_PREFILL_SHORT_FIRST_ROWS set, `ShortestFirstAdmission` with
    ATOM_SCHED_SHORTEST_FIRST_AGE_S or ATOM_SCHED_PARTIAL_RESERVE_TOKENS set,
    `ShortestFirstOrder` with ATOM_PREFILL_SHORTEST_FIRST_CREDIT set,
    `ARRIVAL_ORDER` otherwise. Refuses at startup a setting that cannot work,
    two orders at once, and a server the order is not for."""
    rows = envs.ATOM_PREFILL_SHORT_FIRST_ROWS
    age_s = envs.ATOM_SCHED_SHORTEST_FIRST_AGE_S
    reserve_tokens = envs.ATOM_SCHED_PARTIAL_RESERVE_TOKENS
    credit = envs.ATOM_PREFILL_SHORTEST_FIRST_CREDIT
    switches = [
        name
        for name, value in (
            ("ATOM_PREFILL_SHORT_FIRST_ROWS", rows),
            ("ATOM_SCHED_SHORTEST_FIRST_AGE_S", age_s),
            ("ATOM_SCHED_PARTIAL_RESERVE_TOKENS", reserve_tokens),
            # 0 is this order too, one that never ages a request.
            ("ATOM_PREFILL_SHORTEST_FIRST_CREDIT", credit is not None),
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
    elif credit is not None:
        if len(switches) > 1:
            # Each gives out seats and tokens by its own rules.
            raise ValueError(
                f"{' and '.join(switches)} are different prefill orders; set one"
            )
        if not getattr(sched.kv_connector, "is_offload", False):
            raise ValueError(
                "ATOM_PREFILL_SHORTEST_FIRST_CREDIT needs a KV connector that "
                "loads prefixes from a tier"
            )
        if sched._muse_admission:
            # It takes its own request from `waiting`, whatever the order left.
            raise ValueError(
                "ATOM_PREFILL_SHORTEST_FIRST_CREDIT does not apply to Muse Spark"
            )
        return ShortestFirstOrder(
            credit,
            envs.ATOM_PREFILL_LOAD_AHEAD_TOKENS,
            envs.ATOM_PREFILL_LOOKUP_STALE_S,
        )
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
            return ShortestFirstAdmission(age_s, reserve_tokens)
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
