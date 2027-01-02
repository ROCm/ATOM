# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Who gets the prefill tokens of a step first.

A `Scheduler` chooses one order object when it is built (`choose_prefill_order`)
and calls it in `Scheduler._schedule`: to arrange `waiting` before
the remote-KV pass (`arrange_waiting`); for Phase 1 (`resume`), the partial
prefills in progress, before Phase 2 admits from `waiting`; and once Phase 2 is
done (`after_admission`). Phase 2 also tells it of a request the KV pool has no
room for (`no_room`). Those calls, what the order sets for the Phase 2 between
them (`held`, `phase2_heads`) and the `prefix_copies` it wants of the block
manager are all the scheduler knows of it.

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

`ReservedOrder` (ATOM_POOL_RESERVE_PASSES) has waiting requests reserve their
place in a pool that copies prefixes from other ranks. It is the default with such
a pool, but over the fabric only when set.
"""

from __future__ import annotations

import itertools
import math
import time
from typing import TYPE_CHECKING

from atom.model_engine.pool_reservation import PoolReservations, PrefixCopies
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
    # When the block manager has prefixes copied in for waiting requests.
    prefix_copies: type[PrefixCopies] = PrefixCopies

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

    def no_room(self, sched: Scheduler, seq: Sequence) -> None:
        """Phase 2 reached `seq`, and the KV pool has no room for it."""

    def admission_closed(self, sched: Scheduler) -> None:
        """A drain holds back every waiting request that has no token yet."""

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


# Full steps the waiting requests reserve ahead unless set.
_RESERVE_PASSES = 3


class ReservedOrder(ArrivalOrder):
    """A waiting request reserves its place in a pool the ranks share before its
    prefix is copied in (`PoolReservations`), and is admitted once that is here.

    Requests reserve by arrival, and only so far ahead (`passes`): what waiting
    requests hold is not there for the prefixes of later turns. A request
    reserves while those before it, reserved and not running yet, have less than
    that many full steps to compute. Each counts for one step at most: the rest
    of a longer one is computed beside the others. The first that does not fit
    ends the walk, so nobody behind it takes the room it waits for.
    """

    prefix_copies = PoolReservations

    def __init__(self, passes: int) -> None:
        self.passes = passes

    def no_room(self, sched: Scheduler, seq: Sequence) -> None:
        sched.block_manager.prefix_copies.refuse(seq)

    def admission_closed(self, sched: Scheduler) -> None:
        # No step may follow, and a preempted request may need the room.
        reservations = sched.block_manager.prefix_copies
        for seq in filter(sched._held_back, reservations.reserved()):
            reservations.drop(seq)

    def arrange_waiting(self, sched: Scheduler) -> None:
        if not sched.waiting:
            return
        reservations = sched.block_manager.prefix_copies
        self._reserve(sched)
        # Only a request that has reserved can be ready: the queue is not asked.
        ready = reservations.ready()
        if self._leaves_room(sched, ready):
            # The step has room for a request nothing has to be copied for:
            # hear now what the other pools hold, not a step later.
            sched.block_manager.poll_shared_fetches(wait_asks=True)
            ready = reservations.ready()
        # Admission walks past a few heads only (`_prefix_bypass_limit`). One
        # reserved behind more of them would never run, and would hold for good
        # the room they wait for. The next steps mostly find them in front.
        ready_ids = {seq.id for seq in ready}
        heads = itertools.islice(sched.waiting, len(ready_ids))
        if any(seq.id not in ready_ids for seq in heads):
            ordered = sorted(sched.waiting, key=lambda seq: seq.id not in ready_ids)
            sched.waiting.clear()
            sched.waiting.extend(ordered)

    def _reserve(self, sched: Scheduler) -> None:
        reservations = sched.block_manager.prefix_copies
        for seq in reservations.reserved():
            # Aborted in place; or decode took back its room for this one, and
            # may have it for a later one first, which needs what is held here.
            if (
                seq.status == SequenceStatus.ABORTED
                or not reservations.is_pending(seq)
                and sched._held_at_admission_gate(seq)
            ):
                reservations.drop(seq)
        step = sched.max_num_batched_tokens
        left = self.passes * step
        for seq in sorted(sched.waiting, key=_arrival):
            if left <= 0:
                break
            if not reservations.is_reserved(seq):
                if not sched._is_admittable_prefill(seq):
                    continue
                if sched.block_manager.kv.fetch_pending(seq.id):
                    continue  # asked for before the cache was cleared; ask anew
                if sched._held_at_admission_gate(seq):
                    continue
                if not reservations.reserve(seq):
                    break
            left -= min(step, reservations.num_new_tokens(seq))

    @staticmethod
    def _leaves_room(sched: Scheduler, ready: list[Sequence]) -> bool:
        """Whether the prefills in progress and the `ready` requests leave a
        seat and part of this step's token budget."""
        if len(sched.running) + len(ready) >= sched.max_num_seqs:
            return False
        reservations = sched.block_manager.prefix_copies
        left = sched.max_num_batched_tokens - sched._partial_prefill_remaining_tokens()
        return left > sum(map(reservations.num_new_tokens, ready))


def _reserved_order(config: Config, others: list[str]) -> ReservedOrder | None:
    """`ReservedOrder` on a server it is for, None on any other, with
    ATOM_POOL_RESERVE_PASSES=0, or with it unset and a pool over the fabric.
    Refuses a value set on a server it is not for."""
    passes = envs.ATOM_POOL_RESERVE_PASSES
    if passes == 0:
        return None
    refusal = _reservation_refusal(config, others, is_default=passes is None)
    if refusal is None:
        return ReservedOrder(_RESERVE_PASSES if passes is None else passes)
    if passes is None:
        return None
    raise ValueError(f"ATOM_POOL_RESERVE_PASSES does not apply with {refusal}")


def _reservation_refusal(
    config: Config, others: list[str], is_default: bool
) -> str | None:
    """Why the waiting requests of this server do not reserve, or not by default,
    or None."""
    from atom.kv_transfer.disaggregation.factory import (
        KVConnectorFactory,
        pd_transfer_config,
    )
    from atom.kv_transfer.pool.umbp.settings import UmbpPoolSettings

    leaves = dict(KVConnectorFactory.leaf_connectors(config) or ())
    if "umbp_pool" not in leaves:
        return "no KV pool that copies from other ranks (umbp_pool)"
    settings = UmbpPoolSettings.from_transfer_config(
        leaves["umbp_pool"].kv_transfer_config
    )
    pd = pd_transfer_config(config.kv_transfer_config) or {}
    # On a P/D decode server prompts are received: no step to be ahead of. An
    # offload tier gives blocks to waiting requests by rules of its own, and below
    # a share ratio of 1 demotions take some: no reservation counts those.
    has_tier = any(map(KVConnectorFactory.is_offload_backend, leaves))
    receives = pd.get("kv_role", "kv_producer") != "kv_producer"
    for applies, refusal in (
        (others, " and ".join(others)),
        (config.enable_rapidserve, "--enable-rapidserve"),
        (config.scheduler_delay_factor > 0, "--scheduler-delay-factor"),
        (config.enable_mixed_prefill_decode, "--enable-mixed-prefill-decode"),
        (receives, "a P/D decode server"),
        (has_tier, "a KV offload tier"),
        (not settings.fetch, "fetch off in the umbp_pool"),
        (settings.share_ratio < 1, "a umbp_pool share ratio below 1"),
        (not config.enable_prefix_caching, "prefix caching off"),
        # Not measured there: an ask goes to another tray, and a step waits for it.
        (is_default and settings.transport == "fabric", "the fabric transport"),
    ):
        if applies:
            return refusal
    return None


def choose_prefill_order(sched: Scheduler, config: Config) -> ArrivalOrder:
    """The order `sched` gives prefill out in: `ShortFirstOrder` with
    ATOM_PREFILL_SHORT_FIRST_ROWS set, `ShortestFirstAdmission` with
    ATOM_SCHED_SHORTEST_FIRST_AGE_S or ATOM_SCHED_PARTIAL_RESERVE_TOKENS set,
    `ReservedOrder` with a pool that copies prefixes from other ranks, over the
    fabric only when asked for (`_reserved_order`), `ARRIVAL_ORDER` otherwise.
    Refuses at startup a setting that cannot work, and a server the order is not
    for."""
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
    reserved = _reserved_order(config, switches)
    if reserved is not None:
        return reserved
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
