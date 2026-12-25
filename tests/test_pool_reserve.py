# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""ATOM_POOL_RESERVE_PASSES: a waiting request reserves all it needs of the pool
or nothing, what is reserved stays until its forward owns it, and it runs. The
real scheduler over the model of the UMBP service. "off" pins how three ways to
lose a copied prefix end without it: the whole prefix recomputed."""

import random
import time

import pytest
from conftest import MockConfig
from test_scheduler import _ConnectorStub
from test_umbp_ask_async import _Jobs
from test_umbp_l1_pool import FakeL1, make_pool, settle
from test_umbp_state_images import (
    TOKENS,
    _evict_images,
    _first_image_copy_stops_after,
    _key,
    _p,
    _seq,
    _spend_pool,
    _turn,
    pools,
)

from atom.model_engine import block_manager as bm_module
from atom.model_engine import pool_state_images
from atom.model_engine.block_manager import BlockManager
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import SequenceStatus

__all__ = ["pools"]
POOL = 60
PASS = 4  # blocks a full pass computes


def prompt(i, blocks):
    return [1000 * i + j for j in range(4 * blocks)]


def put(bm, seq):
    """A finished turn: its blocks cached."""
    bm.allocate(seq, 0)
    bm.hash_blocks(seq, len(seq.token_ids))
    bm.deallocate(seq)
    settle(bm.kv)


class Rank:
    """A prefill rank: passes of the real scheduler, the asks and the copies
    done when the test says, and a forward (`PoolMidForward._pass`) after each."""

    def __init__(self, blocks=POOL):
        self.sched = Scheduler(
            MockConfig(
                num_kvcache_blocks=blocks,
                kv_cache_block_size=4,
                enable_prefix_caching=True,
                max_num_seqs=8,
                max_model_len=1 << 20,
                eos_token_id=-1,
                max_num_batched_tokens=4 * PASS,
            )
        )
        self.sched.asks_midforward = True
        self.bm = self.sched.block_manager
        self.kv = self.bm.kv
        self.kv._ask_executor, self.kv._executor = _Jobs(), _Jobs()
        self.hits = {}  # request id -> blocks it was admitted on
        self.arrived = time.time()
        self.sent = []  # finished prompts whose blocks D has not taken yet

    def add(self, *seqs, waited=0):
        for seq in seqs:
            self.arrived += 1
            seq.arrive_time = self.arrived - waited
            self.sched.add(seq)

    def asks(self):
        while self.kv._ask_executor.jobs:
            self.kv._ask_executor.run()

    def copies(self, n=99):
        while self.kv._executor.jobs and n:
            self.kv._executor.run()
            n -= 1

    def step(self, copies=True, pull=True):
        """One pass and its forward; returns the ids that ran."""
        result = self.sched.schedule()
        ran = {} if not result else result[1]
        for seq in ran.values():
            self.hits.setdefault(seq.id, seq.num_cached_tokens // 4)
        self.kv.poll_fetches(new_pass=False)
        self.sched._early_copy_shared_prefixes()
        self.asks()
        self.kv.poll_fetches(new_pass=False)
        if copies:
            self.copies()
        if pull:
            for table in self.sent:
                self.kv.free_many(reversed(table))
            self.sent = []
        if ran:
            batch = result[0]
            for seq_id, final in zip(batch.req_ids, batch.is_final_chunk):
                if final:  # D takes its blocks some passes later
                    table = list(ran[seq_id].block_table)
                    self.kv.claim_many(table)
                    self.sent.append(table)
            out = ScheduledBatchOutput(
                req_ids=list(batch.req_ids),
                token_ids=[(7,)] * len(batch.req_ids),
                num_rejected=None,
                num_bonus=None,
                draft_token_ids=None,
            )
            self.sched.postprocess(list(self.sched.running), out, batch=batch)
            for seq in list(self.sched.running):
                if not seq.is_partial_prefill:
                    self.sched.running.remove(seq)
                    self.bm.deallocate(seq)
        settle(self.kv)
        assert self.kv.num_free >= sum(map(self.bm._to_take, self.bm._reservations))
        return list(ran)

    def until(self, seq, passes=60, **kw):
        for n in range(passes):
            self.step(**kw)
            if seq.id in self.hits:
                return n
        raise AssertionError("never admitted")

    def drained(self):
        for _ in range(80):
            if not (self.sched.waiting or self.sched.running or self.sent):
                break
            self.step()
        assert not self.sched.waiting and not self.sched.running
        self.asks()
        self.copies()
        self.kv.poll_fetches()
        assert not self.bm._reservations and not self.kv._reserved_for
        assert self.kv.num_used == 0
        return self.hits


@pytest.fixture
def make(monkeypatch):
    """`make(passes=0, **env)`: `(store, rank)`, the store holding what other
    pools have; `rank.l1` is the service both talk to."""
    l1, names = FakeL1(), iter(["store", "b"])

    def pool(config, num_blocks, *, on_evict=None, on_remap=None, **_):
        return make_pool(
            l1, next(names), num_blocks, on_evict=on_evict, on_remap=on_remap
        )

    monkeypatch.setattr(bm_module, "make_block_pool", pool)

    def build(passes=3, blocks=POOL, headroom=0, **env):
        for name, value in (
            {
                "ASK_ASYNC": 1,
                "ASK_PROBE_ONLY": 1,
                "COPY_REASK_S": 2,
                "COPY_BUDGET": 0.15,
                "EARLY_COPY_FIFO": 1,
                "COPY_INPASS_WAIT_MS": 0,
                "COPY_WAIT_MS": 0,
                "RESERVE_PASSES": passes,
                "ADMIT_HEADROOM": headroom,
            }
            | env
        ).items():
            monkeypatch.setenv(f"ATOM_POOL_{name}", str(value))
        monkeypatch.setenv("ATOM_PREFILL_ORDER", "cached_first")
        store = BlockManager(
            MockConfig(
                num_kvcache_blocks=4000,
                kv_cache_block_size=4,
                enable_prefix_caching=True,
            )
        )
        rank = Rank(blocks)
        rank.l1 = l1
        return store, rank

    return build


ON_OFF = pytest.mark.parametrize("passes", [0, 3], ids=["off", "on"])
ORDERS = pytest.mark.parametrize("newest", [0, 1], ids=["arrival", "newest"])


# -- three ways to lose a whole prefix ---------------------------------------- #
@ON_OFF
def test_a_landed_copy_outlives_the_copies_behind_it(make, seq_factory, passes):
    store, b = make(passes)
    for i, n in ((1, 24), (2, 30), (3, 30)):
        put(store, seq_factory(prompt(i, n)))
    long, *others = (
        seq_factory(prompt(i, n) + [7, 8]) for i, n in ((1, 24), (2, 30), (3, 30))
    )
    b.add(long)
    b.sched.running_max = b.sched.max_num_seqs
    b.sched.max_num_seqs = 0  # nothing is admitted: every slot is taken
    b.step()
    b.step()
    b.add(*others)
    for _ in range(3):
        b.step()
    if not passes:  # what admission does with each request it reaches
        for s in others:
            b.bm.shared_prefix_pending(s)
        b.asks()
        b.kv.poll_fetches()
        b.copies()
        b.kv.poll_fetches()
    b.sched.max_num_seqs = b.sched.running_max
    b.until(long)
    assert b.hits[long.id] == (24 if passes else 0)
    if passes:
        assert [b.drained()[s.id] for s in others] == [30, 30]


@ON_OFF
def test_a_copy_without_room_is_not_admitted_without_its_prefix(
    make, seq_factory, passes
):
    store, b = make(passes)
    put(store, seq_factory(prompt(1, 24)))
    seq = seq_factory(prompt(1, 24) + [7, 8])
    running = [b.kv.pop() for _ in range(POOL)]  # every block taken
    for block_id in running:
        b.kv.allocate(block_id)
    b.add(seq)
    b.step()
    b.step()
    if passes:  # nothing asked, nothing held for it
        assert not b.bm._reservations and not b.kv.copy_asks
    for block_id in running:
        b.kv.free(block_id)
    b.until(seq)
    assert b.hits[seq.id] == (24 if passes else 0)


@ON_OFF
def test_the_local_head_outlives_the_copy_of_its_own_tail(make, seq_factory, passes):
    store, b = make(passes)
    put(store, seq_factory(prompt(1, 24)))
    put(b.bm, seq_factory(prompt(1, 12)))  # an earlier turn ran here
    for i in (2, 3):
        put(store, seq_factory(prompt(i, 30)))
    seq = seq_factory(prompt(1, 24) + [7, 8])
    b.add(seq)
    b.step(copies=False)  # its tail is in flight
    others = [seq_factory(prompt(i, 30) + [7, 8]) for i in (2, 3)]
    b.add(*others)
    if not passes:
        for s in others:
            b.bm.shared_prefix_pending(s)
    b.step(copies=False)
    b.until(seq)
    assert b.hits[seq.id] == (24 if passes else 0)


# -- all or nothing, in line -------------------------------------------------- #
def test_full_of_long_prompts_each_runs_whole_and_none_deadlocks(make, seq_factory):
    """Six prompts of 40% of the pool each (as 500K tokens are of a smaller
    one), two of them half here, D slow to take what was computed."""
    store, b = make(passes=4, headroom=0.1)
    for i in range(1, 7):
        put(store, seq_factory(prompt(i, 24)))
    for i in (1, 2):
        put(b.bm, seq_factory(prompt(i, 12)))
    seqs = [seq_factory(prompt(i, 24) + [7, 8]) for i in range(1, 7)]
    b.add(*seqs)
    for n in range(12):
        b.step(pull=n % 3 == 2)
        held = sum(n for n, _ in b.bm._reservations.values())
        assert held <= 0.9 * POOL
    assert b.drained() == {s.id: 24 for s in seqs}


@ORDERS
def test_the_newest_is_reserved_first_after_one_that_waited_too_long(
    make, seq_factory, newest
):
    _, b = make(passes=2, blocks=400, RESERVE_NEWEST=newest)
    b.sched.max_num_seqs = 0
    running = [b.kv.pop() for _ in range(400)]  # every block taken
    for block_id in running:
        b.kv.allocate(block_id)
    seqs = [seq_factory(prompt(i, 6)) for i in range(1, 6)]  # 1.5 passes each
    b.add(*seqs)
    seqs[1].arrive_time -= 1000
    assert not b.bm._reservations
    for block_id in running:
        b.kv.free(block_id)
    b.step()
    ahead = [1, 4] if newest else [0, 1]
    assert [i for i, s in enumerate(seqs) if b.bm.is_reserved(s)] == ahead
    later = seq_factory(prompt(6, 6))  # two passes are held already
    b.add(later)
    b.step()
    assert not b.bm.is_reserved(later) and len(b.bm._reservations) == 2


@ORDERS
def test_the_first_in_line_gets_the_room_the_others_wait_behind(
    make, seq_factory, newest
):
    """A prompt that needs most of the pool against a stream of short ones: it
    is reserved as soon as what holds the pool is done, none behind it first.
    With the newest first, once it waited too long."""
    store, b = make(passes=8, RESERVE_NEWEST=newest)
    put(store, seq_factory(prompt(1, 50)))
    ahead = [seq_factory(prompt(i, 6)) for i in (2, 3, 4)]
    b.add(*ahead)
    b.step(pull=False)
    long = seq_factory(prompt(1, 50) + [7, 8])
    b.add(long, waited=1000 * newest)
    later, n = [], 0
    while long.id not in b.hits:
        n += 1
        assert n < 20
        later.append(seq_factory(prompt(10 + n, 2)))
        b.add(later[-1])
        b.step(pull=n > 3)
        if not b.bm.is_reserved(long) and long.id not in b.hits:
            assert not any(map(b.bm.is_reserved, later))
    assert b.hits[long.id] == 50
    b.drained()
    assert all(s.id in b.hits for s in later)


@ORDERS
def test_a_stream_of_small_requests_does_not_starve_a_long_one(
    make, seq_factory, newest
):
    """Small ones may be reserved past the passes ahead, but the long one is
    measured against what arrived before it alone. With the newest first, once
    it waited too long."""
    store, b = make(passes=1, blocks=400, RESERVE_NEWEST=newest)
    put(store, seq_factory(prompt(1, 50)))
    first = seq_factory(prompt(2, 20))  # five passes of work
    long = seq_factory(prompt(1, 50) + [7, 8])
    b.add(first)
    b.step()
    b.add(long, waited=1000 * newest)
    for n in range(40):
        b.add(seq_factory(prompt(10 + n, PASS)))  # one pass each: at capacity
        b.step()
        if long.id in b.hits:
            break
    assert b.hits[long.id] == 50 and n <= 8


def test_no_more_is_reserved_than_the_passes_ahead(make, seq_factory):
    _, b = make(passes=2, blocks=400)
    seqs = [seq_factory(prompt(i, 6)) for i in range(1, 12)]  # 1.5 passes each
    b.sched.max_num_seqs = 0
    b.add(*seqs)
    for _ in range(4):
        b.step()
    assert [b.bm.is_reserved(s) for s in seqs] == [True] * 2 + [False] * 9
    small = seq_factory(prompt(20, PASS))  # what is missing is one pass at most
    b.add(small)
    b.step()
    assert b.bm.is_reserved(small)


def test_a_long_prompt_to_compute_does_not_hold_back_the_copies_behind_it(
    make, seq_factory, monkeypatch
):
    """Ten passes of new tokens count for one of the three: what arrived behind
    is copied while they are computed, not after."""
    monkeypatch.setenv("ATOM_PREFILL_SHORT_LANE", "0.5")
    store, b = make(passes=3, blocks=400)
    for i in (2, 3):
        put(store, seq_factory(prompt(i, 24)))
    long = seq_factory(prompt(1, 10 * PASS))
    b.add(long)
    b.step()
    others = [seq_factory(prompt(i, 24) + [7, 8]) for i in (2, 3)]
    b.add(*others)
    assert all(map(b.bm.is_reserved, others))
    for _ in range(4):
        b.step()
    assert long.is_partial_prefill
    assert [b.hits[s.id] for s in others] == [24, 24]
    b.drained()


@pytest.mark.parametrize("headroom", [0, 0.25])
def test_a_reservation_leaves_the_headroom(make, seq_factory, headroom):
    """25 blocks each of 60: both fit, but not beside the headroom of 15."""
    _, b = make(passes=24, headroom=headroom)
    b.sched.max_num_seqs = 0
    seqs = [seq_factory(prompt(i, 24) + [7, 8]) for i in (1, 2)]
    b.add(*seqs)
    assert [b.bm.is_reserved(s) for s in seqs] == [True, not headroom]


def test_one_larger_than_the_pool_less_the_headroom_runs(make, seq_factory):
    """It gets the headroom too, once the pool is empty: held to it, it would
    stay first in line for good."""
    store, b = make(passes=3, headroom=0.15)
    put(store, seq_factory(prompt(1, 50)))
    seqs = [seq_factory(prompt(i, 6)) for i in (2, 3)]
    big = seq_factory(prompt(1, 50) + [7] * 20)  # 55 of 60 blocks
    b.add(seqs[0], big, seqs[1])
    assert b.drained() == {seqs[0].id: 0, big.id: 50, seqs[1].id: 0}


def test_the_default_order_reaches_one_reserved_behind_many_that_wait(
    make, seq_factory
):
    """Small ones are reserved past the passes ahead, and hold the room the long
    ones before them wait for. Admission walks past eight heads: the small ones
    stand behind twelve."""
    _, b = make(passes=1, blocks=100)
    b.sched._prefill_order = "fcfs"
    seqs = [seq_factory(prompt(i, 70 if i > 1 else 40)) for i in range(1, 14)]
    seqs += [seq_factory(prompt(i, PASS)) for i in range(20, 40)]
    b.sched.waiting.extend(seqs)
    for i, s in enumerate(seqs):
        s.arrive_time = b.arrived + i
    for _ in range(400):
        b.step()
        if len(b.hits) == len(seqs):
            break
    assert len(b.hits) == len(seqs)
    b.drained()


def test_the_default_order_reaches_the_newest_reserved_first(make, seq_factory):
    """Thirty wait, and the newest hold the pool: behind more heads than
    admission walks past."""
    store, b = make(passes=3, blocks=100, RESERVE_NEWEST=1)
    b.sched._prefill_order = "fcfs"
    for i in range(1, 31):
        put(store, seq_factory(prompt(i, 24)))
    seqs = [seq_factory(prompt(i, 24) + [7, 8]) for i in range(1, 31)]
    b.sched.waiting.extend(seqs)
    for i, s in enumerate(seqs):
        s.arrive_time = b.arrived - 31 + i
    assert b.drained() == {s.id: 24 for s in seqs}


@ORDERS
def test_one_held_at_the_admission_gate_reserves_nothing(make, seq_factory, newest):
    """D has room for one of the three first: the two others must not hold the
    room it needs here."""
    store, b = make(passes=3, RESERVE_NEWEST=newest)
    for i in (1, 2, 3):
        put(store, seq_factory(prompt(i, 24)))
    seqs = [seq_factory(prompt(i, 24) + [7, 8]) for i in (1, 2, 3)]
    first = seqs[0 if newest else 2]
    ready = {first.id}
    b.sched.kv_connector = _ConnectorStub()
    b.sched.kv_connector.admission_ready = lambda seq: seq.id in ready
    b.add(*seqs)
    assert [s for s in seqs if b.bm.is_reserved(s)] == [first]
    assert b.until(first, passes=6) and b.hits == {first.id: 24}
    ready.update(s.id for s in seqs)
    assert b.drained() == {s.id: 24 for s in seqs}


def test_one_held_at_the_admission_gate_again_lets_go(make, seq_factory):
    """D gives the room it had for the first to the second, which needs what
    the first holds here."""
    store, b = make(passes=3)
    for i in (1, 2):
        put(store, seq_factory(prompt(i, 40)))
    seqs = [seq_factory(prompt(i, 40) + [7, 8]) for i in (1, 2)]
    ready = {seqs[0].id}
    b.sched.kv_connector = _ConnectorStub()
    b.sched.kv_connector.admission_ready = lambda seq: seq.id in ready
    b.add(*seqs)
    b.asks()
    b.kv.poll_fetches(new_pass=False)
    b.copies()
    b.kv.poll_fetches(new_pass=False)
    assert b.bm.is_reserved(seqs[0]) and b.kv.held_for(seqs[0].id) == 40
    ready = {seqs[1].id}
    assert b.until(seqs[1], passes=6) and b.hits == {seqs[1].id: 40}
    ready = {s.id for s in seqs}
    assert b.drained() == {s.id: 40 for s in seqs}


# -- resuming from less than is held ------------------------------------------- #
@pytest.fixture
def resumes_at(monkeypatch):
    """`resumes_at[request id] = blocks`: its state image past that is gone."""
    cut = {}
    monkeypatch.setattr(
        BlockManager,
        "_gated_hit",
        lambda self, seq, hit, hashes, assume_checkpointed=False: min(
            hit, cut.get(seq.id, hit)
        ),
    )
    return cut


def test_requests_that_cannot_resume_from_what_they_hold_do_not_deadlock(
    make, seq_factory, resumes_at
):
    """Each holds its prefix of 24 of the 60 blocks and needs 25 others: the
    12 that are left are for neither."""
    _, b = make(passes=3)
    for i in (1, 2):
        put(b.bm, seq_factory(prompt(i, 24)))
    seqs = [seq_factory(prompt(i, 24) + [7, 8]) for i in (1, 2)]
    resumes_at.update({s.id: 0 for s in seqs})
    b.add(*seqs)
    assert all(map(b.bm.is_reserved, seqs))
    for n in range(12):
        b.step()  # asserts that what is kept for each is there
    assert set(b.hits) == {s.id for s in seqs}
    b.drained()


def test_one_that_needs_more_than_was_kept_leaves_the_others_theirs(
    make, seq_factory, resumes_at
):
    """Two hold the same 20 blocks and resume from none of them; the blocks of
    a third are kept free. Those two wait, it runs whole."""
    store, b = make(passes=3)
    put(b.bm, seq_factory(prompt(1, 20)))
    put(store, seq_factory(prompt(2, 24)))
    cut = [seq_factory(prompt(1, 20) + [7, t]) for t in (8, 9)]
    whole = seq_factory(prompt(2, 24) + list(range(7000, 7040)))  # 34 in all
    resumes_at.update({s.id: 0 for s in cut})
    b.add(*cut, whole)
    assert all(map(b.bm.is_reserved, [*cut, whole]))
    hits = b.drained()  # `step` asserts that what is kept free is there
    assert hits == {cut[0].id: 0, cut[1].id: 0, whole.id: 24}


def test_one_refused_for_want_of_a_state_slot_keeps_what_it_holds(
    make, seq_factory, monkeypatch
):
    store, b = make(passes=3)
    put(store, seq_factory(prompt(1, 24)))
    seq = seq_factory(prompt(1, 24) + [7, 8])
    b.add(seq)
    seq.has_per_req_cache = True
    monkeypatch.setattr(b.bm.state, "has_free", lambda n=1: False)
    for _ in range(4):
        b.step()
    assert b.bm.is_reserved(seq) and b.kv.held_for(seq.id) == 24
    b.kv.prepare(POOL - 25)  # every block nobody holds is evicted
    seq.has_per_req_cache = False
    b.until(seq)
    assert b.hits[seq.id] == 24


@ORDERS
@pytest.mark.parametrize("seed", range(12))
def test_random_load_with_images_gone_never_stops(
    make, seq_factory, resumes_at, seed, newest
):
    """Prompts up to most of the pool, a third of them resuming from less than
    is here, turns of one session at once, no headroom to hide behind."""
    rng = random.Random(seed)
    store, b = make(
        rng.choice([1, 3, 24]),
        headroom=rng.choice([0, 0.15]),
        RESERVE_NEWEST=newest,
    )
    b.arrived -= 90 * newest  # the first 30 waited too long
    size = {i: rng.randint(28, 42) for i in range(1, 4)}
    size |= {i: rng.randint(4, 20) for i in range(4, 8)}
    for i, n in size.items():
        put(store, seq_factory(prompt(i, n)))
    want, cut = {}, set()
    for n in range(50):
        i = rng.choice(list(size))
        for _ in range(rng.choice([0, 1, 3])):
            s = seq_factory(prompt(i, size[i]) + [9000 + n] * rng.randint(1, 30))
            if rng.random() < 0.35:
                resumes_at[s.id] = rng.choice([0, size[i] // 2, size[i] - 2])
                cut.add(s.id)
            want[s.id] = size[i]
            b.add(s)
        b.step(copies=rng.random() < 0.6, pull=rng.random() < 0.5)
    for _ in range(2000):
        if not (b.sched.waiting or b.sched.running or b.sent):
            break
        b.step()
    hits = b.drained()
    assert set(hits) == set(want)
    assert all(hits[i] >= n for i, n in want.items() if i not in cut)


# -- abort and failure -------------------------------------------------------- #
@pytest.mark.parametrize("stage", ["in line", "asked", "copying", "landed", "running"])
def test_an_abort_gives_everything_back(make, seq_factory, stage):
    store, b = make(passes=3)
    put(store, seq_factory(prompt(1, 24)))
    put(b.bm, seq_factory(prompt(1, 6)))
    gone = seq_factory(prompt(1, 24) + list(range(7000, 7040)))
    if stage == "in line":
        blocker = [b.kv.pop() for _ in range(50)]
        for x in blocker:
            b.kv.allocate(x)
    b.add(gone)
    if stage == "in line":
        assert not b.bm.is_reserved(gone)
        for x in blocker:
            b.kv.free(x)
    elif stage == "asked":
        assert b.kv.ask_pending(gone.id) and b.bm.is_reserved(gone)
    else:
        b.step(copies=False)
        assert b.kv.fetch_pending(gone.id) and not b.kv.ask_pending(gone.id)
        if stage != "copying":
            b.copies()
            b.kv.poll_fetches(new_pass=False)
            assert b.kv.held_for(gone.id) == 18
        if stage == "running":
            b.step()
            assert gone in b.sched.running and not b.bm._reservations
    if stage == "running":
        b.sched.running.remove(gone)
        b.sched._partial_prefill_count = 0
        b.bm.deallocate(gone)
    else:
        gone.status = SequenceStatus.ABORTED
        b.sched.schedule()
        assert not b.bm._reservations
    after = seq_factory(prompt(1, 24) + [7, 8])
    b.add(after)
    b.until(after)
    assert b.hits[after.id] == 24
    b.drained()


@pytest.mark.parametrize("again", [True, False], ids=["then whole", "then short"])
@pytest.mark.parametrize("how", ["raises", "short"])
def test_a_failed_copy_is_made_once_more_then_it_runs_with_what_is_here(
    make, seq_factory, how, again
):
    store, b = make(passes=3)
    put(store, seq_factory(prompt(1, 24)))
    seq = seq_factory(prompt(1, 24) + [7, 8])
    if how == "raises":
        b.l1.fail_fetch_into = True
    else:
        fetch = b.l1.fetch
        b.l1.fetch = lambda pool_id, keys, dst_slots=(), probe_only=False: fetch(
            pool_id, keys if probe_only else keys[:10], dst_slots, probe_only
        )
    b.add(seq)
    b.asks()
    b.kv.poll_fetches()
    b.copies()
    if again:
        b.l1.fail_fetch_into = False
        b.l1.__dict__.pop("fetch", None)
    b.until(seq, passes=6)
    assert b.hits[seq.id] == (24 if again else 0 if how == "raises" else 10 + 10)
    assert b.kv.copy_asks == 2
    b.drained()


def test_an_ask_that_fails_is_made_once_more(make, seq_factory):
    store, b = make(passes=3)
    put(store, seq_factory(prompt(1, 24)))
    seq = seq_factory(prompt(1, 24) + [7, 8])
    b.l1.fail_probe = True
    b.add(seq)
    b.asks()
    b.l1.fail_probe = False
    b.until(seq, passes=6)
    assert b.hits[seq.id] == 24 and b.kv.probe_failures == 1
    b.drained()


def test_a_short_copy_gives_its_room_to_the_first_in_line(make, seq_factory):
    """The first in line waits for the room of one behind it whose copy came
    short, which is reserved once more only after it."""
    store, b = make(passes=3)
    for i, n in ((1, 50), (2, 30)):
        put(store, seq_factory(prompt(i, n)))
    first, second = (seq_factory(prompt(i, n) + [7, 8]) for i, n in ((1, 50), (2, 30)))
    b.arrived += 1
    first.arrive_time = b.arrived
    b.add(second)  # the first comes back to the queue: preempted
    b.asks()
    b.l1.fail_fetch_into = True
    b.kv.poll_fetches(new_pass=False)
    b.copies()
    b.l1.fail_fetch_into = False
    b.sched.waiting.append(first)
    assert b.until(first, passes=8) < 8
    assert b.drained() == {first.id: 50, second.id: 30}


def test_a_prefix_the_pools_lost_is_not_waited_for(make, seq_factory):
    _, b = make(passes=3)
    seq = seq_factory(prompt(1, 24) + [7, 8])
    b.add(seq)
    assert b.until(seq) <= 2 and b.hits[seq.id] == 0
    b.drained()


def test_blocks_here_past_a_gap_are_held_with_the_copy(make, seq_factory):
    """A block of the chain another request computed here meanwhile is kept in
    place of the copy: it was cached and held by nobody."""
    store, b = make(passes=3)
    put(store, seq_factory(prompt(1, 24)))
    seq = seq_factory(prompt(1, 24) + [7, 8])
    b.add(seq)
    b.asks()
    b.kv.poll_fetches(new_pass=False)
    put(b.bm, seq_factory(prompt(1, 12)))
    b.copies()
    b.kv.poll_fetches(new_pass=False)
    assert b.kv.held_for(seq.id) == 24
    b.kv.prepare(POOL)  # every block nobody holds is evicted
    assert b.bm._memoised_walk(seq).ids and len(b.bm._memoised_walk(seq).ids) == 24


def test_an_idle_rank_takes_the_answer_of_its_only_ask(make, seq_factory):
    """No forward runs to take the grant, and a second request asks for
    nothing yet: the pass itself takes it."""
    store, b = make(passes=1)
    for i in (1, 2):
        put(store, seq_factory(prompt(i, 40)))
    seqs = [seq_factory(prompt(i, 40) + [7, 8]) for i in (1, 2)]
    b.add(*seqs)
    for _ in range(8):  # passes alone, no `PoolMidForward`
        b.asks()
        b.copies()
        result = b.sched.schedule()
        if result and result[1]:
            break
    assert seqs[0].id in result[1] and seqs[0].num_cached_tokens == 160


def test_the_grant_must_be_on_this_thread(make):
    with pytest.raises(ValueError, match="ASK_PROBE_ONLY"):
        make(passes=3, ASK_PROBE_ONLY=0)


@ORDERS
@pytest.mark.parametrize("seed", range(12))
def test_random_load_every_request_runs_on_all_the_pools_had(
    make, seq_factory, seed, newest
):
    rng = random.Random(seed)
    store, b = make(
        rng.choice([1, 2, 4]), headroom=rng.choice([0, 0.15]), RESERVE_NEWEST=newest
    )
    b.arrived -= 90 * newest  # the first 30 waited too long
    size = {i: rng.randint(4, 40) for i in range(1, 7)}
    for i, n in size.items():
        put(store, seq_factory(prompt(i, n)))
    want = {}
    for n in range(60):
        if rng.random() < 0.6:
            i = rng.choice(list(size))
            s = seq_factory(prompt(i, size[i]) + [9000 + n] * rng.randint(1, 30))
            want[s.id] = size[i]
            b.add(s)
        if b.sched.waiting and rng.random() < 0.05:
            s = rng.choice(list(b.sched.waiting))
            s.status = SequenceStatus.ABORTED
            want.pop(s.id)
        b.step(copies=rng.random() < 0.6, pull=rng.random() < 0.5)
    hits = b.drained()
    assert {i: hits[i] for i in want} == want


# -- the state image ---------------------------------------------------------- #
def _reserved_run(p, seq):
    for n in range(100):
        p.redo_short_reservation(seq)
        if not p.is_reserved(seq):
            assert p.reserve(seq)
        while p.kv.fetch_pending(seq.id):
            p.kv.poll_fetches()
        p.redo_short_reservation(seq)
        if not p.shared_prefix_pending(seq):
            return n
    raise AssertionError("never ready")


@pytest.mark.parametrize("gone", [None, "image"])
def test_the_image_is_reserved_with_the_prefix(pools, monkeypatch, gone):
    monkeypatch.setenv("ATOM_POOL_RESERVE_PASSES", "3")
    p = _p(num_blocks=48, state_checkpoint_demand=False)
    p.reserve_passes = 0
    chain = _turn(p, TOKENS[:44])
    p.reserve_passes = 3
    image = chain[9]
    _evict_images(p)
    _spend_pool(p)
    if gone:
        p.kv.umbp._client.drop(
            p.kv.umbp.pool_id, _key(p.state_images.unit_hashes(image)[2])
        )
    seq = _seq(TOKENS[:44] + [8] * 4)
    assert _reserved_run(p, seq) == 0
    assert p.state_images._held_blocks(seq.id) == (0 if gone else 10)
    held = p.state_images._admission.get(seq.id)
    assert gone or held[1] == float("inf")
    _spend_pool(p)  # everything nobody holds goes
    assert p.can_allocate(seq) == (8 if gone else 10)
    p.allocate(seq, p.can_allocate(seq))
    assert not p.state_images._admission and not p._reservations


def test_an_image_that_is_here_is_held_with_the_prefix(pools, monkeypatch):
    """Nothing to copy: the image it resumes from outlives a full pool."""
    monkeypatch.setenv("ATOM_POOL_RESERVE_PASSES", "3")
    p = _p(num_blocks=48, state_checkpoint_demand=False)
    p.reserve_passes = 0
    _turn(p, TOKENS[:44])
    p.reserve_passes = 3
    seq = _seq(TOKENS[:44] + [8] * 4)
    assert _reserved_run(p, seq) == 0 and p.state_images._held_blocks(seq.id) == 10
    _spend_pool(p)  # everything nobody holds goes
    store = p.paged_state_checkpoints.store
    while store.ensure_free_units(p.kv.num_free + 1):
        pass
    assert p.can_allocate(seq) == 10
    p.allocate(seq, p.can_allocate(seq))
    assert not p.state_images._admission and not p._reservations


def test_an_image_another_copy_dropped_is_brought_after_all(pools, monkeypatch):
    """Two requests need the same image: the second waits for the first's copy,
    which stops short of it. Both reserve once more and resume from it."""
    monkeypatch.setenv("ATOM_POOL_RESERVE_PASSES", "3")
    p = _p(num_blocks=48, state_checkpoint_demand=False)
    p.reserve_passes = 0
    image = _turn(p, TOKENS[:40])[8]
    p.reserve_passes = 3
    _evict_images(p)
    _spend_pool(p)
    _first_image_copy_stops_after(p, image, 2)
    seqs = [_seq(TOKENS[:40] + [t] * 8) for t in (7, 8)]
    assert all(map(p.reserve, seqs)) and p.state_images.waits(seqs[1])
    for _ in range(1000):
        p.kv.poll_fetches()
        for seq in seqs:
            p.redo_short_reservation(seq)
            assert p.is_reserved(seq) or p.reserve(seq)
        if not any(map(p.shared_prefix_pending, seqs)):
            break
        time.sleep(1e-3)
    _spend_pool(p)
    assert [p.can_allocate(seq) for seq in seqs] == [9, 9]
    for seq in seqs:
        p.allocate(seq, p.can_allocate(seq))
        p.deallocate(seq)
    assert not p.state_images._admission and not p.kv.umbp._reserved_for


@pytest.mark.parametrize("on", [0, 3], ids=["off", "on"])
def test_an_image_that_lands_after_its_request_went_is_let_go(pools, monkeypatch, on):
    """Aborted while its copy ran: the image lands for nobody. It is held for
    the time an image is held without a reservation, not for good."""
    monkeypatch.setenv("ATOM_POOL_RESERVE_PASSES", str(on))
    monkeypatch.setenv("ATOM_POOL_ASK_ASYNC", "1")
    monkeypatch.setenv("ATOM_POOL_ASK_PROBE_ONLY", "1")
    p = _p(num_blocks=48, state_checkpoint_demand=False)
    pool = p.kv.umbp
    p.reserve_passes, pool._ask_async = 0, False
    _turn(p, TOKENS[:40])
    p.reserve_passes, pool._ask_async = on, True
    _evict_images(p)
    _spend_pool(p)
    pool._ask_executor, pool._executor = _Jobs(), _Jobs()
    seq = _seq(TOKENS[:40] + [8] * 8)
    assert p.reserve(seq) if on else p.shared_prefix_pending(seq)
    pool._ask_executor.run()
    p.kv.poll_fetches()
    assert p.kv.fetch_pending(seq.id) and not p.kv.ask_pending(seq.id)
    p.deallocate(seq)
    pool._executor.run()
    p.kv.poll_fetches()
    assert list(p.state_images._admission) == [seq.id]
    later = time.monotonic() + pool_state_images.ADMISSION_HOLD_S + 1
    monkeypatch.setattr(pool_state_images, "monotonic", lambda: later)
    p.complete_previous_state_batch()
    assert not p.state_images._admission
    records = p.paged_state_checkpoints.store.records.values()
    assert [r.pin_count for r in records] == [0]
