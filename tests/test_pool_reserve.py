# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Reservations (ATOM_POOL_RESERVE_PASSES): a waiting request reserves all it needs of a pool
the ranks share, or nothing; what is reserved stays until its forward owns it.
The real scheduler over the Python model of the UMBP service."""

import random
import types
from concurrent.futures import Future
from contextlib import suppress
from functools import partial

import pytest
from test_drain import _engine, _pause
from test_umbp_l1_pool import settle
from test_umbp_pool_connector import transfer
from test_umbp_pool_scheduler import _config, _scheduler, ranks

from atom.config import KVEventsConfig
from atom.distributed.kv_events import BlockRemoved, BlockStored
from atom.model_engine.block_manager import BlockManager
from atom.model_engine.engine_stats import EngineStats
from atom.model_engine.prefill_order import ReservedOrder, choose_prefill_order
from atom.model_engine.scheduler import ScheduledBatchOutput
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.sampling_params import SamplingParams

__all__ = ["ranks"]
POOL = 60
STEP = 4  # blocks a full step computes


class Job(Future):
    """Runs when the test says, or when it is waited for."""

    def result(self, timeout=None):
        if not self.done():
            try:
                self.set_result(self.call())
            except (OSError, RuntimeError) as exc:
                self.set_exception(exc)
        return super().result(timeout)


class Jobs(list):
    """An executor of such jobs, those not run yet."""

    def submit(self, fn, *args, **kwargs):
        self.append(job := Job())
        job.call = partial(fn, *args, **kwargs)
        return job

    def run(self):
        while self:
            job = self.pop(0)
            if not job.cancelled():
                with suppress(OSError, RuntimeError):
                    job.result()


def request(i, blocks, new=0):
    """Turn of session `i`: `blocks` blocks of its history and `new` tokens."""
    tokens = [1000 * i + j for j in range(4 * blocks)] + [7] * new
    return Sequence(tokens, 4, sampling_params=SamplingParams(max_tokens=1))


def put(bm, i, blocks):
    """A finished turn of session `i`: its blocks cached."""
    seq = request(i, blocks)
    bm.allocate(seq, 0)
    bm.hash_blocks(seq, len(seq))
    bm.deallocate(seq)
    settle(bm.kv.umbp)


def take(kv, n):
    """Hold `n` blocks, as running requests do."""
    ids = [kv.pop() for _ in range(n)]
    for block_id in ids:
        kv.allocate(block_id)
    return ids


class Rank:
    """A prefill rank. Its copies are done after a step, or when the test says."""

    def __init__(self, sched):
        self.sched, self.bm = sched, sched.block_manager
        self.kv = self.bm.kv
        self.asks = self.kv.umbp._ask_executor = Jobs()
        self.copies = self.kv.umbp._executor = Jobs()
        self.hits = {}  # request id -> blocks it was admitted on

    def step(self, copies=True):
        result = self.sched.schedule()
        self.asks.run()
        if copies:
            self.copies.run()
        if result and result[1]:
            batch, ran = result
            for seq in ran.values():
                self.hits.setdefault(seq.id, seq.num_cached_tokens // 4)
            tokens = [(7,)] * len(batch.req_ids)
            out = ScheduledBatchOutput(list(batch.req_ids), tokens, None, None, None)
            self.sched.postprocess(list(self.sched.running), out, batch=batch)
        self.sched.take_rejected()
        settle(self.kv.umbp)
        kept = self.bm.prefix_copies.stats().get("blocks_kept_for_waiting", 0)
        assert self.kv.num_free >= kept >= 0

    def run(self, *seqs):
        """Step until every request is done; the blocks `seqs` started on."""
        for _ in range(300):
            self.step()
        assert self.sched.is_finished() and self.kv.num_used == 0
        return [self.hits[seq.id] for seq in seqs]

    def hold_admission(self, steps=2):
        """Steps that admit nobody: every seat is taken."""
        seats, self.sched.max_num_seqs = self.sched.max_num_seqs, 0
        for _ in range(steps):
            self.step()
        self.bm.poll_shared_fetches()
        self.sched.max_num_seqs = seats


@pytest.fixture
def make(ranks, monkeypatch):
    """`make(passes, blocks)`: a block manager whose pool holds what other ranks
    have, and the rank under test. `passes` "" leaves the switch unset."""

    def build(passes=3, blocks=POOL, **overrides):
        store = BlockManager(_config(num_kvcache_blocks=4000), kv_connector=ranks())
        monkeypatch.setenv("ATOM_POOL_RESERVE_PASSES", str(passes))
        settings = {
            "num_kvcache_blocks": blocks,
            "max_num_seqs": 8,
            "max_num_batched_tokens": 4 * STEP,
            "max_model_len": 1 << 20,
            "enable_rapidserve": False,
            "kv_transfer_config": transfer(),
        }
        sched = _scheduler(monkeypatch, ranks(), **settings | overrides)
        return store, Rank(sched)

    return build


@pytest.mark.parametrize("passes, found", [(0, 0), ("", 24)], ids=["off", "unset"])
@pytest.mark.parametrize("way", ["evicted by the next copies", "no room for it"])
def test_two_ways_to_lose_a_whole_prefix(make, passes, found, way):
    store, b = make(passes)
    put(store, 1, 24)
    b.sched.add(first := request(1, 24, 2))
    if way == "no room for it":  # and it is asked for once only
        running = take(b.kv, POOL)
        b.step()
        b.kv.free_many(running)
    else:
        b.bm.shared_prefix_pending(first)  # as admission does that reaches it
        b.hold_admission()
        for i in (2, 3):
            put(store, i, 30)
            b.sched.add(behind := request(i, 30, 2))
            b.bm.shared_prefix_pending(behind)
        b.hold_admission()
    assert b.run(first) == [found]


def reserved(b, seqs):
    return [i for i, seq in enumerate(seqs) if b.bm.prefix_copies.is_reserved(seq)]


@pytest.mark.parametrize("passes, ahead", [(2, 2), ("", 3)])
def test_requests_reserve_by_arrival_and_only_the_steps_ahead(make, passes, ahead):
    _, b = make(passes, blocks=400)
    seqs = [request(i, n) for i, n in enumerate((30, 6, 6, 6, 1))]  # 4 to a step
    running = take(b.kv, 396)
    b.sched.extend(seqs)
    b.sched.waiting.rotate(3)  # the queue is not in order of arrival
    b.hold_admission()
    assert reserved(b, seqs) == []  # the room is kept for the first
    b.kv.free_many(running)
    b.hold_admission()
    assert reserved(b, seqs) == list(range(ahead))


def test_admission_reaches_one_reserved_behind_many(make, monkeypatch):
    """D has room for one of twenty only, then for the last instead."""
    _, b = make(blocks=400)
    seqs = [request(i, 2) for i in range(1, 21)]
    ready = {seqs[3].id}
    monkeypatch.setattr(
        b.sched.kv_connector, "admission_ready", lambda seq: seq.id in ready
    )
    b.sched.extend(seqs)
    b.sched.max_num_seqs = 0
    b.sched.schedule()
    assert reserved(b, seqs) == [3]
    ready = {seqs[-1].id}
    b.sched.schedule()
    assert reserved(b, seqs) == [3, 19]  # what is under way for it goes on
    b.sched.max_num_seqs = 8
    b.hold_admission()
    assert reserved(b, seqs) == [19]
    b.step()
    assert list(b.hits) == [seqs[-1].id]
    ready = {seqs[12].id}
    b.step()  # reserves, hears that nobody has its prefix, and starts
    assert list(b.hits) == [seqs[-1].id, seqs[12].id]


def test_a_step_waits_for_the_answers_only_while_it_has_room(make):
    _, b = make(blocks=400)
    b.sched.add(first := request(1, 2))
    b.sched.max_num_seqs, seats = 0, b.sched.max_num_seqs
    b.sched.schedule()
    assert len(b.asks) == 1  # no seat
    b.sched.max_num_seqs = seats
    b.step()
    assert first.id in b.hits  # nobody has its prefix: it starts at once
    b.sched.add(long := request(2, 10 * STEP))
    b.step()
    assert long.is_partial_prefill
    b.sched.add(request(3, 2))
    b.sched.schedule()
    assert not b.asks[0].done()  # the long one fills the step


@pytest.mark.parametrize("seats, blocks", [(1, 2), (8, STEP)], ids=["seats", "tokens"])
def test_a_step_waits_for_no_answer_when_those_ready_fill_it(make, seats, blocks):
    _, b = make(blocks=400)
    b.sched.add(first := request(1, blocks))
    b.hold_admission()
    b.sched.max_num_seqs = seats
    b.sched.add(request(2, 2))
    b.sched.schedule()
    assert list(b.sched.running) == [first] and not b.asks[0].done()


def test_the_lookahead_of_a_draft_is_reserved(make):
    """The prompt ends with its 24th block, and the draft writes into a 25th. With that
    one the next request, which needs 36 of the 60, has no room beside it."""
    store, b = make()
    b.sched.draft_lookahead = b.bm.draft_lookahead = 1
    put(store, 1, 24)
    b.sched.add(seq := request(1, 24))
    b.sched.add(other := request(2, 35, 2))
    b.hold_admission()
    assert reserved(b, [seq, other]) == [0]
    assert b.run(seq, other) == [23, 0]


def test_a_prompt_that_fits_no_pool_with_its_lookahead_is_rejected(make):
    """It would reserve never, and keep those behind it from reserving."""
    _, b = make()
    b.sched.draft_lookahead = b.bm.draft_lookahead = 1
    b.sched.add(request(1, POOL))
    b.sched.add(seq := request(2, 4))
    assert b.run(seq) == [0]


def test_a_clear_by_the_connector_ends_a_walk_before_it(make):
    """A weight update clears the pool itself; refused, serving goes on without
    `clear_cache`. A request that found no room before must not hold those blocks."""
    _, b = make()
    put(b.bm, 1, 12)
    running = take(b.kv, 47)
    b.sched.add(seq := request(1, 12, 8))
    b.sched.schedule()
    assert not b.bm.prefix_copies.is_reserved(seq)
    b.sched.kv_connector.drop_cached_kv()
    b.kv.free_many(running)
    b.sched.max_num_seqs = 0
    b.sched.schedule()
    assert b.bm.prefix_copies.is_reserved(seq) and b.kv.num_used == 0


@pytest.fixture
def resumes_at(monkeypatch):
    """`resumes_at[request id] = blocks`: no state for a hit past that."""
    cut = {}
    monkeypatch.setattr(
        BlockManager,
        "_gated_hit",
        lambda self, seq, hit, *_, **__: min(hit, cut.get(seq.id, hit)),
    )
    return cut


@pytest.mark.parametrize("cleared", [False, True])
def test_two_that_cannot_resume_from_what_they_hold_do_not_deadlock(
    make, resumes_at, cleared
):
    """Each holds 24 of the 60 blocks and needs 25 others."""
    _, b = make()
    seqs = [request(i, 24, 2) for i in (1, 2)]
    for i, seq in enumerate(seqs, 1):
        put(b.bm, i, 24)
        resumes_at[seq.id] = 0
        b.sched.add(seq)
    b.hold_admission()
    # The prefill delayer only asks: that takes nothing from them.
    assert not b.sched._can_admit_head_prefill(b.sched._prefill_limits())
    assert b.bm.prefix_copies.stats()["blocks_held_for_waiting"] == 48
    b.step()
    b.hold_admission()
    # One was refused. It reserves again, but holds nothing.
    assert b.bm.prefix_copies.stats()["blocks_held_for_waiting"] == 24
    if cleared:  # what they could not resume from is gone
        b.bm.clear_cache()
        assert not b.bm.prefix_copies._refused
    b.run(*seqs)
    assert not b.bm.prefix_copies._refused


def test_one_that_lacks_only_a_state_slot_keeps_what_it_holds(make, monkeypatch):
    store, b = make()
    put(store, 1, 24)
    b.sched.add(seq := request(1, 24, 2))
    seq.has_per_req_cache = True
    monkeypatch.setattr(b.bm.state, "has_free", lambda n=1: False)
    for _ in range(4):
        b.step()
    assert b.bm.prefix_copies.stats()["blocks_held_for_waiting"] == 24


@pytest.mark.parametrize("stage", ["asked", "copying", "landed", "cleared"])
def test_an_abort_or_a_cleared_cache_gives_everything_back(make, stage):
    store, b = make()
    put(store, 1, 24)
    put(b.bm, 1, 6)
    b.sched.add(seq := request(1, 24, 2))
    b.hold_admission(steps={"asked": 0, "copying": 1}.get(stage, 2))
    if stage == "asked":
        b.sched.max_num_seqs = 0
        b.sched.schedule()
    if stage == "cleared":
        b.bm.clear_cache()
    else:
        seq.status = SequenceStatus.ABORTED
        if stage == "asked":
            b.sched.max_num_seqs = 8
            b.sched.schedule()
            assert b.asks[0].cancelled()  # nor does a thread send it
        b.step()
        b.step()
        b.sched.add(seq := request(1, 24, 2))
    b.sched.max_num_seqs = 8
    assert b.kv.num_used == 0
    assert b.kv.umbp.blocks_fetched == (0 if stage == "asked" else 18)
    assert b.run(seq) == [24]


def test_a_prefix_held_already_takes_no_room_again(make):
    """Two turns of a session: the pool has its 24 blocks once and three new ones."""
    _, b = make()
    put(b.bm, 1, 24)
    take(b.kv, POOL - 27)
    turns = [request(1, 24, 2), request(1, 24, 8)]
    for seq in turns:
        b.sched.add(seq)
    b.sched.max_num_seqs = 0
    b.sched.schedule()
    assert reserved(b, turns) == [0, 1]


def test_a_copy_waits_until_all_of_it_fits(make):
    """Decodes have taken room kept for it."""
    store, b = make()
    put(store, 1, 24)
    b.sched.add(seq := request(1, 24, 2))
    b.sched.max_num_seqs, seats = 0, b.sched.max_num_seqs
    b.sched.schedule()
    decodes = take(b.kv, 50)
    b.asks.run()
    b.bm.poll_shared_fetches()
    assert b.bm.prefix_copies.is_pending(seq) and not b.copies
    b.kv.free_many(decodes)
    b.sched.max_num_seqs = seats
    assert b.run(seq) == [24]


def test_a_drain_takes_back_what_waiting_requests_hold(make):
    """A preempted request needs 40 of the 60 blocks, a waiting one holds 24."""
    store, b = make()
    put(store, 1, 24)
    b.sched.add(seq := request(1, 24, 2))
    b.hold_admission()
    assert b.bm.prefix_copies.stats()["blocks_held_for_waiting"] == 24
    assert _pause(_engine(b.sched), mode="drain")["drained"]
    assert b.kv.num_used == 0  # with no step
    preempted = request(2, 40)
    preempted.append_token(7)
    b.sched.add(preempted)
    for _ in range(20):
        b.step()
    assert preempted.id in b.hits and list(b.sched.waiting) == [seq]
    assert b.kv.num_used == 0
    b.sched.admission_closed = False
    b.run(seq)


def test_a_drain_leaves_a_preempted_request_its_reservation(make):
    _, b = make()
    preempted, fresh = request(1, 10), request(2, 10)
    preempted.append_token(7)
    b.sched.add(preempted)
    b.sched.add(fresh)
    b.hold_admission()
    assert reserved(b, [preempted, fresh]) == [0, 1]
    assert not _pause(_engine(b.sched), mode="drain")["drained"]
    assert reserved(b, [preempted, fresh]) == [0]


@pytest.mark.parametrize(
    "passes, fails", [(0, "fail_probe"), ("", "fail_probe"), ("", "fail_fetch_into")]
)
def test_a_failed_ask_or_copy_leaves_what_is_here_to_run_on(make, passes, fails):
    store, b = make(passes, kv_events_config=KVEventsConfig(True, "null"))
    b.kv.umbp.reports_misses = True
    put(store, 1, 24)
    put(b.bm, 1, 6)
    setattr(b.kv.umbp._client, fails, True)
    b.sched.add(seq := request(1, 24, 2))
    assert b.run(seq) == [6] and not b.bm._shared_fetches
    assert b.kv.umbp.probe_failures == (fails == "fail_probe")
    # A probe that failed does not say that nobody holds the next block.
    assert not [e for e in b.bm.take_events() if isinstance(e, BlockRemoved)]


def test_an_answer_from_before_a_clear_starts_no_copy(make):
    store, b = make()
    put(store, 1, 24)
    b.sched.add(seq := request(1, 24, 2))
    b.sched.max_num_seqs = 0
    b.sched.schedule()
    b.kv.clear_index()  # as new weights do
    for _ in range(3):
        b.step()
    assert b.kv.umbp.blocks_fetched == 0 and b.bm.prefix_copies.is_reserved(seq)


def test_one_whose_copy_was_cleared_is_copied_for_again(make):
    store, b = make()
    put(store, 1, 24)
    b.sched.add(seq := request(1, 24, 2))
    b.hold_admission(steps=1)
    assert b.kv.fetch_size(seq.id) == 24
    b.bm.clear_cache()
    assert b.run(seq) == [24]


@pytest.mark.parametrize("asked", [True, False])
def test_what_is_computed_here_meanwhile_is_held_too(make, asked):
    """While its ask is out: it is not copied then. Or its copy under way: the
    index names the other request's blocks then, which it lets go of."""
    store, b = make()
    put(store, 1, 24)
    b.sched.add(seq := request(1, 24, 2))
    if asked:
        b.sched.max_num_seqs = 0
        b.sched.schedule()
        b.sched.max_num_seqs = 8
    else:
        b.hold_admission(steps=1)
    put(b.bm, 1, 12)
    b.bm.poll_shared_fetches()
    b.asks.run()
    b.bm.poll_shared_fetches()
    assert b.kv.fetch_size(seq.id) == (12 if asked else 24)
    assert b.bm.prefix_copies.stats()["blocks_kept_for_waiting"] == 1
    b.copies.run()
    b.bm.poll_shared_fetches()
    put(b.bm, 1, 24)
    b.bm.poll_shared_fetches()
    b.kv.prepare(POOL)  # every block nobody holds is evicted
    assert b.run(seq) == [24]


def test_what_is_here_stays_held_while_the_rest_is_copied(make):
    """Another request computes the blocks here anew while the copy is out."""
    store, b = make()
    put(store, 1, 24)
    put(b.bm, 1, 12)
    b.sched.add(seq := request(1, 24, 2))
    b.hold_admission(steps=1)
    assert b.kv.fetch_size(seq.id) == 12
    put(b.bm, 1, 12)
    b.bm.poll_shared_fetches()
    b.kv.prepare(POOL)  # every block nobody holds is evicted
    assert b.run(seq) == [24]


def test_a_copy_that_brings_nothing_new_still_ends_in_a_hold(make):
    """Another request computed all of the prefix while it was copied."""
    store, b = make()
    put(store, 1, 24)
    b.sched.add(request(1, 24, 2))
    b.hold_admission(steps=1)
    put(b.bm, 1, 24)
    b.bm.poll_shared_fetches()
    b.copies.run()
    b.bm.poll_shared_fetches()
    assert b.bm.prefix_copies.stats()["blocks_held_for_waiting"] == 24


def test_what_is_told_of_it(make, caplog):
    """The pressure line; and the first block nobody holds to the event stream,
    but not of a media-seeded chain. After an abort a copy in flight is still told
    when it lands, and an ask that has not answered leaves nothing."""
    store, b = make(kv_events_config=KVEventsConfig(True, "null"))
    b.kv.umbp.reports_misses = True
    put(store, 1, 24)
    seqs = [request(1, 26), request(2, 6), request(3, 6)]
    seqs[1].cache_seed = 7
    b.sched.extend(seqs)
    b.hold_admission(steps=1)
    with caplog.at_level("INFO", "atom"):
        EngineStats._log_pressure(b.bm.pool_pressure())
    assert "3 waiting requests: 0 blocks held, 14 kept free" in caplog.text
    removed = [e for e in b.bm.take_events() if isinstance(e, BlockRemoved)]
    assert [len(event.block_hashes) for event in removed] == [2]
    b.sched.abort_request(seqs[0].id)
    b.sched.add(gone := request(4, 6))
    b.sched.max_num_seqs = 0
    b.sched.schedule()
    b.sched.abort_request(gone.id)
    b.sched.max_num_seqs = 8
    b.run()
    assert not b.bm._shared_fetches
    stored = [e for e in b.bm.take_events() if isinstance(e, BlockStored)]
    assert [len(event.block_hashes) for event in stored].count(24) == 1


@pytest.mark.parametrize("seed", range(24))
def test_random_load_every_request_runs_on_all_the_pools_had(make, resumes_at, seed):
    """Slow copies and aborts; with an odd seed, a third lack state for a part."""
    rng = random.Random(seed)
    store, b = make(rng.choice([1, 2, 3, 24]))
    size = [rng.randint(28, 42), *(rng.randint(4, 20) for _ in range(5))]
    for i, blocks in enumerate(size):
        put(store, i, blocks)
    want = {}
    for _ in range(60):
        i = rng.randrange(len(size))
        for _ in range(rng.choice([0, 1, 3])):
            seq = request(i, size[i], rng.randint(1, 30))
            want[seq] = size[i]
            if seed % 2 and rng.random() < 0.35:
                resumes_at[seq.id] = rng.choice([0, size[i] // 2])
                want[seq] = 0
            b.sched.add(seq)
        if b.sched.waiting and rng.random() < 0.1:
            gone = rng.choice(list(b.sched.waiting))
            gone.status = SequenceStatus.ABORTED
            want.pop(gone, None)
        b.step(copies=rng.random() < 0.6)
    assert all(hit >= n for hit, n in zip(b.run(*want), want.values(), strict=True))


DECODE, TIER = (
    {"kv_connector": "multi", "connectors": [other, transfer()]}
    for other in (
        {"kv_connector": "mooncake", "kv_role": "kv_consumer"},
        {"kv_connector": "lmcache_offload", "kv_role": "offload"},
    )
)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"enable_rapidserve": True}, "--enable-rapidserve"),
        ({"scheduler_delay_factor": 0.5}, "--scheduler-delay-factor"),
        ({"enable_mixed_prefill_decode": True}, "--enable-mixed-prefill-decode"),
        ({"kv_transfer_config": DECODE}, "P/D decode server"),
        ({"kv_transfer_config": TIER}, "KV offload tier"),
        ({"kv_transfer_config": None}, "no KV pool that copies"),
        ({"kv_transfer_config": transfer(fetch=False)}, "fetch off"),
        ({"kv_transfer_config": transfer(share_ratio=0.5)}, "share ratio below 1"),
        ({"enable_prefix_caching": False}, "prefix caching off"),
        ({"age": "60"}, "ATOM_SCHED_SHORTEST_FIRST_AGE_S"),
    ],
)
def test_a_server_it_is_not_for_runs_without_it_and_refuses_a_value(
    monkeypatch, overrides, message
):
    settings = {"enable_rapidserve": False, "kv_transfer_config": transfer()}
    settings["parallel_config"] = types.SimpleNamespace(data_parallel_size=1)
    settings |= overrides
    monkeypatch.setenv("ATOM_SCHED_SHORTEST_FIRST_AGE_S", settings.pop("age", "0"))
    config = _config(**settings)
    sched = types.SimpleNamespace(max_num_batched_tokens=16, kv_connector=object())
    for off in ("", "0"):
        monkeypatch.setenv("ATOM_POOL_RESERVE_PASSES", off)
        assert not isinstance(choose_prefill_order(sched, config), ReservedOrder)
    monkeypatch.setenv("ATOM_POOL_RESERVE_PASSES", "3")
    with pytest.raises(ValueError, match=message):
        choose_prefill_order(sched, config)


@pytest.mark.parametrize("passes, reserves", [("", False), ("3", True)])
def test_over_the_fabric_a_server_reserves_only_when_told(
    monkeypatch, passes, reserves
):
    monkeypatch.setenv("ATOM_POOL_RESERVE_PASSES", passes)
    fabric = transfer(transport="fabric", node_id="a", group="g")
    config = _config(enable_rapidserve=False, kv_transfer_config=fabric)
    config.parallel_config = types.SimpleNamespace(data_parallel_size=1)
    sched = types.SimpleNamespace(max_num_batched_tokens=16, kv_connector=object())
    assert isinstance(choose_prefill_order(sched, config), ReservedOrder) is reserves


def test_a_prefill_server_beside_a_decode_server_reserves(monkeypatch):
    monkeypatch.delenv("ATOM_POOL_RESERVE_PASSES", raising=False)
    producer = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
    multi = {"kv_connector": "multi", "connectors": [producer, transfer()]}
    config = _config(enable_rapidserve=False, kv_transfer_config=multi)
    assert isinstance(choose_prefill_order(None, config), ReservedOrder)
