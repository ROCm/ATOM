# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Least prefill left first on a server with a tier
(ATOM_PREFILL_SHORTEST_FIRST_CREDIT, `prefill_order.ShortestFirstOrder`).

The schedulers below take 256 tokens a step from requests that a connector double
answers for: how much of each prompt its tier holds, and when the load is done."""

import random
import time
from types import SimpleNamespace

import pytest
from conftest import MockConfig

from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
from atom.kv_transfer.offload._offload_common import OffloadSchedulerMixin
from atom.model_engine.kv_block import STATE_SLOT_CLASS
from atom.model_engine.prefill_order import ARRIVAL_ORDER, ShortestFirstOrder
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import Sequence, SequenceStatus

SWITCH = "ATOM_PREFILL_SHORTEST_FIRST_CREDIT"


class _Tier(OffloadSchedulerMixin, KVConnectorSchedulerBase):
    """`hits`: prompt tokens the tier holds, by request id. `silent`: requests
    whose lookup has not answered yet."""

    is_producer = False
    is_offload = True
    chunk_size = 4
    supports_early_load = False
    lowers_hbm_hit_to_chunk = False

    def __init__(self):
        self.hits = {}
        self.silent = set()
        self.asked_again = []

    def ask_tier_again(self, seq):
        self.asked_again.append(seq)
        return True

    def held_tier_hit(self, seq):
        return 0

    def prefetch_lookups(self, seqs):
        list(seqs)

    def lookup_pending(self, seq):
        return seq.id in self.silent

    def lookup_would_defer(self, seq):
        return seq.id in self.silent

    def lookup_ready(self, seq):
        return seq.id not in self.silent

    def get_num_new_matched_tokens(self, seq):
        hit = self.hits.get(seq.id, 0)
        return hit, hit > 0

    def should_park_partial_prefill_for_load(self, seq):
        return False

    def update_state_after_alloc(self, seq): ...

    def should_park_for_load_after_alloc(self, seq):
        return self.hits.get(seq.id, 0) > 0

    def build_connector_meta(self):
        return None

    def should_defer_free(self, seq):
        return False

    def load_failed(self, req_id):
        return False

    def load_finished(self, req_id):
        return True

    def close(self): ...
    def send_finished(self, req_id): ...
    def cancel_preadmission(self, seq): ...
    def cancel_pending_load(self, seq): ...
    def save_finished(self, req_id): ...
    def abandon_save(self, req_id): ...
    def release_stalled_save(self, seq): ...
    def source_blocks_released(self, seq): ...
    def request_finished(self, seq): ...


def _sched(monkeypatch, credit="0", **overrides):
    monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", "0")
    if credit is None:
        monkeypatch.delenv(SWITCH, raising=False)
    else:
        monkeypatch.setenv(SWITCH, credit)
    config = {
        "max_num_seqs": 32,
        "num_kvcache_blocks": 4000,
        "kv_cache_block_size": 4,
        "max_model_len": 4096,
        "max_num_batched_tokens": 256,
        "enable_rapidserve": False,
        **overrides,
    }
    sched = Scheduler(MockConfig(**config))
    sched.kv_connector = _Tier()
    return sched


def _add(sched, seq_factory, first, length, *, hit=0, age=0.0, **kwargs):
    seq = seq_factory(list(range(first, first + length)), **kwargs)
    seq.arrive_time = time.time() - age
    if hit:
        sched.kv_connector.hits[seq.id] = hit
    sched.add(seq)
    return seq


def _step(sched):
    """One step: (request, tokens) in batch order, bookkeeping as postprocess
    leaves it."""
    result = sched.schedule()
    if result is None:
        return []
    batch, seqs = result
    taken = []
    for seq, tokens in zip(seqs.values(), batch.num_scheduled_tokens):
        taken.append((seq, int(tokens)))
        seq.num_cached_tokens += int(tokens)
        partial = seq.num_cached_tokens < seq.num_prompt_tokens
        if partial != seq.is_partial_prefill:
            sched._partial_prefill_count += 1 if partial else -1
            seq.is_partial_prefill = partial
        if not partial:
            sched.running.remove(seq)
            sched.block_manager.deallocate(seq)
    return taken


def _land(sched, seq):
    """The tier load of `seq` is done."""
    seq.offload_loaded_tokens = sched.kv_connector.hits[seq.id]
    sched.finished_recving_kv_req_ids.append(seq.id)


def test_off_by_default(monkeypatch):
    assert _sched(monkeypatch, None).prefill_order is ARRIVAL_ORDER
    assert isinstance(_sched(monkeypatch, "0").prefill_order, ShortestFirstOrder)
    assert _sched(monkeypatch, "1000").prefill_order.credit == 1000


@pytest.mark.parametrize(
    "env, config",
    [
        ({"ATOM_PREFILL_SHORT_FIRST_ROWS": "4"}, {}),
        ({}, {"enable_mixed_prefill_decode": True}),
    ],
)
def test_refuses_what_it_is_not_for(monkeypatch, env, config):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=SWITCH):
        _sched(monkeypatch, **config)


def test_a_short_request_goes_ahead_of_a_long_prompt_in_progress(
    monkeypatch, seq_factory
):
    sched = _sched(monkeypatch)
    a = _add(sched, seq_factory, 1000, 1600)
    assert _step(sched) == [(a, 256)]
    b = _add(sched, seq_factory, 20_000, 100)
    c = _add(sched, seq_factory, 30_000, 60)
    # The long prompt has what they leave, in whole chunk units.
    assert _step(sched) == [(c, 60), (b, 100), (a, 64)]
    assert _step(sched) == [(a, 256)]


def test_arrival_order_makes_them_wait(monkeypatch, seq_factory):
    sched = _sched(monkeypatch, None)
    a = _add(sched, seq_factory, 1000, 640)
    assert _step(sched) == [(a, 256)]
    b = _add(sched, seq_factory, 20_000, 60)
    assert _step(sched) == [(a, 256)]
    assert _step(sched) == [(a, 128), (b, 60)]


def test_the_wait_counts(monkeypatch, seq_factory):
    """1,000 tokens a second: a prompt 640 tokens longer goes first when it is a
    second older."""
    for credit, first in (("1000", 0), ("0", 1)):
        sched = _sched(monkeypatch, credit)
        seqs = [
            _add(sched, seq_factory, 1000, 960, age=1.0),
            _add(sched, seq_factory, 20_000, 320),
        ]
        _step(sched)  # asked; whoever was first took this step
        assert _step(sched)[0][0] is seqs[first]


def test_a_load_starts_while_a_long_prompt_computes(monkeypatch, seq_factory):
    sched = _sched(monkeypatch)
    a = _add(sched, seq_factory, 1000, 1600)
    assert _step(sched) == [(a, 256)]
    b = _add(sched, seq_factory, 20_000, 1064, hit=1000)
    # In arrival order `a` takes the whole step and `b` is not even asked for.
    assert _step(sched) == [(a, 256)]
    assert b.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert _step(sched) == [(a, 256)]
    _land(sched, b)
    assert _step(sched) == [(b, 64), (a, 192)]


def test_a_cold_long_prompt_waits_for_its_place(monkeypatch, seq_factory):
    sched = _sched(monkeypatch)
    a = _add(sched, seq_factory, 1000, 1024)
    assert _step(sched) == [(a, 256)]
    b = _add(sched, seq_factory, 20_000, 2048)
    for _ in range(3):
        assert _step(sched) == [(a, 256)]
        assert b.tier_asked and b.status == SequenceStatus.WAITING
    assert _step(sched) == [(b, 256)]
    # Alone it starts at once, asked and admitted in one step.
    sched = _sched(monkeypatch)
    b = _add(sched, seq_factory, 20_000, 2048)
    assert _step(sched) == [(b, 256)]


def test_a_silent_lookup_holds_nobody(monkeypatch, seq_factory):
    sched = _sched(monkeypatch)
    b = _add(sched, seq_factory, 20_000, 640, hit=600)
    sched.kv_connector.silent.add(b.id)
    a = _add(sched, seq_factory, 1000, 640)
    assert _step(sched) == [(a, 256)]
    assert _step(sched) == [(a, 256)]
    assert b.status == SequenceStatus.WAITING and b in sched.waiting
    sched.kv_connector.silent.clear()
    assert _step(sched) == [(a, 128)]
    assert b.status == SequenceStatus.WAITING_FOR_REMOTE_KVS


def test_equal_keys_go_in_order_of_arrival(monkeypatch, seq_factory):
    """Also when the tier answered for the later one a step earlier, and the step had
    no tokens left for it: it waits in front of the other then."""
    sched = _sched(monkeypatch)
    short = [_add(sched, seq_factory, 10_000 * i, 90) for i in range(1, 4)]
    first = _add(sched, seq_factory, 50_000, 96, age=2)
    second = _add(sched, seq_factory, 60_000, 96, age=1)
    sched.kv_connector.silent.add(first.id)
    assert _step(sched) == [(short[0], 90), (short[1], 90), (short[2], 64)]
    assert list(sched.waiting) == [second, first]
    sched.kv_connector.silent.clear()
    assert _step(sched) == [(short[2], 26), (first, 96), (second, 96)]


def test_what_fits_goes_in_one_step(monkeypatch, seq_factory):
    sched = _sched(monkeypatch)
    a = _add(sched, seq_factory, 1000, 320)
    assert _step(sched) == [(a, 256)]
    b = _add(sched, seq_factory, 20_000, 128)
    c = _add(sched, seq_factory, 30_000, 64)
    assert _step(sched) == [(a, 64), (c, 64), (b, 128)]
    assert not sched.waiting and not sched.running


def test_finished_loads_run_when_they_hold_every_seat(monkeypatch, seq_factory):
    """Four seats, all held by requests whose load is done, and more requests
    waiting for a seat to load into: the first ones must run."""
    sched = _sched(monkeypatch, max_num_seqs=4)
    seqs = [_add(sched, seq_factory, 10_000 * i, 1064, hit=1000) for i in range(1, 13)]
    done = set()
    for _ in range(60):
        for seq, _tokens in _step(sched):
            done.add(seq.id)
        for seq in seqs:
            if seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS:
                _land(sched, seq)
    assert done == {seq.id for seq in seqs}


def test_loads_without_a_seat_do_not_hide_a_new_cold_request(monkeypatch, seq_factory):
    sched = _sched(monkeypatch, max_num_seqs=4)
    seqs = [_add(sched, seq_factory, 10_000 * i, 1064, hit=1000) for i in range(1, 9)]
    for _ in range(4):
        _step(sched)  # as many as find a seat are loading, the rest wait for one
    assert any(seq.status == SequenceStatus.WAITING for seq in seqs)
    cold = _add(sched, seq_factory, 200_000, 64)
    assert cold in [seq for _ in range(2) for seq, _tokens in _step(sched)]


def test_a_load_starts_only_while_a_seat_is_free(monkeypatch, seq_factory):
    sched = _sched(monkeypatch, max_num_seqs=4)
    seqs = [_add(sched, seq_factory, 10_000 * i, 1064, hit=1000) for i in (1, 2, 3)]
    for _ in range(3):
        _step(sched)
    parked = [s for s in seqs if s.status == SequenceStatus.WAITING_FOR_REMOTE_KVS]
    assert len(parked) == 3 and sched._num_parked_remote_kv == 3


HYBRID = {"has_per_req_cache": True}


def _loads(sched, seq_factory, firsts, *, land=False, asked=True, **kwargs):
    """Requests of 1,064 tokens, 1,000 of them in the tier. `land`: loaded, with
    their seat, state slot and blocks; else waiting for them, the tier asked."""
    seqs = [
        _add(sched, seq_factory, first, 1064, hit=1000, **kwargs) for first in firsts
    ]
    if land:
        for _ in range(4):
            _step(sched)
        for seq in seqs:
            assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
            _land(sched, seq)
    elif asked:
        for seq in seqs:
            sched._query_connector_prefill_match(seq, skip=False)
    return seqs


def _loading(seqs):
    return [s for s in seqs if s.status == SequenceStatus.WAITING_FOR_REMOTE_KVS]


def test_loads_that_do_not_fit_together_leave_the_step_to_the_rest(
    monkeypatch, seq_factory
):
    """Each of two loads fits into the pool, both do not. The one that finds no
    blocks must not end the step before a finished load has run."""
    sched = _sched(monkeypatch, num_kvcache_blocks=600)
    ready = _loads(sched, seq_factory, [10_000], land=True)
    loads = _loads(sched, seq_factory, [20_000, 30_000])
    assert _step(sched) == [(ready[0], 64)]
    assert _loading(loads) == loads[:1]


@pytest.mark.parametrize("free", [0, 1, 2])
def test_a_free_state_slot_starts_one_load_and_ends_nothing(
    monkeypatch, seq_factory, free
):
    """Seats to spare but not state slots: finished requests keep theirs until their
    KV is sent. What is free is handed out once, and the finished loads run."""
    sched = _sched(monkeypatch, pool_entries={STATE_SLOT_CLASS: 6})
    ready = _loads(sched, seq_factory, [10_000, 20_000], land=True, **HYBRID)
    for _ in range(4 - free):
        sched.block_manager.state.pop()  # a finished request's, still sending
    loads = _loads(sched, seq_factory, range(30_000, 90_000, 10_000), **HYBRID)
    assert _step(sched) == [(seq, 64) for seq in ready]
    assert _loading(loads) == loads[:free]


@pytest.mark.parametrize("busy", [True, False])
def test_live_kv_leaves_room_for_state_images(monkeypatch, seq_factory, busy):
    """A load that fits only into the images' room waits while others hold blocks;
    alone it may have the whole pool."""
    sched = _sched(monkeypatch, num_kvcache_blocks=600)
    monkeypatch.setattr(
        sched.block_manager, "state_image_units", lambda count: 100, raising=False
    )
    if busy:
        _loads(sched, seq_factory, [10_000], land=True)
        first = _loads(sched, seq_factory, [20_000])
        _step(sched)
        assert _loading(first) == []  # 266 + 266 + 100 > 600
        _step(sched)
        assert _loading(first) == first
    else:
        whole = _add(sched, seq_factory, 10_000, 2380, hit=2000)
        for _ in range(3):
            _step(sched)
        assert _loading([whole]) == [whole]


def test_the_room_kept_for_images(monkeypatch):
    blocks = _sched(monkeypatch, num_kvcache_blocks=4000).block_manager
    assert blocks.state_image_units(24) == 0  # no images in the pool
    paged = SimpleNamespace(store=SimpleNamespace(units_per_checkpoint=5))
    monkeypatch.setattr(blocks, "paged_state_checkpoints", paged)
    assert blocks.state_image_units(24) == 120
    paged.store.units_per_checkpoint = 200
    assert blocks.state_image_units(24) == blocks.kv.num_usable_blocks // 16


def test_the_end_of_a_prompt_does_not_run_alone(monkeypatch, seq_factory):
    """The last tokens of a prompt in progress go first, then a finished load with
    more left, although loads that find no state slot wait before it."""
    sched = _sched(monkeypatch, "1000", pool_entries={STATE_SLOT_CLASS: 2})
    a = _add(sched, seq_factory, 200_000, 300, age=60.0, **HYBRID)
    assert _step(sched) == [(a, 256)]
    ready = _loads(sched, seq_factory, [10_000], **HYBRID)
    sched.prefill_order.resume = lambda *args: args[3:5]  # `a` waits meanwhile
    for _ in range(3):
        _step(sched)
    del sched.prefill_order.resume
    assert _loading(ready) == ready
    _land(sched, ready[0])
    _loads(sched, seq_factory, [20_000, 30_000], **HYBRID)
    assert _step(sched) == [(a, 44), (ready[0], 64)]


def test_the_oldest_request_gets_the_next_state_slot(monkeypatch, seq_factory):
    """Loads keep coming for more slots than there are. A cold request that has
    waited longer than they have gets the next one."""
    sched = _sched(monkeypatch, "1000", pool_entries={STATE_SLOT_CLASS: 2})
    loads = _loads(sched, seq_factory, range(10_000, 90_000, 10_000), **HYBRID)
    _step(sched)
    assert len(_loading(loads)) == 2
    cold = _add(sched, seq_factory, 900_000, 64, age=30.0, **HYBRID)
    ran = []
    for i in range(6):
        loads += _loads(sched, seq_factory, [100_000 + 10_000 * i], **HYBRID)
        for seq in _loading(loads):
            _land(sched, seq)
        ran.append([seq for seq, _tokens in _step(sched)])
    when = [cold in step for step in ran].index(True)
    assert when <= 1, ran


@pytest.mark.parametrize(
    "seats, blocks",
    [(32, 4000), (4, 4000), (3, 1200), (6, 900), (2, 700), (4, 600)],
)
@pytest.mark.parametrize("credit", ["0", "50"])
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("remainders", ["0", "1"])
def test_every_request_is_computed_once(
    monkeypatch, seq_factory, credit, seed, seats, blocks, remainders
):
    """Random arrivals, tier hits, late answers and loads: nothing is lost and
    nothing is computed twice, and nothing stands still."""
    monkeypatch.setenv("ATOM_PREFILL_ORDER_REMAINDERS", remainders)
    rnd = random.Random(seed)
    sched = _sched(monkeypatch, credit, max_num_seqs=seats, num_kvcache_blocks=blocks)
    tier, todo, got, loading, at = sched.kv_connector, {}, {}, [], {}
    for tick in range(4000):
        if len(todo) < 60 and rnd.random() < 0.3:
            length = rnd.choice([5, 90, 200, 600, 2000])
            hit = 4 * rnd.randrange(0, length // 4) if rnd.random() < 0.6 else 0
            seq = _add(
                sched, seq_factory, 100_000 + 10_000 * len(todo), length, hit=hit
            )
            todo[seq.id] = (seq, length - hit)
            if rnd.random() < 0.3:
                tier.silent.add(seq.id)
                at[seq.id] = tick + rnd.randrange(1, 9)
        for i in [i for i, t in at.items() if t <= tick]:
            tier.silent.discard(i)
            del at[i]
        for seq, _ in todo.values():
            if (
                seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
                and seq not in loading
            ):
                loading.append(seq)
        for seq in loading[:]:
            if rnd.random() < 0.3:
                loading.remove(seq)
                _land(sched, seq)
        names = [s.id for s in sched.waiting]
        assert len(names) == len(set(names))
        for seq, tokens in _step(sched):
            got[seq.id] = got.get(seq.id, 0) + tokens
        if len(todo) == 60 and not sched.waiting and not sched.running:
            break
    assert len(todo) == 60 and not sched.waiting and not sched.running
    assert got == {i: left for i, (_, left) in todo.items()}


AHEAD = "ATOM_PREFILL_LOAD_AHEAD_TOKENS"


def _pass_time(monkeypatch, seconds):
    now = time.time() + seconds
    monkeypatch.setattr(time, "time", lambda: now)


def test_a_load_waits_until_its_turn_is_near(monkeypatch, seq_factory):
    """600 tokens in front of it and loads start 300 ahead: nothing is taken for `b`
    until enough of `a` is done, and it goes as soon as it has landed."""
    monkeypatch.setenv(AHEAD, "300")
    sched = _sched(monkeypatch)
    a = _add(sched, seq_factory, 1000, 1112, age=900.0)
    sched.prefill_order.credit = 1.0  # `a` stays in front
    assert _step(sched) == [(a, 256)]
    b = _add(sched, seq_factory, 20_000, 1064, hit=1000)
    for _ in range(2):
        assert _step(sched) == [(a, 256)]
        assert b.status == SequenceStatus.WAITING and not b.block_table
        assert b.tier_asked
    assert _step(sched) == [(a, 256)]  # 344 of `a` were left before it, 88 after it
    assert b.status == SequenceStatus.WAITING
    assert _step(sched) == [(a, 88)]
    assert b.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    _land(sched, b)
    assert _step(sched) == [(b, 64)]


def test_far_loads_leave_their_seats_to_others(monkeypatch, seq_factory):
    monkeypatch.setenv(AHEAD, "100")
    sched = _sched(monkeypatch, max_num_seqs=8)
    loads = _loads(sched, seq_factory, [10_000 * i for i in range(1, 7)])
    _step(sched)
    # 64 tokens are left of each: the third has 128 in front of it.
    assert _loading(loads) == loads[:2]


def test_a_request_without_room_holds_no_load_back(monkeypatch, seq_factory):
    """The first in line finds no blocks, and its tokens are more than the distance
    loads start at: those behind it load all the same."""
    monkeypatch.setenv(AHEAD, "300")
    sched = _sched(monkeypatch, num_kvcache_blocks=700)
    held = _loads(sched, seq_factory, [10_000], land=False, asked=False)
    _step(sched)
    assert _loading(held) == held
    big = _add(sched, seq_factory, 20_000, 2400, age=900.0)
    sched.prefill_order.credit = 10.0
    late = _loads(sched, seq_factory, [40_000], asked=False)
    _step(sched)
    assert big.status == SequenceStatus.WAITING and not big.block_table
    assert _loading(late) == late


@pytest.mark.parametrize("cold", [False, True])
def test_an_old_answer_is_asked_for_again(monkeypatch, seq_factory, cold):
    """The turn before was still being stored when `b` came."""
    monkeypatch.setenv(AHEAD, "4000")
    monkeypatch.setenv("ATOM_PREFILL_LOOKUP_STALE_S", "2")
    sched = _sched(monkeypatch, max_num_seqs=2)
    monkeypatch.setattr(sched.prefill_order, "WORTH", 64)
    a = _add(sched, seq_factory, 1000, 1024, age=5.0)
    sched.prefill_order.credit = 1000.0
    assert _step(sched) == [(a, 256)]
    tier = sched.kv_connector
    b = _add(sched, seq_factory, 20_000, 2048, hit=0 if cold else 400)
    b.arrive_time = a.arrive_time + 0.001
    # No seat for it: the second one is the last, and `a` runs in the first.
    monkeypatch.setattr(sched, "max_num_seqs", 1)
    assert _step(sched) == [(a, 256)]
    assert b.tier_asked and tier.asked_again == []
    tier.hits[b.id] = 2000
    assert _step(sched) == [(a, 256)]  # still fresh
    assert tier.asked_again == []
    _pass_time(monkeypatch, 3.0)
    monkeypatch.setattr(sched, "max_num_seqs", 2)
    tier.silent.add(b.id)
    assert _step(sched) == [(a, 256)]
    assert tier.asked_again == [b] and not b.tier_asked
    assert b.status == SequenceStatus.WAITING and not b.block_table
    tier.silent.clear()
    _step(sched)
    assert b.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    _land(sched, b)
    assert _step(sched) == [(b, 48)]
    assert tier.asked_again == [b]


def test_without_a_connector_nobody_is_asked_again(monkeypatch, seq_factory):
    """A long prompt near its turn, on a server that has no tier to ask."""
    monkeypatch.setenv(AHEAD, "4000")
    sched = _sched(monkeypatch)
    sched.kv_connector = None
    a = _add(sched, seq_factory, 1000, 2048)
    assert _step(sched) == [(a, 256)]


def test_what_a_new_answer_cannot_save_is_not_asked_for(monkeypatch, seq_factory):
    monkeypatch.setenv(AHEAD, "4000")
    sched = _sched(monkeypatch)
    b = _add(sched, seq_factory, 20_000, 1064, hit=1000)  # 64 left, under WORTH
    sched._query_connector_prefill_match(b, skip=False)
    _step(sched)
    assert sched.kv_connector.asked_again == []
    assert b.status == SequenceStatus.WAITING_FOR_REMOTE_KVS


def test_off_a_load_starts_at_once_and_nothing_is_asked_again(monkeypatch, seq_factory):
    monkeypatch.delenv(AHEAD, raising=False)
    sched = _sched(monkeypatch)
    a = _add(sched, seq_factory, 1000, 3000, age=900.0)
    sched.prefill_order.credit = 1.0
    assert _step(sched) == [(a, 256)]
    b = _add(sched, seq_factory, 20_000, 3000, hit=1000)
    assert _step(sched) == [(a, 256)]
    assert b.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert sched.kv_connector.asked_again == []


@pytest.mark.parametrize("ahead", ["1", "200", "1000"])
def test_every_request_runs_whatever_the_distance(monkeypatch, seq_factory, ahead):
    """Random loads and cold prompts, answers that grow old and longer: everything is
    computed once and nobody stays behind."""
    monkeypatch.setenv(AHEAD, ahead)
    monkeypatch.setenv("ATOM_PREFILL_LOOKUP_STALE_S", "0.5")
    rng = random.Random(int(ahead))
    sched = _sched(monkeypatch, credit="100", max_num_seqs=6, num_kvcache_blocks=1500)
    monkeypatch.setattr(sched.prefill_order, "WORTH", 8)
    clock = [time.time()]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    tier, todo, computed, loading = sched.kv_connector, {}, {}, {}
    for step in range(900):
        clock[0] += 0.1
        if step < 300 and rng.random() < 0.5:
            length = rng.choice([64, 200, 900, 2000])
            hit = rng.choice([0, 0, length // 2]) // 4 * 4
            seq = _add(sched, seq_factory, 5000 * (step + 1), length, hit=hit)
            seq.arrive_time = clock[0]
            todo[seq.id] = seq
        for seq in list(todo.values()):
            if (
                seq.status == SequenceStatus.WAITING
                and not seq.block_table
                and rng.random() < 0.05
            ):
                tier.hits[seq.id] = max(tier.hits.get(seq.id, 0), len(seq) // 8 * 4)
        for seq, tokens in _step(sched):
            computed[seq.id] = computed.get(seq.id, 0) + tokens
            if not seq.is_partial_prefill:
                loaded = getattr(seq, "offload_loaded_tokens", 0) or 0
                assert computed[seq.id] == len(seq) - loaded
                del todo[seq.id]
        for seq in todo.values():
            if seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS:
                due = loading.setdefault(seq.id, step + rng.randrange(1, 4))
                if step == due:
                    _land(sched, seq)
        if step > 300 and not todo:
            break
    assert not todo
    assert tier.asked_again


MAX_WAIT = "ATOM_PREFILL_SHORTEST_FIRST_MAX_WAIT_S"


def test_max_wait_off_by_default(monkeypatch):
    monkeypatch.delenv(MAX_WAIT, raising=False)
    assert _sched(monkeypatch, "1000").prefill_order.max_wait is None
    monkeypatch.setenv(MAX_WAIT, "600")
    assert _sched(monkeypatch, "1000").prefill_order.max_wait == 600


@pytest.mark.parametrize("value", ["0", "-5", "nan", "soon"])
def test_max_wait_is_a_positive_number(monkeypatch, value):
    monkeypatch.setenv(MAX_WAIT, value)
    with pytest.raises(ValueError, match=MAX_WAIT):
        _sched(monkeypatch, "1000")


def test_max_wait_needs_the_credit(monkeypatch):
    monkeypatch.setenv(MAX_WAIT, "600")
    with pytest.raises(ValueError, match=MAX_WAIT):
        _sched(monkeypatch, None)


@pytest.mark.parametrize("bound, first", [(None, 1), ("20", 1), ("5", 0)])
def test_past_the_bound_a_long_prompt_goes_first(
    monkeypatch, seq_factory, bound, first
):
    """No aging (credit 0): the short request goes first, unless the long prompt has
    waited past the bound (10 s against 5)."""
    if bound is None:
        monkeypatch.delenv(MAX_WAIT, raising=False)
    else:
        monkeypatch.setenv(MAX_WAIT, bound)
    sched = _sched(monkeypatch, "0")
    seqs = [
        _add(sched, seq_factory, 1000, 960, age=10.0),
        _add(sched, seq_factory, 20_000, 320),
    ]
    _step(sched)  # asked; whoever was first took this step
    assert _step(sched)[0][0] is seqs[first]


def test_past_the_bound_the_oldest_goes_first(monkeypatch, seq_factory):
    """Both prompts past the bound go by arrival, the longer older one first, and
    both before the short one under it."""
    monkeypatch.setenv(MAX_WAIT, "5")
    sched = _sched(monkeypatch, "0")
    older = _add(sched, seq_factory, 1000, 960, age=30.0)
    younger = _add(sched, seq_factory, 20_000, 640, age=10.0)
    fresh = _add(sched, seq_factory, 40_000, 64)
    seen = []
    for _ in range(20):
        for seq, _tokens in _step(sched):
            if seq not in seen:
                seen.append(seq)
    assert seen == [older, younger, fresh]


def test_under_the_bound_the_credit_still_ages(monkeypatch, seq_factory):
    """`test_the_wait_counts` with a bound none of them reaches: unchanged."""
    monkeypatch.setenv(MAX_WAIT, "3600")
    for credit, first in (("1000", 0), ("0", 1)):
        sched = _sched(monkeypatch, credit)
        seqs = [
            _add(sched, seq_factory, 1000, 960, age=1.0),
            _add(sched, seq_factory, 20_000, 320),
        ]
        _step(sched)
        assert _step(sched)[0][0] is seqs[first]


def _starving_stream(monkeypatch, seq_factory, bound):
    """A long prompt, then a short request of a whole step every step: with no
    aging the long prompt gets nothing until the bound. Returns the clock's seconds
    from its arrival to its first tokens (None if it got none)."""
    if bound is None:
        monkeypatch.delenv(MAX_WAIT, raising=False)
    else:
        monkeypatch.setenv(MAX_WAIT, bound)
    sched = _sched(monkeypatch, "0")
    clock = [time.time()]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    long = _add(sched, seq_factory, 1000, 2000)
    long.arrive_time = clock[0]
    for step in range(60):
        clock[0] += 0.1
        short = _add(sched, seq_factory, 100_000 + 1000 * step, 256)
        short.arrive_time = clock[0]
        if any(seq is long for seq, _tokens in _step(sched)):
            return clock[0] - long.arrive_time
    return None


def test_the_bound_ends_a_starvation(monkeypatch, seq_factory):
    assert _starving_stream(monkeypatch, seq_factory, None) is None
    waited = _starving_stream(monkeypatch, seq_factory, "2")
    assert waited is not None and 2.0 < waited <= 2.0 + 0.1 + 1e-6


def _trace(monkeypatch, seq_factory, credit, bound, seed):
    """Random arrivals, sizes, tier hits and loads on a fake clock: every step's
    batch as (index of the request, tokens)."""
    if bound is None:
        monkeypatch.delenv(MAX_WAIT, raising=False)
    else:
        monkeypatch.setenv(MAX_WAIT, bound)
    rng = random.Random(seed)
    sched = _sched(monkeypatch, credit, max_num_seqs=6, num_kvcache_blocks=1500)
    clock = [time.time()]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    index, trace, todo, loading = {}, [], {}, {}
    for step in range(600):
        clock[0] += 0.1
        if step < 200 and rng.random() < 0.5:
            length = rng.choice([64, 200, 900, 2000])
            hit = rng.choice([0, 0, length // 2]) // 4 * 4
            seq = _add(sched, seq_factory, 5000 * (step + 1), length, hit=hit)
            seq.arrive_time = clock[0]
            index[seq.id] = len(index)
            todo[seq.id] = seq
        batch = _step(sched)
        trace.append([(index[seq.id], tokens) for seq, tokens in batch])
        for seq, _tokens in batch:
            if not seq.is_partial_prefill:
                todo.pop(seq.id, None)
        for seq in todo.values():
            if seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS:
                due = loading.setdefault(seq.id, step + rng.randrange(1, 4))
                if step == due:
                    _land(sched, seq)
        if step > 200 and not todo:
            break
    assert not todo
    return trace


@pytest.mark.parametrize("credit", ["0", "100", "1000"])
@pytest.mark.parametrize("seed", range(3))
def test_a_bound_nobody_reaches_changes_nothing(monkeypatch, seq_factory, credit, seed):
    """Unset, or set above every wait: the same batches, step for step."""
    unset = _trace(monkeypatch, seq_factory, credit, None, seed)
    assert _trace(monkeypatch, seq_factory, credit, "100000", seed) == unset


@pytest.mark.parametrize("seed", range(3))
def test_with_a_bound_every_request_is_computed(monkeypatch, seq_factory, seed):
    """A bound most requests pass: the random stream still finishes, once each."""
    _trace(monkeypatch, seq_factory, "0", "0.5", seed)


SHARE = "ATOM_PREFILL_AGED_SHARE_TOKENS"


def _aged_sched(monkeypatch, share, **overrides):
    """No aging (credit 0), a bound of 5 s, and `share` (None: unset)."""
    monkeypatch.setenv(MAX_WAIT, "5")
    if share is None:
        monkeypatch.delenv(SHARE, raising=False)
    else:
        monkeypatch.setenv(SHARE, share)
    return _sched(monkeypatch, "0", **overrides)


def test_share_off_by_default_and_needs_the_bound(monkeypatch):
    assert _aged_sched(monkeypatch, None).prefill_order.share == 0
    assert _aged_sched(monkeypatch, "64").prefill_order.share == 64
    monkeypatch.delenv(MAX_WAIT)
    with pytest.raises(ValueError, match=SHARE):
        _sched(monkeypatch, "0")


def test_share_on_a_server_without_a_prefill_order(monkeypatch):
    """A P/D decode gets the prefill side's env too: no order, nothing to
    share, and no refusal for the bound it does not have."""
    monkeypatch.delenv(MAX_WAIT, raising=False)
    monkeypatch.setenv(SHARE, "8192")
    assert _sched(monkeypatch, None).prefill_order is ARRIVAL_ORDER


@pytest.mark.parametrize("seed", range(3))
def test_share_zero_changes_nothing(monkeypatch, seq_factory, seed):
    """A bound most requests pass, with the share unset or 0: the same batches,
    step for step."""
    monkeypatch.delenv(SHARE, raising=False)
    unset = _trace(monkeypatch, seq_factory, "0", "0.5", seed)
    monkeypatch.setenv(SHARE, "0")
    assert _trace(monkeypatch, seq_factory, "0", "0.5", seed) == unset


@pytest.mark.parametrize("share, first", [(None, 256), ("64", 64)])
def test_an_aged_prompt_takes_its_share_while_others_wait(
    monkeypatch, seq_factory, share, first
):
    sched = _aged_sched(monkeypatch, share)
    a = _add(sched, seq_factory, 1000, 2000, age=10.0)
    assert _step(sched) == [(a, 256)]
    b = _add(sched, seq_factory, 20_000, 200)
    c = _add(sched, seq_factory, 30_000, 200)
    taken = _step(sched)
    assert taken[0] == (a, first)
    if share:
        # The rest of the step goes to the others, the first to come first.
        assert taken[1:] == [(b, 192)]
        assert c.status == SequenceStatus.WAITING


def test_what_the_others_leave_goes_back_to_it(monkeypatch, seq_factory):
    sched = _aged_sched(monkeypatch, "64")
    a = _add(sched, seq_factory, 1000, 2000, age=10.0)
    _step(sched)
    b = _add(sched, seq_factory, 20_000, 64)
    assert _step(sched) == [(a, 192), (b, 64)]


def test_aged_prompts_share_one_share(monkeypatch, seq_factory):
    """Two requests past the bound share 64 tokens, the oldest first, and the gate
    counts them as 64 together: a load starting 100 tokens ahead starts behind them
    (64 each would be 128)."""
    monkeypatch.setenv(AHEAD, "100")
    sched = _aged_sched(monkeypatch, "64", max_num_batched_tokens=512)
    old = _add(sched, seq_factory, 1000, 1000, age=20.0)
    young = _add(sched, seq_factory, 5000, 1000, age=10.0)
    # Nobody else is ready: the oldest takes the step.
    assert _step(sched) == [(old, 512)]
    short = _add(sched, seq_factory, 9000, 448)
    # `old` uses the whole share: nothing of it is left to `young`.
    assert _step(sched) == [(old, 64), (short, 448)]
    b = _add(sched, seq_factory, 20_000, 1064, hit=1000)
    shorts = [_add(sched, seq_factory, 30_000 + 1000 * i, 256) for i in range(2)]
    assert _step(sched) == [(old, 64), (shorts[0], 256), (shorts[1], 192)]
    assert young.status == SequenceStatus.WAITING
    assert b.status == SequenceStatus.WAITING_FOR_REMOTE_KVS


@pytest.mark.parametrize("share, first", [(None, 256), ("64", 64)])
def test_its_first_chunk_is_capped_too(monkeypatch, seq_factory, share, first):
    """Still waiting past the bound, beside a short request: Phase 2 admits it with
    the share, the short one takes the rest."""
    sched = _aged_sched(monkeypatch, share)
    a = _add(sched, seq_factory, 1000, 2000, age=10.0)
    b = _add(sched, seq_factory, 20_000, 192)
    taken = _step(sched)
    assert taken[0] == (a, first)
    if share:
        assert taken[1:] == [(b, 192)]
    # Alone it is admitted with the whole step.
    sched = _aged_sched(monkeypatch, share)
    a = _add(sched, seq_factory, 1000, 2000, age=10.0)
    assert _step(sched) == [(a, 256)]


def test_alone_an_aged_prompt_takes_the_whole_step(monkeypatch, seq_factory):
    sched = _aged_sched(monkeypatch, "64")
    a = _add(sched, seq_factory, 1000, 2000, age=10.0)
    for _ in range(3):
        assert _step(sched) == [(a, 256)]


@pytest.mark.parametrize("share, started", [(None, False), ("64", True)])
def test_the_gate_counts_the_share(monkeypatch, seq_factory, share, started):
    """Loads start 300 tokens ahead: behind the aged prompt's 1,744 tokens left
    nothing loads, behind its share of 64 the load starts at once."""
    monkeypatch.setenv(AHEAD, "300")
    sched = _aged_sched(monkeypatch, share)
    a = _add(sched, seq_factory, 1000, 2000, age=10.0)
    assert _step(sched) == [(a, 256)]
    b = _add(sched, seq_factory, 20_000, 1064, hit=1000)
    assert _step(sched) == [(a, 256)]  # a load to start is not ready to compute
    assert (b.status == SequenceStatus.WAITING_FOR_REMOTE_KVS) is started
    # Between two steps of a pipeline, by the same count.
    sched = _aged_sched(monkeypatch, share)
    a = _add(sched, seq_factory, 1000, 2000, age=10.0)
    _step(sched)
    b = _add(sched, seq_factory, 20_000, 1064, hit=1000)
    sched._query_connector_prefill_match(b, skip=False)
    assert (sched.prefill_order.loads_due(sched) == [b]) is started


def _load_starts(monkeypatch, seq_factory, share, with_aged):
    """Eight requests of which six need a tier load (75 %), beside an aged prompt
    of 2,000 tokens in progress or none: the step each load started in."""
    monkeypatch.setenv(AHEAD, "1000")
    sched = _aged_sched(monkeypatch, share)
    if with_aged:
        a = _add(sched, seq_factory, 1000, 2000, age=10.0)
        assert _step(sched) == [(a, 256)]
    seqs = [
        (
            _add(sched, seq_factory, 10_000 * (i + 1), 1064, hit=1000 if i % 4 else 0)
            if i % 4
            else _add(sched, seq_factory, 10_000 * (i + 1), 300)
        )
        for i in range(8)
    ]
    started = {}
    for step in range(6):
        _step(sched)
        for i, seq in enumerate(seqs):
            if seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS:
                started.setdefault(i, step)
                _land(sched, seq)
    return started


def test_loads_start_beside_a_capped_prompt_as_without_it(monkeypatch, seq_factory):
    """The load-ahead gate counts a capped aged prompt as its share: the loads of
    the others start in the same steps as with no aged prompt at all; counted
    whole, they wait behind it."""
    alone = _load_starts(monkeypatch, seq_factory, "64", with_aged=False)
    assert sorted(alone) == [1, 2, 3, 5, 6, 7]
    assert _load_starts(monkeypatch, seq_factory, "64", with_aged=True) == alone
    assert _load_starts(monkeypatch, seq_factory, None, with_aged=True) != alone


def test_an_aged_prompt_moves_on_every_step(monkeypatch, seq_factory):
    """A short request of a whole step arrives every step: the aged prompt takes
    its share of each and is done in 1,744 / 64 = 28 steps after its first."""
    sched = _aged_sched(monkeypatch, "64")
    a = _add(sched, seq_factory, 1000, 2000, age=10.0)
    assert _step(sched) == [(a, 256)]
    for step in range(28):
        _add(sched, seq_factory, 100_000 + 1000 * step, 256)
        taken = _step(sched)
        assert taken[0] == (a, 64 if step < 27 else 1744 - 27 * 64)
        assert len(taken) > 1  # the short requests get the rest
    assert not a.is_partial_prefill


def _stall(monkeypatch, seq_factory, share):
    """A 500K prompt at 1/64 scale (8,000 tokens, 31 steps of 256) past the bound,
    and a stream of short prompts: the longest run of steps in which no short prompt
    got tokens, and the steps the long prompt took after its first."""
    sched = _aged_sched(monkeypatch, share, max_model_len=16384)
    clock = [time.time()]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    rng = random.Random(0)
    big = _add(sched, seq_factory, 1_000_000, 8000)
    big.arrive_time = clock[0] - 10.0
    gap = longest = steps = 0
    done = False
    for step in range(400):
        clock[0] += 0.1
        if step < 300:
            short = _add(
                sched, seq_factory, 5000 * (step + 1), rng.choice([64, 128, 192])
            )
            short.arrive_time = clock[0]
        taken = _step(sched)
        if not taken:
            break
        gap = 0 if any(seq is not big for seq, _ in taken) else gap + 1
        longest = max(longest, gap)
        if not done:
            steps += 1
            done = any(seq is big for seq, _ in taken) and not big.is_partial_prefill
    assert done
    return longest, steps


def test_a_capped_prompt_no_longer_stalls_the_short_ones(monkeypatch, seq_factory):
    stalled, _ = _stall(monkeypatch, seq_factory, None)
    assert stalled >= 30  # the whole prompt, step after step
    longest, steps = _stall(monkeypatch, seq_factory, "64")
    assert longest == 0
    # It still moves on every step: done within 8,000 / 64 steps.
    assert steps <= 8000 // 64 + 1


REMAINDERS = "ATOM_PREFILL_ORDER_REMAINDERS"


def _tail_and_long(monkeypatch, seq_factory, on, short=100, **overrides):
    """A prompt with a last piece of 44 tokens left, a long one in progress behind
    it, and a short request that has come meanwhile."""
    monkeypatch.setenv(REMAINDERS, "1" if on else "0")
    sched = _sched(monkeypatch, **overrides)
    long = _add(sched, seq_factory, 5000, 2000)
    assert _step(sched) == [(long, 256)]
    tail = _add(sched, seq_factory, 1000, 300)
    assert _step(sched) == [(tail, 256)]
    b = _add(sched, seq_factory, 20_000, short)
    return sched, tail, long, b


def test_remainders_off_by_default(monkeypatch):
    assert _sched(monkeypatch).prefill_order.remainders is False
    monkeypatch.setenv(REMAINDERS, "1")
    assert _sched(monkeypatch).prefill_order.remainders is True


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("bound, share", [(None, None), ("0.5", "64")])
def test_remainders_off_changes_nothing(monkeypatch, seq_factory, seed, bound, share):
    """Unset or 0: the same batches, step for step, with and without aged shares."""
    if share:
        monkeypatch.setenv(SHARE, share)
    monkeypatch.delenv(REMAINDERS, raising=False)
    unset = _trace(monkeypatch, seq_factory, "100", bound, seed)
    monkeypatch.setenv(REMAINDERS, "0")
    assert _trace(monkeypatch, seq_factory, "100", bound, seed) == unset


@pytest.mark.parametrize("seed", range(3))
def test_remainders_on_every_request_is_computed(monkeypatch, seq_factory, seed):
    monkeypatch.setenv(REMAINDERS, "1")
    _trace(monkeypatch, seq_factory, "100", "0.5", seed)


def test_a_short_request_goes_before_the_remainder_behind_a_last_piece(
    monkeypatch, seq_factory
):
    sched, tail, long, b = _tail_and_long(monkeypatch, seq_factory, on=False)
    # Off: the last piece sets the bar, and the long remainder takes the rest.
    assert _step(sched) == [(tail, 44), (long, 192)]
    assert b.status == SequenceStatus.WAITING
    sched, tail, long, b = _tail_and_long(monkeypatch, seq_factory, on=True)
    assert _step(sched) == [(tail, 44), (b, 100), (long, 64)]


def test_the_last_piece_still_goes_first(monkeypatch, seq_factory):
    """A waiting request of a better key than the last piece still comes after it."""
    sched, tail, long, b = _tail_and_long(monkeypatch, seq_factory, on=True, short=20)
    assert _step(sched) == [(tail, 44), (b, 20), (long, 192)]


def test_an_aged_prompt_keeps_its_share_beside_remainders(monkeypatch, seq_factory):
    monkeypatch.setenv(REMAINDERS, "1")
    sched = _aged_sched(monkeypatch, "64")
    a = _add(sched, seq_factory, 1000, 2000, age=10.0)
    assert _step(sched) == [(a, 256)]
    tail = _add(sched, seq_factory, 5000, 232)
    assert _step(sched) == [(a, 64), (tail, 192)]
    long = _add(sched, seq_factory, 9000, 1000)
    b = _add(sched, seq_factory, 20_000, 100)
    # The last piece first, then the share, then the others by their keys.
    assert _step(sched) == [(tail, 40), (a, 64), (b, 100)]
    assert _step(sched) == [(a, 64), (long, 192)]


def _passed_over(
    monkeypatch, seq_factory, on, seed, *, mix, load, size=1024, steps=6000
):
    """yuhua-k31's count of the order fault on run 8's prefill log (16.7 % of the
    passes there), at 16,384 / `size` scale: the share of passes that give a prompt
    in progress more than a quarter of the pass (4,096) while a request with a key
    500 tokens better, ready since before the pass before, has not begun. Credit
    250 tokens a second, a pass every 0.278 s, prompts of `mix` x 64 tokens and a
    last piece, arriving at `load` of what the passes hold."""
    monkeypatch.setenv(REMAINDERS, "1" if on else "0")
    scale = size / 16384
    credit = 250 * scale
    rng = random.Random(seed)
    sched = _sched(
        monkeypatch,
        str(credit),
        max_num_seqs=8,
        max_model_len=65536,
        max_num_batched_tokens=size,
        num_kvcache_blocks=40000,
    )
    clock = [time.time()]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    finalize = sched._finalize_prefill_chunk

    def last_piece_apart(seq, start, chunk):
        # As on run 8: the last rung of the grid ends a pass, the last piece (98 % of
        # the prompts have one) goes in the pass after.
        chunk = finalize(seq, start, chunk)
        piece = seq.num_tokens % 64
        if start + chunk == seq.num_tokens and chunk > piece > 0:
            chunk -= piece
        return chunk

    sched._finalize_prefill_chunk = last_piece_apart
    rate = load * size / (64 * sum(mix) / len(mix) + 32)
    seen: list[Sequence] = []
    ready: set[int] = set()
    passes = faults = 0
    for step in range(steps):
        clock[0] += 0.278
        before = ready  # waiting since before the pass before
        ready = {seq.id for seq in sched.waiting}
        while step < steps // 2 and rng.random() < rate / (1 + rate):
            length = 64 * rng.choice(mix) + rng.randrange(1, 64)
            seq = _add(sched, seq_factory, 100_000 * (len(seen) + 1), length)
            seq.arrive_time = clock[0]
            seen.append(seq)
        done = {seq.id: seq.num_cached_tokens for seq in seen}
        batch = _step(sched)
        if not batch:
            continue
        passes += 1
        now = clock[0]
        keys = [
            seq.num_prompt_tokens - done[seq.id] - credit * (now - seq.arrive_time)
            for seq, tokens in batch
            if done[seq.id] > 0 and tokens > size // 4
        ]
        faults += bool(keys) and any(
            seq.id in before
            and seq.num_prompt_tokens - credit * (now - seq.arrive_time)
            < max(keys) - 500 * scale
            for seq in sched.waiting
        )
    assert not sched.waiting and not sched.running
    return faults / passes


@pytest.mark.parametrize("seed", range(3))
def test_remainders_end_most_passes_over(monkeypatch, seq_factory, seed):
    """At 95 % load: 3.0-4.5 % of the passes off (run 8: 16.7 %, with nine passes
    in flight and tier loads), under 0.1 % on."""
    kwargs = dict(mix=(4, 8, 16, 32, 32, 128), load=0.95, steps=6000)
    off = _passed_over(monkeypatch, seq_factory, False, seed, **kwargs)
    on = _passed_over(monkeypatch, seq_factory, True, seed, **kwargs)
    assert off > 0.02
    assert on < 0.005
