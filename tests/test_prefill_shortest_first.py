# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Least prefill left first on a server with a tier
(ATOM_PREFILL_SHORTEST_FIRST_CREDIT, `prefill_order.ShortestFirstOrder`).

The schedulers below take 256 tokens a step from requests that a connector double
answers for: how much of each prompt its tier holds, and when the load is done."""

import random
import threading
import time
from types import SimpleNamespace

import pytest
from conftest import MockConfig
from test_mooncake_store_async_lookup import _store_scheduler, wait_until

from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
from atom.kv_transfer.offload._offload_common import OffloadSchedulerMixin
from atom.model_engine.kv_block import STATE_SLOT_CLASS
from atom.model_engine.prefill_order import (
    ARRIVAL_ORDER,
    ShortestFirstOrder,
    _Room,
)
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import SequenceStatus
from atom.model_engine.state_runtime import REPLAY, StateTransfer

SWITCH = "ATOM_PREFILL_SHORTEST_FIRST_CREDIT"


class _Tier(OffloadSchedulerMixin, KVConnectorSchedulerBase):
    """`hits`: prompt tokens the tier holds, by request id. `silent`: requests
    whose lookup is out; admission waits for it while `in_window`. `taken`: those
    whose answer has been read."""

    is_producer = False
    is_offload = True
    chunk_size = 4
    supports_early_load = False
    lowers_hbm_hit_to_chunk = False

    def __init__(self):
        self.hits = {}
        self.silent = set()
        self.taken = set()
        self.in_window = True
        self.windows = set()
        self.asked_again = []
        self.offered = []

    def held_tier_hit(self, seq):
        return 0

    def prefetch_lookups(self, seqs):
        list(seqs)

    def offer_lookups(self, seqs):
        self.offered += seqs

    def ask_tier_again(self, seq):
        self.asked_again.append(seq)
        self.taken.discard(seq.id)
        return True

    def lookup_pending(self, seq):
        if seq.id in self.silent:
            self.windows.add(seq.id)
        return self.lookup_would_defer(seq)

    def lookup_would_defer(self, seq):
        return seq.id in self.silent - self.taken and self.in_window

    def lookup_ready(self, seq):
        return seq.id not in self.silent | self.taken

    def _hit(self, seq):
        return 0 if seq.id in self.silent else self.hits.get(seq.id, 0)

    def get_num_new_matched_tokens(self, seq):
        if seq.id not in self.silent:
            self.taken.add(seq.id)
        hit = self._hit(seq)
        return hit, hit > 0

    def should_park_partial_prefill_for_load(self, seq):
        return False

    def update_state_after_alloc(self, seq):
        self.taken.discard(seq.id)  # a preempted request asks again
        seq.offload_loaded_tokens = self.hits.get(seq.id, 0)  # the planned boundary

    def should_park_for_load_after_alloc(self, seq):
        return self._hit(seq) > seq.num_cached_tokens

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
        "kv_transfer_config": {"kv_connector": "mooncake_store"},
        **overrides,
    }
    monkeypatch.setattr(
        "atom.utils.forward_context.get_kvconnector", lambda *_: _Tier()
    )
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


def _left(sched, seq):
    """What `seq` has to compute, and whether it loads first."""
    left, _, loads = sched.prefill_order._left(sched, seq)
    return left, loads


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


@pytest.mark.parametrize(
    "prompt, waiting, want",
    [
        (456, [100], [(0, 100), (None, 128)]),  # both do not fit: the shorter first
        (320, [32, 128], [(None, 64), (0, 32), (1, 128)]),  # all of them fit
        (1600, [60, 3000], [(0, 60), (None, 192)]),  # not the longer one's turn
    ],
)
def test_who_gets_the_tokens_of_a_step(monkeypatch, seq_factory, prompt, waiting, want):
    """`prompt`, None below, has had one step."""
    sched = _sched(monkeypatch)
    running = _add(sched, seq_factory, 1000, prompt)
    assert _step(sched) == [(running, 256)]
    seqs = [
        _add(sched, seq_factory, 20_000 * (i + 1), n) for i, n in enumerate(waiting)
    ]
    assert _step(sched) == [(running if i is None else seqs[i], n) for i, n in want]


def test_of_two_prompts_in_progress_the_shorter_goes_first(monkeypatch, seq_factory):
    sched = _sched(monkeypatch)
    a = _add(sched, seq_factory, 1000, 1600)
    _step(sched)
    b = _add(sched, seq_factory, 20_000, 300)
    assert _step(sched) == [(b, 256)]
    assert _step(sched) == [(b, 44), (a, 192)]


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
        assert b in sched.prefill_order._answers and b.status == SequenceStatus.WAITING
    assert _step(sched) == [(b, 256)]
    # Alone it starts at once, asked and admitted in one step.
    sched = _sched(monkeypatch)
    b = _add(sched, seq_factory, 20_000, 2048)
    assert _step(sched) == [(b, 256)]


def test_of_two_finished_loads_the_shorter_runs_first(monkeypatch, seq_factory):
    sched = _sched(monkeypatch)
    long = _add(sched, seq_factory, 1000, 1200, hit=1000)
    short = _add(sched, seq_factory, 20_000, 1064, hit=1000)
    _step(sched)
    for seq in (long, short):
        _land(sched, seq)
    assert _step(sched) == [(short, 64), (long, 192)]


@pytest.mark.parametrize("seats", [1, 32])
def test_a_silent_lookup_holds_nobody(monkeypatch, seq_factory, seats):
    sched = _sched(monkeypatch, max_num_seqs=seats)
    b = _add(sched, seq_factory, 20_000, 640, hit=600)
    sched.kv_connector.silent.add(b.id)
    a = _add(sched, seq_factory, 1000, 640)
    assert _step(sched) == [(a, 256)]
    assert _step(sched) == [(a, 256)]
    assert b.status == SequenceStatus.WAITING and b in sched.waiting
    sched.kv_connector.silent.clear()
    assert _step(sched) == [(a, 128)]
    _step(sched)  # with one seat it loads once that is free
    assert b.status == SequenceStatus.WAITING_FOR_REMOTE_KVS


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
    sched = _sched(monkeypatch, max_num_seqs=3)
    seqs = []
    for i in (1, 2, 3):  # one in flight takes no second seat
        seqs.append(_add(sched, seq_factory, 10_000 * i, 1064, hit=1000))
        _step(sched)
    assert all(s.status == SequenceStatus.WAITING_FOR_REMOTE_KVS for s in seqs)


def test_a_load_without_a_seat_stands_in_front_of_nobody(monkeypatch, seq_factory):
    sched = _sched(monkeypatch, max_num_seqs=2)
    loads = [_add(sched, seq_factory, 10_000 * i, 1064, hit=1000) for i in (1, 2, 3)]
    cold = _add(sched, seq_factory, 50_000, 100)
    assert _step(sched) == [(cold, 100)]
    assert [s.status == SequenceStatus.WAITING for s in loads] == [False, False, True]


def test_a_request_the_pool_can_never_hold_is_refused(monkeypatch, seq_factory):
    """Left without room it would stay out of Phase 2's reach, and wait for ever."""
    sched = _sched(monkeypatch, num_kvcache_blocks=500)
    a = _add(sched, seq_factory, 1000, 1600)
    _step(sched)
    big = _add(sched, seq_factory, 20_000, 3000)
    assert _step(sched) == [(a, 256)]
    assert big in sched._rejected and big not in sched.waiting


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


def test_a_load_that_admission_would_put_off_takes_no_place(monkeypatch, seq_factory):
    """Its state image is not confirmed yet: the last state slot goes to the next one."""
    sched = _sched(monkeypatch, pool_entries={STATE_SLOT_CLASS: 1})
    blocks = sched.block_manager
    (load,) = _loads(sched, seq_factory, [10_000], **HYBRID)
    cold = _add(sched, seq_factory, 20_000, 2000, **HYBRID)
    record = blocks.record_allocation
    monkeypatch.setattr(blocks, "awaits_state_verdict", lambda seq: seq is load)
    monkeypatch.setattr(
        blocks, "record_allocation", lambda s, *a, **k: s is not load and record(s, *a)
    )
    assert _step(sched) == [(cold, 256)]
    assert load.status == SequenceStatus.WAITING


def test_a_hit_whose_state_image_is_gone_is_sized_anew(monkeypatch, seq_factory):
    """The tier lost it between its answer and the request's turn: the prompt is long
    again, and a shorter one goes first."""
    sched = _sched(monkeypatch, pool_entries={STATE_SLOT_CLASS: 2})
    (load,) = _loads(sched, seq_factory, [10_000], **HYBRID)
    assert _left(sched, load) == (64, True)
    monkeypatch.setattr(sched.block_manager, "tier_reach", lambda seq: 0)
    sched.kv_connector.should_park_for_load_after_alloc = lambda seq: False
    short = _add(sched, seq_factory, 20_000, 300)
    assert _step(sched) == [(short, 256)]
    assert _left(sched, load) == (1064, False)


def test_the_room_kept_for_decodes_is_not_given_out(monkeypatch, seq_factory):
    """Each of two loads fits beside it, both do not."""
    sched = _sched(monkeypatch, num_kvcache_blocks=600)
    monkeypatch.setattr(sched.block_manager, "reserved_decode_blocks", 100)
    loads = _loads(sched, seq_factory, [10_000, 20_000])
    other = _add(sched, seq_factory, 30_000, 64)
    assert _step(sched) == [(other, 64)]
    assert _loading(loads) == loads[:1]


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
    paged = SimpleNamespace(enabled=True, store=SimpleNamespace(units_per_checkpoint=5))
    monkeypatch.setattr(blocks, "paged_state_checkpoints", paged)
    assert blocks.state_image_units(24) == 120
    paged.store.units_per_checkpoint = 200
    assert blocks.state_image_units(24) == blocks.kv.num_usable_blocks // 16
    paged.enabled = False
    assert blocks.state_image_units(24) == 0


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
    "seats, blocks", [(32, 4000), (4, 4000), (3, 1200), (6, 900), (2, 700)]
)
@pytest.mark.parametrize("credit", ["0", "50"])
@pytest.mark.parametrize("seed", range(4))
def test_every_request_is_computed_once(
    monkeypatch, seq_factory, credit, seed, seats, blocks
):
    """Random arrivals, tier hits, late answers and loads: nothing is lost and
    nothing is computed twice."""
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


def test_every_request_runs(monkeypatch, seq_factory):
    """Random loads and cold prompts, tier hits that grow while they wait: everything
    is computed once and nobody stays behind."""
    rng = random.Random(1)
    sched = _sched(monkeypatch, credit="100", max_num_seqs=6, num_kvcache_blocks=1500)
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


def test_a_landed_load_is_sized_from_where_its_forward_starts(monkeypatch, seq_factory):
    sched = _sched(monkeypatch)
    seq = _add(sched, seq_factory, 1000, 1040)
    monkeypatch.setattr(sched, "_tier_waiter_resume", lambda _: (1024, 896))
    assert _left(sched, seq) == (144, False)


def test_room_for_images_once_a_second_request_has_its_place(monkeypatch, seq_factory):
    sched = _sched(monkeypatch)
    bm = sched.block_manager
    monkeypatch.setattr(bm, "state_image_units", lambda count: 100)
    monkeypatch.setattr(bm, "admission_need", lambda seq: 300)
    monkeypatch.setattr(bm, "admission_fits", lambda units: units <= 600)
    first, second = (_add(sched, seq_factory, i, 64) for i in (1000, 2000))
    room = _Room(sched)
    assert room.fits(first, load=False)
    room.take(first, load=False)
    assert not room.fits(second, load=False)


def test_a_request_held_at_the_admission_gate_takes_no_seat(monkeypatch, seq_factory):
    sched = _sched(monkeypatch, max_num_seqs=1)
    held = _add(sched, seq_factory, 1000, 64)
    ready = _add(sched, seq_factory, 20_000, 128)
    monkeypatch.setattr(sched, "_held_at_admission_gate", lambda seq: seq is held)
    assert _step(sched) == [(ready, 128)]


def test_the_admission_gate_is_not_asked_past_the_seats(monkeypatch, seq_factory):
    sched = _sched(monkeypatch, max_num_seqs=1)
    first = _add(sched, seq_factory, 1000, 64)
    _add(sched, seq_factory, 20_000, 128)
    asked = []
    monkeypatch.setattr(
        sched, "_held_at_admission_gate", lambda seq: asked.append(seq) or False
    )
    sched.prefill_order._now = time.time()
    sched.prefill_order._order_waiting(sched, [])
    assert asked == [first]


def test_a_replay_that_loads_first_takes_a_place_as_a_load(monkeypatch, seq_factory):
    sched = _sched(monkeypatch)
    seq = _add(sched, seq_factory, 1000, 64)
    seq.replay_kv_load = True
    taken = []
    take = _Room.take
    monkeypatch.setattr(
        _Room, "take", lambda s, q, *, load: taken.append(load) or take(s, q, load=load)
    )
    sched.prefill_order._now = time.time()
    sched.prefill_order._order_waiting(sched, [])
    assert taken == [True] and seq.replay_kv_load


def test_refuses_another_tier_and_muse_spark(monkeypatch):
    mooncake = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
    for connectors in ([mooncake], [mooncake, {"kv_connector": "lmcache_mp"}]):
        config = {"kv_connector": "multi", "connectors": connectors}
        with pytest.raises(ValueError, match="needs the Mooncake Store"):
            _sched(monkeypatch, kv_transfer_config=config)
    both = [mooncake, {"kv_connector": "mooncake_store"}]
    config = {"kv_connector": "multi", "connectors": both}
    sched = _sched(monkeypatch, kv_transfer_config=config)
    assert isinstance(sched.prefill_order, ShortestFirstOrder)
    hf = SimpleNamespace(model_type="muse_spark")
    with pytest.raises(ValueError, match="Muse Spark"):
        _sched(monkeypatch, hf_config=hf)


def test_a_hit_too_small_to_load_is_computed(monkeypatch, seq_factory):
    sched = _sched(monkeypatch)
    sched.config.offload_min_load_tokens = 128
    seq = _add(sched, seq_factory, 1000, 256)
    seq.offload_joint.kv_prefix_tokens = 64
    sched.prefill_order.on_tier_answer(sched, seq)
    assert _left(sched, seq) == (256, False)
    seq.offload_joint.kv_prefix_tokens = 128
    sched.prefill_order.on_tier_answer(sched, seq)
    assert _left(sched, seq) == (128, True)


def test_a_pending_send_counts_as_kv_in_the_pool(monkeypatch, seq_factory):
    sched = _sched(monkeypatch)
    assert not _Room(sched)._others
    sched.deferred_free_blocks[0] = seq_factory([1, 2])
    assert _Room(sched)._others


def test_a_hit_that_computes_does_not_stop_admission_before_a_landed_load(
    monkeypatch, seq_factory
):
    """The one seat is the landed load's: a request the connector would park
    must not stand in front of it."""
    sched = _sched(monkeypatch, max_num_seqs=1)
    sched.config.offload_min_load_tokens = 8
    loaded = _add(sched, seq_factory, 1000, 384, hit=256)
    _step(sched)
    assert loaded.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    _add(sched, seq_factory, 20_000, 32, hit=4)
    _land(sched, loaded)
    assert _step(sched) == [(loaded, 128)]


def test_a_tier_hit_that_hbm_covers_waits_for_its_place(monkeypatch, seq_factory):
    """The connector reports a load before anybody has looked at HBM."""
    sched = _sched(monkeypatch, enable_prefix_caching=True)
    bm = sched.block_manager
    before = seq_factory(list(range(20_000, 20_256)))
    bm.can_allocate(before)
    bm.allocate(before)
    bm.hash_blocks(before, 256)
    bm.deallocate(before)
    a = _add(sched, seq_factory, 1000, 640)
    assert _step(sched) == [(a, 256)]
    b = _add(sched, seq_factory, 20_000, 1024, hit=256)
    assert _step(sched) == [(a, 256)]
    assert b.status == SequenceStatus.WAITING


def test_past_the_window_a_request_is_cold_until_its_answer_comes(
    monkeypatch, seq_factory
):
    sched = _sched(monkeypatch)
    tier = sched.kv_connector
    b = _add(sched, seq_factory, 20_000, 320, hit=300)
    tier.silent.add(b.id)
    a = _add(sched, seq_factory, 1000, 640)
    assert _step(sched) == [(a, 256)]
    tier.in_window = False
    assert _step(sched) == [(b, 256)]  # 320 left, `a` has 384
    sched = _sched(monkeypatch)
    tier = sched.kv_connector
    a = _add(sched, seq_factory, 1000, 640)
    b = _add(sched, seq_factory, 20_000, 2000, hit=1900)
    tier.silent.add(b.id)
    tier.in_window = False
    assert _step(sched) == [(a, 256)]
    tier.silent.clear()
    assert _step(sched) == [(a, 256)]
    assert b.status == SequenceStatus.WAITING_FOR_REMOTE_KVS


def test_an_answer_phase_2_did_not_wait_for_is_read_when_it_comes(
    monkeypatch, seq_factory
):
    """Phase 2 asks about a request whose window is over, and has too few tokens left
    to admit it."""
    sched = _sched(monkeypatch)
    tier = sched.kv_connector
    a = _add(sched, seq_factory, 1000, 255)
    b = _add(sched, seq_factory, 20_000, 2000, hit=1900)
    tier.silent.add(b.id)
    tier.in_window = False
    assert _step(sched) == [(a, 255)]
    assert b in sched.prefill_order._answers and b.status == SequenceStatus.WAITING
    c = _add(sched, seq_factory, 30_000, 640)
    assert _step(sched) == [(c, 256)]
    tier.silent.clear()
    assert _step(sched) == [(c, 256)]
    assert b.status == SequenceStatus.WAITING_FOR_REMOTE_KVS


def test_an_answer_after_the_window_is_read_from_the_store(monkeypatch, seq_factory):
    """The Store's own scheduler: its query takes longer than admission waits."""
    gate = threading.Event()

    def lookup(seq, lookup_id=None):
        return 7936 if len(seq) == 8192 and gate.wait(20) else 0

    monkeypatch.setenv("OFFLOAD_LOOKUP_DEFER_S", "0")
    sched = _sched(
        monkeypatch,
        kv_cache_block_size=16,
        max_model_len=65536,
        max_num_batched_tokens=1024,
    )
    store, client = _store_scheduler(lookup)
    store._saves_paused_until, store._max_pending_saves = 0.0, None
    sched.kv_connector = store
    a = _add(sched, seq_factory, 100_000, 7000)
    wait_until(lambda: _step(sched) == [(a, 1024)], "the long prompt")
    late = _add(sched, seq_factory, 1000, 8192)
    assert _step(sched) == [(a, 1024)]  # as a cold one it is the longer
    gate.set()
    wait_until(lambda: client.answered(str(late.id)), "the answer")
    _step(sched)
    client.close()
    assert late.status == SequenceStatus.WAITING_FOR_REMOTE_KVS


def test_hits_that_wait_for_a_seat_are_not_read_again(monkeypatch, seq_factory):
    """The Store's own scheduler keeps such a hit ready. Reading it again in every
    step would leave no reads for a new request."""
    sched = _sched(
        monkeypatch,
        max_num_seqs=1,
        kv_cache_block_size=16,
        max_model_len=65536,
        max_num_batched_tokens=1024,
    )
    store, client = _store_scheduler(
        lambda seq, lookup_id=None: 1792 if len(seq) == 2048 else 0
    )
    store._saves_paused_until, store._max_pending_saves = 0.0, None
    sched.kv_connector = store
    monkeypatch.setattr(sched.prefill_order, "ASKS", 2)

    def answer(seq):
        store.offer_lookups([seq])
        wait_until(lambda: client.answered(str(seq.id)), "the answer")

    long = _add(sched, seq_factory, 500_000, 20_000)
    answer(long)
    assert _step(sched) == [(long, 1024)]
    hits = [_add(sched, seq_factory, 10_000 * i, 2048) for i in range(1, 4)]
    for seq in hits:
        answer(seq)
    for _ in range(2):
        assert _step(sched) == [(long, 1024)]
    assert all(store.held_tier_hit(seq) for seq in hits)
    new = _add(sched, seq_factory, 900_000, 512)
    answer(new)
    _step(sched)
    client.close()
    assert new in sched.prefill_order._answers


def test_a_burst_starts_no_more_windows_than_phase_2_would(monkeypatch, seq_factory):
    """The Store answers one lookup after the other: with all windows started at once
    the last ones would end before their lookup is sent."""
    sched = _sched(monkeypatch)
    seqs = [_add(sched, seq_factory, 10_000 * i, 2000) for i in range(1, 31)]
    sched.kv_connector.silent.update(seq.id for seq in seqs)
    assert _step(sched) == []
    first = seqs[: sched._prefix_bypass_limit()]
    assert sched.kv_connector.windows == {seq.id for seq in first}


def test_the_window_starts_while_phase_2_does_not_come_to_it(monkeypatch, seq_factory):
    sched = _sched(monkeypatch)
    a = _add(sched, seq_factory, 1000, 1600)
    assert _step(sched) == [(a, 256)]
    b = _add(sched, seq_factory, 20_000, 2000)
    sched.kv_connector.silent.add(b.id)
    c = _add(sched, seq_factory, 30_000, 60)
    assert _step(sched) == [(c, 60), (a, 192)]  # Phase 2 ends behind `c`
    assert sched.kv_connector.windows == {b.id}


def test_a_step_reads_a_bounded_number_of_answers(monkeypatch, seq_factory):
    sched = _sched(monkeypatch)
    tier = sched.kv_connector
    seqs = [_add(sched, seq_factory, 10_000 * i, 2000) for i in range(1, 51)]
    read = []
    answer = tier.get_num_new_matched_tokens
    tier.get_num_new_matched_tokens = lambda seq: read.append(seq) or answer(seq)
    sched.prefill_order._now = time.time()
    sched.prefill_order._order_waiting(sched, [])
    assert read == seqs[: ShortestFirstOrder.ASKS] and tier.offered == seqs
    sched.prefill_order._order_waiting(sched, [])
    assert set(read) == set(seqs) and len(read) == len(seqs)
    tier.offered.clear()
    sched.prefill_order._order_waiting(sched, [])
    assert tier.offered == []  # one lookup for each


def test_a_capped_long_prompt_leaves_the_rest_of_the_step(monkeypatch, seq_factory):
    sched = _sched(monkeypatch, long_prefill_token_threshold=64)
    first = _add(sched, seq_factory, 1000, 2000)
    assert _step(sched) == [(first, 64)]
    others = [_add(sched, seq_factory, 10_000 * i, 2000) for i in (1, 2, 3)]
    _add(sched, seq_factory, 100_000, 1064, hit=1000)
    assert _step(sched) == [(seq, 64) for seq in (first, *others)]


@pytest.mark.parametrize("in_progress", [True, False])
def test_a_load_starts_in_a_step_that_one_prompt_fills(
    monkeypatch, seq_factory, in_progress
):
    sched = _sched(monkeypatch)
    a = _add(sched, seq_factory, 1000, 512 if in_progress else 256)
    if in_progress:
        assert _step(sched) == [(a, 256)]
    b = _add(sched, seq_factory, 20_000, 1364, hit=1000)
    assert _step(sched) == [(a, 256)]
    assert b.status == SequenceStatus.WAITING_FOR_REMOTE_KVS


@pytest.mark.parametrize("silent", [False, True])
def test_a_preempted_request_asks_the_tier_again(monkeypatch, seq_factory, silent):
    """Its prompt is there by now: it goes before shorter ones that are cold, but not
    for what the tier held when it was admitted."""
    sched = _sched(monkeypatch)
    a = _add(sched, seq_factory, 1000, 512)
    assert _step(sched) == [(a, 256)]
    sched.schedule()
    assert a in sched.running and a not in sched.prefill_order._answers
    a.num_cached_tokens, a.is_partial_prefill = 512, False
    sched._partial_prefill_count = 0
    sched.kv_connector.hits[a.id] = 500
    sched.running.remove(a)
    assert sched.preempt(a)
    if silent:
        sched.kv_connector.silent.add(a.id)
        sched.kv_connector.in_window = False
        a.offload_joint.kv_prefix_tokens = 500
    b = _add(sched, seq_factory, 20_000, 300)
    assert _step(sched) == [(b, 256)]
    assert _loading([a]) == ([] if silent else [a])


def test_answers_not_read_yet_are_not_read_in_phase_2(monkeypatch, seq_factory):
    sched = _sched(monkeypatch, max_num_seqs=64)
    order = sched.prefill_order
    monkeypatch.setattr(order, "ASKS", 2)
    loads = [_add(sched, seq_factory, 10_000 * i, 1064, hit=1000) for i in range(1, 6)]
    for read in (2, 4, 5):
        _step(sched)
        assert [s.status for s in loads] == (
            [SequenceStatus.WAITING_FOR_REMOTE_KVS] * read
            + [SequenceStatus.WAITING] * (5 - read)
        )


def test_what_a_load_left_is_not_cut_to_the_cap(monkeypatch, seq_factory):
    sched = _sched(monkeypatch, "1000", long_prefill_token_threshold=64)
    a = _add(sched, seq_factory, 1000, 2000)
    assert _step(sched) == [(a, 64)]
    loaded = _add(sched, seq_factory, 20_000, 1600, hit=1000, age=100.0)
    assert _step(sched) == [(a, 64)]
    _land(sched, loaded)
    assert _step(sched) == [(loaded, 256)]
    # A prompt in progress by now, and as such cut: `short` fits beside both.
    short = _add(sched, seq_factory, 30_000, 60, age=200.0)
    assert _step(sched) == [(loaded, 64), (a, 64), (short, 60)]


def test_a_prompt_that_runs_whole_is_not_counted_as_cut(monkeypatch, seq_factory):
    """Media without its spans cannot be split: the cap is not for it."""
    sched = _sched(monkeypatch, long_prefill_token_threshold=64)
    a = _add(sched, seq_factory, 1000, 300)
    assert _step(sched) == [(a, 64)]
    whole = _add(sched, seq_factory, 20_000, 230)
    whole.multimodal_data = {"pixel_values": 1}
    assert _step(sched) == [(whole, 230)]


def test_the_rows_a_prompt_in_progress_replays_count(monkeypatch, seq_factory):
    """Its last forward starts 64 tokens below what it has, 214 rows for the 150 it
    lacks: not all fit, and the short request goes first."""
    sched = _sched(monkeypatch)
    a = _add(sched, seq_factory, 1000, 406)
    assert _step(sched) == [(a, 256)]
    monkeypatch.setattr(
        sched.block_manager,
        "replay_start",
        lambda seq, start, hit: start - 64 * (seq is a),
    )
    short = _add(sched, seq_factory, 20_000, 60)
    assert _step(sched) == [(short, 60), (a, 192)]


def test_replayed_rows_ride_on_top_of_the_cap(monkeypatch, seq_factory):
    """A prompt in progress at 64, inside a replay that ends at 192, asks for 128 rows
    and its cap of 64. A waiting one whose hit of 128 starts at 64 asks for 64 and 64.
    """
    sched = _sched(monkeypatch, long_prefill_token_threshold=64)
    order, bm = sched.prefill_order, sched.block_manager
    a = _add(sched, seq_factory, 1000, 2000)
    assert _step(sched) == [(a, 64)]
    a.replay = SimpleNamespace(until=192, rebuilds=False, start=0)
    _add(sched, seq_factory, 20_000, 64)
    order.resume(sched, {}, [], 0, 0, 256)
    assert order._deferred == [a]  # together they fill the step
    seq = _add(sched, seq_factory, 30_000, 1000)
    monkeypatch.setattr(bm, "can_allocate_memoized", lambda *_: 32)
    monkeypatch.setattr(bm, "replay_start", lambda seq, start, hit: start - 64 * hit)
    assert order._left(sched, seq) == (936, 128, False)


def test_a_hit_without_a_state_image_is_computed_in_its_turn(monkeypatch, seq_factory):
    """The tier has the KV of a prefix and no state to resume it from: nothing is
    loaded, and the long prompt goes behind the short one."""
    sched = _sched(monkeypatch)
    monkeypatch.setattr(sched.block_manager, "tier_reach", lambda seq: 0)
    sched.kv_connector.should_park_for_load_after_alloc = lambda seq: False
    long = _add(sched, seq_factory, 1000, 3000, hit=1000)
    short = _add(sched, seq_factory, 20_000, 300)
    assert _step(sched) == [(short, 256)]
    assert long.status == SequenceStatus.WAITING


def test_a_state_is_loaded_with_however_little_kv(monkeypatch, seq_factory):
    """The Store's state scheduler does not hold such a load to the minimum."""
    sched = _sched(monkeypatch)
    sched.kv_connector.chunk_size = sched.config.offload_min_load_tokens = 256
    seq = _add(sched, seq_factory, 1000, 384)
    sched.prefill_order._answers[seq] = 0.0, 192
    assert _left(sched, seq) == (384, False)
    bm = sched.block_manager
    seq.has_per_req_cache, bm.state_offload = True, object()
    assert _left(sched, seq) == (192, True)
    # All of that KV is in HBM: the state alone may still have to be loaded.
    sched.prefill_order._answers[seq] = 0.0, 0
    monkeypatch.setattr(bm, "can_allocate_memoized", lambda *_: 48)
    for off_hbm in (False, True):
        monkeypatch.setattr(
            bm, "state_off_hbm", lambda _, n, off=off_hbm: off and n == 48
        )
        assert _left(sched, seq) == (192, off_hbm)


def test_one_whose_load_failed_is_ordered_by_what_it_computes(monkeypatch, seq_factory):
    """A joint load fails and takes the blocks with it; the connector tries no second
    one."""
    sched = _sched(monkeypatch)
    long = _add(sched, seq_factory, 1000, 3000, hit=1000)
    assert _step(sched) == []
    for name in ("retreat_joint_to_hbm", "disown_claimed_prefix"):
        monkeypatch.setattr(sched.block_manager, name, lambda seq: False)
    long.offload_joint.boundary_tokens = 1000
    sched.kv_connector.hits[long.id] = 0
    sched.kv_connector.taken.add(long.id)  # no answer waits to be read
    sched.failed_recving_kv_req_ids.append(long.id)
    short = _add(sched, seq_factory, 20_000, 300)
    assert _step(sched) == [(short, 256)]
    assert long.offload_load_failed and not long.block_table
    assert long.offload_joint.kv_prefix_tokens == 0  # needs no load's seat


def test_requests_held_at_the_gate_do_not_fill_the_scan(monkeypatch, seq_factory):
    """The decode has made room for the last one alone."""
    sched = _sched(monkeypatch)
    monkeypatch.setattr(sched.prefill_order, "SCAN", 4)
    held = [_add(sched, seq_factory, 10_000 * i, 64) for i in range(1, 6)]
    ready = _add(sched, seq_factory, 90_000, 64)
    monkeypatch.setattr(sched, "_held_at_admission_gate", lambda seq: seq in held)
    assert [_step(sched), _step(sched)] == [[], [(ready, 64)]]
    assert set(sched.waiting) == set(held) and len(sched.waiting) == 5


def test_a_drain_gives_no_place_to_what_it_holds(monkeypatch, seq_factory):
    """`admission_closed`: one that has begun to answer may run, a new one not."""
    sched = _sched(monkeypatch, max_num_seqs=1)
    _add(sched, seq_factory, 20_000, 64)
    begun = _add(sched, seq_factory, 1000, 200)
    begun.append_token(7)
    sched.admission_closed = True
    assert _step(sched) == [(begun, 201)]


def test_one_whose_prefix_is_being_copied_takes_no_place(monkeypatch, seq_factory):
    sched = _sched(monkeypatch, max_num_seqs=1)
    waits = _add(sched, seq_factory, 20_000, 64)
    other = _add(sched, seq_factory, 1000, 200)
    monkeypatch.setattr(
        sched.block_manager, "shared_prefix_pending", lambda seq: seq is waits
    )
    assert _step(sched) == [(other, 200)]


def test_a_prompt_that_waits_for_its_checkpoint_leaves_the_step(
    monkeypatch, seq_factory
):
    """Pipeline parallelism (`_checkpoint_holds`): it cannot run in this step, so those
    that go after it can."""
    sched = _sched(monkeypatch)
    a = _add(sched, seq_factory, 1000, 640)
    assert _step(sched) == [(a, 256)]
    sched._checkpoint_holds[a.id] = 256
    short = _add(sched, seq_factory, 20_000, 64)
    long = _add(sched, seq_factory, 30_000, 2000)
    assert _step(sched) == [(short, 64), (long, 192)]


def test_followers_of_a_prefix_in_progress_hold_no_places(monkeypatch, seq_factory):
    sched = _sched(monkeypatch, max_num_seqs=2)
    followers = [_add(sched, seq_factory, 10_000 * i, 64) for i in (1, 2)]
    other = _add(sched, seq_factory, 50_000, 200)
    sched._local_prefill_coalescing = True
    monkeypatch.setattr(
        sched, "_wait_for_inflight_prefix", lambda seq, _: seq in followers
    )
    assert _step(sched) == [(other, 200)]


def test_a_load_is_measured_from_the_chunk_hbm_ends_in(monkeypatch, seq_factory):
    """12 tokens in HBM, chunks of 8, 24 in the tier: the Store loads 16, not 8."""
    sched = _sched(monkeypatch)
    sched.kv_connector.chunk_size = 8
    sched.config.offload_min_load_tokens = 16
    seq = _add(sched, seq_factory, 1000, 64)
    seq.offload_joint.kv_prefix_tokens = 24
    sched.prefill_order.on_tier_answer(sched, seq)
    monkeypatch.setattr(sched.block_manager, "can_allocate_memoized", lambda *_: 3)
    assert _left(sched, seq) == (40, True)
    seq.has_per_req_cache = True  # admission cannot lower the state's checkpoint
    assert _left(sched, seq) == (52, False)
    # A state that is rebuilt by replay can be: it runs the last 4 loaded again.
    sched.block_manager.state.transfer = StateTransfer(kind=REPLAY)
    assert _left(sched, seq) == (44, True)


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
        assert b in sched.prefill_order._answers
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
    monkeypatch.setenv("ATOM_PREFILL_LOOKUP_STALE_S", "1")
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
    assert b in sched.prefill_order._answers and tier.asked_again == []
    tier.hits[b.id] = 2000
    assert _step(sched) == [(a, 256)]  # still fresh
    assert tier.asked_again == []
    _pass_time(monkeypatch, 1.5)
    monkeypatch.setattr(sched, "max_num_seqs", 2)
    tier.silent.add(b.id)
    assert _step(sched) == [(a, 256)]
    assert tier.asked_again == [b] and b not in sched.prefill_order._answers
    assert b.status == SequenceStatus.WAITING and not b.block_table
    tier.silent.clear()
    _step(sched)
    assert b.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    _land(sched, b)
    assert _step(sched) == [(b, 48)]
    assert tier.asked_again == [b]


def test_one_asked_again_gets_its_place_with_the_new_answer(monkeypatch, seq_factory):
    """Here that comes before the step is over: Phase 2 must not take it."""
    monkeypatch.setenv(AHEAD, "4000")
    sched = _sched(monkeypatch)
    b = _add(sched, seq_factory, 20_000, 2048)
    sched._query_connector_prefill_match(b, skip=False)
    _pass_time(monkeypatch, 3.0)
    sched.kv_connector.hits[b.id] = 2000
    assert _step(sched) == [] and b.status == SequenceStatus.WAITING
    _step(sched)
    assert b.status == SequenceStatus.WAITING_FOR_REMOTE_KVS


def test_one_asked_again_holds_no_load_back(monkeypatch, seq_factory):
    """Whether it finds room is not known before its new answer."""
    monkeypatch.setenv(AHEAD, "300")
    sched = _sched(monkeypatch)
    sched.prefill_order.credit = 10.0
    old = _add(sched, seq_factory, 20_000, 2000, age=900.0)
    sched._query_connector_prefill_match(old, skip=False)
    _pass_time(monkeypatch, 3.0)
    late = _add(sched, seq_factory, 40_000, 1064, hit=1000)
    _step(sched)
    assert sched.kv_connector.asked_again == [old]
    assert late.status == SequenceStatus.WAITING_FOR_REMOTE_KVS


def test_a_late_answer_is_as_old_as_its_reading(monkeypatch, seq_factory):
    """Admission asked in vain long before: what comes now is not asked for again."""
    sched = _sched(monkeypatch)
    seq = _add(sched, seq_factory, 1000, 2000)
    sched.kv_connector.silent.add(seq.id)
    sched._query_connector_prefill_match(seq, skip=False)
    sched.kv_connector.silent.clear()
    _pass_time(monkeypatch, 10.0)
    sched.prefill_order._now = time.time()
    sched.prefill_order._order_waiting(sched, [])
    assert sched.prefill_order._answers[seq][0] == time.time()


def test_what_a_new_answer_cannot_save_is_not_asked_for(monkeypatch, seq_factory):
    monkeypatch.setenv(AHEAD, "4000")
    sched = _sched(monkeypatch)
    b = _add(sched, seq_factory, 20_000, 1064, hit=1000)  # 64 left, under WORTH
    sched._query_connector_prefill_match(b, skip=False)
    _pass_time(monkeypatch, 3.0)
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


def test_loads_on_their_way_count_towards_the_distance(monkeypatch, seq_factory):
    """100 ahead, 64 tokens left of each after its load: the third has 128 in front of
    it in this step and in the next, while the first two are still in flight."""
    monkeypatch.setenv(AHEAD, "100")
    sched = _sched(monkeypatch, max_num_seqs=8)
    loads = _loads(sched, seq_factory, [10_000 * i for i in range(1, 7)])
    for _ in range(3):
        _step(sched)
        assert _loading(loads) == loads[:2]


@pytest.mark.parametrize("scan", [256, 1])
def test_loads_in_flight_are_found_past_the_scan(monkeypatch, seq_factory, scan):
    monkeypatch.setenv(AHEAD, "100")
    sched = _sched(monkeypatch, max_num_seqs=8)
    monkeypatch.setattr(sched.prefill_order, "SCAN", scan)
    loads = _loads(sched, seq_factory, [10_000 * i for i in range(1, 7)])
    for _ in range(6):
        _step(sched)
    assert len(_loading(loads)) == 2


def test_a_longer_load_in_flight_holds_no_shorter_one(monkeypatch, seq_factory):
    monkeypatch.setenv(AHEAD, "100")
    sched = _sched(monkeypatch)
    big = _add(sched, seq_factory, 10_000, 3000, hit=1000)
    _step(sched)
    assert big.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    small = _add(sched, seq_factory, 20_000, 1064, hit=1000)
    _step(sched)
    assert small.status == SequenceStatus.WAITING_FOR_REMOTE_KVS


def test_an_answer_is_dated_when_first_read_and_repeats_are_bounded(
    monkeypatch, seq_factory
):
    sched = _sched(monkeypatch)
    order = sched.prefill_order
    sent = []
    sched.kv_connector.ask_tier_again = lambda seq: sent.append(seq) or True
    seqs = [_add(sched, seq_factory, 10_000 * i, 64) for i in range(1, 11)]
    for seq in seqs:
        order.on_tier_answer(sched, seq)  # as the early-load pass does
    order._now, order._again = time.time(), order.AGAIN
    assert not order._ask_again(sched, seqs[0], order.WORTH)
    _pass_time(monkeypatch, order.stale + 1)
    order._now = time.time()
    order.on_tier_answer(sched, seqs[0])  # the same answer again: still old
    assert [order._ask_again(sched, s, order.WORTH) for s in seqs] == (
        [True] * order.AGAIN + [False] * (10 - order.AGAIN)
    )
    assert sent == seqs[: order.AGAIN]


def test_a_load_in_flight_counts_the_rows_it_replays(monkeypatch, seq_factory):
    """16 tokens past its load, 144 from where its forward starts: past `ahead`."""
    monkeypatch.setenv(AHEAD, "100")
    sched = _sched(monkeypatch)
    sched.prefill_order.credit = 0.0
    monkeypatch.setattr(sched, "_resume_start_after_tier_load", lambda s, at: at - 128)
    first = _add(sched, seq_factory, 10_000, 1040, hit=1024, age=1.0)
    _step(sched)
    assert first.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    second = _add(sched, seq_factory, 20_000, 1168, hit=1024)
    _step(sched)
    assert second.status == SequenceStatus.WAITING and not second.block_table


def test_loads_arriving_together_count_the_rows_they_replay(monkeypatch, seq_factory):
    """16 tokens past its load, 144 from where its forward starts: past `ahead`."""
    monkeypatch.setenv(AHEAD, "100")
    sched = _sched(monkeypatch)
    sched.prefill_order.credit = 0.0
    monkeypatch.setattr(
        sched, "_resume_start_after_tier_load", lambda s, at: max(0, at - 128)
    )
    first = _add(sched, seq_factory, 10_000, 1040, hit=1024)
    second = _add(sched, seq_factory, 20_000, 1168, hit=1024)
    _step(sched)
    assert first.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert second.status == SequenceStatus.WAITING and not second.block_table


@pytest.mark.parametrize(
    "seats, blocks, ahead", [(1, 4000, "4000"), (32, 600, "4000"), (32, 4000, "100")]
)
def test_no_lookup_is_repeated_without_a_place_or_far_from_its_turn(
    monkeypatch, seq_factory, seats, blocks, ahead
):
    monkeypatch.setenv(AHEAD, ahead)
    sched = _sched(monkeypatch, max_num_seqs=seats, num_kvcache_blocks=blocks)
    running = _add(sched, seq_factory, 1000, 640)
    _step(sched)  # 384 tokens of it go before the next
    waiter = _add(sched, seq_factory, 20_000, 2000)
    sched._query_connector_prefill_match(waiter, skip=False)
    _pass_time(monkeypatch, 3.0)
    assert _step(sched) == [(running, 256)]
    assert sched.kv_connector.asked_again == []


def test_a_finished_load_counts_towards_the_distance(monkeypatch, seq_factory):
    """Of the two in front of the next load only the one with less left does."""
    monkeypatch.setenv(AHEAD, "50")
    sched = _sched(monkeypatch)
    prompt = _add(sched, seq_factory, 1000, 1600)
    (landed,) = _loads(sched, seq_factory, [10_000], land=True)
    _add(sched, seq_factory, 20_000, 1164, hit=1000)
    assert _step(sched)[0] == (landed, 64)
    assert sched._num_parked_remote_kv == 0 and prompt.num_cached_tokens


def test_a_request_without_an_answer_is_not_asked_again(monkeypatch, seq_factory):
    monkeypatch.setenv(AHEAD, "4000")
    sched = _sched(monkeypatch)
    seq = _add(sched, seq_factory, 1000, 2000)
    sched.kv_connector.silent.add(seq.id)
    sched.kv_connector.in_window = False
    assert _step(sched) == [(seq, 256)]
    assert sched.kv_connector.asked_again == []
