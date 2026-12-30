# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_MAX_PARKED_LOADS: the bound on requests admitted with an offload tier
load still to land (`atom/model_engine/load_lanes.py`)."""

import itertools
import logging
import time
from queue import Queue
from types import SimpleNamespace
from unittest import mock

import pytest
from aiter_stub import stubbed_aiter
from conftest import MockConfig, with_min_load

from atom.entrypoints.openai.metrics_setup import create_metrics_exporter
from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
from atom.kv_transfer.disaggregation.multi.multi_connector import (
    MultiConnectorScheduler,
)
from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload.connector import LMCacheOffloadConnectorScheduler
from atom.kv_transfer.offload.dense.connector import DenseOffloadScheduler
from atom.kv_transfer.offload.hybrid.dsv4.connector import DSV4OffloadScheduler
from atom.kv_transfer.offload.hybrid.kimi_k3.connector import KimiK3OffloadScheduler
from atom.kv_transfer.offload.lookup_client import as_lookup_client
from atom.kv_transfer.offload.mooncake_store.scheduler import (
    MooncakeStoreOffloadScheduler,
)
from atom.kv_transfer.offload.mp import connector as mp_connector
from atom.kv_transfer.offload.umbp_store.scheduler import UMBPStoreOffloadScheduler
from atom.model_engine.block_manager import JointBoundaryDecision
from atom.model_engine.engine_utility import EngineUtilityHandler
from atom.model_engine.prefill_delayer import PrefillDecision
from atom.model_engine.prefill_order import ShortestFirstAdmission
from atom.model_engine.recapture import EngineRecapture
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import OffloadJointRecord, Sequence, SequenceStatus
from atom.sampling_params import SamplingParams

PARKED = SequenceStatus.WAITING_FOR_REMOTE_KVS
NO_JOINT = JointBoundaryDecision()
# First tokens of prompts that share no prefix.
_fresh_tokens = itertools.count(100000, 100)


class _Tier(KVConnectorSchedulerBase):
    """A tier that runs four loads at once and has a load for every request in
    `loads`, held from its allocation until `_land`."""

    is_producer = False
    is_offload = True

    def __init__(self):
        self.loads: set[int] = set()
        self.held: set[int] = set()
        self.queries: list[int] = []

    def num_concurrent_loads(self):
        return 4

    def num_requests_loading(self):
        return len(self.held)

    def get_num_new_matched_tokens(self, seq):
        self.queries.append(seq.id)
        return (8, True) if seq.id in self.loads else (0, False)

    def update_state_after_alloc(self, seq):
        if seq.id in self.loads:
            self.held.add(seq.id)

    def should_park_for_load_after_alloc(self, seq):
        return seq.id in self.held

    def build_connector_meta(self): ...

    def cancel_pending_load(self, seq):
        self.held.discard(seq.id)

    def request_finished(self, seq):
        self.held.discard(seq.id)

    def should_defer_free(self, seq):
        return False

    def send_finished(self, req_id): ...
    def source_blocks_released(self, seq): ...


def _engine(monkeypatch, connector, limit, **overrides):
    """A scheduler over `connector` with ATOM_MAX_PARKED_LOADS=`limit`."""
    if limit is None:
        monkeypatch.delenv("ATOM_MAX_PARKED_LOADS", raising=False)
    else:
        monkeypatch.setenv("ATOM_MAX_PARKED_LOADS", str(limit))
    config = MockConfig(
        **{
            "num_kvcache_blocks": 200,
            "max_num_seqs": 32,
            "max_num_batched_tokens": 256,
            "max_model_len": 256,
            "enable_prefix_caching": True,
            "kv_transfer_config": {
                "kv_connector": "mooncake_store",
                "kv_role": "kv_both",
            },
            **overrides,
        }
    )
    with mock.patch(
        "atom.utils.forward_context.get_kvconnector", return_value=connector
    ):
        return Scheduler(config)


def _prompt(*runs):
    """A request over the token runs `(first, n)`, back to back."""
    tokens = [token for first, n in runs for token in range(first, first + n)]
    seq = Sequence(tokens, 4, sampling_params=SamplingParams(max_tokens=1))
    seq.arrive_time = time.time()
    return seq


def _add(sched, tier, n, *, loads=True):
    seqs = [_prompt((next(_fresh_tokens), 16)) for _ in range(n)]
    for seq in seqs:
        if loads:
            tier.loads.add(seq.id)
        sched.add(seq)
    return seqs


def _pass(sched):
    """One scheduling pass whose prefills then leave the engine; their ids."""
    result = sched.schedule()
    for seq in list(sched.running):
        sched.running.remove(seq)
        sched.block_manager.deallocate(seq)
        seq.status = SequenceStatus.FINISHED
    return [] if result is None else list(result[1])


def _land(sched, tier, seq):
    tier.held.discard(seq.id)
    sched.finished_recving_kv_req_ids.append(seq.id)


def _waiting_for_a_lane(sched):
    return [seq for seq in sched.waiting if seq.id in sched._load_lanes._set_aside]


# -- the setting ---------------------------------------------------------------


@pytest.mark.parametrize("limit", [None, "", 0])
def test_off_parks_every_load(monkeypatch, limit):
    tier = _Tier()
    sched = _engine(monkeypatch, tier, limit)
    loads = _add(sched, tier, 12)
    _pass(sched)
    assert sched._load_lanes is None
    assert [seq.status for seq in loads] == [PARKED] * 12


@pytest.mark.parametrize("limit, bound", [("auto", 8), (3, 3)])
def test_the_bound_is_twice_the_tiers_loads_or_the_count_given(
    monkeypatch, limit, bound
):
    assert _engine(monkeypatch, _Tier(), limit)._load_lanes.limit == bound


@pytest.mark.parametrize("limit", ["-1", "many", "1.5"])
def test_a_bound_that_is_no_count_is_refused(monkeypatch, limit):
    with pytest.raises(ValueError, match="ATOM_MAX_PARKED_LOADS"):
        _engine(monkeypatch, _Tier(), limit)


class _UncountedTier(_Tier):
    def num_concurrent_loads(self):
        return 0


@pytest.mark.parametrize("make", [lambda: None, _UncountedTier])
def test_a_connector_without_countable_loads_is_not_bounded_and_says_so(
    monkeypatch, caplog, make
):
    with caplog.at_level(logging.WARNING, logger="atom"):
        sched = _engine(monkeypatch, make(), "auto")
    assert sched._load_lanes is None
    assert "ATOM_MAX_PARKED_LOADS=auto does nothing here" in caplog.text


def test_data_parallelism_is_not_bounded_and_says_so(monkeypatch, caplog):
    dp = SimpleNamespace(data_parallel_size=2, data_parallel_rank=0)
    with caplog.at_level(logging.WARNING, "atom"):
        sched = _engine(monkeypatch, _Tier(), "auto", parallel_config=dp)
    assert sched._load_lanes is None
    assert "does nothing with data parallelism" in caplog.text


# -- admission -------------------------------------------------------------------


def test_past_the_bound_a_load_waits_and_the_rest_is_admitted(monkeypatch):
    tier = _Tier()
    sched = _engine(monkeypatch, tier, "auto")
    loads = _add(sched, tier, 10)
    hits = _add(sched, tier, 3, loads=False)

    assert _pass(sched) == [seq.id for seq in hits]
    assert [seq.status for seq in loads[:8]] == [PARKED] * 8
    # The other two keep their place and hold nothing.
    assert list(sched.waiting)[:2] == loads[8:] == _waiting_for_a_lane(sched)
    assert not loads[8].block_table and not loads[9].block_table

    # While the lanes stay held they are not asked about again.
    tier.queries.clear()
    (hit,) = _add(sched, tier, 1, loads=False)
    assert _pass(sched) == [hit.id]
    assert tier.queries == [hit.id]


def test_a_pass_asks_the_tier_about_a_bounded_number_of_requests(monkeypatch):
    """The next pass goes on behind those it set aside, without asking again."""
    monkeypatch.setattr("atom.model_engine.load_lanes.LoadLanes.MAX_PER_PASS", 3)
    tier = _Tier()
    sched = _engine(monkeypatch, tier, 1)
    loads = _add(sched, tier, 6)
    (local,) = _add(sched, tier, 1, loads=False)
    assert _pass(sched) == []
    assert _waiting_for_a_lane(sched) == loads[1:4]
    assert tier.queries == [seq.id for seq in loads[:4]]
    tier.queries.clear()
    assert _pass(sched) == [local.id]
    assert _waiting_for_a_lane(sched) == loads[1:]
    assert tier.queries == [loads[4].id, loads[5].id, local.id]


def test_a_freed_lane_goes_to_the_first_request_set_aside(monkeypatch):
    tier = _Tier()
    sched = _engine(monkeypatch, tier, 2)
    first, second, third, fourth = _add(sched, tier, 4)
    _pass(sched)
    _land(sched, tier, second)
    assert _pass(sched) == [second.id]
    assert third.status == PARKED
    assert _waiting_for_a_lane(sched) == [fourth]
    _land(sched, tier, first)
    assert _pass(sched) == [first.id]
    assert fourth.status == PARKED
    assert _waiting_for_a_lane(sched) == []


def test_a_request_the_tier_no_longer_serves_prefills_and_leaves_the_wait(monkeypatch):
    tier = _Tier()
    sched = _engine(monkeypatch, tier, 1)
    _, evicted, waiter = _add(sched, tier, 3)
    _pass(sched)
    tier.loads.discard(evicted.id)
    tier.held.clear()
    assert _pass(sched) == [evicted.id]
    assert waiter.status == PARKED
    assert sched._load_lanes.statistics()["requests_waiting_load_lane"] == 0


def test_requests_waiting_for_a_lane_spend_no_bypass(monkeypatch):
    """A request parked for its lookup lets only a few heads past it; those
    that wait for a lane are not among them."""
    tier = _Tier()
    sched = _engine(monkeypatch, tier, 1)
    _add(sched, tier, 40)
    _pass(sched)
    looking_up = _prompt((90000, 16))
    tier.lookup_pending = lambda seq: seq is looking_up
    tier.lookup_would_defer = lambda seq: seq is looking_up
    sched.add(looking_up)
    sched.waiting.rotate(1)  # ahead of the 39 that wait for a lane
    (hit,) = _add(sched, tier, 1, loads=False)
    assert _pass(sched) == [hit.id]


def test_a_request_waiting_for_a_lane_is_no_prefill_work(monkeypatch):
    tier = _Tier()
    sched = _engine(monkeypatch, tier, 1)
    _, waiter = _add(sched, tier, 2)
    _pass(sched)
    assert not sched._is_admittable_prefill(waiter)
    tier.held.clear()
    assert sched._is_admittable_prefill(waiter)


def test_an_aborted_request_no_longer_waits_for_a_lane(monkeypatch):
    tier = _Tier()
    sched = _engine(monkeypatch, tier, 1)
    _, waiter = _add(sched, tier, 2)
    _pass(sched)
    waiter.status = SequenceStatus.ABORTED
    _pass(sched)
    assert sched._load_lanes.statistics()["requests_waiting_load_lane"] == 0


class _EarlyTier(_Tier):
    supports_early_load = True
    chunk_size = 4

    def lookup_ready(self, seq):
        return True


class _Delayer:
    is_local = False
    max_queue_ms = None
    kv_high_watermark = 0.9
    rank_prefill_costs: tuple = ()
    allow = False

    def protects_decode(self, running_decode_batch):
        return False

    def should_allow_prefill(self, **_):
        return PrefillDecision(allow=self.allow, prefillable_ranks=1)

    def notify_prefill_executed(self): ...


def test_early_loads_leave_the_last_lane_and_pass_no_one_waiting(monkeypatch):
    monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", "0")
    monkeypatch.setenv("ATOM_OFFLOAD_EARLY_LOAD_KV_WATERMARK", "1.0")
    monkeypatch.setenv("ATOM_OFFLOAD_EARLY_LOAD_MAX_FRAC", "1.0")
    tier = _EarlyTier()
    sched = _engine(monkeypatch, tier, 4)
    delayer = _Delayer()
    sched.set_prefill_delayer(delayer)
    loads = _add(sched, tier, 6)

    _pass(sched)  # prefill held: early loads only
    assert [seq.status == PARKED for seq in loads] == [True] * 3 + [False] * 3
    assert sched._early_load.skips["load_lanes"] == 1

    delayer.allow = True
    _pass(sched)  # admission takes the last lane and sets the rest aside
    assert loads[3].status == PARKED and _waiting_for_a_lane(sched) == loads[4:]

    delayer.allow = False
    tier.held -= {loads[0].id, loads[1].id}
    _pass(sched)
    assert _waiting_for_a_lane(sched) == loads[4:]


def test_a_finished_early_load_passes_a_blocked_head_behind_a_lane_waiter(monkeypatch):
    """The head is the first request admission would try, not the one it set
    aside for a lane: that head waits for the blocks the finished load holds."""
    monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", "0")
    monkeypatch.setenv("ATOM_OFFLOAD_EARLY_LOAD_KV_WATERMARK", "1.0")
    monkeypatch.setenv("ATOM_OFFLOAD_EARLY_LOAD_MAX_FRAC", "1.0")
    tier = _EarlyTier()
    sched = _engine(monkeypatch, tier, 2)
    delayer = _Delayer()
    sched.set_prefill_delayer(delayer)
    (blocked,), (done,) = _add(sched, tier, 1, loads=False), _add(sched, tier, 1)
    _pass(sched)  # prefill held: the early load alone
    assert done.status == PARKED
    _land(sched, tier, done)
    _pass(sched)
    assert done.status == SequenceStatus.WAITING and done.block_table

    loads = _add(sched, tier, 3)
    sched.waiting.rotate(3)  # as an order other than arrival has them
    evaluate = sched.block_manager._evaluate
    monkeypatch.setattr(
        sched.block_manager,
        "_evaluate",
        lambda seq, *args, **kwargs: (
            -1 if seq is blocked else evaluate(seq, *args, **kwargs)
        ),
    )
    delayer.allow = True
    _pass(sched)
    assert _waiting_for_a_lane(sched) == loads[2:]
    assert [s for s in sched.waiting if s.status != PARKED] == [
        *loads[2:],
        blocked,
        done,
    ]
    sched._prioritize_ready_remote_kv_requests()
    assert sched.waiting[0] is done


def test_the_lookup_window_passes_the_requests_waiting_for_a_lane(monkeypatch):
    monkeypatch.setenv("OFFLOAD_ASYNC_LOOKUP_DEPTH", "3")
    tier, asked = _Tier(), []
    tier.prefetch_lookups = asked.extend
    sched = _engine(monkeypatch, tier, 1)
    loading, *set_aside = _add(sched, tier, 4)
    _pass(sched)
    assert _waiting_for_a_lane(sched) == set_aside
    behind = _add(sched, tier, 3)
    for lane_is_free in (False, True):  # they have their answers either way
        if lane_is_free:
            tier.held.clear()
        asked.clear()
        sched._prefetch_waiting_lookups()
        assert asked == [loading, *behind[:2]]


def _queue_behind_a_wave(monkeypatch, sizes):
    """Three requests set aside at the head of `waiting`, then prompts of `sizes`
    tokens; only the first two that admission does not pass are looked at."""
    tier = _Tier()
    sched = _engine(monkeypatch, tier, 1)
    _add(sched, tier, 4)
    _pass(sched)
    sched.waiting.rotate(1)  # the load in flight, behind the ones set aside
    sched.waiting.popleft()
    behind = [_prompt((next(_fresh_tokens), size)) for size in sizes]
    for seq in behind:
        sched.add(seq)
    return sched, _waiting_for_a_lane(sched), behind


def test_shortest_first_looks_past_the_requests_waiting_for_a_lane(monkeypatch):
    sched, aside, (long, short, beyond) = _queue_behind_a_wave(monkeypatch, (64, 4, 4))
    shortest = ShortestFirstAdmission(100.0, 0)
    shortest.depth = 2
    shortest.arrange_waiting(sched)
    assert list(sched.waiting) == [*aside, short, long, beyond]

    # A free lane: they are ordered like the rest (16 tokens each) and still
    # take no place, so `beyond` stays where it is.
    sched.kv_connector.held.clear()
    shortest.arrange_waiting(sched)
    assert list(sched.waiting) == [short, *aside, long, beyond]


@pytest.mark.parametrize("lane_is_free", [False, True])
def test_a_request_set_aside_keeps_its_prefix_and_takes_no_place(
    monkeypatch, lane_is_free
):
    """It loads from the end of its cached prefix once a lane is free. The places
    of the retention window are for the requests admission comes to next: one
    lane that frees up does not cost the last of them their claims."""
    monkeypatch.setenv("ATOM_SCHED_RETAIN_WAITING_PREFIX", "1")
    monkeypatch.setattr(
        "atom.model_engine.queue_retention._RETAIN_WAITING_DEPTH", 2, raising=True
    )
    sched, aside, behind = _queue_behind_a_wave(monkeypatch, (16, 16, 16))
    refreshed = []
    refresh = sched.waiting_retention.refresh
    monkeypatch.setattr(
        sched.waiting_retention,
        "refresh",
        lambda *args: (refresh(*args), refreshed.append(True)),
    )
    if lane_is_free:
        sched.kv_connector.held.clear()
    sched.max_num_seqs = 0  # nothing is admitted in this pass
    sched.schedule()
    assert refreshed
    claimed = [*aside, *behind[:2]]
    assert sched.waiting_retention._signature == tuple(seq.id for seq in claimed)


# -- the chunked tiers -------------------------------------------------------------


class _Lookup:
    """A tier that holds `hits[first token]` tokens of a prompt."""

    def __init__(self):
        self.hits = {}

    def lookup(self, token_ids, lookup_id):
        return self.hits.get(token_ids[0], 0)

    def clear_lookup_status(self, lookup_id): ...


class _BoundedTier(DenseOffloadScheduler):
    """The chunked rules over a stub lookup, with the count that puts the Mooncake
    Store's loads under the bound."""

    num_concurrent_loads = MooncakeStoreOffloadScheduler.num_concurrent_loads


def _chunked_tier(cls, kv_role="kv_both"):
    """The scheduler of a chunked tier over a stub lookup: blocks of 4 tokens and
    two pipeline stages; `offcfg` holds the chunk size."""
    connector = cls(
        with_min_load(
            SimpleNamespace(
                kv_transfer_config={
                    "kv_connector": "lmcache_offload",
                    "kv_role": kv_role,
                },
                kv_cache_block_size=4,
                decode_context_parallel_size=1,
                tensor_parallel_size=1,
                pipeline_parallel_size=2,
                kv_progress_doorbell_addr=None,
            )
        )
    )
    lookup = _Lookup()
    connector._lookup_client = as_lookup_client(lookup)
    return connector, lookup


@pytest.fixture
def dense_tier(monkeypatch):
    """Makes a bounded tier's scheduler for a role: chunks of 8 tokens, two load
    threads."""
    monkeypatch.setenv("OFFLOAD_LOAD_WORKERS", "2")
    monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", "8")
    monkeypatch.setattr(
        offcfg, "build_lmcache_config", lambda _c=None: SimpleNamespace(chunk_size=8)
    )
    monkeypatch.setattr(offcfg, "build_lmcache_metadata", lambda *_a: object())
    return lambda kv_role: _chunked_tier(_BoundedTier, kv_role)


@pytest.fixture
def dense(dense_tier):
    return dense_tier("kv_both")


def _dense_engine(monkeypatch, connector, limit):
    engine = _engine(monkeypatch, connector, limit)
    connector.bind_block_manager(engine.block_manager)
    return engine


def _compute(engine, seq):
    """`seq` is prefilled here and leaves its prefix in HBM."""
    engine.add(seq)
    assert seq.id in engine.schedule()[1]
    engine.block_manager.hash_blocks(seq, seq.num_prompt_tokens)
    seq.num_cached_tokens = seq.num_prompt_tokens
    engine.running.remove(seq)
    seq.status = SequenceStatus.FINISHED
    engine.block_manager.deallocate(seq)
    engine.kv_connector.request_finished(seq)


def _hold_every_lane(engine, lookup):
    lookup.hits[2000] = 32
    blocker = _prompt((2000, 48))
    engine.add(blocker)
    engine.schedule()
    assert blocker.status == PARKED and engine._load_lanes.is_full()
    return blocker


def test_a_prefix_that_covers_the_tiers_hit_needs_no_lane(monkeypatch, dense):
    connector, lookup = dense
    engine = _dense_engine(monkeypatch, connector, 1)
    _compute(engine, _prompt((1000, 32)))
    lookup.hits[1000] = 32
    _hold_every_lane(engine, lookup)
    turn = _prompt((1000, 32), (5000, 16))
    engine.add(turn)
    assert turn.id in engine.schedule()[1]
    assert turn.num_cached_tokens == 32


def test_one_pass_admits_no_load_past_the_bound(monkeypatch, dense):
    """The first load is not at the workers yet when the second one is decided."""
    connector, lookup = dense
    engine = _dense_engine(monkeypatch, connector, 1)
    lookup.hits.update({1000: 32, 2000: 32})
    first, second = _prompt((1000, 48)), _prompt((2000, 48))
    engine.add(first)
    engine.add(second)
    engine.schedule()
    assert first.status == PARKED and second.status == SequenceStatus.WAITING
    assert _waiting_for_a_lane(engine) == [second]


def test_a_load_past_the_hbm_prefix_waits_until_a_load_is_done(monkeypatch, dense):
    connector, lookup = dense
    engine = _dense_engine(monkeypatch, connector, 1)
    _compute(engine, _prompt((1000, 32)))
    lookup.hits[1000] = 48
    blocker = _hold_every_lane(engine, lookup)
    turn = _prompt((1000, 48), (5000, 16))
    engine.add(turn)
    engine.schedule()
    assert _waiting_for_a_lane(engine) == [turn] and not turn.block_table

    _, operation = connector._active_load_operations[str(blocker.id)]
    engine._update_from_kv_xfer_finished(
        KVConnectorOutput(finished_loading={operation})
    )
    engine.schedule()
    assert turn.status == PARKED


def test_a_preempted_hand_off_gives_its_lane_back(monkeypatch, dense):
    """Its load is armed behind the prefill to the chunk boundary; kept, it
    would hold the only lane against the request itself."""
    connector, lookup = dense
    engine = _dense_engine(monkeypatch, connector, 1)
    _compute(engine, _prompt((1000, 12)))
    lookup.hits[1000] = 40
    turn = _prompt((1000, 12), (6000, 36))
    engine.add(turn)
    assert turn.id in engine.schedule()[1]
    assert connector.num_requests_loading() == 1

    engine.running.remove(turn)
    assert engine.preempt(turn)
    assert connector.num_requests_loading() == 0
    assert turn.id in engine.schedule()[1]


def test_the_tier_counts_its_loads_and_the_shells_pass_the_count_on(monkeypatch, dense):
    connector, lookup = dense
    shell = LMCacheOffloadConnectorScheduler.__new__(LMCacheOffloadConnectorScheduler)
    shell._impl = connector
    multi = MultiConnectorScheduler.__new__(MultiConnectorScheduler)
    multi._connectors = [SimpleNamespace(is_offload=False), shell]
    for face in (connector, shell, multi):
        assert face.num_concurrent_loads() == 4
        assert face.num_requests_loading() == 0
    _hold_every_lane(_dense_engine(monkeypatch, connector, 1), lookup)
    seq = _prompt((1000, 24))
    lookup.hits[1000] = 16
    assert connector.get_num_new_matched_tokens(seq) == (16, True)
    for face in (connector, shell, multi):
        assert face.num_requests_loading() == 1
        assert face.will_load(seq, 0, NO_JOINT)
        assert not face.will_load(seq, 16, NO_JOINT)
    multi._connectors = [SimpleNamespace(is_offload=False)]
    assert multi.num_concurrent_loads() == multi.num_requests_loading() == 0


def test_a_tier_that_only_saves_has_no_lanes(monkeypatch, dense_tier):
    connector, _ = dense_tier("kv_producer")
    assert connector.num_concurrent_loads() == 0
    assert _dense_engine(monkeypatch, connector, 1)._load_lanes is None


def test_only_the_mooncake_store_is_bounded(monkeypatch, dense_tier, caplog):
    """The bound has been run with no other tier: elsewhere it does nothing, and
    startup says so."""
    for cls in (
        mp_connector.LMCacheMPConnectorScheduler,
        DSV4OffloadScheduler,
        UMBPStoreOffloadScheduler,
    ):
        scheduler = cls.__new__(cls)
        scheduler._do_load = True
        assert scheduler.num_concurrent_loads() == 0
    connector, _ = _chunked_tier(DenseOffloadScheduler)
    with caplog.at_level(logging.WARNING, logger="atom"):
        assert _dense_engine(monkeypatch, connector, 1)._load_lanes is None
    assert "does nothing here" in caplog.text


@pytest.mark.parametrize(
    "hbm, loads",
    [
        (0, True),
        (16, True),
        (28, True),  # off the chunk grid: hand-off to 32, then 16 tokens
        (44, False),  # a hand-off to 48 leaves nothing to load
        (48, False),
        (56, False),
    ],
)
def test_will_load_answers_as_the_decision_after_allocation(dense, hbm, loads):
    connector, lookup = dense
    lookup.hits[1000] = 48
    seq = _prompt((1000, 64))
    connector.get_num_new_matched_tokens(seq)
    spec = connector._load_specs[str(seq.id)]
    assert connector.will_load(seq, hbm, NO_JOINT) is loads
    assert (spec.hbm_cached_tokens, spec.lmcache_cached_tokens) == (0, 48)
    assert connector.num_requests_loading() == 0

    seq.num_cached_tokens = hbm
    parks = connector.should_park_for_load_after_alloc(seq)
    assert (parks or connector.num_requests_loading() == 1) is loads


def test_a_request_the_tier_has_no_answer_for_will_not_load(dense):
    """Under a MultiConnector the load may be another connector's."""
    connector, _ = dense
    assert connector.will_load(_prompt((1000, 64)), 0, NO_JOINT) is False


@pytest.fixture
def hybrid(monkeypatch):
    """The KDA hybrid tier's scheduler, whose tier holds 8192 tokens of the prompt."""
    monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", "256")
    monkeypatch.setattr(
        offcfg, "build_lmcache_config", lambda _c=None: SimpleNamespace(chunk_size=256)
    )
    monkeypatch.setattr(offcfg, "build_lmcache_metadata", lambda *_a: object())
    connector, lookup = _chunked_tier(KimiK3OffloadScheduler)
    lookup.hits[1000] = 8192
    return connector


def test_a_request_without_state_loads_from_a_hybrid_tier_like_a_dense_one(hybrid):
    seq = _prompt((1000, 9000))
    hybrid.get_num_new_matched_tokens(seq)
    assert hybrid.will_load(seq, 0, NO_JOINT) is True
    decision = hybrid._decide_load_after_alloc(seq, hybrid._load_specs[str(seq.id)])
    assert decision[:2] == (True, "aligned_large_hit")


@pytest.mark.parametrize(
    "hbm, boundary, kv, claim, loads",
    [
        (512, 0, 0, 0, False),  # no boundary both legs reach
        (300, 1024, 0, 0, False),  # unaligned start
        (512, 9000, 0, 0, False),  # past the lookup
        (512, 1000, 1024, 0, True),
        (0, 5120, 5120, 4096, True),
        (0, 4096, 4096, 4096, False),  # its KV is resident
    ],
)
def test_a_hybrid_tier_decides_on_the_joint_boundary(
    hybrid, hbm, boundary, kv, claim, loads
):
    k3 = hybrid
    seq = _prompt((1000, 9000))
    seq.has_per_req_cache = True
    k3.get_num_new_matched_tokens(seq)
    spec = k3._load_specs[str(seq.id)]
    seq.num_cached_tokens = hbm
    joint = JointBoundaryDecision(
        boundary_tokens=boundary, kv_tokens=kv, claim_tokens=claim
    )
    assert k3.will_load(seq, hbm, joint) is loads
    assert (spec.hbm_cached_tokens, spec.lmcache_cached_tokens) == (0, 8192)

    seq.offload_joint = OffloadJointRecord(
        boundary_tokens=boundary, kv_tokens=kv, claim_tokens=claim
    )
    assert k3._decide_load_after_alloc(seq, spec)[0] is loads


# -- metrics -----------------------------------------------------------------------


def test_the_lanes_reach_the_scrape(monkeypatch):
    with stubbed_aiter():
        from atom.model_engine.llm_engine import LLMEngine

    tier = _Tier()
    sched = _engine(monkeypatch, tier, 2)
    _add(sched, tier, 5)
    _pass(sched)
    latest = {0: EngineUtilityHandler(None, Queue(), scheduler=sched).collect_metrics()}
    engine = SimpleNamespace(
        _recapture=EngineRecapture(),
        core_mgr=SimpleNamespace(latest_metrics=latest, get_dp_router_statistics=dict),
    )
    exporter, _, _ = create_metrics_exporter()
    exporter.update(LLMEngine.get_metrics_statistics(engine))
    scrape = exporter.render().decode()
    assert "\natom:load_lanes_held 2.0\n" in scrape
    assert "\natom:load_lanes_limit 2.0\n" in scrape
    assert "\natom:requests_waiting_load_lane 3.0\n" in scrape
