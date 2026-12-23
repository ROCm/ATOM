# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Admission of an engine's offload tier loads, bounded by the tier's load
lanes (`Scheduler._parked_load_limit`, `KVConnectorSchedulerBase.load_lanes`),
opt-in through ATOM_MAX_PARKED_LOADS.

A load runs whole on one of the `OFFLOAD_LOAD_WORKERS` load threads of every
PP stage's worker; loads admitted past them only wait in the workers' queue on
their destination blocks. With the bound, a request whose load would take a
lane while every lane is held is set aside in its place, the requests behind it
that take none are still admitted, and the next lane to free is the oldest
waiter's. Whether a load takes a lane is the tier's decision after allocation,
asked before it on the HBM prefix the request would keep
(`KVConnectorSchedulerBase.load_takes_lane`).
"""

import logging
import math
import random
import time
from types import SimpleNamespace
from unittest import mock

import pytest
from conftest import MockConfig, with_min_load
from prometheus_client import CollectorRegistry
from test_dense_offload_connector import _arm_load, _load_seq
from test_dense_offload_connector import _scheduler as _dense_scheduler

from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
from atom.kv_transfer.disaggregation.multi.multi_connector import (
    MultiConnectorScheduler,
)
from atom.kv_transfer.disaggregation.types import (
    KVConnectorOutput,
    LoadLanes,
    LoadOperationId,
)
from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload.connector import LMCacheOffloadConnectorScheduler
from atom.kv_transfer.offload.dense.connector import DenseOffloadScheduler
from atom.kv_transfer.offload.lookup_client import as_lookup_client
from atom.kv_transfer.offload.metadata import LoadSpec
from atom.kv_transfer.offload.mp import connector as mp_connector
from atom.kv_transfer.offload.mp import scheduler as mp_scheduler
from atom.metrics.scheduler import ADMISSION_STOP_REASONS, SchedulerMetrics
from atom.model_engine.prefill_delayer import PrefillDecision
from atom.model_engine.scheduler import (
    DecodeScheduler,
    ScheduledBatchOutput,
    Scheduler,
)
from atom.model_engine.sequence import (
    OffloadJointRecord,
    Sequence,
    SequenceStatus,
)
from atom.sampling_params import SamplingParams

WAITING = SequenceStatus.WAITING
PARKED = SequenceStatus.WAITING_FOR_REMOTE_KVS
LABELS = {"dp_rank": "0", "engine_role": "default"}


def _kv_config(role: str) -> dict:
    """The connectors an engine of `role` runs with: a P/D producer's leg
    beside a Mooncake Store tier; a P/D consumer's leg alone (no offload tier
    sits beside a consumer); an offload tier alone (`kv_both`)."""
    if role == "kv_consumer":
        return {"kv_connector": "moriio", "kv_role": role}
    if role == "kv_both":
        return {"kv_connector": "mooncake_store", "kv_role": role}
    return {
        "kv_connector": "multi",
        "connectors": [
            {"kv_connector": "moriio", "kv_role": role},
            {"kv_connector": "mooncake_store", "kv_role": "kv_both"},
        ],
    }


class _Tier(KVConnectorSchedulerBase):
    """An offload tier that counts its lanes as `ChunkedOffloadSchedulerBase`
    does: a request holds one from the allocation that armed its load until
    the load lands (`_land`) or is cancelled. A request in `loads` needs a tier
    load; any other matches nothing here (an HBM hit, or no prefix at all). One
    in `covered` too is the commonest case of all: the lookup arms a load (it
    answers before any HBM probe), and once allocated the HBM prefix covers the
    tier's hit, so it loads nothing and holds no lane."""

    is_producer = False
    is_offload = True
    cancels_undispatched_loads = True

    def __init__(self, width=2, depth=2):
        self.width, self.depth = width, depth
        self.loads: set = set()
        self.covered: set = set()
        self.armed: set = set()
        self.held: set = set()
        self.dispatched: set = set()
        # Whether a metadata build hands the loads to the workers.
        self.dispatches = True
        self.queries: list = []
        self.bound = None

    def load_lanes(self):
        return LoadLanes(self.width, self.depth, len(self.held))

    def bind_parked_load_limit(self, limit):
        self.bound = limit

    def load_takes_lane(self, seq, num_hbm_tokens, joint=None):
        return seq.id in self.armed and seq.id not in self.covered

    def get_num_new_matched_tokens(self, seq):
        self.queries.append(seq.id)
        if seq.id in self.loads:
            self.armed.add(seq.id)
            return 8, True
        self.armed.discard(seq.id)
        return 0, False

    def update_state_after_alloc(self, seq):
        if seq.id in self.armed:
            self.held.add(seq.id)

    def should_park_for_load_after_alloc(self, seq):
        if seq.id in self.covered:  # `hbm_satisfies_after_alloc`
            self.armed.discard(seq.id)
            self.held.discard(seq.id)
        return seq.id in self.held

    def build_connector_meta(self):
        if self.dispatches:
            self.dispatched |= self.held

    def cancel_pending_load(self, seq):
        self.armed.discard(seq.id)
        if seq.id not in self.dispatched:
            self.held.discard(seq.id)

    def cancel_undispatched_load(self, seq):
        if seq.id in self.held and seq.id not in self.dispatched:
            self.held.discard(seq.id)
            return True
        return False

    def request_finished(self, seq):
        self.held.discard(seq.id)

    def should_defer_free(self, seq):
        return False

    def send_finished(self, req_id): ...
    def source_blocks_released(self, seq): ...


def _sched(monkeypatch, tier, *, role="kv_producer", limit="auto", cls=Scheduler, **kw):
    """An engine over `tier`, bounded as ATOM_MAX_PARKED_LOADS=`limit` asks
    (None: unset)."""
    if limit is None:
        monkeypatch.delenv("ATOM_MAX_PARKED_LOADS", raising=False)
    else:
        monkeypatch.setenv("ATOM_MAX_PARKED_LOADS", str(limit))
    config = {
        "num_kvcache_blocks": 200,
        "max_num_seqs": 32,
        "max_num_batched_tokens": 64,
        "max_model_len": 128,
        "kv_transfer_config": _kv_config(role),
    }
    config.update(kw)
    with mock.patch("atom.utils.forward_context.get_kvconnector", return_value=tier):
        return cls(MockConfig(**config))


def _seq(n=16):
    seq = Sequence(list(range(1, n + 1)), 4, sampling_params=SamplingParams())
    seq.arrive_time = time.time()  # as the front end stamps it
    return seq


def _add(sched, tier, n, *, loads=True, tokens=16):
    seqs = [_seq(tokens) for _ in range(n)]
    for seq in seqs:
        if loads:
            tier.loads.add(seq.id)
        sched.add(seq)
    return seqs


def _land(sched, tier, *seqs):
    """Each load is terminal on every stage: its lane frees, and the next pass
    resumes the request."""
    for seq in seqs:
        tier.held.discard(seq.id)
        tier.dispatched.discard(seq.id)
        sched.finished_recving_kv_req_ids.append(seq.id)


def _hand_off(sched):
    """The pass's prefills ran and their requests left this producer."""
    for seq in list(sched.running):
        sched.running.remove(seq)
        sched.block_manager.deallocate(seq)
        seq.status = SequenceStatus.FINISHED


def _scheduled(sched):
    result = sched.schedule()
    scheduled = [] if result is None else list(result[1])
    _hand_off(sched)
    return scheduled


def _parked(seqs):
    return [seq for seq in seqs if seq.status == PARKED]


def _stamped(sched):
    return [seq for seq in sched.waiting if seq.lane_wait_since is not None]


# -- the bound ---------------------------------------------------------------


def test_a_producer_derives_its_bound_from_the_lanes_and_logs_it(monkeypatch, caplog):
    tier = _Tier(width=2, depth=2)
    with caplog.at_level(logging.INFO, logger="atom"):
        sched = _sched(monkeypatch, tier)
    assert sched._parked_load_limit == 8
    assert tier.bound == 8  # for its [OFFLOAD-PERF] statistics
    assert "load lanes width=2 depth=2 L=8 derived" in caplog.text


def test_the_gate_closes_at_l_and_work_without_a_load_is_still_admitted(monkeypatch):
    tier = _Tier()
    sched = _sched(monkeypatch, tier)
    loads = _add(sched, tier, 10)
    hits = _add(sched, tier, 3, loads=False)

    scheduled = _scheduled(sched)

    assert _parked(loads) == loads[:8]
    assert sched._num_parked_remote_kv == 8 and len(tier.held) == 8
    # The two it had no lane for wait in their place, stamped in order, and
    # hold nothing.
    assert list(sched.waiting)[:2] == loads[8:]
    assert _stamped(sched) == loads[8:]
    assert loads[8].lane_wait_since <= loads[9].lane_wait_since
    assert not loads[8].block_table and not loads[9].block_table
    # Behind them, the requests that need no load prefilled in the same pass.
    assert scheduled == [seq.id for seq in hits]


def test_a_stamped_waiter_is_walked_past_unqueried_while_the_lanes_are_held(
    monkeypatch,
):
    tier = _Tier()
    sched = _sched(monkeypatch, tier)
    loads = _add(sched, tier, 10)
    _scheduled(sched)
    queried = len(tier.queries)
    hit = _add(sched, tier, 1, loads=False)[0]

    scheduled = _scheduled(sched)

    assert scheduled == [hit.id]
    assert tier.queries[queried:] == [hit.id]  # no probe, no query for them
    assert _stamped(sched) == loads[8:]


@pytest.mark.parametrize("order", ["fcfs", "cached_first"])
def test_a_freed_lane_goes_to_the_oldest_waiter(monkeypatch, order):
    monkeypatch.setenv("ATOM_PREFILL_ORDER", order)
    tier = _Tier()
    sched = _sched(monkeypatch, tier)
    loads = _add(sched, tier, 8)
    # Under cached_first the order would admit the shortest first: the later
    # arrival is the shorter.
    first = _add(sched, tier, 1, tokens=24)[0]
    _scheduled(sched)
    assert _stamped(sched) == [first]
    later = _add(sched, tier, 1, tokens=16)[0]
    _scheduled(sched)
    assert _stamped(sched) == [first, later]

    _land(sched, tier, loads[0])
    scheduled = _scheduled(sched)

    assert scheduled == [loads[0].id]  # the landed load resumes
    assert first.status == PARKED and first.lane_wait_since is None
    assert later.status == WAITING and _stamped(sched) == [later]

    _land(sched, tier, loads[1])
    _scheduled(sched)
    assert later.status == PARKED and _stamped(sched) == []


def test_set_aside_order_holds_across_passes(monkeypatch):
    tier = _Tier()
    sched = _sched(monkeypatch, tier)
    _add(sched, tier, 8)
    waiters = _add(sched, tier, 4)
    for _ in range(3):
        _scheduled(sched)
        assert _stamped(sched) == waiters
        assert list(sched.waiting)[:4] == waiters


@pytest.mark.parametrize("limit", [None, "", 0, -1])
def test_the_bound_is_off_unless_asked(monkeypatch, limit):
    """Opt-in: unset, 0 and -1 keep the seats alone, as before the bound."""
    tier = _Tier()
    sched = _sched(monkeypatch, tier, limit=limit)
    loads = _add(sched, tier, 10)

    _scheduled(sched)

    assert sched._parked_load_limit == 0 and tier.bound is None
    assert _parked(loads) == loads
    assert _stamped(sched) == []


def test_a_set_bound_is_logged_as_set(monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger="atom"):
        sched = _sched(monkeypatch, _Tier(), limit=12)
    assert sched._parked_load_limit == 12
    assert "load lanes width=2 depth=2 L=12 set" in caplog.text


def test_the_seat_check_still_stops_admission_behind_the_lanes(monkeypatch):
    tier = _Tier()
    sched = _sched(monkeypatch, tier, max_num_seqs=4)
    loads = _add(sched, tier, 6)

    _scheduled(sched)

    # Four seats bind before eight lanes do, exactly as without the lanes.
    assert _parked(loads) == loads[:4]
    assert _stamped(sched) == []


def test_a_set_bound_applies_on_an_engine_that_is_no_producer(monkeypatch):
    tier = _Tier()
    sched = _sched(monkeypatch, tier, role="kv_both", limit=3)
    loads = _add(sched, tier, 5)

    _scheduled(sched)

    assert sched._parked_load_limit == 3
    assert _parked(loads) == loads[:3]
    assert _stamped(sched) == loads[3:]


# -- what the bound leaves alone ------------------------------------------------


def test_auto_bounds_no_consumer_and_says_so(monkeypatch, caplog):
    """A P/D consumer's receives are not tier loads: "auto" bounds nothing on
    one, and the log says why rather than dropping the ask silently."""
    tier = _Tier()
    with caplog.at_level(logging.INFO, logger="atom"):
        sched = _sched(monkeypatch, tier, role="kv_consumer")
    loads = _add(sched, tier, 10)

    _scheduled(sched)

    assert sched._parked_load_limit == 0
    assert _parked(loads) == loads
    assert "ATOM_MAX_PARKED_LOADS=auto ignored" in caplog.text


class _Receiver(_Tier):
    """A P/D receive leg: it counts no lanes (the base answer)."""

    load_lanes = KVConnectorSchedulerBase.load_lanes
    bind_parked_load_limit = KVConnectorSchedulerBase.bind_parked_load_limit


@pytest.mark.parametrize("cls", [Scheduler, DecodeScheduler])
def test_a_connector_without_lanes_is_never_bounded(monkeypatch, caplog, cls):
    tier = _Receiver()
    with caplog.at_level(logging.INFO, logger="atom"):
        sched = _sched(monkeypatch, tier, role="kv_consumer", limit=4, cls=cls)
    assert sched._parked_load_limit == 0
    assert "ATOM_MAX_PARKED_LOADS=4 ignored" in caplog.text
    if cls is Scheduler:
        loads = _add(sched, tier, 6)
        _scheduled(sched)
        assert _parked(loads) == loads


def test_no_connector_no_bound(monkeypatch):
    monkeypatch.setenv("ATOM_MAX_PARKED_LOADS", "4")
    sched = Scheduler(MockConfig())
    assert sched.kv_connector is None and sched._parked_load_limit == 0


@pytest.mark.parametrize("limit", [-2, "eight", "1.5"])
def test_a_bound_neither_auto_nor_an_integer_from_minus_one_is_refused(
    monkeypatch, limit
):
    with pytest.raises(ValueError, match="ATOM_MAX_PARKED_LOADS"):
        _sched(monkeypatch, _Tier(), limit=limit)


# -- aborts ------------------------------------------------------------------------


def test_an_undispatched_abort_frees_its_lane_once(monkeypatch):
    tier = _Tier()
    tier.dispatches = False
    sched = _sched(monkeypatch, tier)
    loads = _add(sched, tier, 10)
    _scheduled(sched)
    waiter = loads[9]
    assert sched.abort_request(waiter.id)  # set aside: it held nothing
    assert len(tier.held) == 8 and sched._num_parked_remote_kv == 8

    assert sched.abort_request(loads[0].id)
    assert len(tier.held) == 7 and sched._num_parked_remote_kv == 7

    _scheduled(sched)

    # One lane freed, one waiter admitted.
    assert loads[8].status == PARKED
    assert len(tier.held) == 8 and sched._num_parked_remote_kv == 8


# -- the waiters' place --------------------------------------------------------------


def test_the_prefillable_probe_walks_past_waiters_while_the_lanes_are_held(
    monkeypatch,
):
    tier = _Tier()
    sched = _sched(monkeypatch, tier)
    # Every lane is held by loads whose requests are not in the probe's way
    # (parked ones in front would each count as an entry it examined).
    tier.held.update(range(1000, 1008))
    _add(sched, tier, 6)
    _scheduled(sched)
    assert len(_stamped(sched)) == 6
    assert not sched._can_admit_head_prefill()  # only waiters for a lane

    _add(sched, tier, 1, loads=False)
    assert sched._can_admit_head_prefill()

    sched.waiting.pop()
    tier.held.clear()  # the lanes free: the waiter at the head is admittable
    assert sched._can_admit_head_prefill()


def test_the_short_lane_keeps_nothing_for_a_waiter_while_the_lanes_are_held(
    monkeypatch,
):
    monkeypatch.setenv("ATOM_PREFILL_ORDER", "cached_first")
    monkeypatch.setenv("ATOM_PREFILL_SHORT_LANE", "0.5")
    tier = _Tier()
    sched = _sched(monkeypatch, tier)
    _add(sched, tier, 8)
    _add(sched, tier, 1)
    _scheduled(sched)
    _add(sched, tier, 1, loads=False, tokens=8)

    # The waiter heads the order, but Phase 2 walks past it: what is kept is
    # the short request's, not the whole share a head past the wait takes.
    assert sched._short_lane_reserve(64) == 8


class _ProbedTier(_Tier):
    """`_Tier` with the pin-free estimate `cached_first` ranks by."""

    def tier_probe(self, seq, num_hbm_tokens):
        return 8 if seq.id in self.loads else 0


def test_the_short_lane_keeps_one_unit_for_a_waiter_once_a_lane_frees(monkeypatch):
    """With a lane free the waiter at the head parks for its load, computing
    nothing in the pass: the running long prefill keeps the budget but the one
    aligned unit Phase 2 needs to admit the waiter, not the lane's share."""
    monkeypatch.setenv("ATOM_PREFILL_ORDER", "cached_first")
    monkeypatch.setenv("ATOM_PREFILL_SHORT_LANE", "0.5")
    tier = _ProbedTier()
    tier.dispatches = False  # undispatched: an abort frees the lane
    sched = _sched(
        monkeypatch,
        tier,
        limit=2,
        max_model_len=4096,
        max_num_batched_tokens=512,
        num_kvcache_blocks=1200,
    )
    loads = _add(sched, tier, 2)
    long_prefill = _add(sched, tier, 1, loads=False, tokens=2000)[0]
    waiter = _add(sched, tier, 1)[0]
    batch, scheduled = sched.schedule()
    sched.postprocess(
        list(sched.running),
        ScheduledBatchOutput(
            req_ids=[],
            token_ids=[],
            num_rejected=None,
            num_bonus=None,
            draft_token_ids=None,
        ),
        batch=batch,
    )
    assert long_prefill.id in scheduled and long_prefill.is_partial_prefill
    assert waiter.lane_wait_since is not None
    assert sched.abort_request(loads[0].id)  # a lane frees

    unit = sched._chunk_alignment()
    assert 0 < unit < 256  # the share, 0.5 x 512, is what it kept before
    assert sched._short_lane_reserve(512) == unit
    batch, scheduled = sched.schedule()

    assert waiter.status == PARKED
    assert dict(zip(scheduled, batch.num_scheduled_tokens)) == {
        long_prefill.id: 512 - unit
    }


def test_a_waiter_that_does_not_fit_ranks_last_under_cached_first(monkeypatch):
    """Ranked by its stamp ahead of a request that fits, a waiter whose pages
    are no longer there would stop admission (`kv_blocks`) with a lane free:
    it ranks as any request that does not fit, last. One that fits ranks
    first of those ranked by size."""
    monkeypatch.setenv("ATOM_PREFILL_ORDER", "cached_first")
    tier = _Tier()
    tier.dispatches = False
    sched = _sched(
        monkeypatch,
        tier,
        limit=2,
        num_kvcache_blocks=20,
        max_model_len=128,
        max_num_batched_tokens=128,
    )
    loads = _add(sched, tier, 2)  # 4 blocks each, and both lanes
    big = _add(sched, tier, 1, tokens=72)[0]  # 18 blocks, and a load
    _scheduled(sched)
    assert _parked(loads) == loads
    # Set aside when it fitted; the pool has filled since (12 blocks free).
    big.lane_wait_since = time.monotonic()
    assert sched.abort_request(loads[0].id)  # a lane frees
    small = _add(sched, tier, 1, loads=False, tokens=8)[0]
    now = time.time()
    assert sched._order_class(big, now, None) == (3, 0)

    scheduled = _scheduled(sched)

    assert small.id in scheduled
    assert big.status == WAITING and not big.block_table
    fitting = _add(sched, tier, 1, tokens=16)[0]
    fitting.lane_wait_since = time.monotonic()
    assert sched._order_class(fitting, now, None) == (2, 0)


def test_a_request_whose_hbm_prefix_covers_the_tier_takes_no_lane(monkeypatch):
    """The lookup arms a load before any HBM probe; asked on the prefix it
    would keep, the tier says none, so with every lane held it prefills now
    instead of waiting for a lane it would give back at once."""
    tier = _Tier()
    sched = _sched(monkeypatch, tier)
    _add(sched, tier, 8)
    _scheduled(sched)
    turn = _add(sched, tier, 1)[0]
    tier.covered.add(turn.id)

    assert _scheduled(sched) == [turn.id]

    assert turn.lane_wait_since is None and len(tier.held) == 8


def test_a_burst_of_loads_holds_no_cold_request_back(monkeypatch):
    """A set-aside spends no bypass: a burst of loads arriving with every lane
    held leaves the request behind it as many passes from its prefill as with
    seats alone."""
    passes = {}
    for limit in (-1, 8):
        tier = _Tier()
        tier.dispatches = False
        sched = _sched(
            monkeypatch, tier, limit=limit, max_num_seqs=64, num_kvcache_blocks=2000
        )
        if limit > 0:
            tier.held.update(range(1000, 1008))  # older loads hold every lane
        _add(sched, tier, 40)
        cold = _add(sched, tier, 1, loads=False)[0]
        passes[limit] = 1
        while cold.id not in _scheduled(sched):
            passes[limit] += 1
            assert passes[limit] < 20
    assert passes[8] == passes[-1] == 1


def test_waiters_for_a_held_lane_are_no_forward_work(monkeypatch):
    """`has_forward_work` (DP idle vote): Phase 2 walks past them, and the
    loads holding the lanes land without a forward."""
    tier = _Tier()
    sched = _sched(monkeypatch, tier)
    tier.held.update(range(1000, 1008))
    _add(sched, tier, 3)
    _scheduled(sched)
    assert len(_stamped(sched)) == 3
    assert not sched.has_forward_work()

    tier.held.clear()
    assert sched.has_forward_work()


# -- early loads -----------------------------------------------------------------


class _EarlyTier(_Tier):
    supports_early_load = True
    chunk_size = 4

    def lookup_ready(self, seq):
        return True


class _Holding:
    """A prefill delayer that holds prefill until told otherwise."""

    is_local = False
    max_queue_ms = None
    kv_high_watermark = 0.9
    rank_prefill_costs: tuple = ()

    def __init__(self):
        self.allow = False

    def protects_decode(self, running_decode_batch):
        return False

    def should_allow_prefill(self, **_):
        return PrefillDecision(allow=self.allow, prefillable_ranks=1)

    def notify_prefill_executed(self): ...


def test_early_loads_leave_the_last_lane_and_wait_behind_a_waiter(monkeypatch):
    monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", "0")
    monkeypatch.setenv("ATOM_OFFLOAD_EARLY_LOAD_KV_WATERMARK", "1.0")
    monkeypatch.setenv("ATOM_OFFLOAD_EARLY_LOAD_MAX_FRAC", "1.0")
    tier = _EarlyTier()
    sched = _sched(monkeypatch, tier)
    delayer = _Holding()
    sched.set_prefill_delayer(delayer)
    loads = _add(sched, tier, 10)

    _scheduled(sched)  # HOLD: early loads only

    assert _parked(loads) == loads[:7]
    assert sched._early_load.skips["load_lanes"] == 1

    delayer.allow = True
    _scheduled(sched)  # FIRE: admission takes the last lane, then sets aside
    assert loads[7].status == PARKED
    assert _stamped(sched) == loads[8:]

    _land(sched, tier, loads[0])
    delayer.allow = False
    _scheduled(sched)  # HOLD: no early load ahead of the waiters
    assert _stamped(sched) == loads[8:]
    assert len(tier.held) == 7

    delayer.allow = True
    _scheduled(sched)
    assert loads[8].status == PARKED and _stamped(sched) == [loads[9]]


# -- metrics -----------------------------------------------------------------------


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("atom.metrics.scheduler.time.perf_counter", lambda: now[0])
    return now


def _samples(registry, name, label):
    values = {
        reason: registry.get_sample_value(name, {**LABELS, label: reason})
        for reason in ADMISSION_STOP_REASONS
    }
    return {reason: n for reason, n in values.items() if n}


def test_the_wait_for_a_lane_is_counted_as_load_parked_cap(monkeypatch, clock):
    tier = _Tier()
    sched = _sched(monkeypatch, tier)
    registry = CollectorRegistry()
    sched.metrics = SchedulerMetrics(admission=True, registry=registry)
    _add(sched, tier, 9)

    _scheduled(sched)
    clock[0] += 2.0
    sched.stop_charging_admission_gates()

    stops = "atom:prefill_admission_stops_total"
    gates = "atom:prefill_admission_gate_seconds_total"
    assert _samples(registry, stops, "reason") == {"load_parked_cap": 1}
    assert _samples(registry, gates, "gate") == {"load_parked_cap": 2.0}


def test_the_backpressure_line_reports_the_lanes(monkeypatch, caplog):
    tier = _Tier()
    sched = _sched(monkeypatch, tier)
    _add(sched, tier, 9)
    sched._schedule_tick = 999
    with caplog.at_level(logging.INFO, logger="atom"):
        _scheduled(sched)
    assert "PD backpressure: parked=8" in caplog.text
    assert "lanes=8/8" in caplog.text


# -- the tier's own count ------------------------------------------------------------


def _tier(monkeypatch, role="kv_both", pp=2):
    monkeypatch.setenv("OFFLOAD_LOAD_WORKERS", "2")
    connector = _dense_scheduler(monkeypatch, role)
    connector._config.pipeline_parallel_size = pp
    return connector


def test_the_tier_counts_a_lane_from_admission_to_the_terminal(monkeypatch):
    connector = _tier(monkeypatch)
    assert connector.load_lanes() == LoadLanes(width=2, depth=2, in_flight=0)
    seq = _load_seq(1, num_prompt_tokens=16)
    _arm_load(connector, seq, hbm=0, lmcache=16)
    assert connector.load_lanes().in_flight == 1  # queued for dispatch

    connector.build_connector_meta()
    operation = connector._active_load_operations[str(seq.id)][1]
    assert isinstance(operation, LoadOperationId)
    assert connector.load_lanes().in_flight == 1  # in the workers' hands

    assert connector.load_finished(operation)
    assert connector.load_lanes().in_flight == 0


def test_the_tier_counts_each_request_once_wherever_its_load_waits(monkeypatch):
    connector = _tier(monkeypatch)
    queued, handoff, renewing = (_load_seq(i, num_prompt_tokens=16) for i in (1, 2, 3))
    _arm_load(connector, queued)
    connector._handoff_loads.add(str(handoff.id))  # prefilling its head first
    connector._pending_loads = {str(renewing.id): renewing}  # renewal parked
    connector._handoff_loads.add(str(queued.id))
    assert connector.load_lanes().in_flight == 3

    connector._begin_load_lifecycle(queued)  # as its admission did
    connector.cancel_pending_load(queued)
    assert connector.load_lanes().in_flight == 2


def test_a_tier_that_loads_nothing_has_no_lanes(monkeypatch):
    assert _tier(monkeypatch, role="kv_producer").load_lanes() is None


def test_the_tier_reports_its_lanes_once_bound(monkeypatch):
    connector = _tier(monkeypatch)
    _arm_load(connector, _load_seq(1, num_prompt_tokens=16))
    assert "load_lanes_limit" not in connector.get_statistics()

    connector.bind_parked_load_limit(8)

    statistics = connector.get_statistics()
    assert statistics["load_lanes_in_flight"] == 1
    assert statistics["load_lanes_limit"] == 8


def _clocked_tier(monkeypatch, limit):
    """`_tier` under a bound, its holds timed on a clock the test moves."""
    connector = _tier(monkeypatch)
    clock = [1000.0]
    connector._lane_clock = lambda: clock[0]
    connector.bind_parked_load_limit(limit)
    return connector, clock


def test_the_tier_times_its_lanes_under_a_bound(monkeypatch):
    connector, clock = _clocked_tier(monkeypatch, 1)
    seq = _load_seq(1, num_prompt_tokens=16)  # two blocks
    _arm_load(connector, seq)
    connector.build_connector_meta()  # samples, then dispatches
    clock[0] += 0.5  # half a second at the bound
    operation = connector._active_load_operations[str(seq.id)][1]
    assert connector.load_finished(operation)

    statistics = connector.get_statistics()

    assert statistics["load_lanes_in_flight"] == 0
    assert statistics["load_lanes_blocks"] == 0
    assert statistics["load_lanes_hold_n"] == 1
    assert statistics["load_lanes_hold_ms"] == 500
    assert statistics["load_lanes_hold_max_ms"] == 500
    for key, value in (
        ("sampled_ms", 500),
        ("held_ms", 500),
        ("full_ms", 500),
        ("blocks_ms", 1000),
        ("stale", 0),
    ):
        assert statistics[f"load_lanes_{key}"] == value, key


def test_a_lane_held_past_the_stale_limit_stops_counting(monkeypatch, caplog):
    """A terminal report lost on its way back would keep its lane for good:
    past `_LANE_HOLD_STALE_S` the hold is warned about once and not counted."""
    connector, clock = _clocked_tier(monkeypatch, 8)
    seq = _load_seq(1, num_prompt_tokens=16)
    _arm_load(connector, seq)
    connector.build_connector_meta()
    assert connector.load_lanes().in_flight == 1
    clock[0] += connector._LANE_HOLD_STALE_S - 1
    assert connector.load_lanes().in_flight == 1
    clock[0] += 2

    with caplog.at_level(logging.WARNING, logger="atom"):
        assert connector.load_lanes().in_flight == 0
        clock[0] += 5
        assert connector.load_lanes().in_flight == 0

    assert caplog.text.count("load lane held") == 1
    assert connector.get_statistics()["load_lanes_stale"] == 1
    # The report that does come ends the hold like any other.
    operation = connector._active_load_operations[str(seq.id)][1]
    assert connector.load_finished(operation)
    statistics = connector.get_statistics()
    assert statistics["load_lanes_hold_n"] == 1
    assert statistics["load_lanes_in_flight"] == 0


def test_a_hold_presumed_lost_that_ends_says_it_was_slow(monkeypatch, caplog):
    """The stale mark cannot tell a lost report from a slow load (a joint
    load may wait up to the Store's 300 s save-abandon window for its image):
    a hold past the mark that ends after all is logged as such, apart from
    the warning, and counted in `stale_ended`. A hold that never ends stays
    `stale` alone; a hold that ends before the mark is neither."""
    connector, clock = _clocked_tier(monkeypatch, 8)
    slow, lost, quick = (_load_seq(i, num_prompt_tokens=16) for i in (1, 2, 3))
    for seq in (slow, lost, quick):
        _arm_load(connector, seq)
    connector.build_connector_meta()
    operations = {
        seq.id: connector._active_load_operations[str(seq.id)][1]
        for seq in (slow, lost, quick)
    }
    assert connector.load_finished(operations[quick.id])
    assert connector.load_lanes().in_flight == 2

    with caplog.at_level(logging.WARNING, logger="atom"):
        clock[0] += connector._LANE_HOLD_STALE_S + 1
        assert connector.load_lanes().in_flight == 0
        clock[0] += 120
        assert connector.load_finished(operations[slow.id])
        statistics = connector.get_statistics()

    assert caplog.text.count("load lane held") == 2  # each warned once
    messages = [record.getMessage() for record in caplog.records]
    ended = [message for message in messages if "presumed lost" in message]
    assert ended == [
        (
            f"load lane of request {slow.id}, presumed lost at the 60 s stale mark, "
            "ended after 181 s: a late terminal report or a cancel, not a lost one"
        )
    ]
    assert statistics["load_lanes_stale"] == 2
    assert statistics["load_lanes_stale_ended"] == 1  # `lost` never ended
    assert statistics["load_lanes_hold_n"] == 2
    assert statistics["load_lanes_hold_max_ms"] == 181_000
    assert statistics["load_lanes_in_flight"] == 0


def test_the_tier_takes_a_lane_where_its_decision_after_allocation_loads(
    monkeypatch,
):
    """`load_takes_lane` is `should_park_for_load_after_alloc` asked before
    the allocation, on the HBM prefix it would keep, changing nothing."""
    connector = _tier(monkeypatch)
    connector._min_load_tokens = 8
    seq = _load_seq(1, num_prompt_tokens=64)
    connector._load_specs[str(seq.id)] = spec = LoadSpec(
        hbm_cached_tokens=0, lmcache_cached_tokens=48, can_load=False
    )
    cases = {
        0: True,  # aligned, 48 tokens to load
        16: True,  # aligned, 32
        28: True,  # off the 8-token chunk grid: a hand-off to 32, then 16
        44: False,  # a hand-off to 48 would leave nothing to load
        48: False,  # HBM covers the tier's hit
        56: False,  # and more
    }
    for hbm, takes in cases.items():
        assert connector.load_takes_lane(seq, hbm) is takes, hbm
        assert (spec.hbm_cached_tokens, spec.lmcache_cached_tokens) == (0, 48)
        assert not connector._handoff_loads and not connector._reqs_need_recv
    connector._min_load_tokens = 24
    assert not connector.load_takes_lane(seq, 32)  # 16: too little to load
    assert not connector.load_takes_lane(_load_seq(2), 0)  # no load armed


def test_k3_takes_a_lane_exactly_where_its_joint_rule_loads():
    """A hybrid loads only to the joint boundary both legs reach
    (`per_req_cache_state_boundary` when there is none): the same rule,
    asked on the boundary `record_allocation` would commit."""
    from atom.kv_transfer.offload.hybrid.kimi_k3.connector import (
        KimiK3OffloadScheduler,
    )

    k3 = KimiK3OffloadScheduler.__new__(KimiK3OffloadScheduler)
    k3.chunk_size = 256
    k3._do_load = True
    k3._min_load_tokens = 256

    def hybrid(hbm, joint=0, kv=0, claimed=0):
        return SimpleNamespace(
            id=1,
            has_per_req_cache=True,
            num_cached_tokens=hbm,
            offload_joint=OffloadJointRecord(
                boundary_tokens=joint, kv_tokens=kv, claim_tokens=claimed
            ),
        )

    cases = [
        hybrid(512),  # no joint: HBM covers what the state can resume from
        hybrid(512, joint=256),
        hybrid(300, joint=1024),  # unaligned start
        hybrid(512, joint=9000),  # boundary past the lookup
        hybrid(512, joint=1000, kv=1024),
        hybrid(0, joint=5120, kv=5120, claimed=4096),
        hybrid(0, joint=4096, kv=4096, claimed=4096),  # already resident
    ]
    decided = []
    for seq in cases:
        k3._load_specs = {"1": LoadSpec(0, 8192, False)}
        spec = k3._load_specs["1"]
        takes = k3.load_takes_lane(seq, seq.num_cached_tokens, seq.offload_joint)
        assert (spec.hbm_cached_tokens, spec.lmcache_cached_tokens) == (0, 8192)
        loads, *_ = k3._decide_load_after_alloc(seq, spec)
        assert takes is loads
        decided.append(loads)
    assert decided == [False, False, False, False, True, True, False]


def test_the_shells_answer_for_the_tier_they_wrap(monkeypatch):
    connector = _tier(monkeypatch)
    shell = LMCacheOffloadConnectorScheduler.__new__(LMCacheOffloadConnectorScheduler)
    shell._impl = connector
    multi = MultiConnectorScheduler.__new__(MultiConnectorScheduler)
    multi._connectors = [SimpleNamespace(is_offload=False), shell]
    assert multi.load_lanes() == shell.load_lanes() == connector.load_lanes()

    multi.bind_parked_load_limit(8)
    assert connector._parked_load_limit == 8

    seq = _load_seq(1, num_prompt_tokens=16)
    _arm_load(connector, seq, lmcache=16)
    assert multi.load_takes_lane(seq, 0) and shell.load_takes_lane(seq, 0)
    assert not multi.load_takes_lane(seq, 16) and not shell.load_takes_lane(seq, 16)

    multi._connectors = [SimpleNamespace(is_offload=False)]
    assert multi.load_lanes() is None
    assert multi.load_takes_lane(seq, 16)  # cannot tell: gated
    shell._impl = SimpleNamespace()
    assert shell.load_lanes() is None
    assert shell.load_takes_lane(seq, 16)


# -- the chunked tier's own decisions, end to end --------------------------------------


class _Lookup:
    """A tier holding `hits[first token]` tokens of any prompt starting there."""

    def __init__(self):
        self.hits = {}

    def lookup(self, token_ids, lookup_id):
        return self.hits.get(token_ids[0], 0)

    def clear_lookup_status(self, lookup_id):
        pass


def _dense_tier(monkeypatch):
    """`DenseOffloadScheduler` -- the chunked tier's query, allocation and
    dispatch code -- over a stub lookup: 8-token chunks over 4-token blocks,
    PP2, one load worker."""
    monkeypatch.setattr(
        offcfg, "build_lmcache_config", lambda _c=None: SimpleNamespace(chunk_size=8)
    )
    monkeypatch.setattr(offcfg, "build_lmcache_metadata", lambda *_a: object())
    config = with_min_load(
        SimpleNamespace(
            kv_transfer_config={"kv_role": "kv_both"},
            kv_cache_block_size=4,
            decode_context_parallel_size=1,
            tensor_parallel_size=1,
            kv_progress_doorbell_addr=None,
            pipeline_parallel_size=2,
        )
    )
    connector = DenseOffloadScheduler(config)
    lookup = _Lookup()
    connector._lookup_client = as_lookup_client(lookup)
    connector._min_load_tokens = 8
    return connector, lookup


def _dense_engine(monkeypatch, connector, limit):
    monkeypatch.setenv("ATOM_MAX_PARKED_LOADS", str(limit))
    monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", "8")
    config = MockConfig(
        enable_prefix_caching=True,
        num_kvcache_blocks=200,
        max_num_seqs=32,
        max_num_batched_tokens=256,
        max_model_len=256,
        kv_transfer_config={"kv_connector": "lmcache_offload", "kv_role": "kv_both"},
    )
    with mock.patch(
        "atom.utils.forward_context.get_kvconnector", return_value=connector
    ):
        engine = Scheduler(config)
    connector.bind_block_manager(engine.block_manager)
    return engine


def _prompt(*runs):
    """A prompt of the token runs `(first, n)`, back to back."""
    tokens = [token for first, n in runs for token in range(first, first + n)]
    return Sequence(tokens, 4, sampling_params=SamplingParams(max_tokens=1))


def _computed(engine, seq):
    """`seq` prefilled whole here and finished: its prefix is in HBM."""
    engine.add(seq)
    result = engine.schedule()
    assert result is not None and seq.id in result[1]
    engine.block_manager.hash_blocks(seq, seq.num_prompt_tokens)
    seq.num_cached_tokens = seq.num_prompt_tokens
    engine.running.remove(seq)
    seq.status = SequenceStatus.FINISHED
    engine.block_manager.deallocate(seq)
    engine.kv_connector.request_finished(seq)


def _hold_both_lanes(engine, lookup):
    blockers = [_prompt((2000, 48)), _prompt((3000, 48))]
    lookup.hits.update({2000: 32, 3000: 32})
    for seq in blockers:
        engine.add(seq)
    engine.schedule()
    assert [seq.status for seq in blockers] == [PARKED, PARKED]
    assert engine.kv_connector.load_lanes().in_flight == 2
    return blockers


@pytest.mark.parametrize("limit", [-1, 2])
def test_a_next_turn_on_its_hbm_prefix_prefills_with_every_lane_held(
    monkeypatch, limit
):
    """The commonest request of all on a producer: the next turn over a
    prefix this producer computed, and saved. Its lookup arms a load before any
    HBM probe; the allocation drops it (`hbm_satisfies_after_alloc`). With both
    lanes held it prefills in the same pass on its HBM prefix, as without the
    bound, instead of waiting for a lane it would give back at once."""
    connector, lookup = _dense_tier(monkeypatch)
    engine = _dense_engine(monkeypatch, connector, limit)
    _computed(engine, _prompt((1000, 32)))
    lookup.hits[1000] = 32  # the tier holds what HBM holds
    _hold_both_lanes(engine, lookup)
    turn = _prompt((1000, 32), (5000, 16))
    engine.add(turn)

    result = engine.schedule()

    assert result is not None and turn.id in result[1]
    assert turn.num_cached_tokens == 32 and turn.lane_wait_since is None
    assert connector.load_lanes().in_flight == 2
    assert connector._perf_counters["skip_hbm_satisfies_after_alloc"] == 1


def test_a_load_past_the_hbm_prefix_still_waits_for_a_lane(monkeypatch):
    connector, lookup = _dense_tier(monkeypatch)
    engine = _dense_engine(monkeypatch, connector, 2)
    _computed(engine, _prompt((1000, 32)))
    lookup.hits[1000] = 48  # 16 tokens past what HBM holds
    blockers = _hold_both_lanes(engine, lookup)
    turn = _prompt((1000, 48), (5000, 16))
    engine.add(turn)

    for _ in range(3):  # any number of passes while both loads run
        result = engine.schedule()
        assert result is None or turn.id not in result[1]
    assert turn.status == WAITING and turn.lane_wait_since is not None
    assert not turn.block_table

    operation = connector._active_load_operations[str(blockers[0].id)][1]
    engine._update_from_kv_xfer_finished(
        KVConnectorOutput(finished_loading={operation})
    )
    engine.schedule()
    assert turn.status == PARKED and turn.lane_wait_since is None
    assert connector.load_lanes().in_flight == 2


def test_a_preempted_hand_off_gives_its_lane_back(monkeypatch):
    """A hand-off (an HBM prefix off the chunk grid prefills to the boundary,
    then loads) holds a lane while it prefills. Preempted there, it gives the
    lane back: held, it would bar its own re-admission for good at L = 1."""
    connector, lookup = _dense_tier(monkeypatch)
    engine = _dense_engine(monkeypatch, connector, 1)
    _computed(engine, _prompt((1000, 12)))  # three blocks: off the 8-token grid
    lookup.hits[1000] = 40
    turn = _prompt((1000, 12), (6000, 36))
    engine.add(turn)
    result = engine.schedule()
    assert turn.id in result[1]  # its hand-off prefill
    sid = str(turn.id)
    assert sid in connector._handoff_loads
    assert connector.load_lanes().in_flight == 1

    engine.running.remove(turn)
    assert engine.preempt(turn)

    assert sid not in connector._handoff_loads
    assert connector.load_lanes().in_flight == 0
    result = engine.schedule()
    assert result is not None and turn.id in result[1]  # its hand-off again
    assert turn.lane_wait_since is None


def test_lmcache_mp_and_dsv4_count_no_lanes():
    """lmcache_mp's server queues its own loads; DSV4 keeps the base answer."""
    from atom.kv_transfer.offload.hybrid.dsv4.connector import DSV4OffloadScheduler

    impl = mp_scheduler.LMCacheMPConnectorScheduler
    assert impl.__new__(impl).load_lanes() is None
    shell = mp_connector.LMCacheMPConnectorScheduler.__new__(
        mp_connector.LMCacheMPConnectorScheduler
    )
    shell._impl = None
    assert shell.load_lanes() is None
    assert DSV4OffloadScheduler.load_lanes is KVConnectorSchedulerBase.load_lanes


# -- a replay of the lanes in simulated time ------------------------------------------


def _arrivals(seconds, rate, period, seed):
    """Poisson arrivals of requests that each need a load, with its service on
    each stage: stage 1's drawn like the 12-22 arm C stage-1 loads (median
    140 ms, p90 605 ms), stage 0's the same load at its measured 0.63 of that
    (1.29 against 2.00 busy s/s at one load rate), and when in the batch period
    after stage 0 stage 1 takes it."""
    rng = random.Random(seed)
    sigma = math.log(0.605 / 0.140) / 1.2816
    arrivals, now = [], rng.expovariate(rate)
    while now < seconds:
        stage1 = rng.lognormvariate(math.log(0.140), sigma)
        arrivals.append((now, 0.63 * stage1, stage1, rng.uniform(0.0, period)))
        now += rng.expovariate(rate)
    return arrivals


def _replay(monkeypatch, limit, arrivals, *, seconds, period, width=2):
    """A producer's passes every `period` s over `arrivals`, its PP2 workers
    each running a load on the first of their `width` load threads to free, in
    dispatch order; a load is terminal once both stages ran it, and the next
    pass sees it. Returns the loads landed per second and the most requests
    holding a lane, and parked, at once."""
    tier = _Tier(width=width, depth=2)
    tier.dispatches = False  # handed to the threads below instead
    sched = _sched(
        monkeypatch, tier, limit=limit, max_num_seqs=512, num_kvcache_blocks=8192
    )
    threads = [[0.0] * width, [0.0] * width]
    by_id, terminal = {}, {}
    now, landed, held, parked, k = 0.0, 0, 0, 0, 0
    while now < seconds:
        while k < len(arrivals) and arrivals[k][0] <= now:
            (seq,) = _add(sched, tier, 1)
            by_id[seq.id] = (seq, arrivals[k])
            k += 1
        done = [sid for sid, end in terminal.items() if end <= now]
        for sid in done:
            del terminal[sid]
        _land(sched, tier, *(by_id[sid][0] for sid in done))
        landed += len(done)
        _scheduled(sched)
        held = max(held, len(tier.held))
        parked = max(parked, sched._num_parked_remote_kv)
        # This pass's metadata hands its new loads to the workers.
        for sid in sorted(tier.held - tier.dispatched):
            _, stage0, stage1, lag = by_id[sid][1]
            end = now
            for stage, start, took in ((0, now, stage0), (1, now + lag, stage1)):
                free = threads[stage]
                i = free.index(min(free))
                free[i] = max(start, free[i]) + took
                end = max(end, free[i])
            terminal[sid] = end
            tier.dispatched.add(sid)
        now += period
    return landed / seconds, held, parked


@pytest.mark.parametrize(
    "rate, kept",
    [
        # What the gate is predicted to leave of the loads (4-5/s): it never
        # binds for long, and lands what parking every request lands.
        (5.0, 0.99),
        # Past the lanes (about 7.4/s here), as in arm C: at most L hold a lane
        # and the lanes stay near their rate (0.93 of it over six seeds at
        # this pass period; 0.99 at 0.15 s; 0.98 with L = 12).
        (12.0, 0.85),
    ],
)
def test_a_replay_holds_l_and_keeps_the_lanes_busy(monkeypatch, rate, kept):
    arrivals = _arrivals(60.0, rate, 0.25, seed=1)
    seats, held_seats, _ = _replay(monkeypatch, -1, arrivals, seconds=60.0, period=0.25)
    landed, held, parked = _replay(
        monkeypatch, "auto", arrivals, seconds=60.0, period=0.25
    )

    assert seats > 0.6 * min(rate, 7.4)  # the replay lands loads at all
    assert held <= 8 and parked <= 8
    if rate > 7.4:
        assert held_seats > 100  # without the bound the workers' queue grows
    assert landed >= kept * seats


# -- the lanes on /metrics ------------------------------------------------------


def _scrape(*rank_metrics):
    """The unlabelled series `/metrics` serves for these ranks' metric pushes,
    through the engine's DP aggregation (`LLMEngine.get_metrics_statistics`)."""
    from aiter_stub import stubbed_aiter
    from prometheus_client.parser import text_string_to_metric_families

    from atom.entrypoints.openai.metrics_setup import create_metrics_exporter

    with stubbed_aiter():
        from atom.model_engine.llm_engine import LLMEngine

    engine = SimpleNamespace(
        core_mgr=SimpleNamespace(
            latest_metrics=dict(enumerate(rank_metrics)),
            get_dp_router_statistics=dict,
        )
    )
    exporter, _, _ = create_metrics_exporter()
    exporter.update(LLMEngine.get_metrics_statistics(engine))
    return {
        sample.name: sample.value
        for family in text_string_to_metric_families(exporter.render().decode())
        for sample in family.samples
        if not sample.labels
    }


def test_the_lanes_reach_the_scrape_under_their_statistics_names(monkeypatch):
    """The gate's readouts are read off the scrape sysprof records every 10 s,
    not only off `[OFFLOAD-PERF]`: each `load_lanes_<key>` a rank pushes
    arrives as `atom:load_lanes_<key>` (a counter's with `_total`), every one
    of them and nothing else, through the engine's aggregation."""
    from queue import Queue

    from atom.model_engine.engine_utility import EngineUtilityHandler

    connector, lookup = _dense_tier(monkeypatch)
    engine = _dense_engine(monkeypatch, connector, 2)
    blockers = _hold_both_lanes(engine, lookup)
    pushed = EngineUtilityHandler(None, Queue(), scheduler=engine).collect_metrics()
    lanes = {
        key: value
        for key, value in pushed["offload"].items()
        if key.startswith("load_lanes_")
    }

    scraped = _scrape(pushed)

    exported = {
        name.removeprefix("atom:").removesuffix("_total"): value
        for name, value in scraped.items()
        if name.startswith("atom:load_lanes_")
    }
    assert exported == lanes
    assert scraped["atom:load_lanes_in_flight"] == 2
    assert scraped["atom:load_lanes_limit"] == 2
    assert scraped["atom:load_lanes_blocks"] == sum(
        len(seq.block_table) for seq in blockers
    )
    assert scraped["atom:load_lanes_stale_total"] == 0


def test_the_ranks_lanes_add_up_and_the_longest_hold_is_any_ranks_longest():
    """Over DP ranks the lanes, bounds and cumulative timings sum, so that a
    gate-closed share reads Δfull / Δsampled over them all; the longest hold is
    the longest of any rank. Where no bound is bound the series read 0."""

    def rank(limit, held, full_ms, longest):
        return {
            "enabled": True,
            "offload": {
                "load_lanes_in_flight": held,
                "load_lanes_limit": limit,
                "load_lanes_sampled_ms": 1000,
                "load_lanes_full_ms": full_ms,
                "load_lanes_hold_n": 4,
                "load_lanes_hold_max_ms": longest,
            },
        }

    scraped = _scrape(rank(8, 8, 600, 700), rank(8, 3, 0, 1200))

    assert scraped["atom:load_lanes_in_flight"] == 11
    assert scraped["atom:load_lanes_limit"] == 16
    assert scraped["atom:load_lanes_full_ms_total"] == 600
    assert scraped["atom:load_lanes_sampled_ms_total"] == 2000
    assert scraped["atom:load_lanes_hold_n_total"] == 8
    assert scraped["atom:load_lanes_hold_max_ms"] == 1200

    unbound = _scrape({"enabled": True, "offload": {"loads_pending": 3}})
    assert unbound["atom:lmcache_loads_pending"] == 3
    assert unbound["atom:load_lanes_limit"] == 0
    assert unbound["atom:load_lanes_in_flight"] == 0
