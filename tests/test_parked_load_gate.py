# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Admission of a P/D producer's offload tier loads, bounded by the tier's load
lanes (`Scheduler._parked_load_limit`, `KVConnectorSchedulerBase.load_lanes`).

A load runs whole on one of the `OFFLOAD_LOAD_WORKERS` load threads of every
PP stage's worker; loads admitted past them only wait in the workers' queue on
their destination blocks. With the bound, a request that needs a load while
every lane is held is set aside in its place, the requests behind it that need
no load are still admitted, and the next lane to free is the oldest waiter's.
"""

import logging
import math
import random
import time
from types import SimpleNamespace
from unittest import mock

import pytest
from conftest import MockConfig
from prometheus_client import CollectorRegistry
from test_dense_offload_connector import _arm_load, _load_seq
from test_dense_offload_connector import _scheduler as _dense_scheduler

from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
from atom.kv_transfer.disaggregation.multi.multi_connector import (
    MultiConnectorScheduler,
)
from atom.kv_transfer.disaggregation.types import LoadLanes, LoadOperationId
from atom.kv_transfer.offload.connector import LMCacheOffloadConnectorScheduler
from atom.kv_transfer.offload.mp import connector as mp_connector
from atom.kv_transfer.offload.mp import scheduler as mp_scheduler
from atom.metrics.scheduler import ADMISSION_STOP_REASONS, SchedulerMetrics
from atom.model_engine.prefill_delayer import PrefillDecision
from atom.model_engine.scheduler import DecodeScheduler, Scheduler
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.sampling_params import SamplingParams

WAITING = SequenceStatus.WAITING
PARKED = SequenceStatus.WAITING_FOR_REMOTE_KVS
LABELS = {"dp_rank": "0", "engine_role": "default"}


def _kv_config(role: str) -> dict:
    """A producer's (or a consumer's) P/D leg beside a Mooncake Store tier."""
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
    load; any other matches nothing here (an HBM hit, or no prefix at all)."""

    is_producer = False
    is_offload = True
    cancels_undispatched_loads = True

    def __init__(self, width=2, depth=2):
        self.width, self.depth = width, depth
        self.loads: set = set()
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


def _sched(monkeypatch, tier, *, role="kv_producer", limit=None, cls=Scheduler, **kw):
    if limit is not None:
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


def test_minus_one_restores_the_seat_bound_alone(monkeypatch):
    tier = _Tier()
    sched = _sched(monkeypatch, tier, limit=-1)
    loads = _add(sched, tier, 10)

    _scheduled(sched)

    assert sched._parked_load_limit == 0 and tier.bound is None
    assert _parked(loads) == loads
    assert _stamped(sched) == []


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


def test_a_consumer_parks_as_before(monkeypatch):
    """A P/D consumer's receives are not tier loads: no bound unless asked."""
    tier = _Tier()
    sched = _sched(monkeypatch, tier, role="kv_consumer")
    loads = _add(sched, tier, 10)

    _scheduled(sched)

    assert sched._parked_load_limit == 0
    assert _parked(loads) == loads


class _Receiver(_Tier):
    """A P/D receive leg: it counts no lanes (the base answer)."""

    load_lanes = KVConnectorSchedulerBase.load_lanes
    bind_parked_load_limit = KVConnectorSchedulerBase.bind_parked_load_limit


@pytest.mark.parametrize("cls", [Scheduler, DecodeScheduler])
def test_a_connector_without_lanes_is_never_bounded(monkeypatch, cls):
    tier = _Receiver()
    sched = _sched(monkeypatch, tier, role="kv_consumer", limit=4, cls=cls)
    assert sched._parked_load_limit == 0
    if cls is Scheduler:
        loads = _add(sched, tier, 6)
        _scheduled(sched)
        assert _parked(loads) == loads


def test_no_connector_no_bound(monkeypatch):
    monkeypatch.setenv("ATOM_MAX_PARKED_LOADS", "4")
    sched = Scheduler(MockConfig())
    assert sched.kv_connector is None and sched._parked_load_limit == 0


def test_a_bound_below_minus_one_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="ATOM_MAX_PARKED_LOADS"):
        _sched(monkeypatch, _Tier(), limit=-2)


# -- replays, aborts --------------------------------------------------------------


def test_a_replay_that_loads_first_waits_for_a_lane_too(monkeypatch):
    tier = _Tier()
    sched = _sched(monkeypatch, tier)
    _add(sched, tier, 8)
    _scheduled(sched)
    replay = _add(sched, tier, 1, loads=False)[0]
    reprobe = sched._reprobe_after_tier_answer

    def replaying(seq, probe, probed):
        probe = reprobe(seq, probe, probed)
        seq.replay_kv_load = seq is replay
        return probe

    monkeypatch.setattr(sched, "_reprobe_after_tier_answer", replaying)

    assert _scheduled(sched) == []

    assert replay.status == WAITING and _stamped(sched) == [replay]
    assert not replay.block_table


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


def test_the_shells_answer_for_the_tier_they_wrap(monkeypatch):
    connector = _tier(monkeypatch)
    shell = LMCacheOffloadConnectorScheduler.__new__(LMCacheOffloadConnectorScheduler)
    shell._impl = connector
    multi = MultiConnectorScheduler.__new__(MultiConnectorScheduler)
    multi._connectors = [SimpleNamespace(is_offload=False), shell]
    assert multi.load_lanes() == shell.load_lanes() == connector.load_lanes()

    multi.bind_parked_load_limit(8)
    assert connector._parked_load_limit == 8

    multi._connectors = [SimpleNamespace(is_offload=False)]
    assert multi.load_lanes() is None
    shell._impl = SimpleNamespace()
    assert shell.load_lanes() is None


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
    landed, held, parked = _replay(monkeypatch, 0, arrivals, seconds=60.0, period=0.25)

    assert seats > 0.6 * min(rate, 7.4)  # the replay lands loads at all
    assert held <= 8 and parked <= 8
    if rate > 7.4:
        assert held_seats > 100  # without the bound the workers' queue grows
    assert landed >= kept * seats
