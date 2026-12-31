# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Prefill admission stops and gate seconds (`atom:prefill_admission_*`), and
request-seconds in deferred free (`atom:requests_deferred_free_seconds`)."""

from collections import deque
from queue import Queue
from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter
from conftest import MockConfig
from prometheus_client import CollectorRegistry

from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
from atom.kv_transfer.disaggregation.blocked_head_walk import BlockedHeadWalk
from atom.kv_transfer.disaggregation.multi import multi_connector
from atom.metrics.scheduler import ADMISSION_STOP_REASONS as REASONS
from atom.metrics.scheduler import DEFERRED_FREE_LEGS as LEGS
from atom.metrics.scheduler import SchedulerMetrics
from atom.model_engine import scheduler as scheduler_module
from atom.model_engine.engine_utility import WEIGHTS_STOPPED_CMD, EngineUtilityHandler
from atom.model_engine.prefill_order import ShortFirstOrder
from atom.model_engine.scheduler import ChunkKind, ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence, SequenceStatus


def _always(answer):
    return lambda *args, **kwargs: answer


class _Connector(KVConnectorSchedulerBase):
    """A connector that matches and holds nothing, but for `overrides`."""

    is_producer = is_offload = False
    get_num_new_matched_tokens = _always((0, False))
    should_defer_free = runs_no_prefill = detach_lookup = _always(False)
    build_connector_meta = update_state_after_alloc = _always(None)
    request_finished = send_finished = source_blocks_released = _always(None)

    def __init__(self, **overrides):
        vars(self).update(overrides)


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("atom.metrics.scheduler.time.perf_counter", lambda: now[0])
    monkeypatch.setattr("atom.metrics.summed_counters.WRITE_INTERVAL_S", 0.0)
    return now


def _sched(**overrides):
    config = {"num_kvcache_blocks": 100, "max_num_seqs": 4, "max_model_len": 128}
    sched = Scheduler(MockConfig(**config | {"max_num_batched_tokens": 64} | overrides))
    registry = CollectorRegistry()
    sched.metrics = SchedulerMetrics(registry=registry)
    return sched, registry


def _seq(n, **kwargs):
    return Sequence(list(range(1, n + 1)), 4, **kwargs)


def _values(registry, name, label):
    """The non-zero series of one family; each value of `label` has one from the
    start."""
    read = {
        sample.labels[label]: sample.value
        for family in registry.collect()
        for sample in family.samples
        if sample.name == f"atom:{name}_total"
    }
    assert set(read) == set(LEGS if label == "leg" else REASONS)
    return {value: number for value, number in read.items() if number}


def _stops(registry):
    return _values(registry, "prefill_admission_stops", "reason")


def _gates(registry):
    return _values(registry, "prefill_admission_gate_seconds", "gate")


def _gates_a_second_later(clock, sched, registry):
    clock[0] += 1.0
    sched.metrics.report_gates(())
    return _gates(registry)


def _run(sched, *seqs):
    """Admit `seqs` in one pass and give their forward's output: they decode."""
    sched.waiting.extend(seqs)
    batch, _ = sched.schedule()
    ids = [seq.id for seq in sched.running if not seq.is_partial_prefill]
    output = ScheduledBatchOutput(ids, [(999,)] * len(ids), None, None, None)
    sched.postprocess(list(sched.running), output, batch=batch)


def test_gate_seconds_are_written_once_a_second_or_at_their_end(clock, monkeypatch):
    monkeypatch.setattr("atom.metrics.summed_counters.WRITE_INTERVAL_S", 1.0)
    sched, registry = _sched()
    metrics = sched.metrics
    metrics.report_gates(["kv_blocks"])
    clock[0] += 0.25
    metrics.report_gates(["kv_blocks"])  # the first write, at once
    clock[0] += 0.5
    metrics.report_gates(["kv_blocks"])  # the same gates are not even summed
    assert not metrics._admission_sums.unwritten
    metrics.report_gates(["max_num_seqs"])  # other gates: the old one is settled
    assert _gates(registry) == {"kv_blocks": 0.25}
    clock[0] += 0.125
    metrics.report_gates([])
    assert _gates(registry) == {"kv_blocks": 0.75, "max_num_seqs": 0.125}


@pytest.mark.parametrize(
    "seats, owns_slots, stop, gates",
    [
        (4, False, "state_slots", {"pp_inflight", "state_slots"}),
        (1, False, "max_num_seqs", {"pp_inflight", "state_slots", "max_num_seqs"}),
        # A resumed offload load waits with its slots: a full pool is no gate of its.
        (1, True, "max_num_seqs", {"pp_inflight", "max_num_seqs"}),
    ],
)
def test_seats_and_slots_are_gates_of_their_own(clock, seats, owns_slots, stop, gates):
    sched, registry = _sched(max_num_seqs=seats, pool_entries={"state": 1})
    _run(sched, _seq(8, has_per_req_cache=True))
    waiter = _seq(8, has_per_req_cache=True)
    waiter.state_slots = [0] if owns_slots else []
    sched.add(waiter)
    sched.schedule()
    sched.count_skipped_pass("pp_inflight")  # both beside a gate that is neither
    assert _stops(registry) == {stop: 1, "pp_inflight": 1}
    clock[0] += 1.0
    sched.settle_time_counters()  # an idle DP rank's push: it waits as before
    clock[0] += 1.0
    sched.abort_request(waiter.id)  # noticed by the next pass, or a push before it
    (sched.schedule if owns_slots else sched.settle_time_counters)()
    assert _gates_a_second_later(clock, sched, registry) == dict.fromkeys(gates, 2.0)


_HOLD = SimpleNamespace(allow=False, prefillable_ranks=1)
_HELD_TICK = {"PrefillDecision": _HOLD}
_RECEIVE = {"runs_no_prefill": True}
_LOAD = {"_query_connector_prefill_match": True}
_SEATS_PARKED = {"_num_parked_remote_kv": 4}
_NO_CREDIT = SimpleNamespace(check=_always((False, None)), scheduled=_always(None))
_WALK = BlockedHeadWalk()
_COALESCED = {"_local_prefill_coalescing": 1, "_wait_for_inflight_prefix": True}
_LOADS_AFTER_ALL = {"_confirm_remote_load_after_alloc": True}
_DETACHABLE = (None, (0, 0), True)
_KEEPS_BOUNDARY = {
    "_finish_prefill_admission": lambda seq, _: setattr(
        seq.offload_joint, "boundary_tokens", 4
    ),
    "retreat_joint_to_hbm": False,
    "disown_claimed_prefix": False,
}
_FITS_THEN_NOT = iter((False, True))
_STOP_FROM_24_TO_80 = {(24, 80): "token_budget"}
_ENDS_BELOW_ITS_HIT = {
    "replay_until": 80,
    "_waits_below_resume": lambda *_: next(_FITS_THEN_NOT),
    "_budget_stop": lambda *_, start, resume, **__: _STOP_FROM_24_TO_80[start, resume],
}


@pytest.mark.parametrize(
    "reason, answers",
    [
        ("prefill_delay", {"delay_factor": 1.0, "_passed_delay": False}),
        ("max_num_seqs", {"_muse_admission": True, "allow": True, "max_num_seqs": 1}),
        # A held tick: two local prefills, the second out of bypass credit; receives.
        ("prefill_delay", _HELD_TICK),
        ("prefill_delay", _HELD_TICK | {"_prefix_bypass_limit": 0}),
        ("prefill_delay", _HELD_TICK | _RECEIVE),
        ("decode_reserve", _HELD_TICK | _RECEIVE | {"_budget_for_decodes": 0}),
        # A load, a replay's too, needs a parked seat, a receive credit and pages.
        ("load_parked_cap", _LOAD | _SEATS_PARKED),
        ("load_parked_cap", {"replay_kv_load": 1} | _SEATS_PARKED),
        ("decode_reserve", _LOAD | {"pd_admission": _NO_CREDIT}),
        ("kv_blocks", _LOAD | {"_lower_hbm_hit_for_receive": False}),
        ("token_budget", {"_prefill_chunk_for_budget": None}),
        ("token_budget", {"_waits_below_resume": True, "blocked_head_walk": _WALK}),
        # Its allocation waits for the state tier's verdict, or gets no private pages.
        ("tier_lookup", {"_allocate_admitted_prefill": None}),
        ("kv_blocks", {"_allocate_admitted_prefill": False}),
        # Set aside: its lookup, the decode side, or its prefix.
        ("tier_lookup", {"lookup_pending": True}),
        ("decode_not_ready", {"admission_ready": False}),
        ("inflight_prefix_wait", _COALESCED),
        # Taken back after its allocation.
        ("other", _LOADS_AFTER_ALL | {"_drop_state_leg_of_kv_load": False}),
        ("other", {"_admission_probe": _DETACHABLE, "_decline_lookup_detach": None}),
        ("other", _KEEPS_BOUNDARY),
        ("token_budget", _ENDS_BELOW_ITS_HIT),  # named before its start is reset
    ],
)
def test_each_site_names_what_stopped_the_request(clock, monkeypatch, reason, answers):
    """Behind a decoding request; `answers` are what the scheduler finds or is told."""
    sched, registry = _sched(enable_prefix_caching="replay_kv_load" not in answers)
    sched.enable_mixed_prefill_decode = True
    sched.kv_connector = connector = _Connector()
    _run(sched, _seq(24))
    seq, bm, policy = _seq(28), sched.block_manager, sched.admission_policy
    owners = (sched, connector, bm, policy, Sequence, seq, scheduler_module)
    for name, answer in answers.items():
        owner = next(owner for owner in owners if hasattr(owner, name))
        if callable(getattr(owner, name)) and not callable(answer):
            answer = _always(answer)
        monkeypatch.setattr(owner, name, answer)
    sched.add(seq)
    sched.schedule()
    assert list(sched.waiting) == [seq]
    assert _stops(registry) == {reason: 1}
    assert _gates_a_second_later(clock, sched, registry)[reason] == 1.0


@pytest.mark.parametrize(
    "config, short_first, reason",
    [
        ({}, False, "token_budget"),
        ({"max_num_seqs": 1}, False, "max_num_seqs"),
        ({"scheduler_delay_factor": 1.0}, False, "prefill_delay"),
        # Short-first keeps the long waiter behind the long prompt in progress.
        ({}, True, "other"),
    ],
)
def test_the_loops_first_unmet_condition_names_the_stop(
    monkeypatch, config, short_first, reason
):
    """A long prompt in progress has spent the step's budget in every case."""
    sched, registry = _sched(max_num_batched_tokens=16, **config)
    if short_first:
        sched.prefill_order = ShortFirstOrder(rows=4, long_rows=4, max_skips=0)
    monkeypatch.setattr(sched, "_passed_delay", _always(True))
    _run(sched, _seq(40))  # its first chunk
    answers = [False]  # the loop's one question; the exit does not ask again
    monkeypatch.setattr(sched, "_passed_delay", lambda now: answers.pop())
    sched.waiting.extend((_seq(4), _seq(40)))
    sched.schedule()
    assert _stops(registry) == {reason: 1}


def test_a_loop_that_ends_on_the_step_cost_or_on_tokens_held_by_the_order():
    sched, _ = _sched()
    assert sched._loop_exit_reason(True, 1, 0, 0, 64) == "cost_limit"
    sched.prefill_order = SimpleNamespace(held=64)
    assert sched._loop_exit_reason(True, 1, 0, 0, 0) == "token_budget"


@pytest.mark.parametrize(
    "cost_room, chunk_limit, atomic, resume, stop",
    [
        (0, None, False, 0, "cost_limit"),
        # The token budget alone would not fit a whole prefill either.
        (32, None, True, 0, "token_budget"),
        (32, None, False, 48, "cost_limit"),  # 64 tokens would pass the hit at 48
        (32, 16, False, 48, "token_budget"),  # so short a chunk never would
    ],
)
def test_the_binding_budget(monkeypatch, cost_room, chunk_limit, atomic, resume, stop):
    """The cost balance's only if the 64 tokens alone had room for the request."""
    sched, _ = _sched()
    monkeypatch.setattr(sched, "_prefill_room", _always(cost_room))
    monkeypatch.setattr(sched, "_dynamic_chunk_limit", _always(chunk_limit))
    kind = ChunkKind.WHOLE if atomic else ChunkKind.FIRST
    sizing = {"start": 0, "resume": resume, "atomic_prefill": atomic, "kind": kind}
    assert sched._budget_stop(_seq(100), 100, 0, 64, **sizing) == stop


@pytest.mark.parametrize(
    "case, stop, gates",
    [
        # `decode_not_ready` spends no bypass budget, so it cannot be the stop.
        ("bypass spent", "inflight_prefix_wait", {"decode_not_ready"}),
        # Spent on a parked load alone, which was admitted already: no reason to name.
        ("bypass spent on a load", "other", set()),
        ("no pages", "kv_blocks", {"decode_not_ready", "inflight_prefix_wait"}),
    ],
)
def test_the_stop_beside_set_aside_requests(clock, monkeypatch, case, stop, gates):
    """One stop per pass, for the request still waiting behind those set aside."""
    sched, registry = _sched(num_kvcache_blocks=10)
    _run(sched, _seq(24))
    unready, pending, blocked = _seq(8), _seq(8), _seq(24)
    parked = case == "bypass spent on a load"
    if parked:
        pending.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    if case != "no pages":
        monkeypatch.setattr(sched, "_prefix_bypass_limit", _always(0))
    sched.kv_connector = _Connector(admission_ready=lambda seq: seq is not unready)
    sched.block_manager.shared_prefix_pending = lambda seq: seq is pending
    sched.waiting.extend((unready, pending, blocked)[parked:])
    sched.schedule()
    assert _stops(registry) == {stop: 1}
    later = _gates_a_second_later(clock, sched, registry)
    assert later == dict.fromkeys(gates | {stop}, 1.0)


@pytest.mark.parametrize("held_tick", [False, True])
def test_a_request_that_waits_for_no_admission_counts_nothing(
    clock, monkeypatch, held_tick
):
    """A load was admitted before it parked; a drain's end is no gate."""
    sched, registry = _sched(max_num_seqs=1)
    parked, drained = _seq(8), _seq(8)
    _run(sched, _seq(8))
    sched.kv_connector = _Connector()
    if held_tick:
        monkeypatch.setattr(scheduler_module, "PrefillDecision", _always(_HOLD))
    parked.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    sched.waiting.extend((parked, drained))
    sched.admission_closed = True
    sched.schedule()
    sched.count_skipped_pass("pp_inflight")
    assert _stops(registry) == _gates_a_second_later(clock, sched, registry) == {}


def _blocked_engine(clock, *, pp_head):
    """An engine core, or a PP head with one batch in flight, whose last pass, one
    second ago, left a request waiting at `pp_inflight`; and what takes it 300 s."""
    with stubbed_aiter():
        from atom.model_engine.engine_core import EngineCore
        from atom.model_engine.pp_engine_core import PPEngineCoreProc
    cls = PPEngineCoreProc if pp_head else EngineCore
    sched, registry = _sched()
    sched.add(_seq(8))
    sched.count_skipped_pass("pp_inflight")
    clock[0] += 1.0

    def wait(*_, **__):
        clock[0] += 300.0
        engine._in_flight.clear()
        return {}

    engine = cls.__new__(cls)
    engine.scheduler, engine.is_head, engine.label = sched, True, "test"
    engine._in_flight = deque([(None, {}, False)])
    engine._weight_sync_fenced = engine._rl_weights_inconsistent = False
    engine._is_rl_weights_offloaded = engine._is_rl_kv_offloaded = False
    engine.has_pending_kv_work = _always(False)
    engine.utility_handler = EngineUtilityHandler(None, Queue(), scheduler=sched)
    engine.utility_handler.engine = engine
    return engine, registry, wait


@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize("pp_head", [False, True])
def test_a_loop_that_runs_no_pass_charges_no_gate(clock, monkeypatch, pp_head, held):
    """Two rounds of a real engine loop, each ending in a long wait: held with a
    request waiting, or idle while a drain holds that request back."""
    engine, registry, wait = _blocked_engine(clock, pp_head=pp_head)
    engine._in_flight.clear()
    engine.scheduler.admission_closed = not held
    monkeypatch.setattr("time.monotonic", lambda: clock[0])
    monkeypatch.setattr("time.sleep", wait)
    engine.utility_queue, engine._has_pending_utility = Queue(), False
    engine.runner_mgr = SimpleNamespace(call_func=_always(None))
    engine.pull_and_process_input_queue = iter([False, False, True]).__next__
    engine._is_engine_held, engine._report_backlog = _always(held), False
    engine._wait_for_input, engine._drain_kv_work_at_exit = wait, _always(None)
    (engine._head_busy_loop if pp_head else engine.busy_loop)()
    assert clock[0] > 700.0
    gates = _gates_a_second_later(clock, engine.scheduler, registry)
    assert gates == {"pp_inflight": 1.0}


@pytest.mark.parametrize(
    "pp_head, cmd, args",
    [
        (False, WEIGHTS_STOPPED_CMD, {}),
        (True, WEIGHTS_STOPPED_CMD, {}),  # empties its pipeline first
        (False, "update_weights_shm", {"sync_id": "a", "is_last": False}),
        (False, "update_weights", {"sync_id": "a"}),
        (False, "release_memory", {"tags": ["weights"]}),
        (False, "release_memory", {"tags": ["kv_cache"]}),
    ],
)
def test_a_command_ends_the_gates_before_it_waits(
    clock, monkeypatch, pp_head, cmd, args
):
    """For forwards, the pipeline or a KV transfer, or runs a weight update."""
    engine, registry, wait = _blocked_engine(clock, pp_head=pp_head)
    engine.has_pending_kv_work = iter([True, True, False]).__next__
    engine._complete_last_checkpoint_copies = engine._advance_idle_kv_transfer = wait
    engine._collect_pp_completions = wait
    monkeypatch.setattr("time.monotonic", _always(0.0))
    monkeypatch.setattr("time.sleep", wait)
    handler = engine.utility_handler
    handler._utility_on_every_rank = wait
    if cmd != WEIGHTS_STOPPED_CMD:
        handler._execute_utility_command = wait
    handler.dispatch_command(cmd, args, engine)
    assert clock[0] > 400.0
    gates = _gates_a_second_later(clock, engine.scheduler, registry)
    assert gates == {"pp_inflight": 1.0}


def test_a_metrics_push_charges_the_deferred_free_by_what_holds_it(clock):
    """A P/D producer with an offload tier: a send counts whatever else holds the
    request, a save only alone, an aborted load until its transfer ends."""
    sched, registry = _sched()
    sending, saving = set(), set()
    multi_cls = multi_connector.MultiConnectorScheduler
    sched.kv_connector = multi = multi_cls.__new__(multi_cls)
    multi.is_producer = multi.is_offload = True
    multi._connectors = [
        _Connector(is_producer=True, should_defer_free=lambda s: s.id in sending),
        _Connector(is_offload=True, should_defer_free=lambda s: s.id in saving),
    ]
    handler = EngineUtilityHandler(None, Queue(), scheduler=sched)

    def seconds_after(elapsed):
        clock[0] += elapsed
        handler.push_metrics()
        return _values(registry, "requests_deferred_free_seconds", "leg")

    assert seconds_after(5.0) == {}  # nothing held
    sent, both, saved, loading = (_seq(8) for _ in range(4))
    sending |= {sent.id, both.id}
    saving |= {both.id, saved.id}
    sched.deferred_free_blocks.update({seq.id: seq for seq in (sent, both, saved)})
    loading.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    sched.add(loading)
    sched._count_inflight_load(loading)
    sched.abort_request(loading.id)
    assert seconds_after(1.0) == {"send": 2.0, "save": 1.0, "load": 1.0}
    sending.clear()
    sched._maybe_release_deferred(sent)
    sched._maybe_release_deferred(both)  # its save still holds it
    assert seconds_after(0.5) == {"send": 2.0, "save": 2.0, "load": 1.5}
