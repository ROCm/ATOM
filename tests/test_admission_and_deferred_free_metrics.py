# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Prefill admission stops and gate seconds (`atom:prefill_admission_*`), and
request-seconds in deferred free (`atom:requests_deferred_free_seconds`)."""

from collections import deque
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from conftest import MockConfig
from prometheus_client import CollectorRegistry

from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
from atom.kv_transfer.disaggregation.blocked_head_walk import BlockedHeadWalk
from atom.kv_transfer.disaggregation.multi.multi_connector import (
    MultiConnectorScheduler,
)
from atom.metrics.scheduler import (
    ADMISSION_STOP_REASONS,
    DEFERRED_FREE_LEGS,
    SchedulerMetrics,
)
from atom.model_engine.engine_utility import EngineUtilityHandler
from atom.model_engine.prefill_order import ShortFirstOrder
from atom.model_engine.scheduler import ChunkKind, ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.sampling_params import SamplingParams


class _Connector(KVConnectorSchedulerBase):
    """A connector that matches and holds nothing, but for `overrides`."""

    is_producer = False
    is_offload = False

    def __init__(self, **overrides):
        vars(self).update(overrides)

    def get_num_new_matched_tokens(self, seq):
        return 0, False

    def should_defer_free(self, seq):
        return False

    def build_connector_meta(self): ...
    def update_state_after_alloc(self, seq): ...
    def request_finished(self, seq): ...
    def send_finished(self, req_id): ...
    def source_blocks_released(self, seq): ...


@pytest.fixture(autouse=True)
def _write_at_once(monkeypatch):
    monkeypatch.setattr("atom.metrics.summed_counters.WRITE_INTERVAL_S", 0.0)


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("atom.metrics.scheduler.time.perf_counter", lambda: now[0])
    return now


def _sched(**overrides):
    config = {"num_kvcache_blocks": 100, "max_num_seqs": 4, "max_model_len": 128}
    sched = Scheduler(MockConfig(**config | {"max_num_batched_tokens": 64} | overrides))
    registry = CollectorRegistry()
    sched.metrics = SchedulerMetrics(registry=registry)
    return sched, registry


def _seq(n, **kwargs):
    return Sequence(
        list(range(1, n + 1)), 4, sampling_params=SamplingParams(max_tokens=8), **kwargs
    )


def _values(registry, name, label, values=ADMISSION_STOP_REASONS):
    """The non-zero series of one family; each has one from the start."""
    read = {}
    for value in values:
        labels = {"dp_rank": "0", "engine_role": "default", label: value}
        read[value] = registry.get_sample_value(name, labels)
    assert None not in read.values()
    return {value: number for value, number in read.items() if number}


def _stops(registry):
    return _values(registry, "atom:prefill_admission_stops_total", "reason")


def _gates(registry):
    return _values(registry, "atom:prefill_admission_gate_seconds_total", "gate")


def _run(sched, *seqs):
    """Admit `seqs` in one pass and give their forward's output: they decode."""
    sched.waiting.extend(seqs)
    batch, _ = sched.schedule()
    ids = [seq.id for seq in sched.running if not seq.is_partial_prefill]
    output = ScheduledBatchOutput(ids, [(999,)] * len(ids), None, None, None)
    sched.postprocess(list(sched.running), output, batch=batch)


# -- the instruments -------------------------------------------------------


def test_the_counters_are_written_at_most_once_a_second(clock, monkeypatch):
    monkeypatch.setattr("atom.metrics.summed_counters.WRITE_INTERVAL_S", 1.0)
    registry = CollectorRegistry()
    metrics = SchedulerMetrics(registry=registry)
    metrics.report_gates(["kv_blocks"])
    clock[0] += 0.25
    metrics.report_gates(["kv_blocks"])  # the first write, at once
    assert _gates(registry) == {"kv_blocks": 0.25}
    clock[0] += 0.5
    metrics.report_gates(["kv_blocks"])  # the same gates are not even summed
    assert not metrics._admission_sums.unwritten
    metrics.record_admission_stop("kv_blocks")
    assert _gates(registry) == {"kv_blocks": 0.25} and _stops(registry) == {}
    clock[0] += 0.75
    metrics.report_gates(["kv_blocks"])
    assert _gates(registry) == {"kv_blocks": 1.5}
    assert _stops(registry) == {"kv_blocks": 1}
    metrics.report_gates(["max_num_seqs"])  # other gates: the old one is settled
    clock[0] += 0.25
    metrics.report_gates([])  # every gate opens: written at once
    assert _gates(registry) == {"kv_blocks": 1.5, "max_num_seqs": 0.25}
    assert not metrics.charging_gates


# -- one stop per pass, by reason ------------------------------------------


@pytest.mark.parametrize(
    "config, tokens, first_runs, reason",
    [
        ({"max_num_seqs": 1}, 8, True, "max_num_seqs"),
        ({"max_num_seqs": 1}, 8, False, "max_num_seqs"),  # the rows of one pass
        ({"num_kvcache_blocks": 10}, 24, True, "kv_blocks"),
        ({"pool_entries": {"state": 1}}, 8, True, "state_slots"),
        ({"max_num_batched_tokens": 16}, 16, False, "token_budget"),
    ],
)
def test_the_second_request_waits_for_what_the_first_took(
    clock, config, tokens, first_runs, reason
):
    sched, registry = _sched(**config)
    first, second = (
        _seq(tokens, has_per_req_cache="pool_entries" in config) for _ in "12"
    )
    if first_runs:
        _run(sched, first)
    else:
        sched.add(first)
    sched.add(second)
    sched.schedule()
    assert list(sched.waiting) == [second]
    assert _stops(registry) == {reason: 1}
    clock[0] += 2.0
    sched.abort_request(second.id)
    sched.schedule()  # nothing waits: the gate is charged up to here
    clock[0] += 300.0
    sched.metrics.report_gates(())
    assert _gates(registry) == {reason: 2.0}


def _always(answer):
    return lambda *args, **kwargs: answer


_LOADS = {"_query_connector_prefill_match": True}
_DEFERS = SimpleNamespace(check=_always((False, None)), scheduled=_always(None))


@pytest.mark.parametrize(
    "reason, connector, patches",
    [
        # A load, a replay's too, needs a seat beside the parked ones; a receive
        # needs `pd_admission`'s credit.
        ("load_parked_cap", {}, _LOADS | {"_num_parked_remote_kv": 4}),
        ("load_parked_cap", {}, {"replay_kv_load": 1, "_num_parked_remote_kv": 4}),
        ("decode_reserve", {}, _LOADS | {"pd_admission": _DEFERS}),
        # Its first chunk does not fit the step.
        ("token_budget", {}, {"_prefill_chunk_for_budget": None}),
        # Its allocation waits for the state tier's verdict, or gets no private pages.
        ("tier_lookup", {}, {"_allocate_admitted_prefill": None}),
        ("kv_blocks", {}, {"_allocate_admitted_prefill": False}),
        # Set aside: its lookup, the decode side, or its prefix.
        ("tier_lookup", {"lookup_pending": True}, {}),
        ("decode_not_ready", {"admission_ready": False}, {}),
        (
            "inflight_prefix_wait",
            {},
            {"_local_prefill_coalescing": 1, "_wait_for_inflight_prefix": True},
        ),
        # Its load cannot give up the state leg.
        (
            "other",
            {},
            {
                "_confirm_remote_load_after_alloc": True,
                "_drop_state_leg_of_kv_load": False,
            },
        ),
    ],
)
def test_each_site_names_what_stopped_the_request(
    clock, monkeypatch, reason, connector, patches
):
    sched, registry = _sched()
    sched.kv_connector = _Connector(**{k: _always(v) for k, v in connector.items()})
    seq = _seq(8)
    for name, value in patches.items():
        owner = sched if hasattr(sched, name) else seq
        is_method = callable(getattr(owner, name))
        monkeypatch.setattr(owner, name, _always(value) if is_method else value)
    sched.add(seq)
    sched.schedule()
    assert list(sched.waiting) == [seq]
    assert _stops(registry) == {reason: 1}
    clock[0] += 1.0
    sched.metrics.report_gates(())
    assert _gates(registry) == {reason: 1.0}


def test_a_receive_without_private_pages_stops_admission_for_kv_blocks(monkeypatch):
    sched, registry = _sched(enable_prefix_caching=True)
    _run(sched, _seq(24))
    monkeypatch.setattr(sched, "_query_connector_prefill_match", _always(True))
    monkeypatch.setattr(sched, "_lower_hbm_hit_for_receive", _always(False))
    sched.add(_seq(28))
    sched.schedule()
    assert _stops(registry) == {"kv_blocks": 1}


def test_a_taken_back_admission_is_judged_from_where_its_chunk_started(monkeypatch):
    """A cost target that covers the step's 64 tokens from 0, but only 35 from 40,
    which do not pass the hit at 80."""
    sched, registry = _sched()
    seq = _seq(120)
    looks, below = [], sched._waits_below_resume

    def below_resume(*args):
        looks.append(args)
        if len(looks) != 2:
            return below(*args)
        # As the allocation left it: a replay from 40 of a hit at 80.
        seq.num_cached_tokens = 40
        monkeypatch.setattr(Sequence, "replay_until", 80)
        sched._balance_token_weight, sched._balance_min_tokens = 0, 0
        sched._tick_cost, sched._tick_cost_limit = 0.0, 64 * 64 / 2
        return True

    monkeypatch.setattr(sched, "_waits_below_resume", below_resume)
    sched.add(seq)
    sched.schedule()
    assert seq in sched.waiting and seq.num_cached_tokens == 0
    assert _stops(registry) == {"cost_limit": 1}


def test_the_shortest_first_order_stops_at_full_seats(monkeypatch):
    sched, registry = _sched(max_num_seqs=1)
    _run(sched, _seq(8))
    monkeypatch.setattr(sched, "_muse_admission", True)
    monkeypatch.setattr(sched.admission_policy, "allow", _always(True))
    # The seats fill between the loop's own check and the pick.
    monkeypatch.setattr(sched, "_loop_exit_reason", _always("other"))
    sched.add(_seq(8))
    sched.schedule()
    assert _stops(registry) == {"max_num_seqs": 1}


def test_a_declined_lookup_detach_stops_admission_as_other(monkeypatch):
    sched, registry = _sched()
    sched.kv_connector = _Connector(detach_lookup=_always(False))
    probe = sched._admission_probe
    monkeypatch.setattr(sched, "_admission_probe", lambda seq: (*probe(seq)[:2], True))
    monkeypatch.setattr(sched, "_decline_lookup_detach", _always(None))
    sched.add(_seq(8))
    sched.schedule()
    assert _stops(registry) == {"other": 1}


def test_a_failed_disown_stops_admission_as_other(monkeypatch):
    sched, registry = _sched()
    allocate, bm = sched._allocate_admitted_prefill, sched.block_manager

    def allocate_at_a_joint_boundary(seq, *args):
        allocated = allocate(seq, *args)
        seq.offload_joint.boundary_tokens = 4
        return allocated

    monkeypatch.setattr(
        sched, "_allocate_admitted_prefill", allocate_at_a_joint_boundary
    )
    monkeypatch.setattr(bm, "retreat_joint_to_hbm", _always(False))
    monkeypatch.setattr(bm, "disown_claimed_prefix", _always(False))
    sched.add(_seq(8))
    sched.schedule()
    assert _stops(registry) == {"other": 1}


def test_a_scheduler_delay_wins_over_a_budget_the_running_prefills_spent(monkeypatch):
    """The loop asks for the delay before the budget; the exit does not ask again."""
    sched, registry = _sched(max_num_batched_tokens=16, scheduler_delay_factor=1.0)
    monkeypatch.setattr(sched, "_passed_delay", _always(True))
    _run(sched, _seq(40))  # its first chunk
    assert sched._partial_prefill_count == 1
    answers = [False]
    monkeypatch.setattr(sched, "_passed_delay", lambda now: answers.pop())
    late = _seq(8)
    sched.add(late)
    sched.schedule()  # the prompt in progress takes the whole step
    assert late in sched.waiting
    assert _stops(registry) == {"prefill_delay": 1}
    assert not answers


def _stop_at_the_budget(sched, *, resume=0, budget=64, atomic=False):
    kind = ChunkKind.WHOLE if atomic else ChunkKind.FIRST
    seq = _seq(100)
    return sched._budget_stop(
        seq, 100, 0, budget, start=0, resume=resume, atomic_prefill=atomic, kind=kind
    )


def test_the_budget_that_binds_names_the_stop():
    sched, _ = _sched()
    assert _stop_at_the_budget(sched) == "token_budget"
    sched._tick_cost_limit, sched._tick_cost = 0.0, 0.0
    sched._balance_min_tokens = 0
    assert _stop_at_the_budget(sched) == "cost_limit"
    # The cost target does not hold back the step's first whole prefill.
    assert _stop_at_the_budget(sched, atomic=True) == "token_budget"
    assert sched._loop_exit_reason(True, 1, 0, 0, 64) == "cost_limit"
    # No budget is the decode reserve's, unless the prefill order holds the tokens.
    assert sched._loop_exit_reason(True, 1, 0, 0, 0) == "decode_reserve"
    sched.prefill_order = SimpleNamespace(held=64)
    assert sched._loop_exit_reason(True, 1, 0, 0, 0) == "token_budget"


@pytest.mark.parametrize(
    "cost_room, chunk_limit, stop",
    [
        (32, None, "cost_limit"),  # 64 tokens would pass the hit at 48
        (32, 16, "token_budget"),  # so short a chunk would not, whatever the cost
        (56, 16, "token_budget"),
    ],
)
def test_a_chunk_below_the_hit_is_the_cost_balances_only_if_it_cut_it(
    monkeypatch, cost_room, chunk_limit, stop
):
    sched, _ = _sched()
    sched._tick_cost_limit = 1.0
    monkeypatch.setattr(sched, "_prefill_room", lambda *a, **k: cost_room)
    monkeypatch.setattr(sched, "_dynamic_chunk_limit", lambda *a: chunk_limit)
    assert _stop_at_the_budget(sched, resume=48) == stop


def test_a_waiter_kept_behind_a_long_prompt_in_progress_is_other():
    """Short-first runs one short head, then the long prompt in progress: the
    waiting long prompt stops at the order, not at a budget."""
    sched, registry = _sched(max_num_batched_tokens=16)
    sched.prefill_order = ShortFirstOrder(rows=4, long_rows=4, max_skips=0)
    _run(sched, _seq(40))  # its first chunk; the rest is in progress
    late = _seq(40)
    sched.waiting.extend((_seq(4), late))
    sched.schedule()
    assert list(sched.waiting) == [late]
    assert _stops(registry) == {"other": 1}


# -- set-asides ------------------------------------------------------------


def _prefix_pending(monkeypatch, sched, waiter):
    """`waiter`'s prefix is still being copied in; the heads behind it get no look."""
    bm = sched.block_manager
    monkeypatch.setattr(bm, "shared_prefix_pending", lambda seq: seq is waiter)


def test_a_spent_bypass_names_a_prefix_waiters_reason(clock, monkeypatch):
    """`decode_not_ready` spends no bypass budget, so it cannot be the stop."""
    sched, registry = _sched()
    unready, pending, blocked = _seq(8), _seq(8), _seq(8)
    sched.kv_connector = _Connector(admission_ready=lambda seq: seq is not unready)
    _prefix_pending(monkeypatch, sched, pending)
    monkeypatch.setattr(sched, "_prefix_bypass_limit", _always(0))
    sched.waiting.extend((unready, pending, blocked))
    sched.schedule()
    assert blocked in sched.waiting
    assert _stops(registry) == {"inflight_prefix_wait": 1}
    clock[0] += 1.0
    sched.metrics.report_gates(())
    assert _gates(registry) == {"inflight_prefix_wait": 1.0, "decode_not_ready": 1.0}


def test_a_bypass_bound_spent_on_a_parked_load_stops_as_other(clock, monkeypatch):
    """The load was admitted already: it set no waiter aside to name. The
    request behind it is the one the gate holds."""
    sched, registry = _sched()
    sched.kv_connector = _Connector()
    parked = _seq(8)
    parked.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    _prefix_pending(monkeypatch, sched, parked)
    monkeypatch.setattr(sched, "_prefix_bypass_limit", _always(0))
    sched.waiting.extend((parked, _seq(8)))
    sched.schedule()
    assert len(sched.waiting) == 2
    assert _stops(registry) == {"other": 1}
    clock[0] += 1.0
    sched.metrics.report_gates(())
    assert _gates(registry) == {"other": 1.0}


def test_a_stop_with_a_waiter_behind_it_wins_over_a_set_aside(clock, monkeypatch):
    sched, registry = _sched(num_kvcache_blocks=10)
    _run(sched, _seq(24))
    pending = _seq(8)
    _prefix_pending(monkeypatch, sched, pending)
    sched.waiting.extend((pending, _seq(24)))
    sched.schedule()
    assert _stops(registry) == {"kv_blocks": 1}  # one stop per pass
    clock[0] += 1.0
    sched.metrics.report_gates(())
    assert _gates(registry) == {"kv_blocks": 1.0, "inflight_prefix_wait": 1.0}


def test_a_head_walked_past_is_set_aside_for_what_it_lacks(monkeypatch):
    sched, registry = _sched(num_kvcache_blocks=10)
    monkeypatch.setattr(sched, "blocked_head_walk", BlockedHeadWalk())
    _run(sched, _seq(32))
    big, small = _seq(16), _seq(4)
    sched.waiting.extend((big, small))
    sched.schedule()
    assert list(sched.waiting) == [big] and small in sched.running
    assert _stops(registry) == {"kv_blocks": 1}


@pytest.mark.parametrize("owns_slots", [False, True])
def test_seats_and_state_slots_are_judged_beside_the_stop(clock, owns_slots):
    """A resumed offload load waits with its slots: a full pool is no gate of its."""
    sched, registry = _sched(max_num_seqs=1, pool_entries={"state": 1})
    _run(sched, _seq(8, has_per_req_cache=True))
    waiter = _seq(8, has_per_req_cache=True)
    waiter.state_slots = [0] if owns_slots else []
    sched.add(waiter)
    sched.count_skipped_pass("pp_inflight")
    clock[0] += 1.0
    sched.metrics.report_gates(())
    gates = {"pp_inflight": 1.0, "max_num_seqs": 1.0}
    assert _gates(registry) == (gates if owns_slots else gates | {"state_slots": 1.0})


# -- held ticks and parked loads -------------------------------------------


def _hold_prefill(sched, monkeypatch, *, runs_no_prefill):
    """The delayer holds the tick; only what runs no prefill may be admitted."""
    sched.kv_connector = _Connector(runs_no_prefill=_always(runs_no_prefill))
    held = SimpleNamespace(allow=False, prefillable_ranks=1)
    monkeypatch.setattr("atom.model_engine.scheduler.PrefillDecision", lambda **k: held)


@pytest.mark.parametrize(
    "runs_no_prefill, patches, reason",
    [
        (False, {"_prefix_bypass_limit": 2}, "prefill_delay"),
        (False, {"_prefix_bypass_limit": 0}, "prefill_delay"),
        # A receive with nothing to load after all, and one without a budget.
        (True, {"_query_connector_prefill_match": False}, "prefill_delay"),
        (True, {"_budget_for_decodes": 0}, "decode_reserve"),
    ],
)
def test_a_held_tick_names_what_kept_the_request(
    monkeypatch, runs_no_prefill, patches, reason
):
    sched, registry = _sched(enable_mixed_prefill_decode=True)
    _hold_prefill(sched, monkeypatch, runs_no_prefill=runs_no_prefill)
    for name, answer in patches.items():
        monkeypatch.setattr(sched, name, _always(answer))
    sched.add(_seq(8))
    sched.schedule()
    assert _stops(registry) == {reason: 1}


@pytest.mark.parametrize(
    "state",
    ["parked", "parked, held tick", "parked, seats full", "drained", "running"],
)
def test_a_request_that_waits_for_no_admission_counts_nothing(
    clock, monkeypatch, state
):
    """A load was admitted before it parked; a drain's end is no gate."""
    sched, registry = _sched(max_num_seqs=1)
    seq, bm = _seq(8), sched.block_manager
    if state in ("parked, seats full", "drained", "running"):
        _run(sched, _seq(8))
    if state.startswith("parked"):
        sched.kv_connector = _Connector()
        if state == "parked, held tick":
            _hold_prefill(sched, monkeypatch, runs_no_prefill=False)
        assert bm.allocate(seq, bm.can_allocate(seq))
        seq.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
        sched._count_inflight_load(seq)
    if state != "running":
        sched.add(seq)
    sched.admission_closed = state == "drained"
    sched.schedule()
    clock[0] += 5.0
    sched.schedule()
    assert (seq in sched.waiting) == (state != "running")
    assert _stops(registry) == _gates(registry) == {}


# -- where no pass runs ----------------------------------------------------


@pytest.fixture
def engines():
    from aiter_stub import stubbed_aiter

    with stubbed_aiter():
        from atom.model_engine import engine_core, pp_engine_core
    return engine_core, pp_engine_core


@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize("pp_head", [False, True])
def test_a_loop_that_runs_no_pass_charges_no_gate(
    clock, monkeypatch, engines, pp_head, held
):
    """Two rounds of a real engine loop, each ending in a long wait: held with a
    request waiting, or idle while a drain holds that request back."""
    sched, registry = _sched()
    sched.add(_seq(8))
    sched.count_skipped_pass("pp_inflight")
    clock[0] += 1.0
    sched.admission_closed = not held

    def wait(*_):
        clock[0] += 300.0

    for module in engines:
        timer = SimpleNamespace(monotonic=lambda: clock[0], sleep=wait)
        monkeypatch.setattr(module, "time", timer)
    cls = engines[1].PPEngineCoreProc if pp_head else engines[0].EngineCore
    engine = cls.__new__(cls)
    rounds = iter([False, False, True])
    engine.scheduler = sched
    engine.utility_handler = EngineUtilityHandler(None, Queue(), scheduler=sched)
    engine.utility_queue, engine._has_pending_utility = Queue(), False
    engine.runner_mgr = SimpleNamespace(call_func=_always(None))
    engine.pull_and_process_input_queue = lambda: next(rounds)
    engine.has_pending_kv_work = _always(False)
    engine._is_engine_held = _always(held)
    engine._is_rl_weights_offloaded = engine._is_rl_kv_offloaded = False
    engine._report_backlog = False
    engine._in_flight = deque()
    engine._wait_for_input = wait
    engine._drain_kv_work_at_exit = _always(None)
    (engine._head_busy_loop if pp_head else engine.busy_loop)()
    sched.metrics.report_gates(())
    assert _gates(registry) == {"pp_inflight": 1.0}


@pytest.mark.parametrize("pp_head", [False, True])
def test_a_pause_ends_the_gates_before_its_command_waits(
    clock, monkeypatch, engines, pp_head
):
    """A weight stop pauses the engine, then waits for its forwards; a PP head
    empties its pipeline first."""
    sched, registry = _sched()
    sched.add(_seq(8))
    sched.count_skipped_pass("pp_inflight")
    clock[0] += 1.0

    def wait(*_, **__):
        clock[0] += 300.0
        engine._in_flight.clear()
        return {}

    monkeypatch.setattr("atom.model_engine.engine_utility.time.monotonic", _always(0.0))
    cls = engines[1].PPEngineCoreProc if pp_head else engines[0].EngineCore
    engine = cls.__new__(cls)
    engine.scheduler, engine.is_head = sched, True
    engine._in_flight = deque([(None, {}, False)])
    engine._collect_pp_completions = wait
    handler = EngineUtilityHandler(None, Queue(), scheduler=sched)
    handler.engine, handler._utility_on_every_rank = engine, wait
    handler._handle_weights_stopped({})
    assert engine._generation_paused
    sched.metrics.report_gates(())
    assert _gates(registry) == {"pp_inflight": 1.0}


@pytest.mark.parametrize(
    "cmd, args",
    [
        ("update_weights_shm", {"sync_id": "a", "is_last": False}),
        ("update_weights", {"sync_id": "a"}),
        ("release_memory", {"tags": ["weights"]}),
        ("release_memory", {"tags": ["kv_cache"]}),
    ],
)
def test_a_command_without_a_pause_ends_the_gates_before_it_runs(
    clock, monkeypatch, engines, cmd, args
):
    """A weight update, and a sleep that first waits for a KV transfer, sent to
    a single-stage engine that was not paused."""
    sched, registry = _sched()
    sched.add(_seq(8))
    sched.count_skipped_pass("pp_inflight")
    clock[0] += 1.0

    def runs(*_, **__):
        clock[0] += 300.0
        return {}

    pending = iter([True, True, False])
    engine = engines[0].EngineCore.__new__(engines[0].EngineCore)
    engine.scheduler, engine.label = sched, "test"
    engine._weight_sync_fenced = engine._rl_weights_inconsistent = False
    engine._is_rl_weights_offloaded = engine._is_rl_kv_offloaded = False
    engine.has_pending_kv_work = lambda: next(pending)
    engine._complete_last_checkpoint_copies = _always(None)
    engine._advance_idle_kv_transfer = runs
    handler = EngineUtilityHandler(None, Queue(), scheduler=sched)
    handler._execute_utility_command = ran = MagicMock(side_effect=runs)
    timer = SimpleNamespace(monotonic=_always(0.0), sleep=_always(None))
    monkeypatch.setattr(engines[0], "time", timer)
    handler.engine = engine
    handler.dispatch_command(cmd, args, engine)
    ran.assert_called_once()
    sched.metrics.report_gates(())
    assert _gates(registry) == {"pp_inflight": 1.0}


def test_a_metrics_push_keeps_a_blocked_requests_gate(clock):
    """An idle DP rank runs no pass; a request that still waits is as blocked as
    its last pass left it."""
    sched, registry = _sched()
    seq = _seq(8)
    sched.add(seq)
    sched.count_skipped_pass("pp_inflight")
    clock[0] += 1.0
    sched.settle_time_counters()
    clock[0] += 1.0
    sched.abort_request(seq.id)  # ends it outside a pass
    sched.settle_time_counters()
    clock[0] += 300.0
    sched.metrics.report_gates(())
    assert _gates(registry) == {"pp_inflight": 2.0}


def test_a_full_pp_pipeline_counts_pp_inflight_only_while_a_request_waits(
    clock, engines
):
    sched, registry = _sched()
    cls = engines[1].PPEngineCoreProc
    proc = cls.__new__(cls)
    proc.pp_max_inflight = 1
    proc._in_flight = deque([(None, {}, False)])  # never completes
    proc._stages_push_load_terminals = proc._dynamic_chunking_enabled = False
    proc.scheduler = sched
    proc.runner_mgr = SimpleNamespace(call_func=_always(None))
    proc.pp_transport = SimpleNamespace(recv_completion=_always(None))
    proc._poll_kv_transfer_progress = _always(None)
    proc._pp_head_step()
    assert _stops(registry) == {}
    sched.add(_seq(8))
    proc._pp_head_step()
    clock[0] += 0.5
    proc._pp_head_step()
    assert _stops(registry) == {"pp_inflight": 2}
    assert _gates(registry) == {"pp_inflight": 0.5}


# -- deferred free ---------------------------------------------------------


def test_a_metrics_push_charges_the_deferred_free_by_what_holds_it(clock):
    """A P/D producer with an offload tier: a send counts whatever else holds the
    request, a save only alone, an aborted load until its transfer ends."""
    sched, registry = _sched()
    sending, saving = set(), set()
    sched.kv_connector = multi = MultiConnectorScheduler.__new__(
        MultiConnectorScheduler
    )
    multi.is_producer = multi.is_offload = True
    multi._connectors = [
        _Connector(is_producer=True, should_defer_free=lambda s: s.id in sending),
        _Connector(is_offload=True, should_defer_free=lambda s: s.id in saving),
    ]
    handler = EngineUtilityHandler(None, Queue(), scheduler=sched)

    def seconds_after(elapsed):
        clock[0] += elapsed
        handler.push_metrics()
        name = "atom:requests_deferred_free_seconds_total"
        return _values(registry, name, "leg", DEFERRED_FREE_LEGS)

    assert seconds_after(5.0) == {}  # nothing held
    sent, both, saved = _seq(8), _seq(8), _seq(8)
    sending |= {sent.id, both.id}
    saving |= {both.id, saved.id}
    for seq in (sent, both, saved):
        sched.deferred_free_blocks[seq.id] = seq
    loading = _seq(8)
    loading.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    sched.add(loading)
    sched._count_inflight_load(loading)
    sched.abort_request(loading.id)
    assert seconds_after(1.0) == {"send": 2.0, "save": 1.0, "load": 1.0}
    sending.clear()
    sched._maybe_release_deferred(sent)
    sched._maybe_release_deferred(both)  # its save still holds it
    assert seconds_after(0.5) == {"send": 2.0, "save": 2.0, "load": 1.5}
