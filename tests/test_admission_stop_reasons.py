# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Prefill admission stops and gate seconds (`atom:prefill_admission_*`)."""

import queue
from collections import deque
from types import SimpleNamespace

import pytest
from conftest import MockConfig
from prometheus_client import CollectorRegistry

from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
from atom.metrics.scheduler import (
    ADMISSION_STOP_REASONS,
    SchedulerMetrics,
    TimeIntegral,
)
from atom.model_engine.scheduler import (
    DecodeScheduler,
    PrefillScheduler,
    ScheduledBatchOutput,
    Scheduler,
)
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.sampling_params import SamplingParams

LABELS = {"dp_rank": "0", "engine_role": "default"}


class _Connector(KVConnectorSchedulerBase):
    """A connector that matches nothing and holds nothing; tests override
    the one predicate they drive."""

    is_producer = False
    is_offload = False

    def get_num_new_matched_tokens(self, seq):
        return 0, False

    def build_connector_meta(self):
        return None

    def update_state_after_alloc(self, seq): ...
    def request_finished(self, seq): ...
    def should_defer_free(self, seq):
        return False

    def send_finished(self, req_id): ...
    def source_blocks_released(self, seq): ...


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("atom.metrics.scheduler.time.perf_counter", lambda: now[0])
    return now


def _sched(**overrides):
    config = {
        "num_kvcache_blocks": 100,
        "max_num_seqs": 4,
        "max_num_batched_tokens": 64,
        "max_model_len": 128,
    }
    config.update(overrides)
    sched = Scheduler(MockConfig(**config))
    registry = CollectorRegistry()
    sched.metrics = SchedulerMetrics(admission=True, registry=registry)
    return sched, registry


def _seq(n, **kwargs):
    return Sequence(
        list(range(1, n + 1)), 4, sampling_params=SamplingParams(max_tokens=8), **kwargs
    )


def _stops(registry):
    values = {
        reason: registry.get_sample_value(
            "atom:prefill_admission_stops_total", {**LABELS, "reason": reason}
        )
        for reason in ADMISSION_STOP_REASONS
    }
    return {reason: n for reason, n in values.items() if n}


def _gates(registry):
    values = {
        gate: registry.get_sample_value(
            "atom:prefill_admission_gate_seconds_total", {**LABELS, "gate": gate}
        )
        for gate in ADMISSION_STOP_REASONS
    }
    return {gate: s for gate, s in values.items() if s}


def _run(sched, seqs):
    """One pass, then its forward's output, so the admitted requests decode."""
    batch, _ = sched.schedule()
    sched.postprocess(
        list(sched.running),
        ScheduledBatchOutput(
            req_ids=[seq.id for seq in seqs],
            token_ids=[(999,)] * len(seqs),
            num_rejected=None,
            num_bonus=None,
            draft_token_ids=None,
        ),
        batch=batch,
    )


# -- the instruments -------------------------------------------------------


def test_every_reason_is_exported_from_zero_by_the_admitting_owner_only():
    registry = CollectorRegistry()
    SchedulerMetrics(admission=True, registry=registry)
    for reason in ADMISSION_STOP_REASONS:
        stops = {**LABELS, "reason": reason}
        gate = {**LABELS, "gate": reason}
        get = registry.get_sample_value
        assert get("atom:prefill_admission_stops_total", stops) == 0.0
        assert get("atom:prefill_admission_gate_seconds_total", gate) == 0.0
    default = CollectorRegistry()
    SchedulerMetrics(registry=default)
    names = {family.name for family in default.collect()}
    assert not any("admission" in name for name in names)


@pytest.mark.parametrize(
    "scheduler_cls, counts",
    [(Scheduler, True), (PrefillScheduler, False), (DecodeScheduler, False)],
)
def test_only_the_base_scheduler_counts_admission(scheduler_cls, counts):
    """The disaggregated schedulers run their own loops; an engine loop still
    stops charging their gates."""
    scheduler = scheduler_cls(MockConfig())
    assert bool(scheduler.metrics._admission_stops) == counts
    scheduler.stop_charging_admission_gates()


def test_the_interval_between_reports_goes_whole_to_each_earlier_key():
    integral = TimeIntegral()
    assert integral.report(("a", "b"), 10.0) == {}  # nothing held before
    assert integral.report(("a",), 13.0) == {"a": 3.0, "b": 3.0}
    assert integral.report((), 14.5) == {"a": 1.5}
    assert integral.report(("b",), 20.0) == {}  # nothing was closed


def test_gates_closed_together_each_take_the_interval(clock):
    registry = CollectorRegistry()
    metrics = SchedulerMetrics(admission=True, registry=registry)
    metrics.report_gates(["kv_blocks", "max_num_seqs"])
    clock[0] += 3.0
    metrics.report_gates([])
    assert _gates(registry) == {"kv_blocks": 3.0, "max_num_seqs": 3.0}


def test_gate_seconds_are_written_at_most_once_a_second_and_when_all_open(clock):
    registry = CollectorRegistry()
    metrics = SchedulerMetrics(admission=True, registry=registry)
    metrics.report_gates(["kv_blocks"])
    clock[0] += 0.25
    metrics.report_gates(["kv_blocks"])  # the first write, at once
    assert _gates(registry) == {"kv_blocks": 0.25}
    clock[0] += 0.5
    metrics.report_gates(["kv_blocks"])  # held back: within the second
    assert _gates(registry) == {"kv_blocks": 0.25}
    clock[0] += 0.75
    metrics.report_gates(["kv_blocks"])
    assert _gates(registry) == {"kv_blocks": 1.5}
    clock[0] += 0.25
    metrics.report_gates([])  # every gate opens: written at once
    assert _gates(registry) == {"kv_blocks": 1.75}


# -- one stop per pass, by reason ------------------------------------------


def test_nothing_waiting_counts_nothing(clock):
    sched, registry = _sched()
    assert sched.schedule() is None
    seq = _seq(8)
    sched.add(seq)
    _run(sched, [seq])
    clock[0] += 5.0
    sched.schedule()
    assert _stops(registry) == {}
    assert _gates(registry) == {}


def test_a_spent_token_budget_stops_admission(clock):
    sched, registry = _sched(max_num_batched_tokens=16)
    sched.add(_seq(16))
    sched.add(_seq(8))
    sched.schedule()
    assert _stops(registry) == {"token_budget": 1}
    clock[0] += 2.0
    sched.stop_charging_admission_gates()
    assert _gates(registry) == {"token_budget": 2.0}


def test_seats_stop_admission_and_close_their_gate(clock):
    sched, registry = _sched(max_num_seqs=1)
    first, second = _seq(8), _seq(8)
    sched.add(first)
    _run(sched, [first])
    sched.add(second)
    sched.schedule()
    assert _stops(registry) == {"max_num_seqs": 1}
    clock[0] += 1.0
    sched.stop_charging_admission_gates()
    assert _gates(registry) == {"max_num_seqs": 1.0}


def test_the_rows_of_one_pass_stop_admission_at_max_num_seqs():
    sched, registry = _sched(max_num_seqs=1)
    sched.add(_seq(8))
    sched.add(_seq(8))
    sched.schedule()
    assert _stops(registry) == {"max_num_seqs": 1}


def test_a_refused_page_fit_stops_admission_for_kv_blocks():
    sched, registry = _sched(num_kvcache_blocks=10)
    first, second = _seq(24), _seq(24)
    sched.add(first)
    _run(sched, [first])
    sched.add(second)
    sched.schedule()
    assert second in sched.waiting
    assert _stops(registry) == {"kv_blocks": 1}


def test_a_full_state_pool_stops_admission_for_state_slots(clock):
    sched, registry = _sched(pool_entries={"state": 1})
    first = _seq(8, has_per_req_cache=True)
    second = _seq(8, has_per_req_cache=True)
    sched.add(first)
    _run(sched, [first])
    sched.add(second)
    sched.schedule()
    assert _stops(registry) == {"state_slots": 1}
    clock[0] += 1.0
    sched.stop_charging_admission_gates()
    assert _gates(registry) == {"state_slots": 1.0}


def test_a_seat_for_a_parked_load_stops_admission_for_load_parked_cap(monkeypatch):
    sched, registry = _sched(max_num_seqs=2)
    monkeypatch.setattr(sched, "_query_connector_prefill_match", lambda seq, skip: True)
    sched._num_parked_remote_kv = 2
    sched.add(_seq(8))
    sched.schedule()
    assert _stops(registry) == {"load_parked_cap": 1}


def test_a_deferred_receive_stops_admission_for_decode_reserve(monkeypatch):
    sched, registry = _sched()
    monkeypatch.setattr(sched, "_query_connector_prefill_match", lambda seq, skip: True)
    sched.pd_admission = SimpleNamespace(
        check=lambda seq, probe, running: (False, None), scheduled=lambda seqs: None
    )
    sched.add(_seq(8))
    sched.schedule()
    assert _stops(registry) == {"decode_reserve": 1}


def test_a_failed_take_back_stops_admission_as_other(monkeypatch):
    sched, registry = _sched()
    monkeypatch.setattr(
        sched, "_confirm_remote_load_after_alloc", lambda seq, needs: True
    )
    monkeypatch.setattr(sched, "_drop_state_leg_of_kv_load", lambda seq: False)
    seq = _seq(8)
    sched.add(seq)
    sched.schedule()
    assert seq in sched.waiting
    assert _stops(registry) == {"other": 1}


def test_a_scheduler_delay_stops_admission_for_prefill_delay(monkeypatch):
    sched, registry = _sched(scheduler_delay_factor=1.0)
    monkeypatch.setattr(sched, "_passed_delay", lambda now: False)
    sched.add(_seq(8))
    sched.schedule()
    assert _stops(registry) == {"prefill_delay": 1}


@pytest.mark.parametrize(
    "args, reason",
    [
        ((False, 0, 0, 64), "prefill_delay"),  # the delayer held prefill
        ((True, 4, 0, 64), "max_num_seqs"),
        ((True, 0, 64, 64), "token_budget"),
        ((True, 0, 0, 0), "decode_reserve"),  # no budget beside the decodes
    ],
)
def test_a_loop_condition_names_the_exit(args, reason):
    sched, _ = _sched()
    assert sched._loop_exit_reason(*args) == reason


def test_a_binding_cost_balance_is_cost_limit_not_token_budget():
    sched, _ = _sched()
    assert sched._budget_stop(0, 0, 64) == "token_budget"
    sched._tick_cost_limit, sched._tick_cost = 0.0, 0.0
    sched._balance_min_tokens = 0
    assert sched._budget_stop(0, 0, 64) == "cost_limit"
    sched._tick_cost_limit = sched._tick_cost = 1.0
    assert sched._loop_exit_reason(True, 0, 0, 64) == "cost_limit"


# -- set-asides ------------------------------------------------------------


def test_a_pass_that_sets_every_waiter_aside_charges_its_gate(clock, monkeypatch):
    sched, registry = _sched()
    monkeypatch.setattr(sched.block_manager, "shared_prefix_pending", lambda seq: True)
    # This branch lands a pending copy inside the pass when it can; hold it.
    monkeypatch.setattr(sched, "_land_copy_in_pass", lambda seq: False)
    seq = _seq(8)
    sched.add(seq)
    sched.schedule()
    clock[0] += 2.0
    sched.schedule()
    assert seq in sched.waiting
    assert _stops(registry) == {"inflight_prefix_wait": 2}
    assert _gates(registry) == {"inflight_prefix_wait": 2.0}


def test_an_unanswered_tier_lookup_sets_a_waiter_aside(monkeypatch):
    sched, registry = _sched()
    connector = _Connector()
    connector.lookup_pending = lambda seq: True
    sched.kv_connector = connector
    sched.add(_seq(8))
    sched.schedule()
    assert _stops(registry) == {"tier_lookup": 1}


def test_an_unready_decode_sets_a_waiter_aside():
    sched, registry = _sched()
    connector = _Connector()
    connector.admission_ready = lambda seq: False
    sched.kv_connector = connector
    sched.add(_seq(8))
    sched.schedule()
    assert _stops(registry) == {"decode_not_ready": 1}


def test_a_spent_bypass_names_a_prefix_waiters_reason(clock, monkeypatch):
    """`decode_not_ready` spends no bypass budget, so it cannot be the stop."""
    sched, registry = _sched()
    unready, pending, blocked = _seq(8), _seq(8), _seq(8)
    connector = _Connector()
    connector.admission_ready = lambda seq: seq is not unready
    sched.kv_connector = connector
    monkeypatch.setattr(
        sched.block_manager, "shared_prefix_pending", lambda seq: seq is pending
    )
    # This branch lands a pending copy inside the pass when it can; hold it.
    monkeypatch.setattr(sched, "_land_copy_in_pass", lambda seq: False)
    monkeypatch.setattr(sched, "_prefix_bypass_limit", lambda: 0)
    for seq in (unready, pending, blocked):
        sched.add(seq)
    sched.schedule()
    assert blocked in sched.waiting
    assert _stops(registry) == {"inflight_prefix_wait": 1}
    clock[0] += 1.0
    sched.stop_charging_admission_gates()
    assert _gates(registry) == {"inflight_prefix_wait": 1.0, "decode_not_ready": 1.0}


def test_a_stop_with_a_waiter_behind_it_wins_over_a_set_aside(clock, monkeypatch):
    sched, registry = _sched(num_kvcache_blocks=10)
    running, pending, refused = _seq(24), _seq(8), _seq(24)
    sched.add(running)
    _run(sched, [running])
    monkeypatch.setattr(
        sched.block_manager, "shared_prefix_pending", lambda seq: seq is pending
    )
    # This branch lands a pending copy inside the pass when it can; hold it.
    monkeypatch.setattr(sched, "_land_copy_in_pass", lambda seq: False)
    sched.add(pending)
    sched.add(refused)
    sched.schedule()
    assert _stops(registry) == {"kv_blocks": 1}  # one stop per pass
    clock[0] += 1.0
    sched.stop_charging_admission_gates()
    assert _gates(registry) == {"kv_blocks": 1.0, "inflight_prefix_wait": 1.0}


def test_a_parked_load_is_not_a_waiting_request(clock):
    sched, registry = _sched()
    sched.kv_connector = _Connector()
    seq = _seq(8)
    sched.add(seq)
    bm = sched.block_manager
    assert bm.allocate(seq, bm.can_allocate(seq))
    seq.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    sched._count_inflight_load(seq)
    sched.schedule()
    clock[0] += 1.0
    sched.schedule()
    assert seq in sched.waiting
    assert _stops(registry) == {}
    assert _gates(registry) == {}


# -- where no pass runs ----------------------------------------------------


def test_waiting_ended_outside_a_pass_charges_the_idle_span_to_no_gate(clock):
    from aiter_stub import stubbed_aiter

    with stubbed_aiter():
        from atom.model_engine.engine_core import EngineCore

    sched, registry = _sched(max_num_batched_tokens=16)
    sched.add(_seq(16))
    sched.add(_seq(8))
    sched.schedule()
    clock[0] += 1.0
    engine = SimpleNamespace(
        scheduler=sched,
        output_queue=queue.Queue(),
        _release_request_resources=lambda seqs: None,
    )
    assert EngineCore._end_waiting(engine, "aborted") == 1
    clock[0] += 300.0
    sched.schedule()
    assert _gates(registry) == {"token_budget": 1.0}


@pytest.mark.parametrize("pp_head", [False, True])
def test_a_held_engine_charges_its_hold_to_no_gate(clock, monkeypatch, pp_head):
    from aiter_stub import stubbed_aiter

    with stubbed_aiter():
        from atom.model_engine import engine_core, pp_engine_core

    def hold(seconds):
        clock[0] += 300.0  # the weights stay parked for minutes

    timer = SimpleNamespace(monotonic=lambda: clock[0], sleep=hold)
    monkeypatch.setattr(engine_core, "time", timer)
    monkeypatch.setattr(pp_engine_core, "time", timer)
    sched, registry = _sched(max_num_batched_tokens=16)
    sched.add(_seq(16))
    sched.add(_seq(8))
    sched.schedule()
    clock[0] += 1.0
    passes = iter([False, True])
    engine = SimpleNamespace(
        utility_queue=None,
        utility_handler=SimpleNamespace(
            process_queue=lambda *a: None, push_metrics=lambda **k: None
        ),
        scheduler=sched,
        pull_and_process_input_queue=lambda: next(passes),
        _is_engine_held=lambda: True,
        _report_held_kv_work=lambda: None,
        _drain_kv_work_at_exit=lambda: None,
        runner_mgr=SimpleNamespace(call_func=lambda *a, **k: None),
    )
    if pp_head:
        pp_engine_core.PPEngineCoreProc._head_busy_loop(engine)
    else:
        engine_core.EngineCore.busy_loop(engine)
    sched.schedule()  # the first pass after the hold
    assert _gates(registry) == {"token_budget": 1.0}


def _full_pp_head(scheduler):
    from aiter_stub import stubbed_aiter

    with stubbed_aiter():
        from atom.model_engine.pp_engine_core import PPEngineCoreProc

    proc = PPEngineCoreProc.__new__(PPEngineCoreProc)
    proc.pp_max_inflight = 1
    proc._in_flight = deque([(None, {}, False)])  # never completes
    proc._stages_push_load_terminals = False
    proc._dynamic_chunking_enabled = False
    proc.scheduler = scheduler
    proc.runner_mgr = SimpleNamespace(call_func=lambda *a, **k: None)
    proc.pp_transport = SimpleNamespace(recv_completion=lambda **_: None)
    proc._poll_kv_transfer_progress = lambda: None
    return proc


def test_a_full_pp_pipeline_counts_pp_inflight_only_while_a_request_waits(clock):
    sched, registry = _sched()
    proc = _full_pp_head(sched)
    proc._pp_head_step()
    assert _stops(registry) == {}
    sched.add(_seq(8))
    proc._pp_head_step()
    clock[0] += 0.5
    proc._pp_head_step()
    assert _stops(registry) == {"pp_inflight": 2}
    clock[0] += 0.5
    sched.stop_charging_admission_gates()
    assert _gates(registry) == {"pp_inflight": 1.0}
