# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Prefill admission stops and gate seconds (`atom:prefill_admission_*`)."""

from collections import deque
from queue import Queue
from types import SimpleNamespace

import pytest
from conftest import MockConfig
from prometheus_client import CollectorRegistry

from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
from atom.kv_transfer.disaggregation.blocked_head_walk import BlockedHeadWalk
from atom.metrics.scheduler import ADMISSION_STOP_REASONS, SchedulerMetrics
from atom.model_engine.engine_utility import EngineUtilityHandler
from atom.model_engine.prefill_order import ShortFirstOrder
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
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


@pytest.fixture(autouse=True)
def _write_at_once(monkeypatch):
    monkeypatch.setattr("atom.metrics.summed_counters.WRITE_INTERVAL_S", 0.0)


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
    sched.metrics = SchedulerMetrics(registry=registry)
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


def test_every_reason_is_exported_from_zero():
    registry = CollectorRegistry()
    SchedulerMetrics(registry=registry)
    for reason in ADMISSION_STOP_REASONS:
        stops = {**LABELS, "reason": reason}
        gate = {**LABELS, "gate": reason}
        get = registry.get_sample_value
        assert get("atom:prefill_admission_stops_total", stops) == 0.0
        assert get("atom:prefill_admission_gate_seconds_total", gate) == 0.0


def test_gates_closed_together_each_take_the_interval(clock):
    registry = CollectorRegistry()
    metrics = SchedulerMetrics(registry=registry)
    metrics.report_gates(["kv_blocks", "max_num_seqs"])
    clock[0] += 3.0
    metrics.report_gates([])
    assert _gates(registry) == {"kv_blocks": 3.0, "max_num_seqs": 3.0}


def test_a_pass_writes_at_most_once_a_second_and_when_all_gates_open(
    clock, monkeypatch
):
    monkeypatch.setattr("atom.metrics.summed_counters.WRITE_INTERVAL_S", 1.0)
    registry = CollectorRegistry()
    metrics = SchedulerMetrics(registry=registry)
    metrics.report_gates(["kv_blocks"])
    clock[0] += 0.25
    metrics.report_gates(["kv_blocks"])  # the first write, at once
    assert _gates(registry) == {"kv_blocks": 0.25}
    clock[0] += 0.5
    metrics.record_admission_stop("kv_blocks")
    metrics.report_gates(["kv_blocks"])  # held back: within the second
    assert _gates(registry) == {"kv_blocks": 0.25} and _stops(registry) == {}
    clock[0] += 0.75
    metrics.report_gates(["kv_blocks"])
    assert _gates(registry) == {"kv_blocks": 1.5}
    assert _stops(registry) == {"kv_blocks": 1}
    clock[0] += 0.25
    metrics.report_gates([])  # every gate opens: written at once
    assert _gates(registry) == {"kv_blocks": 1.75}


def test_unchanged_gates_are_settled_only_when_a_write_is_due(clock, monkeypatch):
    monkeypatch.setattr("atom.metrics.summed_counters.WRITE_INTERVAL_S", 1.0)
    registry = CollectorRegistry()
    metrics = SchedulerMetrics(registry=registry)
    metrics.report_gates(["kv_blocks"])
    clock[0] += 0.5
    metrics.report_gates(["kv_blocks"])  # the first write
    for _ in range(3):
        clock[0] += 0.25
        metrics.report_gates(["kv_blocks"])
    assert not metrics._admission_sums.unwritten
    metrics.report_gates(["max_num_seqs"])  # other gates: the old one is settled
    clock[0] += 0.25
    metrics.report_gates([])
    assert _gates(registry) == {"kv_blocks": 1.25, "max_num_seqs": 0.25}
    assert not metrics.charging_gates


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
    sched.metrics.report_gates(())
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
    sched.metrics.report_gates(())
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
    sched.metrics.report_gates(())
    assert _gates(registry) == {"state_slots": 1.0}


def test_a_waiter_that_owns_its_state_slots_is_not_short_of_them(clock):
    """A resumed offload load waits with its slots; the pool being full, partly
    with them, does not hold it back."""
    sched, registry = _sched(pool_entries={"state": 1})
    resumed = _seq(8, has_per_req_cache=True)
    resumed.state_slots = [0]
    sched.block_manager.state.has_free = lambda n: False
    sched._report_gates(resumed, ("prefill_delay",))
    clock[0] += 1.0
    sched.metrics.report_gates(())
    assert _gates(registry) == {"prefill_delay": 1.0}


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


def test_a_receive_without_private_pages_stops_admission_for_kv_blocks(monkeypatch):
    sched, registry = _sched(enable_prefix_caching=True)
    first, second = _seq(24), _seq(28)
    sched.add(first)
    _run(sched, [first])
    monkeypatch.setattr(sched, "_query_connector_prefill_match", lambda seq, skip: True)
    monkeypatch.setattr(sched, "_lower_hbm_hit_for_receive", lambda seq, probe: False)
    sched.add(second)
    sched.schedule()
    assert _stops(registry) == {"kv_blocks": 1}


def test_a_replays_load_without_a_seat_stops_admission_for_load_parked_cap():
    sched, registry = _sched(max_num_seqs=2)
    sched._num_parked_remote_kv = 2
    seq = _seq(8)
    seq.replay_kv_load = True
    sched.add(seq)
    sched.schedule()
    assert _stops(registry) == {"load_parked_cap": 1}


def test_a_prompt_the_step_budget_cannot_start_stops_for_token_budget(monkeypatch):
    sched, registry = _sched()
    monkeypatch.setattr(sched, "_prefill_chunk_for_budget", lambda *a, **k: None)
    sched.add(_seq(8))
    sched.schedule()
    assert _stops(registry) == {"token_budget": 1}


def test_an_admission_the_step_budget_takes_back_stops_for_token_budget(monkeypatch):
    sched, registry = _sched()
    below_resume = iter([False, True])  # the look before the allocation, then after
    monkeypatch.setattr(sched, "_waits_below_resume", lambda *a: next(below_resume))
    seq = _seq(8)
    sched.add(seq)
    sched.schedule()
    assert seq in sched.waiting
    assert _stops(registry) == {"token_budget": 1}


def test_a_taken_back_admission_is_judged_from_where_its_chunk_started(monkeypatch):
    """A cost target that covers the step's tokens from 0 but not from 40."""
    sched, registry = _sched()
    seq = _seq(48)
    looks = []

    def below_resume(*args):
        looks.append(args)
        if len(looks) == 1:
            return False
        seq.num_cached_tokens = 40  # what the allocation resumed at
        sched._balance_token_weight, sched._balance_min_tokens = 0, 0
        sched._tick_cost, sched._tick_cost_limit = 0.0, 64 * 64 / 2
        return True

    monkeypatch.setattr(sched, "_waits_below_resume", below_resume)
    sched.add(seq)
    sched.schedule()
    assert seq in sched.waiting and seq.num_cached_tokens == 0
    assert _stops(registry) == {"cost_limit": 1}


@pytest.mark.parametrize(
    "allocated, reason",
    [
        (None, "tier_lookup"),  # held for the state tier's verdict
        (False, "kv_blocks"),  # its boundary could not be made private
    ],
)
def test_an_allocation_that_fails_names_what_it_lacked(monkeypatch, allocated, reason):
    sched, registry = _sched()
    monkeypatch.setattr(sched, "_allocate_admitted_prefill", lambda *a: allocated)
    seq = _seq(8)
    sched.add(seq)
    sched.schedule()
    assert seq in sched.waiting
    assert _stops(registry) == {reason: 1}


def test_the_shortest_first_order_stops_at_full_seats(monkeypatch):
    sched, registry = _sched(max_num_seqs=1)
    first = _seq(8)
    sched.add(first)
    _run(sched, [first])
    monkeypatch.setattr(sched, "_muse_admission", True)
    monkeypatch.setattr(sched.admission_policy, "allow", lambda *a: True)
    # The seats fill between the loop's own check and the pick.
    monkeypatch.setattr(sched, "_loop_exit_reason", lambda *a: "other")
    sched.add(_seq(8))
    sched.schedule()
    assert _stops(registry) == {"max_num_seqs": 1}


def test_a_declined_lookup_detach_stops_admission_as_other(monkeypatch):
    sched, registry = _sched()
    connector = _Connector()
    connector.detach_lookup = lambda seq, tokens: False
    sched.kv_connector = connector
    probe = sched._admission_probe
    monkeypatch.setattr(sched, "_admission_probe", lambda seq: (*probe(seq)[:2], True))
    monkeypatch.setattr(sched, "_decline_lookup_detach", lambda seq: None)
    seq = _seq(8)
    sched.add(seq)
    sched.schedule()
    assert seq in sched.waiting
    assert _stops(registry) == {"other": 1}


def test_a_failed_disown_stops_admission_as_other(monkeypatch):
    sched, registry = _sched()
    allocate = sched._allocate_admitted_prefill

    def allocate_at_a_joint_boundary(seq, *args):
        allocated = allocate(seq, *args)
        seq.offload_joint.boundary_tokens = 4
        return allocated

    monkeypatch.setattr(
        sched, "_allocate_admitted_prefill", allocate_at_a_joint_boundary
    )
    bm = sched.block_manager
    monkeypatch.setattr(bm, "retreat_joint_to_hbm", lambda seq: False)
    monkeypatch.setattr(bm, "disown_claimed_prefix", lambda seq: False)
    seq = _seq(8)
    sched.add(seq)
    sched.schedule()
    assert seq in sched.waiting
    assert _stops(registry) == {"other": 1}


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


def test_a_scheduler_delay_wins_over_a_budget_the_running_prefills_spent(monkeypatch):
    """The loop asks for the delay before the budget; the exit does not ask again."""
    sched, registry = _sched(max_num_batched_tokens=16, scheduler_delay_factor=1.0)
    monkeypatch.setattr(sched, "_passed_delay", lambda now: True)
    sched.add(_seq(40))
    _run(sched, [])  # its first chunk
    assert sched._partial_prefill_count == 1
    answers = [False]
    monkeypatch.setattr(sched, "_passed_delay", lambda now: answers.pop())
    late = _seq(8)
    sched.add(late)
    sched.schedule()  # the prompt in progress takes the whole step
    assert late in sched.waiting
    assert _stops(registry) == {"prefill_delay": 1}
    assert not answers


@pytest.mark.parametrize(
    "args, reason",
    [
        ((False, 0, 4, 64, 64), "prefill_delay"),  # the delayer held prefill
        ((True, 0, 4, 64, 64), "other"),  # the prefill order's heads ran out
        ((True, 1, 4, 64, 64), "max_num_seqs"),
        ((True, 1, 0, 64, 64), "token_budget"),
        ((True, 1, 0, 0, 0), "decode_reserve"),  # no budget beside the decodes
        ((True, 1, 0, 0, 64), "cost_limit"),
    ],
)
def test_a_loop_condition_names_the_exit(args, reason):
    sched, _ = _sched()
    assert sched._loop_exit_reason(*args) == reason


def test_a_binding_cost_balance_is_cost_limit_not_token_budget():
    sched, _ = _sched()
    assert sched._budget_stop(0, 0, 64, False) == "token_budget"
    sched._tick_cost_limit, sched._tick_cost = 0.0, 0.0
    sched._balance_min_tokens = 0
    assert sched._budget_stop(0, 0, 64, False) == "cost_limit"
    # The cost target does not hold back the step's first whole prefill.
    assert sched._budget_stop(0, 0, 64, True) == "token_budget"


# -- set-asides ------------------------------------------------------------


def test_a_pass_that_sets_every_waiter_aside_charges_its_gate(clock, monkeypatch):
    sched, registry = _sched()
    monkeypatch.setattr(sched.block_manager, "shared_prefix_pending", lambda seq: True)
    seq = _seq(8)
    sched.add(seq)
    sched.schedule()
    clock[0] += 2.0
    sched.schedule()
    assert seq in sched.waiting
    assert _stops(registry) == {"inflight_prefix_wait": 2}
    assert _gates(registry) == {"inflight_prefix_wait": 2.0}


def test_a_running_producers_prefix_sets_a_waiter_aside(monkeypatch):
    sched, registry = _sched()
    sched._local_prefill_coalescing = True
    monkeypatch.setattr(sched, "_wait_for_inflight_prefix", lambda seq, cached: True)
    sched.add(_seq(8))
    sched.schedule()
    assert _stops(registry) == {"inflight_prefix_wait": 1}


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
    monkeypatch.setattr(sched, "_prefix_bypass_limit", lambda: 0)
    for seq in (unready, pending, blocked):
        sched.add(seq)
    sched.schedule()
    assert blocked in sched.waiting
    assert _stops(registry) == {"inflight_prefix_wait": 1}
    clock[0] += 1.0
    sched.metrics.report_gates(())
    assert _gates(registry) == {"inflight_prefix_wait": 1.0, "decode_not_ready": 1.0}


def test_a_stop_with_a_waiter_behind_it_wins_over_a_set_aside(clock, monkeypatch):
    sched, registry = _sched(num_kvcache_blocks=10)
    running, pending, refused = _seq(24), _seq(8), _seq(24)
    sched.add(running)
    _run(sched, [running])
    monkeypatch.setattr(
        sched.block_manager, "shared_prefix_pending", lambda seq: seq is pending
    )
    sched.add(pending)
    sched.add(refused)
    sched.schedule()
    assert _stops(registry) == {"kv_blocks": 1}  # one stop per pass
    clock[0] += 1.0
    sched.metrics.report_gates(())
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


def test_a_parked_load_on_a_held_tick_is_not_a_waiting_request(clock, monkeypatch):
    sched, registry = _sched()
    connector = _Connector()
    connector.runs_no_prefill = lambda seq: False
    sched.kv_connector = connector
    held = SimpleNamespace(allow=False, prefillable_ranks=1)
    monkeypatch.setattr("atom.model_engine.scheduler.PrefillDecision", lambda **k: held)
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


def test_a_head_walked_past_is_set_aside_for_what_it_lacks(monkeypatch):
    sched, registry = _sched(num_kvcache_blocks=10)
    monkeypatch.setattr(sched, "blocked_head_walk", BlockedHeadWalk())
    first, big, small = _seq(32), _seq(16), _seq(4)
    sched.add(first)
    _run(sched, [first])
    sched.add(big)
    sched.add(small)
    sched.schedule()
    assert list(sched.waiting) == [big] and small in sched.running
    assert _stops(registry) == {"kv_blocks": 1}


def test_a_spent_bypass_bound_stops_for_the_parked_heads_reason(monkeypatch):
    sched, registry = _sched()
    parked = _seq(8)
    monkeypatch.setattr(
        sched.block_manager, "shared_prefix_pending", lambda seq: seq is parked
    )
    monkeypatch.setattr(sched, "_prefix_bypass_limit", lambda: 0)
    sched.add(parked)
    sched.add(_seq(8))
    sched.schedule()
    assert len(sched.waiting) == 2
    assert _stops(registry) == {"inflight_prefix_wait": 1}


def test_a_bypass_bound_spent_on_a_parked_load_stops_as_other(monkeypatch):
    """The load was admitted already: it set no waiter aside to name."""
    sched, registry = _sched()
    sched.kv_connector = _Connector()
    parked = _seq(8)
    parked.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    monkeypatch.setattr(
        sched.block_manager, "shared_prefix_pending", lambda seq: seq is parked
    )
    monkeypatch.setattr(sched, "_prefix_bypass_limit", lambda: 0)
    sched.add(parked)
    sched.add(_seq(8))
    sched.schedule()
    assert len(sched.waiting) == 2
    assert _stops(registry) == {"other": 1}


@pytest.mark.parametrize("bypass_limit", [0, 2])
def test_a_held_tick_that_admits_only_receives_is_prefill_delay(
    monkeypatch, bypass_limit
):
    sched, registry = _sched()
    monkeypatch.setattr(sched, "_prefix_bypass_limit", lambda: bypass_limit)
    connector = _Connector()
    connector.runs_no_prefill = lambda seq: False
    sched.kv_connector = connector
    held = SimpleNamespace(allow=False, prefillable_ranks=1)
    monkeypatch.setattr("atom.model_engine.scheduler.PrefillDecision", lambda **k: held)
    sched.add(_seq(8))
    sched.schedule()
    assert _stops(registry) == {"prefill_delay": 1}


def _hold_prefill(sched, monkeypatch):
    """A tick the delayer holds, where a receive may still be admitted."""
    sched.kv_connector = _Connector()
    sched.kv_connector.runs_no_prefill = lambda seq: True
    held = SimpleNamespace(allow=False, prefillable_ranks=1)
    monkeypatch.setattr("atom.model_engine.scheduler.PrefillDecision", lambda **k: held)


def test_a_receive_with_nothing_to_load_on_a_held_tick_is_prefill_delay(monkeypatch):
    sched, registry = _sched()
    _hold_prefill(sched, monkeypatch)
    monkeypatch.setattr(
        sched, "_query_connector_prefill_match", lambda seq, skip: False
    )
    sched.add(_seq(8))
    sched.schedule()
    assert _stops(registry) == {"prefill_delay": 1}


def test_a_held_tick_without_budget_for_a_receive_is_decode_reserve(monkeypatch):
    sched, registry = _sched(enable_mixed_prefill_decode=True)
    _hold_prefill(sched, monkeypatch)
    monkeypatch.setattr(sched, "_budget_for_decodes", lambda *a, **k: 0)
    sched.add(_seq(8))
    sched.schedule()
    assert _stops(registry) == {"decode_reserve": 1}


def test_a_drain_holds_a_waiter_back_at_no_gate(clock):
    sched, registry = _sched(max_num_seqs=1)
    first, second = _seq(8), _seq(8)
    sched.add(first)
    _run(sched, [first])
    sched.add(second)
    sched.admission_closed = True
    sched.schedule()
    clock[0] += 5.0
    sched.schedule()
    assert second in sched.waiting
    assert _stops(registry) == {}
    assert _gates(registry) == {}


def test_a_waiter_kept_behind_a_long_prompt_in_progress_is_other():
    """Short-first runs one short head, then the long prompt in progress: the
    waiting long prompt stops at the order, not at a budget."""
    sched, registry = _sched(max_num_batched_tokens=16)
    sched.prefill_order = ShortFirstOrder(rows=4, long_rows=4, max_skips=0)
    sched.add(_seq(40))
    _run(sched, [])  # its first chunk; the rest is in progress
    assert sched._partial_prefill_count == 1
    short, late = _seq(4), _seq(40)
    sched.add(short)
    sched.add(late)
    sched.schedule()
    assert list(sched.waiting) == [late]
    assert _stops(registry) == {"other": 1}


# -- where no pass runs ----------------------------------------------------


def _engine_loop(clock, monkeypatch, sched, *, held, pp_head, wait_s=300.0):
    """Two rounds of a real engine loop over `sched`, which runs no pass: each
    ends in a wait of `wait_s`."""
    from aiter_stub import stubbed_aiter

    with stubbed_aiter():
        from atom.model_engine import engine_core, pp_engine_core

    def wait(*_):
        clock[0] += wait_s

    timer = SimpleNamespace(monotonic=lambda: clock[0], sleep=wait)
    monkeypatch.setattr(engine_core, "time", timer)
    monkeypatch.setattr(pp_engine_core, "time", timer)
    cls = pp_engine_core.PPEngineCoreProc if pp_head else engine_core.EngineCore
    engine = cls.__new__(cls)
    rounds = iter([False, False, True])
    engine.utility_queue, engine._has_pending_utility = Queue(), False
    engine.utility_handler = EngineUtilityHandler(None, Queue(), scheduler=sched)
    engine.scheduler = sched
    engine.runner_mgr = SimpleNamespace(call_func=lambda *a, **k: None)
    engine.pull_and_process_input_queue = lambda: next(rounds)
    engine.has_pending_kv_work = lambda: False
    engine._is_engine_held = lambda: held
    engine._is_rl_weights_offloaded = engine._is_rl_kv_offloaded = False
    engine._report_backlog = False
    engine._in_flight = deque()
    engine._wait_for_input = wait
    engine._drain_kv_work_at_exit = lambda: None
    (engine._head_busy_loop if pp_head else engine.busy_loop)()


@pytest.mark.parametrize("pp_head", [False, True])
def test_a_held_engine_charges_its_hold_to_no_gate(clock, monkeypatch, pp_head):
    sched, registry = _sched(max_num_batched_tokens=16)
    sched.add(_seq(16))
    sched.add(_seq(8))
    sched.schedule()
    clock[0] += 1.0
    _engine_loop(clock, monkeypatch, sched, held=True, pp_head=pp_head)
    sched.schedule()  # the first pass after the hold
    assert _gates(registry) == {"token_budget": 1.0}


@pytest.mark.parametrize("pp_head", [False, True])
def test_an_idle_engine_charges_a_drain_to_no_gate(clock, monkeypatch, pp_head):
    """The engine has run what it had and a drain holds the waiter back: no pass
    runs, so the gate the last one closed is charged no longer."""
    sched, registry = _sched()
    sched.add(_seq(8))
    sched.count_skipped_pass("pp_inflight")
    clock[0] += 1.0
    sched.admission_closed = True
    _engine_loop(clock, monkeypatch, sched, held=False, pp_head=pp_head)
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
    assert sched.metrics.charging_gates
    clock[0] += 1.0
    sched.abort_request(seq.id)  # ends it outside a pass
    sched.settle_time_counters()
    clock[0] += 300.0
    sched.metrics.report_gates(())
    assert _gates(registry) == {"pp_inflight": 2.0}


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
    sched.metrics.report_gates(())
    assert _gates(registry) == {"pp_inflight": 1.0}
