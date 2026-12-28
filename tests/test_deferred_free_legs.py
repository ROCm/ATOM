# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`atom:requests_deferred_free_seconds`: request-seconds held in deferred free,
by the connector leg holding each request."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from conftest import MockConfig
from prometheus_client import CollectorRegistry, generate_latest
from prometheus_client.parser import text_string_to_metric_families

from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
from atom.kv_transfer.disaggregation.multi.multi_connector import (
    MultiConnectorScheduler,
)
from atom.metrics.scheduler import DEFERRED_FREE_LEGS, SchedulerMetrics
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import Sequence

SECONDS = "atom:requests_deferred_free_seconds_total"


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("atom.metrics.scheduler.time.perf_counter", lambda: now[0])
    return now


class LegConnector(KVConnectorSchedulerBase):
    """Names each held request's legs; defers while it names any."""

    is_producer = False
    is_offload = False

    def __init__(self):
        self.legs: dict[int, tuple[str, ...]] = {}

    def should_defer_free(self, seq):
        return bool(self.legs.get(seq.id))

    def deferring_legs(self, seq):
        return self.legs.get(seq.id, ())

    def get_num_new_matched_tokens(self, seq):
        return 0, False

    def build_connector_meta(self):
        return None

    def update_state_after_alloc(self, seq): ...
    def request_finished(self, seq): ...
    def send_finished(self, req_id): ...
    def source_blocks_released(self, seq): ...


def scheduler_with_legs():
    scheduler = Scheduler(MockConfig())
    registry = CollectorRegistry()
    scheduler.metrics = SchedulerMetrics(registry=registry)
    scheduler.kv_connector = LegConnector()
    return scheduler, registry


def hold(scheduler, *legs):
    seq = Sequence([1, 2, 3], block_size=4)
    scheduler.kv_connector.legs[seq.id] = legs
    scheduler.deferred_free_blocks[seq.id] = seq
    return seq


def release(scheduler, seq):
    scheduler.kv_connector.legs.pop(seq.id)
    scheduler._maybe_release_deferred(seq)
    assert seq.id not in scheduler.deferred_free_blocks


def held_seconds(registry, leg, dp_rank="0", engine_role="default"):
    labels = {"dp_rank": dp_rank, "engine_role": engine_role, "leg": leg}
    return registry.get_sample_value(SECONDS, labels)


def test_every_leg_exports_zero_at_startup():
    registry = CollectorRegistry()
    SchedulerMetrics(3, "decode", registry=registry)
    exposed = {
        sample.labels["leg"]: sample.value
        for family in text_string_to_metric_families(generate_latest(registry).decode())
        for sample in family.samples
        if sample.name == SECONDS
        and sample.labels["dp_rank"] == "3"
        and sample.labels["engine_role"] == "decode"
    }
    assert exposed == dict.fromkeys(DEFERRED_FREE_LEGS, 0.0)


def test_each_held_request_takes_one_leg():
    scheduler, _ = scheduler_with_legs()
    hold(scheduler, "send")
    hold(scheduler, "save")
    hold(scheduler, "send", "save")
    hold(scheduler, "save", "send", "save")
    hold(scheduler)
    aborted = hold(scheduler, "send")
    aborted._awaiting_aborted_load_cleanup = True
    counts = scheduler.deferred_free_by_leg()
    assert counts == {"send": 1, "save": 1, "send_save": 2, "load": 1, "other": 1}
    assert sum(counts.values()) == len(scheduler.deferred_free_blocks)


def test_a_connector_without_legs_holds_in_other():
    scheduler, _ = scheduler_with_legs()
    scheduler.kv_connector = None
    hold_seq = Sequence([1, 2, 3], block_size=4)
    scheduler.deferred_free_blocks[hold_seq.id] = hold_seq
    assert scheduler.deferred_free_by_leg()["other"] == 1


def test_held_counts_are_charged_until_the_next_sample_at_most_twice_a_second(
    clock,
):
    scheduler, registry = scheduler_with_legs()
    hold(scheduler, "send")
    sent = hold(scheduler, "send")
    hold(scheduler, "save")
    scheduler.sample_deferred_legs()
    clock[0] += 4
    scheduler.kv_connector.legs[sent.id] = ()  # no longer deferring, not popped
    scheduler.sample_deferred_legs()
    assert held_seconds(registry, "send") == 8
    assert held_seconds(registry, "save") == 4
    assert held_seconds(registry, "other") == 0
    clock[0] += 0.25
    scheduler.sample_deferred_legs()
    assert held_seconds(registry, "send") == 8
    assert held_seconds(registry, "other") == 0
    clock[0] += 0.25
    scheduler.sample_deferred_legs()
    assert held_seconds(registry, "send") == pytest.approx(8.5)
    assert held_seconds(registry, "other") == pytest.approx(0.5)


def test_the_schedule_and_kv_update_sites_sample(clock):
    scheduler, registry = scheduler_with_legs()
    hold(scheduler, "send")
    scheduler._update_from_kv_xfer_finished(None)
    clock[0] += 1
    scheduler.schedule()
    assert held_seconds(registry, "send") == 1
    clock[0] += 2
    scheduler._update_from_kv_xfer_finished(None)
    assert held_seconds(registry, "send") == 3


def test_an_idle_gap_after_the_last_release_is_not_charged(clock):
    scheduler, registry = scheduler_with_legs()
    seq = hold(scheduler, "send")
    scheduler.sample_deferred_legs()
    clock[0] += 2
    release(scheduler, seq)
    assert held_seconds(registry, "send") == 2
    clock[0] += 300
    scheduler._update_from_kv_xfer_finished(None)
    scheduler.schedule()
    assert held_seconds(registry, "send") == 2


def test_a_short_hold_right_after_the_set_drained_is_charged(clock):
    scheduler, registry = scheduler_with_legs()
    first = hold(scheduler, "save")
    scheduler.sample_deferred_legs()
    clock[0] += 1
    release(scheduler, first)
    clock[0] += 0.1
    seq = hold(scheduler, "send")
    scheduler.sample_deferred_legs()
    clock[0] += 0.2
    release(scheduler, seq)
    assert held_seconds(registry, "save") == 1
    assert held_seconds(registry, "send") == pytest.approx(0.2)


def test_nothing_held_and_nothing_charging_skips_the_classification():
    scheduler, _ = scheduler_with_legs()
    scheduler.deferred_free_by_leg = Mock(side_effect=AssertionError("classified"))
    scheduler.sample_deferred_legs()
    scheduler.sample_deferred_legs(force=True)
    scheduler.schedule()
    scheduler._update_from_kv_xfer_finished(None)


def test_the_pp_head_kv_poll_samples():
    from aiter_stub import stubbed_aiter

    with stubbed_aiter():
        from atom.model_engine.pp_engine_core import PPEngineCoreProc

    proc = PPEngineCoreProc.__new__(PPEngineCoreProc)
    proc.kv_transfer_enabled = True
    proc.scheduler = SimpleNamespace(sample_deferred_legs=Mock())
    proc.runner_mgr = SimpleNamespace(call_func_with_aggregation=lambda _: None)
    proc.pp_transport = SimpleNamespace(recv_kv_status=lambda timeout_ms: [])
    proc._poll_kv_transfer_progress()
    proc.scheduler.sample_deferred_legs.assert_called_once_with()


class FlagConnector(KVConnectorSchedulerBase):
    is_producer = False

    def __init__(self, defers, **flags):
        self.defers = defers
        for name, value in flags.items():
            setattr(self, name, value)

    def should_defer_free(self, seq):
        return self.defers


FlagConnector.__abstractmethods__ = frozenset()


@pytest.mark.parametrize(
    "defers,flags,legs",
    [
        (True, {"is_producer": True}, ("send",)),
        (True, {"is_offload": True}, ("save",)),
        (True, {"is_producer": False}, ()),
        (False, {"is_producer": True}, ()),
        (False, {"is_offload": True}, ()),
    ],
)
def test_base_connector_legs_follow_its_flags(defers, flags, legs):
    seq = SimpleNamespace(id=1)
    assert FlagConnector(defers, **flags).deferring_legs(seq) == legs


def test_multi_connector_joins_its_subs_legs():
    seq = SimpleNamespace(id=1)
    multi = MultiConnectorScheduler.__new__(MultiConnectorScheduler)
    multi._connectors = [
        FlagConnector(True, is_producer=True),
        FlagConnector(True, is_offload=True),
    ]
    assert multi.deferring_legs(seq) == ("send", "save")
    multi._connectors[0].defers = False
    assert multi.deferring_legs(seq) == ("save",)
