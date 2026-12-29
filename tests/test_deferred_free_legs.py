# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`atom:requests_deferred_free_seconds`: request-seconds held in deferred free,
by what holds each request, charged at each metrics push."""

from queue import Queue

import pytest
from conftest import MockConfig
from prometheus_client import CollectorRegistry

from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
from atom.kv_transfer.disaggregation.multi.multi_connector import (
    MultiConnectorScheduler,
)
from atom.metrics.scheduler import DEFERRED_FREE_LEGS, SchedulerMetrics
from atom.model_engine.engine_utility import EngineUtilityHandler
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import Sequence, SequenceStatus


class _Leg(KVConnectorSchedulerBase):
    """A connector that defers the free of the requests in `held`."""

    def __init__(self, *, is_producer):
        self.is_producer = is_producer
        self.is_offload = not is_producer
        self.held = set()

    def should_defer_free(self, seq):
        return seq.id in self.held

    def get_num_new_matched_tokens(self, seq):
        return 0, False

    def build_connector_meta(self):
        return None

    def update_state_after_alloc(self, seq): ...
    def request_finished(self, seq): ...
    def send_finished(self, req_id): ...
    def source_blocks_released(self, seq): ...


class _Engine:
    """A scheduler over a P/D producer and an offload tier, and its pushes."""

    def __init__(self, clock):
        self.clock = clock
        self.sched = Scheduler(MockConfig())
        self.registry = CollectorRegistry()
        self.sched.metrics = SchedulerMetrics(registry=self.registry)
        self.send, self.save = _Leg(is_producer=True), _Leg(is_producer=False)
        multi = MultiConnectorScheduler.__new__(MultiConnectorScheduler)
        multi.is_producer = multi.is_offload = True
        multi._connectors = [self.send, self.save]
        self.sched.kv_connector = multi
        self.handler = EngineUtilityHandler(None, Queue(), scheduler=self.sched)

    def hold(self, *legs):
        seq = Sequence([1, 2, 3], block_size=4)
        for leg in legs:
            leg.held.add(seq.id)
        self.sched.deferred_free_blocks[seq.id] = seq
        return seq

    def push_after(self, seconds):
        self.clock[0] += seconds
        self.handler.push_metrics()

    def seconds(self):
        values = {
            leg: self.registry.get_sample_value(
                "atom:requests_deferred_free_seconds_total",
                {"dp_rank": "0", "engine_role": "default", "leg": leg},
            )
            for leg in DEFERRED_FREE_LEGS
        }
        return values


@pytest.fixture
def engine(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("atom.metrics.scheduler.time.perf_counter", lambda: clock[0])
    return _Engine(clock)


def test_each_held_request_takes_one_leg(engine):
    engine.hold(engine.send)
    engine.hold(engine.send, engine.save)
    engine.hold(engine.save)
    loading = Sequence([1, 2, 3], block_size=4)
    loading.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    engine.sched.waiting.append(loading)
    engine.sched._count_inflight_load(loading)
    engine.sched.abort_request(loading.id)  # its load still writes
    assert engine.sched.deferred_free_by_leg() == {"send": 2, "save": 1, "load": 1}


def test_a_push_charges_the_requests_held_then_since_the_last_push(engine):
    assert engine.seconds() == {"send": 0.0, "save": 0.0, "load": 0.0}
    engine.push_after(5.0)  # nothing held
    sent = engine.hold(engine.send, engine.save)
    engine.hold(engine.send)
    engine.push_after(1.0)
    assert engine.seconds() == {"send": 2.0, "save": 0.0, "load": 0.0}
    engine.send.held.discard(sent.id)  # its save still holds it
    engine.push_after(0.5)
    assert engine.seconds() == {"send": 2.5, "save": 0.5, "load": 0.0}


def test_an_idle_engine_is_not_charged_for_what_it_released(engine):
    seq = engine.hold(engine.send)
    engine.push_after(1.0)
    engine.send.held.clear()
    engine.sched._maybe_release_deferred(seq)
    assert not engine.sched.deferred_free_blocks
    engine.push_after(300.0)
    assert engine.seconds()["send"] == 1.0
