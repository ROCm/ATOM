# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A KV store save's dispatch stamp on a PP stage of another host, on CPU.

The PP head bounds its CLOCK_MONOTONIC on each other host from the clock
samples the stages' kv_status messages carry (`atom.distributed.pp_clock`),
and stamps every save for those hosts (``dispatch_stamps``): a worker there
must never count a save younger than the head does. The property test drives
`HeadClockBounds` with random clock offsets, rates within `RHO`, transit times
and receipt delays; then the transport's samples and beacons, the stages'
loops, the requests the schedulers build and the worker that reads them.
"""

from __future__ import annotations

import itertools
import logging
import random
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import zmq
from kv_store_test_support import CHUNK, engine_config, install_fake_aiter

from atom.distributed import pp_clock
from atom.distributed.pp_clock import RHO, HeadClockBounds
from atom.distributed.pp_transport import PPStageTransport
from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.kv_transfer.offload import lazy_save
from atom.kv_transfer.offload.kv_store import scheduler as store_scheduler_mod
from atom.kv_transfer.offload.kv_store import worker as store_worker_mod
from atom.kv_transfer.offload.kv_store.scheduler import save_dispatch_fields
from atom.kv_transfer.offload.kv_store.worker import KVStoreOffloadConnector
from atom.kv_transfer.offload.metadata import LMCacheReqMeta
from atom.kv_transfer.offload.mooncake_store.worker import (
    MooncakeStoreOffloadConnector,
)
from atom.kv_transfer.offload.umbp_store.worker import UMBPStoreOffloadConnector
from atom.utils import get_open_zmq_ipc_path

HEAD, STAGE = "head-host", "stage-host"


@pytest.fixture
def aiter_arch(monkeypatch):
    """AITER's dtype table, for the connectors' namespaces (CPU runners have
    no AITER); not for the engine-loop tests, which stub AITER themselves."""
    return install_fake_aiter(monkeypatch)


@pytest.fixture
def bounds(monkeypatch):
    """A fresh head-process `BOUNDS`, on a host whose boot is ``HEAD``."""
    fresh = HeadClockBounds()
    monkeypatch.setattr(pp_clock, "BOUNDS", fresh)
    monkeypatch.setattr(pp_clock, "boot_id", lambda: HEAD)
    return fresh


# --- the bound ---------------------------------------------------------------


def _scenario(rng: random.Random) -> int:
    """One head and one other host; returns how many dispatches it checked.

    True time ``t``; the head's clock reads ``a*t + oh``, the other host's
    ``b*t + om``, with ``|a - b| <= RHO * a`` (rates within `RHO` per second
    of the head's clock), offsets up to 1e4 s apart. The host sends samples
    whose transit and receipt delays are random, a few of them seconds long;
    the head reads them in arrival order and dispatches at random instants.
    """
    a = 1.0 + rng.uniform(-5e-4, 5e-4)
    b = a * (1.0 + rng.uniform(-1.0, 1.0) * RHO)
    oh, om = rng.uniform(-1e4, 1e4), rng.uniform(-1e4, 1e4)

    def head(t):
        return a * t + oh

    def host(t):
        return b * t + om

    span = rng.uniform(1.0, 200.0)
    events = []
    for _ in range(rng.randint(0, 6)):
        sent = rng.uniform(0.0, span)
        transit = rng.expovariate(1 / 2e-3) if rng.random() > 0.1 else rng.uniform(0, 5)
        delay = rng.expovariate(1 / 1e-3)  # until the head's poll reads it
        events.append((sent + transit + delay, 0, host(sent), sent))
    for _ in range(rng.randint(1, 4)):
        events.append((rng.uniform(0.0, span + 10.0), 1, None, None))
    events.sort(key=lambda event: event[:2])
    bounds = HeadClockBounds()
    checked, tightest = 0, float("inf")
    for t, kind, sent_at, sent in events:
        if kind == 0:
            bounds.observe(STAGE, sent_at, head(t))
            tightest = min(tightest, head(t) - head(sent))
            continue
        stamps = bounds.translate(head(t))
        if tightest == float("inf"):
            assert STAGE not in stamps  # no sample: no stamp
            continue
        truth = host(t)
        # Never later than the dispatch there (1 ns of float rounding).
        assert stamps[STAGE] <= truth + 1e-9, (a, b, oh, om, events)
        # Only as early as the tightest sample's delays and the rate allowance.
        assert truth - stamps[STAGE] <= tightest + 2 * RHO * a * (span + 10) + 1e-6
        checked += 1
    return checked


def test_a_stamp_is_never_later_than_the_dispatch_on_the_other_host(monkeypatch):
    monkeypatch.setattr(pp_clock, "logger", logging.getLogger("atom.test.silent"))
    pp_clock.logger.disabled = True
    rng = random.Random(855)
    checked = sum(_scenario(rng) for _ in range(100_000))
    assert checked > 100_000


def test_samples_from_this_host_or_no_host_are_not_bounds(bounds):
    bounds.observe(HEAD, 5.0, 3.0)
    bounds.observe(None, 5.0, 3.0)
    assert bounds.translate(10.0) == {} and bounds.bounds() == {}


def test_the_tighter_sample_stays_and_widens_with_time(bounds):
    bounds.observe(STAGE, sent_at=100.0, received_at=1000.0)  # bound 900
    bounds.observe(STAGE, sent_at=200.0, received_at=1100.5)  # 900.5: looser
    assert bounds.bounds() == {STAGE: 900.0}
    bounds.observe(STAGE, sent_at=300.0, received_at=1200.05)  # 900.05 < 900.2
    assert bounds.bounds() == {STAGE: pytest.approx(900.05)}
    # 10 s after the sample: widened by RHO * 10, either side of it.
    assert bounds.translate(1210.05)[STAGE] == pytest.approx(
        1210.05 - 900.05 - RHO * 10
    )
    assert bounds.translate(1190.05)[STAGE] == pytest.approx(
        1190.05 - 900.05 - RHO * 10
    )


# --- the transport -------------------------------------------------------------


@pytest.fixture
def pipeline(monkeypatch, bounds):
    """A head and one later stage over ipc:// sockets; ``host[0]`` is the
    boot the process reports while a side sends or reads."""
    host = [HEAD]
    monkeypatch.setattr(pp_clock, "boot_id", lambda: host[0])
    ctx = zmq.Context()
    meta = ["", get_open_zmq_ipc_path()]
    token, kv = get_open_zmq_ipc_path(), get_open_zmq_ipc_path()
    head = PPStageTransport(0, 2, meta, token, kv_status_addr=kv, ctx=ctx)
    stage = PPStageTransport(1, 2, meta, token, kv_status_addr=kv, ctx=ctx)

    def send(*outputs):
        host[0] = STAGE
        for output in outputs:
            if output is None:
                stage.send_clock_beacon(interval_s=0.0)
            else:
                stage.send_kv_status(output)
        host[0] = HEAD

    yield SimpleNamespace(head=head, stage=stage, send=send)
    head.close()
    stage.close()
    ctx.term()


def _drained(transport, want, timeout_s=5.0):
    deadline, got = time.monotonic() + timeout_s, []
    while len(got) < want and time.monotonic() < deadline:
        got += transport.recv_kv_status(timeout_ms=50)
    return got


def test_status_messages_carry_clock_samples_and_beacons_report_nothing(
    pipeline, bounds
):
    before = time.monotonic()
    pipeline.send(None, "saved", None, "loaded")
    assert _drained(pipeline.head, 2) == [(1, "saved"), (1, "loaded")]
    # One host, one clock: the bound is the transit, a few ms at most.
    [bound] = bounds.bounds().values()
    assert 0.0 <= bound <= time.monotonic() - before


def test_pumped_reports_wait_for_recv_in_order(pipeline, bounds):
    pipeline.send("first", None, "second")
    deadline = time.monotonic() + 5.0
    while len(pipeline.head._kv_status_backlog) < 2 and time.monotonic() < deadline:
        pipeline.head.pump_kv_status()
    assert STAGE in bounds.bounds()  # the samples are read on the pump
    pipeline.send("third")
    assert _drained(pipeline.head, 3) == [(1, "first"), (1, "second"), (1, "third")]


def test_a_wait_for_reports_outlasts_a_beacon(pipeline):
    pipeline.send(None)
    later = threading.Timer(0.2, pipeline.send, args=("saved",))
    later.start()
    try:
        assert pipeline.head.recv_kv_status(timeout_ms=5000) == [(1, "saved")]
    finally:
        later.join()


def test_a_beacon_goes_out_at_most_once_an_interval(pipeline):
    stage = pipeline.stage
    sent, socket = [], stage._kv_status_send
    stage._kv_status_send = SimpleNamespace(send=lambda payload, copy: sent.append(1))
    try:
        stage.send_clock_beacon(interval_s=60.0)  # the first one goes out at once
        stage.send_clock_beacon(interval_s=60.0)
        assert len(sent) == 1
        stage.send_kv_status("saved")  # a report is a sample too
        stage.send_clock_beacon(interval_s=60.0)
        assert len(sent) == 2
        stage._kv_status_sent_at -= 61.0
        stage.send_clock_beacon(interval_s=60.0)
        assert len(sent) == 3
    finally:
        stage._kv_status_send = socket


# --- the stages' loops ---------------------------------------------------------


def _pp_engine_core():
    from aiter_stub import stubbed_aiter

    with stubbed_aiter():
        from atom.model_engine import pp_engine_core
    return pp_engine_core


@pytest.mark.parametrize("report", [KVConnectorOutput(), None, "status"])
def test_a_stage_with_nothing_to_report_sends_a_beacon(report):
    proc_cls = _pp_engine_core().PPEngineCoreProc
    output = KVConnectorOutput(finished_saving={"op"}) if report == "status" else report
    stage = SimpleNamespace(
        runner_mgr=SimpleNamespace(call_func_with_aggregation=lambda _: output),
        pp_transport=MagicMock(),
    )
    proc_cls._poll_and_send_kv_status(stage)
    if report == "status":
        stage.pp_transport.send_kv_status.assert_called_once_with(output)
        stage.pp_transport.send_clock_beacon.assert_not_called()
    else:
        stage.pp_transport.send_kv_status.assert_not_called()
        stage.pp_transport.send_clock_beacon.assert_called_once_with()


@pytest.mark.parametrize("kv_transfer_enabled", [True, False])
def test_the_head_reads_clock_samples_before_it_schedules(kv_transfer_enabled):
    proc_cls = _pp_engine_core().PPEngineCoreProc
    order = []
    stop = iter([False, True])
    proc = SimpleNamespace(
        utility_queue=None,
        utility_handler=SimpleNamespace(
            process_queue=lambda *_: None, push_metrics=lambda **_: None
        ),
        pull_and_process_input_queue=lambda: next(stop),
        _is_engine_held=lambda: False,
        _in_flight=(),
        _run_then_publish_kv_events=lambda step: step(),
        _pp_head_step=lambda: order.append("schedule"),
        has_pending_kv_work=lambda: False,
        _advance_idle_kv_transfer=lambda: None,
        _drain_kv_work_at_exit=lambda: None,
        kv_transfer_enabled=kv_transfer_enabled,
        pp_transport=SimpleNamespace(pump_kv_status=lambda: order.append("pump")),
        runner_mgr=SimpleNamespace(call_func=lambda *_, **__: None),
        scheduler=SimpleNamespace(
            heartbeat_throughput=lambda _: None,
            is_finished=lambda: False,
            publish_kv_events=lambda: None,
            shutdown_kv_events=lambda: None,
            close_kv_connector=lambda: None,
        ),
    )
    proc_cls._head_busy_loop(proc)
    assert order[:2] == (["pump", "schedule"] if kv_transfer_enabled else ["schedule"])


# --- the requests ----------------------------------------------------------------


def test_a_save_is_stamped_for_every_host_bounded(bounds):
    assert save_dispatch_fields()["dispatch_stamps"] is None  # one host
    now = time.monotonic()
    bounds.observe(STAGE, sent_at=now - 1234.5, received_at=now)
    fields = save_dispatch_fields()
    assert fields["dispatch_clock"] == store_scheduler_mod.monotonic_clock_id()
    [(boot, stamp)] = fields["dispatch_stamps"].items()
    elapsed = fields["dispatched_at"] - now
    assert boot == STAGE
    assert stamp == pytest.approx(fields["dispatched_at"] - 1234.5 - RHO * elapsed)


def _lazy_with_cold_blocks():
    from test_umbp_store_lazy import _cold

    sched, _pool, _seq, _cold_blocks = _cold(4, vacant=4, blocks=400)
    return sched


@pytest.mark.usefixtures("aiter_arch")
def test_a_demotion_is_stamped_and_its_reclaim_clock_starts_after(bounds, monkeypatch):
    now = time.monotonic()
    bounds.observe(STAGE, sent_at=now - 50.0, received_at=now)
    sched = _lazy_with_cold_blocks()
    # One clock both modules read, a tick per read: the reclaim stamp must
    # come after the dispatch stamp, not before it.
    ticks = itertools.count(now + 1.0, 1.0)
    clock = SimpleNamespace(
        monotonic=lambda: next(ticks), perf_counter=time.perf_counter
    )
    monkeypatch.setattr(lazy_save, "time", clock)
    monkeypatch.setattr(store_scheduler_mod, "time", clock)
    requests = sched.build_connector_meta().requests
    assert len(requests) == 2
    for req in requests:
        _, reclaim_from = sched._demotions[req.save_operation]
        assert reclaim_from > req.dispatched_at
        assert set(req.dispatch_stamps) == {STAGE}


# --- the worker ------------------------------------------------------------------


@pytest.fixture
def worker(monkeypatch, aiter_arch):
    monkeypatch.setattr(store_worker_mod, "monotonic_clock_id", lambda: STAGE)
    extra = {"umbp_store.address": "unix:///tmp/umbp-test/server.sock"}
    extra["umbp_store.chunk_tokens"] = CHUNK
    worker = UMBPStoreOffloadConnector(engine_config("umbp_store", extra))
    assert worker._source_read_window_s == 240.0
    return worker


def _save(**stamp):
    return LMCacheReqMeta(req_id=1, token_ids=[], block_ids=[], **stamp)


def test_a_worker_on_another_host_counts_from_the_stamp_for_its_clock(worker):
    req = _save(dispatched_at=9e6, dispatch_clock=HEAD, dispatch_stamps={STAGE: 100.0})
    assert worker._dispatch_time(req, received_at=103.0) == 100.0
    # A dispatch never comes after its receipt.
    assert worker._dispatch_time(req, received_at=99.0) == 99.0


@pytest.mark.parametrize("stamps", [None, {}, {"third-host": 100.0}])
def test_a_save_with_no_stamp_for_this_clock_reads_nothing(worker, stamps):
    req = _save(dispatched_at=100.0, dispatch_clock=HEAD, dispatch_stamps=stamps)
    assert worker._dispatch_time(req, received_at=103.0) == 103.0 - 240.0


def test_the_schedulers_own_clock_takes_its_own_stamp(worker):
    req = _save(dispatched_at=50.0, dispatch_clock=STAGE, dispatch_stamps={})
    assert worker._dispatch_time(req, received_at=60.0) == 50.0


def test_head_and_worker_agree_a_save_is_no_younger_than_the_head_counts(
    worker, bounds
):
    theta = 1234.5  # head clock - stage clock
    now = time.monotonic()
    bounds.observe(STAGE, sent_at=now - theta, received_at=now + 0.003)
    req = _save(**save_dispatch_fields())
    head_age = 2.0
    received_there = req.dispatched_at - theta + head_age
    worker_age = received_there - worker._dispatch_time(req, received_there)
    assert worker_age >= head_age


def test_mooncake_store_reads_the_same_stamps():
    # Its worker reads a save's dispatch time through the shared layer.
    assert (
        MooncakeStoreOffloadConnector._dispatch_time
        is KVStoreOffloadConnector._dispatch_time
    )
