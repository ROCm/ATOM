# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`atom:pd_send_phase_seconds`: a producer write request's phases, timed by
`SendTimer`, recorded per rank, and through `MooncakeConnector._execute_transfer`."""

import functools
import importlib
import threading
import time
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import msgpack
import pytest
from aiter_stub import stubbed_aiter
from prometheus_client import CollectorRegistry
from test_pd_pp import _make_transfer_connector, _stateful_write_request

from atom.metrics.background import BackgroundObserver
from atom.metrics.pd_transfer import (
    SEND_PHASE_BUCKETS,
    SEND_PHASES,
    PDSendMetrics,
    SendTimer,
)

NAME = "atom:pd_send_phase_seconds"
MC = "atom.kv_transfer.disaggregation.mooncake.mooncake_connector"
RANKS = {"dp_rank": "1", "pp_rank": "2", "tp_rank": "3"}


@pytest.fixture(scope="module", autouse=True)
def _aiter_stand_ins():
    """The connector binds `aiter.dist` names at import (as in test_pd_pp)."""
    with stubbed_aiter("aiter.ops", "aiter.ops.communication"):
        yield


class _Clock:
    """Reads ``times`` in order; ``done`` once each was read."""

    def __init__(self, *times):
        self._times = list(times)

    def __call__(self):
        return self._times.pop(0)

    @property
    def done(self):
        return not self._times


def _metrics(registry):
    return PDSendMetrics(
        BackgroundObserver(), dp_rank=1, pp_rank=2, tp_rank=3, registry=registry
    )


def _observed(registry, phase, outcome="ok"):
    """(count, sum) of one series, or None where it was never observed."""
    labels = {**RANKS, "phase": phase, "outcome": outcome}
    count = registry.get_sample_value(f"{NAME}_count", labels)
    if not count:
        return None
    return count, registry.get_sample_value(f"{NAME}_sum", labels)


def _assert_one_send(metrics, registry, outcome, seconds):
    """One send was queued; the flush observes exactly ``seconds``' phases of it,
    once, under ``outcome``."""
    series = [(p, o) for p in (*SEND_PHASES, "total") for o in ("ok", "failed")]
    assert not any(_observed(registry, *one) for one in series)
    metrics._observer.flush()
    got = {one: seen for one in series if (seen := _observed(registry, *one))}
    assert got == {
        (phase, outcome): (1, pytest.approx(value)) for phase, value in seconds.items()
    }


def test_nothing_is_recorded_without_a_metrics_directory():
    registry = CollectorRegistry()
    metrics = PDSendMetrics(None, dp_rank=1, pp_rank=2, tp_rank=3, registry=registry)
    metrics.record(SendTimer(0.0), ok=False)
    assert [s for metric in registry.collect() for s in metric.samples] == []


def test_the_top_bucket_is_the_transfer_deadline():
    """No RDMA write starts past it."""
    mc = importlib.import_module(MC)
    assert SEND_PHASE_BUCKETS[-1] == mc.PD_TRANSFER_DEADLINE_S


def _producer(monkeypatch, clock, registry):
    mc = importlib.import_module(MC)
    conn = _make_transfer_connector(
        {"block_ids": [3], "slot_index": 3, "swa_block_ids": [3]}, []
    )
    conn._send_write_done = MagicMock()
    conn._send_phase_metrics = _metrics(registry)
    monkeypatch.setattr(mc, "SendTimer", functools.partial(SendTimer, clock=clock))
    return conn


def test_a_sent_request_records_every_phase_from_its_receipt(monkeypatch):
    registry = CollectorRegistry()
    clock = _Clock(10.5, 10.6, 11.6, 11.65)
    conn = _producer(monkeypatch, clock, registry)

    conn._execute_transfer(_stateful_write_request(_received_at=10.0))

    assert conn._send_write_done.call_args.kwargs["success"] is True
    assert clock.done
    _assert_one_send(
        conn._send_phase_metrics,
        registry,
        "ok",
        {"queue": 0.5, "lookup": 0.1, "write": 1.0, "notify": 0.05, "total": 1.65},
    )


def test_the_write_listener_stamps_a_requests_receipt(monkeypatch):
    mc = importlib.import_module(MC)
    conn = mc.MooncakeConnector.__new__(mc.MooncakeConnector)
    conn._side_channel_port, conn.pp_size = 1, 1
    conn._expire_unpulled_sends = lambda: None
    conn._listener_bound, conn._listener_error = threading.Event(), None
    conn._completed_prefills_lock = threading.Lock()
    conn._pending_chunked_requests = []
    conn._dispatch_ready_chunked_requests = lambda: None
    submitted = []
    conn._send_executor = SimpleNamespace(submit=lambda fn, req: submitted.append(req))
    request = {"transfer_id": 1, "request_id": "r", "dst_block_ids": [5]}
    request |= {"consumer_host": "d", "consumer_rpc_port": 1}
    messages = [[b"d", mc.MSG_WRITE_REQUEST, msgpack.dumps(request)]]

    class Stop(Exception):
        pass

    class Socket:
        def poll(self, timeout):
            if not messages:
                raise Stop
            return mc.zmq.POLLIN

        def recv_multipart(self):
            return messages.pop()

    monkeypatch.setattr(mc, "zmq_socket_ctx", lambda *a, **k: nullcontext(Socket()))
    before = time.monotonic()
    with pytest.raises(Stop):
        conn._write_listener()
    [sent] = submitted
    assert before <= sent["_received_at"] <= time.monotonic()


@pytest.mark.parametrize("fails", ["write", "lookup", "refused"])
def test_a_failed_send_observes_only_the_time_to_its_failure(monkeypatch, fails):
    """Refused: its source was retired, which a PP stage may only know after a wait."""
    registry = CollectorRegistry()
    marks = [10.6, 11.6] if fails == "write" else []
    clock = _Clock(10.5, *marks, 70.5)
    conn = _producer(monkeypatch, clock, registry)
    if fails == "write":
        conn._execute_block_slot_transfer = lambda *_args, **_kwargs: False
    elif fails == "lookup":
        conn._get_kv_cache_ready_event = MagicMock(side_effect=RuntimeError)
    else:
        conn._begin_send = lambda _transfer_id: False

    conn._execute_transfer(_stateful_write_request(_received_at=10.0))

    assert conn._send_write_done.call_args.kwargs["success"] is False
    assert clock.done, "the failure is timed as it happens, not when it is observed"
    _assert_one_send(conn._send_phase_metrics, registry, "failed", {"total": 60.5})


def test_a_send_process_connector_records_under_its_stages_ranks(monkeypatch):
    observer = BackgroundObserver()
    monkeypatch.setattr(
        importlib.import_module(MC), "background_observer", lambda: observer
    )
    sp = importlib.import_module(
        "atom.kv_transfer.disaggregation.mooncake.send_process"
    )
    state = {"_per_block_bytes_list": [], "dp_rank": 1, "pp_rank": 2, "tp_rank": 3}

    conn = sp._connector_class().create(state, {}, lambda _transfer_id: None)

    try:
        assert conn._send_phase_metrics.ranks == RANKS
        conn._send_phase_metrics.record(SendTimer(0.0), ok=False)
        assert len(observer._queued) == 1
    finally:
        conn.zmq_context.term()
