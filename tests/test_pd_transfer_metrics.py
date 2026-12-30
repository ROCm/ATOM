# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`atom:pd_send_phase_seconds`: a producer write request's phases, timed by
`SendTimer`, recorded per rank, and through `MooncakeConnector._execute_transfer`."""

import functools
import importlib
import logging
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

from atom.metrics.pd_transfer import SEND_PHASES, PDSendMetrics, SendTimer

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
    return PDSendMetrics(dp_rank=1, pp_rank=2, tp_rank=3, registry=registry)


def _observed(registry, phase, outcome="ok"):
    """(count, sum) of one series, or None where it was never observed."""
    labels = {**RANKS, "phase": phase, "outcome": outcome}
    count = registry.get_sample_value(f"{NAME}_count", labels)
    if not count:
        return None
    return count, registry.get_sample_value(f"{NAME}_sum", labels)


def _assert_one_send(registry, outcome, seconds):
    """Exactly ``seconds``' phases were observed once under ``outcome``."""
    for phase in (*SEND_PHASES, "total"):
        got = _observed(registry, phase, outcome)
        if phase not in seconds:
            assert got is None, phase
            continue
        assert got is not None, phase
        assert got[0] == 1 and got[1] == pytest.approx(seconds[phase]), phase
    other = "failed" if outcome == "ok" else "ok"
    assert _observed(registry, "total", other) is None


# ---------------------------------------------------------------------------
# SendTimer and PDSendMetrics
# ---------------------------------------------------------------------------


def test_phases_run_back_to_back_from_receipt():
    timer = SendTimer(10.0, clock=_Clock(10.5, 10.6, 11.6, 11.65))
    for _ in SEND_PHASES[1:]:
        timer.mark()

    phases = timer.phases(ok=True)

    assert phases == pytest.approx(
        {"queue": 0.5, "lookup": 0.1, "write": 1.0, "notify": 0.05, "total": 1.65}
    )
    assert sum(phases[p] for p in SEND_PHASES) == pytest.approx(phases["total"])


def test_a_failed_send_keeps_the_phases_it_ended_and_totals_to_the_failure():
    clock = _Clock(1.0, 1.25, 3.0)
    timer = SendTimer(0.5, clock=clock)
    timer.mark()  # lookup ended; the write then failed

    assert timer.phases(ok=False) == pytest.approx(
        {"queue": 0.5, "lookup": 0.25, "total": 2.5}
    )
    assert clock.done


def test_a_ranks_failures_are_exported_from_zero():
    registry = CollectorRegistry()
    _metrics(registry)
    exported = [
        s for m in registry.collect() for s in m.samples if s.name == f"{NAME}_count"
    ]
    (failures,) = exported
    assert failures.value == 0
    assert failures.labels == {**RANKS, "phase": "total", "outcome": "failed"}


def test_a_rank_records_its_series_by_phase_and_outcome():
    registry = CollectorRegistry()
    metrics = _metrics(registry)
    ok = SendTimer(0.0, clock=_Clock(0.01, 0.02, 0.05, 0.06))
    for _ in range(3):
        ok.mark()

    metrics.record(ok, ok=True)

    # Nothing is counted as failed until a send fails.
    _assert_one_send(
        registry,
        "ok",
        {"queue": 0.01, "lookup": 0.01, "write": 0.03, "notify": 0.01, "total": 0.06},
    )
    failed = SendTimer(0.0, clock=_Clock(0.01, 0.5))
    metrics.record(failed, ok=False)
    assert _observed(registry, "queue", "failed") == (1, pytest.approx(0.01))
    assert _observed(registry, "lookup", "failed") is None
    assert _observed(registry, "total", "failed") == (1, pytest.approx(0.5))
    assert _observed(registry, "total") == (1, pytest.approx(0.06))
    labels = {**RANKS, "phase": "total", "outcome": "ok"}
    assert registry.get_sample_value(f"{NAME}_bucket", {**labels, "le": "0.05"}) == 0
    assert registry.get_sample_value(f"{NAME}_bucket", {**labels, "le": "0.075"}) == 1


def test_a_recording_failure_never_reaches_the_send(caplog):
    metrics = _metrics(CollectorRegistry())
    broken = MagicMock()
    broken.phases.side_effect = RuntimeError("no clock")

    with caplog.at_level(logging.WARNING, logger="atom"):
        metrics.record(broken, ok=True)
        metrics.record(broken, ok=False)

    assert caplog.text.count("P/D send phase metrics not recorded") == 1


# ---------------------------------------------------------------------------
# Through the Mooncake producer
# ---------------------------------------------------------------------------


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


def test_a_failed_write_records_a_failed_send_without_notify(monkeypatch):
    registry = CollectorRegistry()
    clock = _Clock(10.5, 10.6, 11.6, 12.0)
    conn = _producer(monkeypatch, clock, registry)
    conn._execute_block_slot_transfer = lambda *_args, **_kwargs: False

    conn._execute_transfer(_stateful_write_request(_received_at=10.0))

    assert conn._send_write_done.call_args.kwargs["success"] is False
    assert clock.done
    _assert_one_send(
        registry, "failed", {"queue": 0.5, "lookup": 0.1, "write": 1.0, "total": 2.0}
    )


def test_a_lookup_that_raises_records_only_the_queue_and_total(monkeypatch):
    registry = CollectorRegistry()
    clock = _Clock(10.5, 70.5)
    conn = _producer(monkeypatch, clock, registry)
    conn._get_kv_cache_ready_event = MagicMock(
        side_effect=RuntimeError("the stage never reported the KV complete")
    )

    conn._execute_transfer(_stateful_write_request(_received_at=10.0))

    assert conn._send_write_done.call_args.kwargs["success"] is False
    assert clock.done
    _assert_one_send(registry, "failed", {"queue": 0.5, "total": 60.5})


def test_a_refused_write_request_records_a_failed_send(monkeypatch):
    """Its source was retired, which a PP stage may only know after a wait."""
    registry = CollectorRegistry()
    clock = _Clock(10.5, 70.5)
    conn = _producer(monkeypatch, clock, registry)
    conn._begin_send = lambda _transfer_id: False

    conn._execute_transfer(_stateful_write_request(_received_at=10.0))

    assert conn._send_write_done.call_args.kwargs["success"] is False
    assert clock.done
    _assert_one_send(registry, "failed", {"queue": 0.5, "total": 60.5})


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
def test_a_producer_binds_its_series_to_its_own_ranks(monkeypatch, role):
    mc = importlib.import_module(MC)
    monkeypatch.setattr(
        mc, "get_tp_group", lambda: SimpleNamespace(rank_in_group=3, world_size=4)
    )
    monkeypatch.setattr(
        mc, "get_dp_group", lambda: SimpleNamespace(rank_in_group=1, world_size=2)
    )
    engine = MagicMock()
    engine.initialize.return_value = 0
    engine.get_rpc_port.return_value = 17001
    monkeypatch.setattr(mc, "_MOONCAKE_AVAILABLE", True)
    monkeypatch.setattr(mc, "TransferEngine", lambda: engine, raising=False)
    monkeypatch.setattr(mc, "get_ip", lambda: "192.0.2.2")
    monkeypatch.setattr(mc, "get_open_port", lambda: 41000)
    monkeypatch.setattr(mc.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(mc.zmq, "Context", MagicMock())
    monkeypatch.setattr(mc, "ThreadPoolExecutor", MagicMock())
    monkeypatch.delenv("ATOM_MOONCAKE_IB_DEVICE", raising=False)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_rank=2),
        pipeline_parallel_size=4,
        hf_config=SimpleNamespace(num_hidden_layers=8),
        kv_cache_block_size=16,
        decode_context_parallel_size=1,
        dcp_config=SimpleNamespace(interleave_size=1),
        kv_transfer_config={"kv_role": role, "protocol": "tcp"},
    )

    conn = mc.MooncakeConnector(config)

    if role == "kv_producer":
        assert conn._send_phase_metrics.ranks == RANKS
    else:
        assert not hasattr(conn, "_send_phase_metrics")


def test_a_send_process_connector_records_under_its_stages_ranks():
    sp = importlib.import_module(
        "atom.kv_transfer.disaggregation.mooncake.send_process"
    )
    state = {"_per_block_bytes_list": [], "dp_rank": 1, "pp_rank": 2, "tp_rank": 3}

    conn = sp._connector_class().create(state, {}, lambda _transfer_id: None)

    try:
        assert conn._send_phase_metrics.ranks == RANKS
    finally:
        conn.zmq_context.term()
