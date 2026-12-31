# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_PP_HEAD_LEAN_LOOP: a lagged forward reply, no idle flush over IPC, and
one wait for every head event instead of a timed poll; off keeps the old loop."""

import os
import queue
import tempfile
import threading
import time
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import zmq
from aiter_stub import stubbed_aiter

from atom.distributed.pp_transport import PPStageTransport
from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.model_engine.block_table_codec import BlockTableDeltaEncoder

with stubbed_aiter():
    from atom.model_engine import pp_engine_core
    from atom.model_engine.async_proc import AsyncIOProcManager
    from atom.model_engine.pp_engine_core import PPEngineCoreProc


# -- AsyncIOProcManager.call_func(reply_lag=...) -----------------------------


def _manager(replies=()):
    mgr = AsyncIOProcManager.__new__(AsyncIOProcManager)
    mgr.label = "mgr"
    mgr._block_table_encoder = BlockTableDeltaEncoder()
    mgr.sent = []
    mgr.rpc_broadcast_mq = SimpleNamespace(enqueue=mgr.sent.append)
    mgr.outputs_queue = queue.Queue()
    for reply in replies:
        mgr.outputs_queue.put(reply)
    return mgr


def test_a_lagged_call_returns_before_its_reply():
    mgr = _manager()
    assert mgr.call_func("forward", None, reply_lag=1) is None
    assert mgr.sent == [("forward", None)]


def test_the_next_lagged_call_takes_the_previous_reply():
    mgr = _manager(["reply0"])
    mgr.call_func("forward", None, reply_lag=1)
    assert mgr.outputs_queue.qsize() == 1
    mgr.call_func("forward", None, reply_lag=1)
    assert mgr.outputs_queue.empty() and mgr._owed_replies == 1


def test_a_waited_call_takes_the_owed_replies_first():
    mgr = _manager(["forward0", "forward1", "flushed"])
    mgr.call_func("forward", None, reply_lag=1)
    mgr.call_func("forward", None, reply_lag=1)
    assert mgr.call_func("flush_pp_send", wait_out=True) == "flushed"
    assert mgr._owed_replies == 0


# -- AsyncIOProcManager.on_kv_progress ----------------------------------------


def _kv_manager(ranks):
    mgr = AsyncIOProcManager.__new__(AsyncIOProcManager)
    mgr.label, mgr.proc_num = "mgr", ranks
    mgr.kv_output_aggregator = None
    mgr._pending_kv_aggregation = None
    mgr.kv_outputs_queues = [queue.Queue() for _ in range(ranks)]
    mgr.rpc_broadcast_mq = SimpleNamespace(enqueue=lambda msg: None)
    mgr.wakes = []
    mgr.on_kv_progress = lambda: mgr.wakes.append(True)
    return mgr


def _reply(mgr, rank, output):
    """What a rank's KV output thread does with its reply."""
    mgr.kv_outputs_queues[rank].put_nowait(output)
    mgr._note_kv_reply(output)


def _poll(mgr):
    return mgr.call_func_with_aggregation("async_proc_aggregation")


def test_only_a_kv_reply_with_progress_wakes_the_head():
    mgr = _kv_manager(1)
    _poll(mgr)
    _reply(mgr, 0, KVConnectorOutput())
    assert mgr.wakes == []
    _poll(mgr)
    _reply(mgr, 0, KVConnectorOutput(finished_sending={"r"}))
    assert mgr.wakes == [True]


def test_a_kv_reply_with_progress_is_a_no_op_without_a_lean_head():
    """Every manager's KV output thread calls this; off the lean head it must
    neither call anything nor start an aggregation's wake."""
    mgr = _kv_manager(1)
    del mgr.on_kv_progress  # the class default, None
    _poll(mgr)
    _reply(mgr, 0, KVConnectorOutput(finished_sending={"r"}))
    assert not mgr._kv_progress_pending
    assert _poll(mgr).finished_sending == {"r"}


def test_the_reply_that_completes_an_aggregation_with_progress_wakes_it_too():
    mgr = _kv_manager(2)
    _poll(mgr)
    _reply(mgr, 0, KVConnectorOutput(finished_sending={"r"}))
    _reply(mgr, 1, KVConnectorOutput())
    assert not _poll(mgr).finished_sending  # rank 1 is not done with "r" yet
    _reply(mgr, 1, KVConnectorOutput(finished_sending={"r"}))
    assert _poll(mgr) is None  # rank 0 has not answered this one
    _reply(mgr, 0, KVConnectorOutput())
    assert len(mgr.wakes) == 4
    assert _poll(mgr).finished_sending == {"r"}
    _reply(mgr, 0, KVConnectorOutput())  # the next aggregation reports nothing
    assert len(mgr.wakes) == 4


# -- the head's step --------------------------------------------------------


class _Transport:
    def __init__(self):
        self.waits, self.polls, self.sent = [], [], []

    def send_metadata(self, batch):
        self.sent.append(batch)

    def wait_head(self, timeout_ms):
        self.waits.append(timeout_ms)
        return False

    def recv_completion(self, timeout_ms=None):
        self.polls.append(timeout_ms)


def _head(*, ipc, batches=(), lean=True):
    batches = list(batches)
    head = PPEngineCoreProc.__new__(PPEngineCoreProc)
    head._pp_ipc = ipc
    head._lean_head = lean
    head.pp_size, head.pp_max_inflight = 2, 4
    head._stages_push_load_terminals = False
    head.kv_transfer_enabled = False
    head._in_flight = deque()
    head.output_queue = queue.Queue()
    head.scheduler = MagicMock()
    head.scheduler.take_rejected.return_value = None
    head.scheduler.schedule.side_effect = lambda: batches.pop(0) if batches else None
    head.runner_mgr = MagicMock()
    head.pp_transport = _Transport()
    head._poll_kv_transfer_progress = lambda: None
    head._poll_dynamic_chunking_calibration = lambda: None
    head._advance_idle_kv_transfer = lambda dispatch_new=True: None
    return head


def _batch(req_id):
    batch = SimpleNamespace(
        req_ids=[req_id], connector_meta_output=None, produces_output=lambda: True
    )
    return batch, {}


@pytest.mark.parametrize("ipc", [True, False])
def test_an_idle_head_flushes_deferred_sends_only_without_ipc(ipc):
    head = _head(ipc=ipc)
    head._pp_head_step()
    flushed = [
        c
        for c in head.runner_mgr.call_func.call_args_list
        if c.args[0] == "flush_pp_send"
    ]
    assert len(flushed) == (0 if ipc else 1)


def test_the_head_never_waits_on_the_forward_it_just_sent():
    head = _head(ipc=True, batches=[_batch(1), _batch(2)])
    head._pp_head_step()
    calls = head.runner_mgr.call_func.call_args_list
    assert [c.args[0] for c in calls] == ["forward", "forward"]
    assert all(c.kwargs == {"reply_lag": 1} for c in calls)
    assert len(head._in_flight) == 2


def test_an_idle_pass_waits_once_for_its_next_event_even_with_nothing_in_flight():
    head = _head(ipc=True)
    head._pp_head_step()
    assert head.pp_transport.waits == [pp_engine_core._PP_HEAD_IDLE_WAIT_MS]


@pytest.mark.parametrize("ipc", [True, False])
def test_switch_off_keeps_the_waited_forward_flush_and_timed_poll(ipc):
    head = _head(ipc=ipc, lean=False, batches=[_batch(1)])
    head._pp_head_step()
    head._pp_head_step()
    calls = head.runner_mgr.call_func.call_args_list
    assert calls[0].args[0] == "forward" and calls[0].kwargs == {"wait_out": True}
    assert calls[1].args[0] == "flush_pp_send"
    assert head.pp_transport.waits == []
    assert head.pp_transport.polls == [0, pp_engine_core._PP_IDLE_POLL_MS]


def test_a_pass_that_launched_waits_for_nothing():
    head = _head(ipc=True, batches=[_batch(1)])
    head._pp_head_step()
    assert head.pp_transport.waits == [] and head.pp_transport.polls == [0]


class _ReportingTransport(_Transport):
    """A stage's KV status lands while the head waits."""

    def __init__(self):
        super().__init__()
        self.pending = []

    def wait_head(self, timeout_ms):
        super().wait_head(timeout_ms)
        self.pending.append((1, "loaded"))
        return True

    def recv_kv_status(self, timeout_ms=0):
        out, self.pending = self.pending, []
        return out


def test_a_kv_status_that_ends_the_wait_reaches_the_next_schedule():
    head = _head(ipc=True)
    head.pp_transport = _ReportingTransport()
    head._in_flight.append((_batch(0)[0], {}, True))
    ingested, seen = [], []
    head._poll_kv_transfer_progress = lambda: ingested.extend(
        head.pp_transport.recv_kv_status()
    )
    head.scheduler.schedule.side_effect = lambda: seen.append(len(ingested))
    head._pp_head_step()  # idle: the status lands during its wait
    head._pp_head_step()
    assert seen == [0, 1]
    # After the idle wait the completion collect does not wait again.
    assert head.pp_transport.polls == [0, 0]


@pytest.mark.parametrize("ipc", [True, False])
def test_shutdown_flushes_deferred_sends_only_without_ipc(ipc):
    """Over IPC the flush would first take the owed forward reply, which a
    stage that stopped forwarding never lets come."""
    head = _head(ipc=ipc)
    head.utility_queue = None
    head.utility_handler = MagicMock()
    head.pull_and_process_input_queue = lambda: True
    head._drain_kv_work_at_exit = lambda: None
    head._head_busy_loop()
    flushed = [
        c
        for c in head.runner_mgr.call_func.call_args_list
        if c.args[0] == "flush_pp_send"
    ]
    assert len(flushed) == (0 if ipc else 1)
    head.scheduler.close_kv_connector.assert_called_once_with()


@pytest.mark.parametrize("value, applied", [("0.0005", [0.0005]), ("0", [])])
def test_the_head_loop_sets_its_switch_interval_once_when_positive(
    value, applied, monkeypatch
):
    import sys

    monkeypatch.setenv("ATOM_PP_HEAD_SWITCH_INTERVAL", value)
    set_to = []
    monkeypatch.setattr(sys, "setswitchinterval", set_to.append)
    head = _head(ipc=True)
    head.utility_queue = None
    head.utility_handler = MagicMock()
    head.pull_and_process_input_queue = lambda: True
    head._drain_kv_work_at_exit = lambda: None
    head._head_busy_loop()
    assert set_to == applied


# -- one wait for every head event --------------------------------------------


@pytest.fixture
def wired():
    """A head and its last stage over IPC sockets, with a KV status channel."""
    ctx = zmq.Context()
    with tempfile.TemporaryDirectory() as tmp:
        meta = [f"ipc://{os.path.join(tmp, f'meta{s}')}" for s in range(2)]
        token = f"ipc://{os.path.join(tmp, 'token')}"
        status = f"ipc://{os.path.join(tmp, 'status')}"
        last = PPStageTransport(1, 2, meta, token, kv_status_addr=status, ctx=ctx)
        head = PPStageTransport(0, 2, meta, token, kv_status_addr=status, ctx=ctx)
        yield head, last
        head.close()
        last.close()
    ctx.term()


def _timed(wait, timeout_ms):
    start = time.monotonic()
    return wait(timeout_ms), time.monotonic() - start


def test_a_kv_status_report_ends_the_wait(wired):
    head, last = wired
    last.send_kv_status({"loaded": [7]})
    ready, took = _timed(head.wait_head, 5000)
    assert ready and took < 2.0
    assert head.recv_kv_status() == [(1, {"loaded": [7]})]


def test_a_completion_ends_the_wait(wired):
    head, last = wired
    last.send_completion([3])
    ready, took = _timed(head.wait_head, 5000)
    assert ready and took < 2.0
    assert head.recv_completion(timeout_ms=0) == ((3,), None)


def test_a_wake_ends_the_wait_and_is_consumed(wired):
    head, _ = wired
    threading.Timer(0.05, head.wake).start()
    ready, took = _timed(head.wait_head, 5000)
    assert ready and took < 2.0
    assert head.wait_head(20) is False


def test_without_an_event_the_wait_runs_out(wired):
    head, _ = wired
    ready, took = _timed(head.wait_head, 50)
    assert not ready and took >= 0.04


def test_an_idle_head_schedules_once_a_wait_not_once_a_millisecond(wired):
    """No event, a batch in flight that never completes: schedule() runs at the
    idle wait's pace (200/s), not at a 1 ms poll's."""
    transport, _ = wired
    head = _head(ipc=True)
    head.pp_transport = transport
    head._in_flight.append((_batch(1)[0], {}, True))
    deadline = time.monotonic() + 0.2
    while time.monotonic() < deadline:
        head._pp_head_step()
    assert head.scheduler.schedule.call_count <= 0.2 * 1000 / 5 + 3


# -- new input wakes the head -------------------------------------------------


def _init_head(monkeypatch, ipc=True):
    """`PPEngineCoreProc.__init__` of a head with the switch on, its base stubbed."""
    before = threading.Event()

    def engine_core_init(self, config, input_address, output_address):
        self.label = "pp-head"
        self._wake_event = before
        self.runner_mgr = SimpleNamespace(kv_progress_event=before)
        self.scheduler = SimpleNamespace(
            block_manager=SimpleNamespace(enable_prefix_caching=False)
        )

    monkeypatch.setenv("ATOM_PP_HEAD_LEAN_LOOP", "1")
    globals_ = PPEngineCoreProc.__init__.__globals__
    monkeypatch.setitem(globals_, "PPStageTransport", MagicMock())
    monkeypatch.setitem(globals_, "pp_ipc_enabled", lambda config: ipc)
    monkeypatch.setitem(globals_, "stages_push_load_terminals", lambda config: False)
    monkeypatch.setattr(PPEngineCoreProc.__bases__[0], "__init__", engine_core_init)
    config = SimpleNamespace(
        pipeline_parallel_size=2,
        parallel_config=SimpleNamespace(
            pipeline_parallel_rank=0, pp_meta_addrs=[], pp_token_addr=""
        ),
    )
    return PPEngineCoreProc(config, "in", "out"), before


def test_the_switch_leaves_a_head_without_the_ipc_boundary_alone(monkeypatch):
    head, before = _init_head(monkeypatch, ipc=False)
    assert not head._lean_head
    assert head._wake_event is before and head.runner_mgr.kv_progress_event is before


def test_the_head_wakes_on_input_and_on_worker_kv_progress_alone(monkeypatch):
    head, _ = _init_head(monkeypatch)
    assert head._pp_ipc and head._lean_head
    head._wake_event.set()  # what the input thread sets
    head.pp_transport.wake.assert_called_once_with()
    # Every worker KV reply no longer sets an event; only progress wakes.
    assert head.runner_mgr.kv_progress_event is None
    assert head.runner_mgr.on_kv_progress == head._wake_event.set
