# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`PPReporter`: the last PP stage's reports leave from one thread in queue
order, each only once its event completed."""

import pickle
import threading
import time
from types import SimpleNamespace

import pytest
import torch
import zmq
from aiter_stub import stubbed_aiter

with stubbed_aiter():
    from atom.distributed.pp_transport import PPStageTransport
    from atom.model_engine import pp_reporter
    from atom.model_engine.pp_reporter import PPReporter


class Gate:
    """An event the GPU completes when the test says; `synchronize` blocks."""

    def __init__(self, on_done=None, error=None):
        self._done = threading.Event()
        self.on_done, self.error = on_done, error
        self.waited = False

    def release(self):
        if self.on_done is not None:
            self.on_done()
        self._done.set()

    def synchronize(self):
        self.waited = True
        assert self._done.wait(10), "event never completed"
        if self.error is not None:
            raise self.error


class LogSocket:
    """The reporter's PUSH socket, appending what it sends to a shared log."""

    def __init__(self, log):
        self.log, self.closed = log, False

    def connect(self, addr):
        pass

    def send(self, payload, copy=True):
        self.log.append(("completion", pickle.loads(payload)))

    def close(self, linger=None):
        self.closed = True


@pytest.fixture
def logged(monkeypatch):
    """A reporter whose completions land in `log`, beside plain reports."""
    log, sockets = [], []

    def socket(kind):
        sockets.append(LogSocket(log))
        return sockets[-1]

    ctx = SimpleNamespace(socket=socket)
    fake_zmq = SimpleNamespace(
        PUSH=zmq.PUSH, Context=SimpleNamespace(instance=lambda: ctx)
    )
    monkeypatch.setattr(pp_reporter, "zmq", fake_zmq)
    made = []

    def make(**kw):
        kw.setdefault("on_error", lambda: None)  # a stray failure must not end pytest
        made.append(PPReporter("ipc://unused", **kw))
        return made[-1]

    yield make, log, sockets
    for reporter in made:
        reporter.close(5)


def ack(log, k):
    """A plain report `after` queues, logged as `("ack", k)`."""
    return lambda: log.append(("ack", k))


def wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.001)


def test_reports_wait_for_their_events_and_leave_in_queue_order(logged):
    make, log, _ = logged
    reporter = make()
    ids, ack1 = Gate(), Gate()
    reporter.after(ack1, ack(log, 0))  # an earlier report
    reporter.complete_after(ids, [1], lambda: "out1")  # step 1, deferred
    reporter.complete([2])  # a middle chunk's ack
    reporter.complete([3], "out3")  # an output read synchronously
    time.sleep(0.05)
    assert log == []
    ack1.release()
    wait_for(lambda: log)
    time.sleep(0.05)
    assert log == [("ack", 0)]  # step 1's ids are not on the host yet
    ids.release()
    assert reporter.drain(5)
    assert log == [
        ("ack", 0),
        ("completion", ((1,), "out1")),
        ("completion", ((2,), None)),
        ("completion", ((3,), "out3")),
    ]


def test_the_output_is_built_from_what_landed_when_the_event_completed(logged):
    make, log, _ = logged
    reporter = make()
    cpu = torch.zeros(2, dtype=torch.int32)  # the copy's pinned destination
    landed = Gate(on_done=lambda: cpu.copy_(torch.tensor([11, 12])))
    reporter.complete_after(landed, [7, 9], lambda: cpu.tolist())
    landed.release()
    assert reporter.drain(5)
    assert log == [("completion", ((7, 9), [11, 12]))]


def test_a_synchronous_output_is_taken_when_queued(logged):
    make, log, _ = logged
    reporter = make()
    first, out = Gate(), {"ids": [5]}
    reporter.after(first, ack(log, 0))
    reporter.complete([4], out)
    out["ids"].append(6)  # the next forward rewrites what the output held
    first.release()
    assert reporter.drain(5)
    assert log[-1] == ("completion", ((4,), {"ids": [5]}))


def test_a_failed_report_stops_the_stage_at_once(logged):
    """`on_error` runs from the thread itself: no forward needs to come by."""
    make, log, sockets = logged
    stopped = threading.Event()

    def on_error():
        stopped.set()
        time.sleep(0.2)  # the thread closes its socket only after this returns

    reporter = make(on_error=on_error)
    bad = Gate(error=RuntimeError("device fault"))
    reporter.after(bad, ack(log, 0))
    reporter.complete([1])
    bad.release()
    assert stopped.wait(5)
    with pytest.raises(RuntimeError, match="reporter failed"):
        reporter.check()
    with pytest.raises(RuntimeError, match="reporter failed"):
        reporter.complete([2])
    reporter.close(5)
    assert log == [] and sockets[0].closed


def test_by_default_a_failed_report_exits_the_process(logged, monkeypatch):
    log = logged[1]
    exits = []
    monkeypatch.setattr(pp_reporter, "os", SimpleNamespace(_exit=exits.append))
    reporter = PPReporter("ipc://unused")
    bad = Gate(error=RuntimeError("device fault"))
    reporter.after(bad, ack(log, 0))
    bad.release()
    wait_for(lambda: exits)
    assert exits == [1] and log == []
    reporter.close(5)


def test_a_failure_during_shutdown_is_logged_not_raised(logged, caplog):
    """The drain returns False, so the stage's cleanup still runs."""
    make, log, _ = logged
    stopped = threading.Event()
    reporter = make(on_error=stopped.set)
    bad = Gate(error=RuntimeError("device fault"))
    reporter.after(bad, ack(log, 0))

    def fail_once_draining():
        wait_for(lambda: reporter._stopping)
        bad.release()

    threading.Thread(target=fail_once_draining).start()
    assert reporter.drain(5) is False
    assert not stopped.is_set()
    assert "unsent at shutdown" in caplog.text and "device fault" in caplog.text
    assert log == []


def test_close_waits_no_longer_than_the_drain_s_deadline(logged):
    """Drain and close share one budget: a report stuck past the drain is not
    waited for again."""
    make = logged[0]
    reporter = make(on_error=lambda: None)
    stuck = Gate()
    reporter.complete_after(stuck, [1], lambda: None)
    assert reporter.drain(0.2) is False
    start = time.monotonic()
    reporter.close(30)
    assert time.monotonic() - start < 5
    stuck.release()


def test_drain_is_bounded_while_an_event_is_pending(logged):
    make, log, _ = logged
    reporter = make()
    pending = Gate()
    reporter.complete_after(pending, [1], lambda: None)
    assert reporter.drain(0.05) is False
    pending.release()
    assert reporter.drain(5) is True
    assert log == [("completion", ((1,), None))]


def test_the_queue_is_bounded(logged):
    """Pre-posting is bounded: past `max_queued` the producer waits."""
    make, log, _ = logged
    reporter = make(max_queued=2)
    gates = [Gate(), Gate()]
    for k, gate in enumerate(gates):
        reporter.after(gate, ack(log, k))
    third = threading.Thread(target=reporter.complete, args=([3],))
    third.start()
    third.join(0.1)
    assert third.is_alive()  # blocked: two queued, none sent
    gates[0].release()
    third.join(5)
    assert not third.is_alive()
    gates[1].release()
    assert reporter.drain(5)
    assert log == [("ack", 0), ("ack", 1), ("completion", ((3,), None))]


def test_close_sends_what_is_queued_then_stops(logged):
    make, log, sockets = logged
    reporter = make()
    late = Gate()
    reporter.complete_after(late, [1], lambda: "out")
    threading.Timer(0.05, late.release).start()
    reporter.close(5)
    assert log == [("completion", ((1,), "out"))]
    assert sockets[0].closed and not reporter._thread.is_alive()


class PollGate(Gate):
    """An event read by polling: `query` until the test releases it."""

    def query(self):
        return self._done.is_set()


def test_the_poll_interval_is_read_once_at_start(logged, monkeypatch):
    """ATOM_HOST_WAIT_POLL_US: a bad value fails the start, a good one polls."""
    make, log, _ = logged
    monkeypatch.setenv("ATOM_HOST_WAIT_POLL_US", "soon")
    with pytest.raises(ValueError):
        make()
    monkeypatch.setenv("ATOM_HOST_WAIT_POLL_US", "100")
    reporter = make()
    monkeypatch.setenv("ATOM_HOST_WAIT_POLL_US", "soon")  # no longer read
    ids = PollGate()
    reporter.complete_after(ids, [1], lambda: "out1")
    ids.release()
    assert reporter.drain(5)
    assert log == [("completion", ((1,), "out1"))] and not ids.waited


def test_completions_reach_the_head_as_it_takes_them(tmp_path):
    """Over a real socket, to the head's `recv_completion`."""
    ctx = zmq.Context()
    addrs = [f"ipc://{tmp_path}/meta{i}" for i in range(2)]
    head = PPStageTransport(0, 2, addrs, f"ipc://{tmp_path}/tok", ctx=ctx)
    reporter = PPReporter(f"ipc://{tmp_path}/tok", on_error=lambda: None)
    try:
        landed = Gate()
        reporter.complete_after(landed, [7, 9], lambda: "out")
        reporter.complete([8])
        landed.release()
        assert reporter.drain(5)
        assert head.recv_completion(timeout_ms=5000) == ((7, 9), "out")
        assert head.recv_completion(timeout_ms=5000) == ((8,), None)
    finally:
        reporter.close(5)
        head.close()
        ctx.term()
