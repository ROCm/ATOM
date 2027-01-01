# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The P->D send process's notifier, on CPU: one thread sends every write-ack, READY
and write-done in order, after the writes they announce; a failed send costs only its
message, a STOP still sends what was handed over, and its death stops the stage."""

import threading
import time
from types import SimpleNamespace

import msgpack
import pd_send_children as children
import pytest
import test_pd_send_process as send_tests
import zmq
from test_mha_landing import LAST, Harness
from test_pd_send_process import DST, SRC, as_child, mc
from wait_helpers import wait_until

from atom.kv_transfer.disaggregation.mooncake import send_process as sp

# The send-process tests' fixtures, the autouse ones included, apply here too.
harness_connector_module = send_tests.harness_connector_module
host_gather = send_tests.host_gather
host_streams = send_tests.host_streams
spawnable = send_tests.spawnable


def test_one_thread_sends_in_the_order_handed_over_and_no_put_waits():
    sent, order, lock = [], [], threading.Lock()
    release = threading.Event()

    def send(addr, parts, repeat=1):
        release.wait(30)  # a stuck socket: nothing handed over waits on it
        sent.append((threading.current_thread().name, addr, parts, repeat))

    notifier = sp.Notifier(send)

    def hand_over(n):
        for i in range(50):
            message = (f"tcp://d{n}:1", [f"{n}.{i}".encode()], 1 + i % 3)
            with lock:  # the order of the puts, which the sends keep
                order.append(message)
                notifier.put(*message)

    senders = [threading.Thread(target=hand_over, args=(n,)) for n in range(4)]
    for t in senders:
        t.start()
    for t in senders:
        t.join(10)
    assert not any(t.is_alive() for t in senders) and not sent
    release.set()
    wait_until(lambda: len(sent) == len(order), "every send")
    assert [s[1:] for s in sent] == order
    assert {s[0] for s in sent} == {"pd-send-notifier"}


def test_a_failed_send_is_retried_once_then_dropped_and_the_rest_go_out(caplog):
    sent, tries = [], {}

    def send(addr, parts, repeat=1):
        tries[parts[0]] = tries.get(parts[0], 0) + 1
        if parts[0] == b"lost" or (parts[0] == b"retried" and tries[b"retried"] == 1):
            raise ConnectionError("notify socket gone")
        sent.append(parts[0])

    notifier, dropped = sp.Notifier(send), []
    for part in (b"ack", b"lost", b"retried", b"write-done"):
        notifier.put(
            "tcp://d:1", [part], on_drop=lambda part=part: dropped.append(part)
        )
    wait_until(lambda: b"write-done" in sent, "the write-done")
    assert sent == [b"ack", b"retried", b"write-done"]
    assert dropped == [b"lost"]  # only after its retry failed too
    assert tries == {b"ack": 1, b"lost": 2, b"retried": 2, b"write-done": 1}
    assert notifier.thread.is_alive() and notifier.error is None
    assert caplog.text.count("notification to tcp://d:1 failed, retrying") == 2
    assert caplog.text.count("notification to tcp://d:1 failed, dropped") == 1


def test_a_dropped_release_notice_goes_to_the_outbox_and_is_sent_again(monkeypatch):
    """A release notice to a later PP stage whose send (and its retry) raises on the
    notifier thread is kept in the outbox, as a raising send of the stage's own is,
    and the write listener's next `_resend_stage_messages` sends it."""
    c = as_child(Harness(LAST, 1), monkeypatch)
    del c._send_on_socket  # the send process's own: through its notifier
    sent, tries = [], []

    def send(addr, parts, repeat=1):
        tries.append(parts[0])
        if len(tries) <= 2:
            raise ConnectionError("no file descriptor left")
        sent.append((addr, parts))

    c._notifier = sp.Notifier(send)  # what `serve` starts
    c._ask_stages_to_retire("xfer-a", [1], answer=False)  # a release notice
    wait_until(lambda: c._unpulled.outbox, "the dropped notice in the outbox")
    assert not sent and [stage for stage, _ in c._unpulled.outbox] == [1]
    c._resend_stage_messages()
    wait_until(lambda: sent, "the notice sent again")
    assert sent[0][0] == c._stage_listener_path(1)
    assert sent[0][1][0] == mc.MSG_RETIRE_SOURCE and not c._unpulled.outbox
    # A retire request (stage 0 asks again until answered) is not kept.
    tries.clear()
    c._ask_stages_to_retire("xfer-a", [1], answer=True)
    wait_until(lambda: len(tries) == 2, "the retire request's two tries")
    c._notifier.close(5)
    assert not c._unpulled.outbox


class Exited(Exception):
    pass


def run_child_main(monkeypatch, connector_class, from_stage):
    """The real `child_main` in this process, its process-wide setters stubbed: what
    it reported to the stage and the code it exited with."""
    import atom.utils

    reported = []

    def exit_(code):
        raise Exited(code)

    monkeypatch.setattr(atom.utils, "enable_orphan_reaping", lambda: None)
    monkeypatch.setattr(atom.utils, "set_process_title", lambda label: None)
    monkeypatch.setattr(sp.logger, "addFilter", lambda f: None)
    monkeypatch.setattr(sp.sys, "setswitchinterval", lambda s: None)
    monkeypatch.setattr(sp.torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(sp, "_open_views", lambda spec, opened=None: {})
    monkeypatch.setattr(sp, "_open_slot_regions", lambda spec, opened: [])
    monkeypatch.setattr(sp, "_connector_class", lambda: connector_class)
    monkeypatch.setattr(sp.os, "_exit", exit_)
    spec = sp.SendProcessSpec({"_cuda_device": 0, "pp_rank": 0}, b"", [], "pd-send")
    with pytest.raises(Exited) as exited:
        sp.child_main(spec, from_stage, SimpleNamespace(send=reported.append))
    return list(reported), exited.value.args[0]


def test_stop_still_sends_what_was_handed_over_before_exit(monkeypatch):
    monkeypatch.delenv("ATOM_PD_SEND_CHILD_ENV", raising=False)
    release, listening, sent = threading.Event(), threading.Event(), []

    def send(addr, parts, repeat=1):
        release.wait(30)  # a READY still on its way when the STOP comes
        sent.append((parts[0], repeat))

    class Served:
        engine_id = "engine"
        _listener_error = None

        @classmethod
        def create(cls, state, views, done, slots=(), num_slots=0):
            return cls()

        def serve(self):
            self.zmq_context = zmq.Context()
            self._notifier = sp.Notifier(send)
            self._notifier.put("tcp://d:1", [mc.MSG_LANDING_READY])
            self._notifier.put("tcp://d:1", [mc.MSG_WRITE_DONE], 3)
            listener = threading.Thread(target=listening.wait, args=(30,), daemon=True)
            listener.start()
            return listener

    def recv():
        threading.Timer(0.2, release.set).start()
        return sp.STOP, None

    try:
        reported, code = run_child_main(monkeypatch, Served, SimpleNamespace(recv=recv))
        at_exit = list(sent)
    finally:
        release.set()
        listening.set()
    assert code == 0
    assert at_exit == [(mc.MSG_LANDING_READY, 1), (mc.MSG_WRITE_DONE, 3)]
    assert reported == [(sp.BOUND, "engine")]  # a closed notifier is no FATAL


def test_a_malformed_child_env_reaches_the_stage_as_fatal(monkeypatch):
    monkeypatch.setenv("ATOM_PD_SEND_CHILD_ENV", "MC_WORKERS_PER_CTX")

    class Unreached:
        @classmethod
        def create(cls, *args):
            raise AssertionError("built a connector")

    reported, code = run_child_main(monkeypatch, Unreached, None)
    assert code == 1 and [kind for kind, _ in reported] == [sp.FATAL]
    assert "'MC_WORKERS_PER_CTX' is not KEY=VALUE" in reported[0][1]


def test_a_transfer_notifies_from_the_notifier_after_the_writes_it_announces(
    monkeypatch,
):
    h = Harness(LAST, 1)
    to_decode = h.c._send_on_socket  # READYs scatter there; their credits return
    c = as_child(h, monkeypatch)
    del c._send_on_socket  # the send process's own: through its notifier
    log, lock = [], threading.Lock()
    write = c.transfer_engine.batch_transfer_sync_write

    def rdma(target, srcs, dsts, sizes):
        ret = write(target, srcs, dsts, sizes)
        with lock:
            log.append("write")
        return ret

    def send(addr, parts, repeat=1):
        with lock:
            log.append((threading.current_thread().name, parts[0], repeat))
        if parts[0] == mc.MSG_LANDING_READY:
            to_decode(addr, parts)
        elif parts[0] == mc.MSG_WRITE_DONE:
            done = msgpack.loads(parts[1])
            h.recv.stage_done(21, h.pp_rank, 3, done["success"], done["landed_slots"])

    c.transfer_engine = SimpleNamespace(batch_transfer_sync_write=rdma)
    c._notifier = sp.Notifier(send)  # what `serve` starts
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", ",".join(map(str, h.partition)))
    h.req.update(src_block_ids=list(SRC), _deadline=time.monotonic() + 60)
    c._await_release({"xfer-a": "xfer-a"})  # the save: it holds the source
    c._ack_write_request(h.req)  # the listener's, before it hands the transfer over
    worker = threading.Thread(target=c._execute_transfer, args=(h.req,))
    worker.start()
    worker.join(30)
    assert not worker.is_alive()
    wait_until(lambda: h.finished, "the decode's finish")
    sends = [entry for entry in log if entry != "write"]
    assert {name for name, _, _ in sends} == {"pd-send-notifier"}
    readys = [kind for _, kind, _ in sends].count(mc.MSG_LANDING_READY)
    assert readys >= 2 and [kind for _, kind, _ in sends] == [
        mc.MSG_WRITE_ACK,
        *[mc.MSG_LANDING_READY] * readys,
        mc.MSG_WRITE_DONE,
    ]
    assert sends[-1][2] == 3  # write-done x3
    # READY k after the k+1-th write at least; the write-done after every write.
    writes_before = [log[:i].count("write") for i, e in enumerate(log) if e != "write"]
    assert all(n > k for k, n in enumerate(writes_before[1:-1]))
    assert writes_before[-1] == log.count("write")
    assert h.finished == [(21, False)]  # every READY arrived before its write-done
    h.check(SRC, DST)


@pytest.mark.usefixtures("spawnable")
def test_a_dead_notifier_stops_the_stage(monkeypatch):
    """The real `child_main`: it sets ATOM_PD_SEND_CHILD_ENV, its threads hand the GIL
    over every millisecond, and a notifier that died fails the stage."""
    monkeypatch.setenv("ATOM_PD_SEND_CHILD_ENV", "ATOM_TEST_PD_SEND_CHILD=set")
    monkeypatch.delenv("ATOM_TEST_PD_SEND_CHILD", raising=False)
    monkeypatch.setattr(sp, "child_main", children.with_a_failing_notifier)
    state = {"_cuda_device": 0, "pp_rank": 0}
    link = sp.StageLink(sp.SendProcessSpec(state, b"", [], "pd-send-pp0"))
    try:
        died = r"pd-send-pp0 failed: notifier exited: Gone\('switch interval "
        with pytest.raises(RuntimeError, match=died + r"0.001, child env set'\)"):
            wait_until(lambda: link.poll_done() and False, "the notifier's death")
    finally:
        link.proc.kill()


@pytest.mark.usefixtures("spawnable")
def test_a_stop_flushes_a_write_done_the_decode_listens_for_only_after_it(
    monkeypatch,
):
    """The real `child_main` exits with os._exit, which drops what a ZMQ socket only
    queued: the STOP must close the notify sockets with a linger first."""
    monkeypatch.setattr(sp, "child_main", children.notifying_over_zmq)
    ctx = zmq.Context()
    decode = ctx.socket(zmq.ROUTER)
    port = decode.bind_to_random_port("tcp://127.0.0.1")
    decode.unbind(decode.last_endpoint)  # nobody listens until after the STOP
    state = {"_cuda_device": 0, "pp_rank": 0, "addr": f"tcp://127.0.0.1:{port}"}
    link = sp.StageLink(sp.SendProcessSpec(state, b"", [], "pd-send-pp0"))
    try:
        stopping = threading.Thread(target=link.close)
        stopping.start()
        link.proc.join(0.5)  # an unflushed child is gone by now
        decode.bind(f"tcp://127.0.0.1:{port}")
        assert decode.poll(3000), "the write-done was dropped at exit"
        assert decode.recv_multipart()[1:] == [b"write_done"]
        stopping.join(10)
        assert link.proc.exitcode == 0
    finally:
        link.proc.kill()
        ctx.destroy(linger=0)
