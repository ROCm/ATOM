# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The P->D send process's notifier, on CPU: one thread sends every write-ack, READY
and write-done in order, after the writes they announce; its death stops the stage."""

import threading
import time
from types import SimpleNamespace

import msgpack
import pd_send_children as children
import pytest
from test_mha_landing import LAST, Harness
from test_pd_send_process import (  # noqa: F401 - autouse fixtures
    DST,
    SRC,
    as_child,
    harness_connector_module,
    host_gather,
    host_streams,
    mc,
    spawnable,
)
from wait_helpers import wait_until

from atom.kv_transfer.disaggregation.mooncake import send_process as sp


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


def test_the_first_send_that_raises_ends_the_notifier():
    sent = []

    def send(addr, parts, repeat=1):
        if parts == [b"lost"]:
            raise ConnectionError("notify socket gone")
        sent.append(parts)

    notifier = sp.Notifier(send)
    for part in (b"ack", b"lost", b"write-done"):
        notifier.put("tcp://d:1", [part])
    notifier.thread.join(10)
    assert not notifier.thread.is_alive()
    assert isinstance(notifier.error, ConnectionError) and sent == [[b"ack"]]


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
    """The real `child_main`: its threads hand the GIL over every millisecond, and a
    notifier that died fails the stage."""
    monkeypatch.setattr(sp, "child_main", children.with_a_failing_notifier)
    state = {"_cuda_device": 0, "pp_rank": 0}
    link = sp.StageLink(sp.SendProcessSpec(state, b"", [], "pd-send-pp0"))
    try:
        died = r"pd-send-pp0 failed: notifier exited: ConnectionError\('gone at "
        with pytest.raises(RuntimeError, match=died + r"switch interval 0.001'\)"):
            wait_until(lambda: link.poll_done() and False, "the notifier's death")
    finally:
        link.proc.kill()
