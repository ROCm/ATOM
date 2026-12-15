# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A worker sends its forward results, KV completion answers and collective-RPC
replies from the thread that computes them (`PushSender`): every send returns
at once, whether the engine reads or not, and the engine receives them whole
and in order; `exit` leaves the senders as they are."""

import pickle
import tempfile
import time

import zmq
from aiter_stub import stubbed_aiter

from atom.model_engine.collective_rpc import RpcPayload
from atom.utils import make_zmq_socket
from atom.utils.zmq_push import PushSender

with stubbed_aiter():
    from atom.model_engine.async_proc import AsyncIOProc

PAYLOAD = list(range(1024))
RECV_TIMEOUT_MS = 5000


def _engine(ctx, addr):
    """The engine's end: a message that never comes fails the test."""
    engine = make_zmq_socket(ctx, addr, zmq.PULL)
    engine.setsockopt(zmq.RCVTIMEO, RECV_TIMEOUT_MS)
    return engine


def test_a_send_returns_at_once_with_no_engine_reading():
    """The engine bound but not reading, and no engine at all: neither makes a
    send wait, so the worker's main thread never blocks on its own output."""
    with tempfile.TemporaryDirectory() as tmp:
        ctx = zmq.Context()
        idle = make_zmq_socket(ctx, f"ipc://{tmp}/idle", zmq.PULL)
        try:
            for addr in (f"ipc://{tmp}/idle", f"ipc://{tmp}/nobody"):
                out = PushSender(addr)
                try:
                    start = time.perf_counter()
                    for _ in range(20_000):
                        out.send(PAYLOAD)
                    assert time.perf_counter() - start < 5.0
                finally:
                    # nothing reads what is still queued: closing waits on none of it
                    start = time.perf_counter()
                    out.close()
                    assert time.perf_counter() - start < 1.0
        finally:
            idle.close(linger=0)
            ctx.term()


def test_the_engine_receives_every_result_in_order():
    with tempfile.TemporaryDirectory() as tmp:
        addr = f"ipc://{tmp}/primary"
        ctx = zmq.Context()
        engine = _engine(ctx, addr)
        out = PushSender(addr)
        try:
            for i in range(100):
                out.send(("forward", i))
            got = [pickle.loads(engine.recv()) for _ in range(100)]
        finally:
            out.close()
            engine.close(linger=0)
            ctx.term()
    assert got == [("forward", i) for i in range(100)]


class _Runner:
    def async_proc_aggregation(self):
        return ("kv", 7)

    def answer(self):
        return 42

    def exit(self):
        return None


def _worker(kv_addr, rpc_addr):
    """An `AsyncIOProc` past `__init__`'s sockets, without its runner."""
    worker = AsyncIOProc.__new__(AsyncIOProc)
    worker.label = "test"
    worker.rank = 0
    worker.primary_output = None
    worker.kv_output = PushSender(kv_addr)
    worker.rpc_output = PushSender(rpc_addr)
    worker.all_ranks_barrier = None
    worker.runners = [_Runner()]
    return worker


def _close(worker):
    worker.kv_output.close()
    worker.rpc_output.close()


def test_kv_answers_and_rpc_replies_leave_on_their_channels():
    """Both from the main thread that ran the call; the RPC reply's request id
    travels in a frame of its own."""
    with tempfile.TemporaryDirectory() as tmp:
        ctx = zmq.Context()
        kv = _engine(ctx, f"ipc://{tmp}/kv")
        rpc = _engine(ctx, f"ipc://{tmp}/rpc")
        worker = _worker(f"ipc://{tmp}/kv", f"ipc://{tmp}/rpc")
        try:
            calls = iter(
                [
                    ("async_proc_aggregation", []),
                    ("answer", [RpcPayload("r1")]),
                    ("exit", []),
                ]
            )
            worker.get_func = lambda: next(calls)
            worker.busy_loop()
            kv_answer = pickle.loads(kv.recv())
            request_id, body = rpc.recv_multipart()
        finally:
            _close(worker)
            kv.close(linger=0)
            rpc.close(linger=0)
            ctx.term()
    assert kv_answer == ("kv", 7)
    assert request_id == b"r1"
    assert pickle.loads(body).value == 42


def test_exit_leaves_the_senders_as_they_are():
    """SIGTERM runs `exit` on the main thread, possibly in the middle of a
    send: `exit` closes no sender, so the interrupted send -- and any after
    it -- still goes out."""
    with tempfile.TemporaryDirectory() as tmp:
        ctx = zmq.Context()
        kv = _engine(ctx, f"ipc://{tmp}/kv")
        worker = _worker(f"ipc://{tmp}/kv", f"ipc://{tmp}/rpc")
        worker.still_running = True
        worker._cleanup_shared_memory = lambda: None
        try:
            worker.exit()
            worker.kv_output.send(("kv", 8))
            got = pickle.loads(kv.recv())
        finally:
            _close(worker)
            kv.close(linger=0)
            ctx.term()
    assert got == ("kv", 8)
