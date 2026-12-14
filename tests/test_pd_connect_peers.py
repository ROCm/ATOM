# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A decode warms its KV transfer paths to the other decodes before any
D-to-D pull needs them (`MooncakeConnector.connect_peers`), on CPU: a
peer's metadata over its side channel, its segment, one read into a buffer
of its own; idempotent, and a failure retried by the next call."""

import socket
import threading
import time

import msgspec
import pytest
import zmq
from aiter_stub import stubbed_aiter
from test_mha_landing import mc


@pytest.fixture(scope="module", autouse=True)
def _aiter_stand_ins():
    with stubbed_aiter("aiter.ops", "aiter.ops.communication"):
        yield


class _Engine:
    def __init__(self):
        self.calls = []

    def get_first_buffer_address(self, target):
        self.calls.append(("segment", target))
        return 0x1000

    def register_memory(self, ptr, size):
        self.calls.append(("register", size))
        return 0

    def transfer_sync_read(self, target, buf, remote, n):
        self.calls.append(("read", target, remote, n))
        return 0


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _peer(port, answers=1):
    """A side channel answering MSG_GET_META ``answers`` times."""
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.ROUTER)
    sock.bind(f"tcp://127.0.0.1:{port}")
    meta = mc.MooncakeAgentMetadata(engine_id="10.0.0.9:777", rpc_port=777)

    def serve():
        for _ in range(answers):
            if not sock.poll(5000):
                break
            ident, kind = sock.recv_multipart()[:2]
            assert kind == mc.MSG_GET_META
            sock.send_multipart([ident, b"", msgspec.msgpack.encode(meta)])
        sock.close()

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    return t


def _worker():
    c = object.__new__(mc.MooncakeConnector)
    c.local_ip, c.base_handshake_port, c.dp_rank = "10.0.0.1", 9000, 0
    c.tp_rank, c.tp_size = 0, 1
    c._cuda_device = "cpu"
    c.transfer_engine = _Engine()
    c.zmq_context = zmq.Context.instance()
    c._decoder = msgspec.msgpack.Decoder(mc.MooncakeAgentMetadata)
    return c


def _wait_for(pred, timeout=5.0):
    t0 = time.monotonic()
    while not pred():
        assert time.monotonic() - t0 < timeout
        time.sleep(0.01)


def _endpoint(port):
    return {
        "host": "127.0.0.1",
        "handshake_port": port,
        "tp_size": 1,
        "pp_size": 1,
        "dp_rank": 0,
        "dp_size": 1,
    }


def test_a_peer_is_warmed_once_and_this_server_skipped():
    c = _worker()
    port = _free_port()
    served = _peer(port)
    me = {"host": "10.0.0.1", "handshake_port": 9000, "dp_rank": 0}
    assert c.connect_peers([_endpoint(port), me, {"bogus": 1}]) == 1
    served.join(5)
    _wait_for(lambda: any(k[0] == "read" for k in c.transfer_engine.calls))
    calls = c.transfer_engine.calls
    assert ("segment", "10.0.0.9:777") in calls
    assert ("read", "10.0.0.9:777", 0x1000, 64) in calls
    # again: nothing new
    assert c.connect_peers([_endpoint(port)]) == 0


def test_a_failed_warm_up_is_tried_again():
    c = _worker()
    port = _free_port()
    # nobody answers: the metadata times out (shortened)
    mc.PD_META_TIMEOUT_MS, saved = 100, mc.PD_META_TIMEOUT_MS
    try:
        assert c.connect_peers([_endpoint(port)]) == 1
        _wait_for(lambda: not c._warmed)
    finally:
        mc.PD_META_TIMEOUT_MS = saved
    served = _peer(port)
    assert c.connect_peers([_endpoint(port)]) == 1
    served.join(5)
    _wait_for(lambda: any(k[0] == "read" for k in c.transfer_engine.calls))


def test_the_scheduler_names_its_endpoint():
    s = object.__new__(mc.MooncakeConnectorScheduler)
    s.host_ip, s.base_handshake_port = "10.0.0.2", 8100
    s.tp_size, s.pp_size, s.dp_rank, s.dp_size = 4, 1, 0, 1
    assert s.kv_endpoint() == {
        "host": "10.0.0.2",
        "handshake_port": 8100,
        "tp_size": 4,
        "pp_size": 1,
        "dp_rank": 0,
        "dp_size": 1,
    }
