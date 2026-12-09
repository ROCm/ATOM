# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A Mooncake producer builds the RDMA endpoint to each consumer once, when the
consumer is first named, off every request path, by reading a few bytes of the
consumer's segment into a scratch buffer of its own.

Mooncake connects a pair of NICs inside the first transfer between them. The
warm-up is driven here through the producer's real write listener, fed by a
scripted socket, and a stub transfer engine records what each call did.
"""

import threading
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import msgpack
import pytest
import zmq
from aiter_stub import stubbed_aiter

with stubbed_aiter():
    from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc

CONSUMER = {
    "consumer_host": "10.0.0.2",
    "consumer_rpc_port": 42000,
    "consumer_ib_device": "rdma3",
}
TARGET = "10.0.0.2:42000"
SCRATCH = 0x7000
FIRST_BUFFER = 0x1000


class StubEngine:
    """Records opens, reads and writes, in order, with the thread they ran on."""

    def __init__(self, first_buffer=FIRST_BUFFER, read_ret=0, read_raises=False):
        self.first_buffer = first_buffer
        self.read_ret = read_ret
        self.read_raises = read_raises
        self.calls = []

    def get_first_buffer_address(self, target):
        self.calls.append(("open", target))
        return self.first_buffer

    def batch_transfer_sync_read(self, target, local, remote, sizes):
        self.calls.append(("read", target, list(local), list(remote), list(sizes)))
        if self.read_raises:
            raise RuntimeError("no route")
        return self.read_ret

    def batch_transfer_sync_write(self, target, sources, destinations, sizes):
        self.calls.append(("write", target))
        return 0


class StopListener(Exception):
    pass


class ScriptedSocket:
    """Hands the listener `frames` one at a time, then stops it."""

    def __init__(self, frames):
        self.frames = list(frames)
        self.sent = []

    def poll(self, timeout):
        if not self.frames:
            raise StopListener
        return zmq.POLLIN

    def recv_multipart(self):
        return self.frames.pop(0)

    def send_multipart(self, parts):
        self.sent.append(parts)


def make_producer(engine=None, rail_pool=None, scratch=True):
    p = mc.MooncakeConnector.__new__(mc.MooncakeConnector)
    p.is_producer = True
    p.pp_size, p.pp_rank = 1, 0
    p.tp_size = p.dcp_size = 1
    p._side_channel_port = 6301
    p._publish_listener_state = lambda exc=None: None
    p._dispatch_ready_chunked_requests = lambda: None
    p._encoder = SimpleNamespace(encode=lambda meta: b"producer-meta")
    p._local_metadata = None
    p._rail_pool = rail_pool
    p.transfer_engine = engine or StubEngine()
    if scratch:
        p._warm_scratch = SimpleNamespace(data_ptr=lambda: SCRATCH)
    p._warm_targets = set()
    # What the listener hands each thread, in order, without running it.
    p.handed = []
    p._endpoint_warmer = SimpleNamespace(
        submit=lambda fn, *a: p.handed.append(("warm", fn, a))
    )
    p._send_executor = SimpleNamespace(
        submit=lambda fn, *a: p.handed.append(("send", fn, a))
    )
    return p


def run_warms(p):
    """Run what the listener handed `_endpoint_warmer`, as its thread would."""
    warms = [h for h in p.handed if h[0] == "warm"]
    p.handed = [h for h in p.handed if h[0] != "warm"]
    for _, fn, args in warms:
        fn(*args)


def listen(p, frames, monkeypatch):
    sock = ScriptedSocket(frames)
    monkeypatch.setattr(mc, "zmq_socket_ctx", lambda *a, **kw: nullcontext(sock))
    with pytest.raises(StopListener):
        p._write_listener()
    return sock


def write_request(consumer=CONSUMER, **overrides):
    request = {
        **consumer,
        "request_id": "decode-1",
        "transfer_id": "prefill-1",
        "dst_block_ids": [9],
        "notify_host": consumer["consumer_host"],
        "notify_port": 42001,
        "consumer_tp_size": 1,
        "write_nonce": 1,
    }
    request.update(overrides)
    return request


def get_meta(consumer=CONSUMER):
    return [b"decode", mc.MSG_GET_META, msgpack.dumps(consumer)]


def write(request):
    return [b"decode", mc.MSG_WRITE_REQUEST, msgpack.dumps(request)]


def test_the_handshake_warms_the_consumer_before_its_first_write_request(
    monkeypatch,
):
    p = make_producer()
    engine = p.transfer_engine

    sock = listen(p, [get_meta()], monkeypatch)
    # Answered as before; the warm-up handed to its own thread, nothing run here.
    assert sock.sent == [[b"decode", b"", b"producer-meta"]]
    assert [(kind, fn) for kind, fn, _ in p.handed] == [("warm", p._warm_endpoint)]
    assert engine.calls == []

    run_warms(p)
    # A read of the consumer's first buffer into the scratch, and no write.
    assert engine.calls == [
        ("open", TARGET),
        ("read", TARGET, [SCRATCH], [FIRST_BUFFER], [mc.PD_WARM_READ_BYTES]),
    ]

    # The first write request then goes to a send worker and warms nothing.
    listen(p, [write(write_request())], monkeypatch)
    assert [(kind, fn) for kind, fn, _ in p.handed] == [("send", p._execute_transfer)]


def test_a_consumer_without_a_handshake_is_warmed_at_its_first_write_request(
    monkeypatch,
):
    # A consumer without slot regions sends no metadata request.
    p = make_producer()
    listen(p, [write(write_request())], monkeypatch)
    # Handed off before the transfer, which never waits for it.
    assert [(kind, fn) for kind, fn, _ in p.handed] == [
        ("warm", p._warm_endpoint),
        ("send", p._execute_transfer),
    ]
    run_warms(p)
    assert [c[0] for c in p.transfer_engine.calls] == ["open", "read"]


def test_each_consumer_is_warmed_once(monkeypatch):
    p = make_producer()
    other = {**CONSUMER, "consumer_host": "10.0.0.3"}
    listen(
        p,
        [
            get_meta(),
            write(write_request()),
            write(write_request(request_id="decode-2")),
            get_meta(),
            get_meta(other),
            write(write_request(other)),
        ],
        monkeypatch,
    )
    warms = [args for kind, _, args in p.handed if kind == "warm"]
    assert warms == [(None, TARGET), (None, "10.0.0.3:42000")]


def test_a_rail_producer_warms_on_the_rail_its_transfers_take(monkeypatch):
    rails = {"rdma3": StubEngine(), "rdma7": StubEngine()}
    pool = SimpleNamespace(get=lambda device: rails[device])
    p = make_producer(rail_pool=pool)
    second_rail = {**CONSUMER, "consumer_ib_device": "rdma7"}
    listen(p, [get_meta(), get_meta(second_rail)], monkeypatch)
    # One target on two rails is two endpoints.
    assert [args for _, _, args in p.handed] == [
        ("rdma3", TARGET),
        ("rdma7", TARGET),
    ]
    run_warms(p)
    assert [c[0] for c in rails["rdma3"].calls] == ["open", "read"]
    assert [c[0] for c in rails["rdma7"].calls] == ["open", "read"]
    assert p.transfer_engine.calls == []


@pytest.mark.parametrize(
    "engine",
    [
        StubEngine(first_buffer=0),
        StubEngine(read_ret=-1),
        StubEngine(read_raises=True),
    ],
    ids=["no_buffers", "read_fails", "read_raises"],
)
def test_a_failed_warm_up_is_retried_when_the_consumer_is_next_named(
    engine, monkeypatch
):
    p = make_producer(engine)
    listen(p, [get_meta()], monkeypatch)
    run_warms(p)
    assert TARGET not in {t for _, t in p._warm_targets}

    engine.first_buffer, engine.read_ret, engine.read_raises = FIRST_BUFFER, 0, False
    listen(p, [write(write_request())], monkeypatch)
    run_warms(p)
    assert engine.calls[-2:] == [
        ("open", TARGET),
        ("read", TARGET, [SCRATCH], [FIRST_BUFFER], [mc.PD_WARM_READ_BYTES]),
    ]
    assert p._warm_targets == {(None, TARGET)}
    assert all(c[0] != "write" for c in engine.calls)


def test_the_listener_never_waits_for_a_warm_up(monkeypatch):
    """A warm-up still connecting does not hold the next write request."""
    release = threading.Event()

    class SlowEngine(StubEngine):
        def batch_transfer_sync_read(self, *args):
            release.wait(5)
            return super().batch_transfer_sync_read(*args)

    p = make_producer(SlowEngine())
    warmer = mc.ThreadPoolExecutor(max_workers=1)
    p._endpoint_warmer = warmer
    try:
        listen(p, [get_meta(), write(write_request())], monkeypatch)
        # The write request reached a send worker while the read was blocked.
        assert [(kind, fn) for kind, fn, _ in p.handed] == [
            ("send", p._execute_transfer)
        ]
        assert ("read",) not in [c[:1] for c in p.transfer_engine.calls]
    finally:
        release.set()
        warmer.shutdown(wait=True)
    assert [c[0] for c in p.transfer_engine.calls] == ["open", "read"]


def test_a_producer_without_a_warm_up_scratch_warms_nothing(monkeypatch):
    # A send process registers no scratch; its transfers connect as before.
    p = make_producer(scratch=False)
    listen(p, [get_meta(), write(write_request())], monkeypatch)
    assert [kind for kind, _, _ in p.handed] == ["send"]


def test_the_consumer_names_itself_in_its_metadata_request():
    c = mc.MooncakeConnector.__new__(mc.MooncakeConnector)
    c.is_producer = False
    c._has_slot_regions = True
    c.local_ip, c.rpc_port, c.ib_device = "10.0.0.2", 42000, "rdma3"
    c._transfers_state = True
    c._slot_regions = []
    sock = MagicMock()
    sock.poll.return_value = 1
    sock.recv_multipart.return_value = [b"", b"meta"]
    c.zmq_context = MagicMock()
    c.zmq_context.socket.return_value = sock
    c._decoder = SimpleNamespace(
        decode=lambda raw: SimpleNamespace(
            transfers_state=None, slot_bps=[], has_slot_regions=False, tp_size=1
        )
    )
    c._slot_region_tp_segments = c._slot_region_tp_replicated = None
    c.tp_size = 1
    c._verify_producer("tcp://10.0.0.1:6301")
    (parts,), _ = sock.send_multipart.call_args
    assert parts[0] == mc.MSG_GET_META
    assert msgpack.loads(parts[1]) == CONSUMER
