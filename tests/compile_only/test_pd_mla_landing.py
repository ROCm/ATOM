# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MLA landing through the Mooncake connector writes exactly the per-token bytes.

The producer packs a decode rank's MLA rows into landing slots of the
consumer's pool and the consumer scatters them into its paged KV. The
connector imports aiter (`aiter.dist`), so these tests need the GPU stack but
no GPU: they run on CPU tensors, the NIC is a memmove, the consumer's GPU
scatter is a memmove over the same segment table, and the ZMQ messages are
routed by hand. The per-token path is the byte reference, as in
test_pd_mla_staging.py. The GPU scatter kernel itself is
tests/gpu/test_pd_mla_landing.py. The planning, the producer credits and the
receiver alone are tests/test_pd_mla_landing.py.
"""

import ctypes
import threading
import time
from contextlib import nullcontext
from unittest.mock import Mock

import msgpack
import numpy as np
import pytest
import torch
from pd_mla_helpers import (
    BLOCK_SIZE,
    LANDING_RESERVE,
    PAGE_BYTES,
    TOKEN_BYTES,
    _config,
    _Dest,
    _land,
    _ready,
)

from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc
from atom.kv_transfer.disaggregation.mooncake.landing import (
    MSG_LANDING_CREDIT,
    MSG_LANDING_READY,
    LandingCredits,
)
from atom.kv_transfer.disaggregation.staging_config import (
    landing_spec,
    mla_landing_configured,
    mla_landing_table_segments,
)
from atom.kv_transfer.disaggregation.types import MLA_KV_ROLE

# ---------------------------------------------------------------------------
# producer + consumer: bytes equal the per-token path
# ---------------------------------------------------------------------------


class _Nic:
    def __init__(self):
        self.labels = []

    def write(
        self, _target, src, dst, sizes, _req, label, *, engine=None, deadline=None
    ):
        for s, d, n in zip(src, dst, sizes):
            ctypes.memmove(d, s, n)
        self.labels.append((label, len(src)))
        return True


class _Stream:
    def wait_event(self, _event):
        pass

    def synchronize(self):
        pass


def _source_regions(num_regions, num_blocks):
    gen = torch.Generator().manual_seed(num_regions * 1000 + num_blocks)
    return [
        torch.randint(0, 256, (num_blocks, PAGE_BYTES), generator=gen).to(torch.uint8)
        for _ in range(num_regions)
    ]


def _producer(mc, regions, *, staging_rows=None):
    conn = object.__new__(mc.MooncakeConnector)
    conn.tp_size = conn.dcp_size = 1
    conn.block_size = BLOCK_SIZE
    conn.pp_rank = 0
    conn.tp_rank = 0
    conn.kv_caches_base_addr = [t.data_ptr() for t in regions]
    conn._per_block_bytes_list = [PAGE_BYTES] * len(regions)
    conn._block_region_roles = [MLA_KV_ROLE] * len(regions)
    conn._block_region_consumer_indices = None
    conn._block_unit_specs = None
    conn._block_head_major_runs = ()
    conn._unit_layout = None
    conn._consumer_region_map = lambda *_a, **_k: list(range(len(regions)))
    conn._prepare_sharded_index = None
    conn._gather_sharded_index = None
    conn._index_staging_chunk_pages = 0
    conn._nic = _Nic()
    conn._rdma_write = conn._nic.write
    if staging_rows:
        conn._kv_staging = torch.empty(
            (2, staging_rows * TOKEN_BYTES), dtype=torch.uint8
        )
        conn._kv_staging_slots = mc.SlotPool(2)
        conn._stream = _Stream()
        conn._send_worker_stream = lambda: conn._stream
        conn._kv_source_views = {
            i: t.view(-1, TOKEN_BYTES) for i, t in enumerate(regions)
        }
        conn._landing_credits = LandingCredits()
    return conn


def _request(num_regions, dcp_size, dcp_rank, dst_bufs):
    return {
        "request_id": "req",
        "write_nonce": 5,
        "notify_host": "decode",
        "notify_port": 1,
        "consumer_base_addrs": [t.data_ptr() for t in dst_bufs],
        "consumer_num_layers": num_regions,
        "consumer_region_roles": [MLA_KV_ROLE] * num_regions,
        "consumer_block_bpb": [PAGE_BYTES] * num_regions,
        "consumer_dcp_size": dcp_size,
        "consumer_dcp_rank": dcp_rank,
        "consumer_dcp_interleave": 1,
    }


def _landed_vs_per_token(
    monkeypatch,
    *,
    dcp_size,
    dcp_rank,
    num_src,
    pool_slots,
    slot_rows=48,
    pump_during=True,
    credit_wait_ms=2000,
):
    monkeypatch.setattr(mc.torch.cuda, "stream", lambda _s: nullcontext())
    monkeypatch.setattr(mc, "LANDING_MIN_SLOTS", 1)
    monkeypatch.setattr(mc, "LANDING_CREDIT_WAIT_S", credit_wait_ms / 1000)
    num_regions = 3
    regions = _source_regions(num_regions, 40)
    rng = np.random.default_rng(dcp_size * 10 + dcp_rank + num_src)
    src_ids = rng.permutation(40)[:num_src]
    dst_ids = rng.permutation(48)[: -(-num_src // dcp_size)]

    # Reference: per-token writes into a copy of the consumer regions.
    dest = _Dest(num_regions=num_regions, pool_slots=pool_slots, slot_rows=slot_rows)
    reference = [t.clone() for t in dest.regions]
    old = _producer(mc, regions)
    assert mc.MooncakeConnector._execute_block_transfer(
        old,
        _request(num_regions, dcp_size, dcp_rank, reference),
        "consumer:1",
        list(src_ids),
        list(dst_ids),
        "req",
        object(),
    )

    new = _producer(mc, regions, staging_rows=slot_rows)
    landing = dest.recv.advertise("stage0", 1)
    new._landing_credits.sync("consumer:1", landing)
    request = _request(num_regions, dcp_size, dcp_rank, dest.regions)
    request["mla_landing"] = landing
    dest.recv.begin("req", 5, list(dst_ids), {0: "stage0"})

    def route(_path, parts):
        kind, payload = parts
        assert kind == MSG_LANDING_READY
        dest.recv.on_ready(msgpack.loads(payload))

    new._send_on_socket = route
    new._write_staging_slot = Mock(wraps=new._write_staging_slot)
    stop = threading.Event()

    def pump():
        while not stop.is_set():
            dest.pump()
            for addr, slots in dest.credits():
                assert addr == "stage0"
                new._landing_credits.release("consumer:1", landing["epoch"], slots)
            time.sleep(0.001)

    pumper = threading.Thread(target=pump)
    if pump_during:
        pumper.start()
    try:
        assert mc.MooncakeConnector._execute_block_transfer(
            new, request, "consumer:1", list(src_ids), list(dst_ids), "req", object()
        )
    finally:
        if not pump_during:
            pumper.start()
        deadline = time.monotonic() + 10
        while dest.recv._requests.get("req") and dest.recv._requests["req"].pending:
            assert time.monotonic() < deadline
            time.sleep(0.005)
        stop.set()
        pumper.join()
    dest.recv.stage_done("req", 0, 5, True, request.get("_landed_slots", []))
    assert dest.finished == [("req", False)]
    for got, want in zip(dest.regions, reference):
        assert torch.equal(got, want)
    return new


@pytest.mark.parametrize(("dcp_size", "dcp_rank"), [(2, 0), (2, 1), (4, 0), (4, 3)])
@pytest.mark.parametrize("num_src", [4, 13, 32])
def test_landed_mla_matches_per_token_bytes(monkeypatch, dcp_size, dcp_rank, num_src):
    new = _landed_vs_per_token(
        monkeypatch,
        dcp_size=dcp_size,
        dcp_rank=dcp_rank,
        num_src=num_src,
        pool_slots=2,
    )
    labels = [label for label, _ in new._nic.labels]
    assert set(labels) == {"landed-kv"}
    # One descriptor per landing slot.
    assert all(n == 1 for _, n in new._nic.labels)


def test_landing_falls_back_to_staged_pages_without_credits(monkeypatch):
    # One slot, nobody returns it until the transfer is over: the first slot
    # lands, the rest goes out as staged pages, and the bytes still match.
    new = _landed_vs_per_token(
        monkeypatch,
        dcp_size=4,
        dcp_rank=1,
        num_src=32,
        pool_slots=1,
        pump_during=False,
        credit_wait_ms=0,
    )
    labels = [label for label, _ in new._nic.labels]
    assert labels[0] == "landed-kv"
    assert labels.count("landed-kv") == 1
    assert "staged-kv" in labels
    # The staged rest reuses the index uploaded for landing.
    calls = new._write_staging_slot.call_args_list
    assert len({call.args[2].data_ptr() for call in calls}) == 1


def test_small_transfers_keep_the_staged_path(monkeypatch):
    monkeypatch.setattr(mc.torch.cuda, "stream", lambda _s: nullcontext())
    monkeypatch.setattr(mc, "LANDING_MIN_SLOTS", 2)
    regions = _source_regions(1, 8)
    new = _producer(mc, regions, staging_rows=512)
    dst = [torch.zeros((8, PAGE_BYTES), dtype=torch.uint8)]
    request = _request(1, 4, 0, dst)
    request["mla_landing"] = {
        "epoch": 1,
        "base": 0,
        "slot_bytes": 1 << 20,
        "slots": [0],
    }
    new._landing_credits.sync("consumer:1", request["mla_landing"])
    assert mc.MooncakeConnector._execute_block_transfer(
        new, request, "consumer:1", [0, 1, 2, 3], [5], "req", object()
    )
    assert [label for label, _ in new._nic.labels] == ["staged-kv"]
    assert "_landed_slots" not in request


def test_a_failure_waits_out_another_stages_staged_fallback(monkeypatch):
    # Stage 1 finds no landing credit and writes the final KV page through
    # the staged path while stage 0 fails. Short of the receive deadline,
    # which a live stage cannot outlast, the failure is reported only after
    # stage 1's write-done, so the scheduler never recomputes into a page
    # stage 1 may still overwrite.
    monkeypatch.setattr(mc.torch.cuda, "stream", lambda _s: nullcontext())
    monkeypatch.setattr(mc, "LANDING_MIN_SLOTS", 1)
    monkeypatch.setattr(mc, "LANDING_CREDIT_WAIT_S", 0)
    dest = _Dest(num_regions=1, pool_slots=2, slot_rows=16)
    dest.recv.advertise("stage0", 2)
    landing = dest.recv.advertise("stage1", 2)
    dest.recv.begin("req", 5, [3], {0: "stage0", 1: "stage1"})
    stage1 = _producer(mc, _source_regions(1, 8), staging_rows=16)
    stage1.pp_rank = 1
    stage1._landing_credits.sync("consumer:1", landing)
    # Another request holds the stage's only credit.
    assert stage1._landing_credits.acquire("consumer:1", landing["epoch"], 0) == 1
    request = _request(1, 4, 0, dest.regions)
    request["mla_landing"] = landing

    started, resume = threading.Event(), threading.Event()

    def slow_write(*args, **kwargs):
        started.set()
        assert resume.wait(timeout=10)
        return stage1._nic.write(*args, **kwargs)

    stage1._rdma_write = slow_write
    result = []
    writer = threading.Thread(
        target=lambda: result.append(
            mc.MooncakeConnector._execute_block_transfer(
                stage1, request, "consumer:1", [0, 1, 2, 3], [3], "req", object()
            )
        )
    )
    writer.start()
    assert started.wait(timeout=10)
    dest.recv.stage_done("req", 0, 5, False, [])
    dest.recv._requests["req"].started_at -= 299
    dest.recv.sweep()
    assert dest.finished == []  # stage 1 is still writing page 3
    resume.set()
    writer.join(timeout=10)
    assert result == [True]
    assert [label for label, _ in stage1._nic.labels] == ["staged-kv"]
    dest.recv.stage_done("req", 1, 5, True, request.get("_landed_slots", []))
    assert dest.finished == [("req", True)]


def test_a_failed_ready_send_still_returns_the_written_slot(monkeypatch):
    # The slot's RDMA write finished but announcing it raised. The failure
    # write-done must still list the slot, or the consumer never returns it
    # and the stage loses the credit for good.
    monkeypatch.setattr(mc.torch.cuda, "stream", lambda _s: nullcontext())
    monkeypatch.setattr(mc, "LANDING_MIN_SLOTS", 1)
    dest = _Dest(num_regions=1, pool_slots=1, slot_rows=16)
    landing = dest.recv.advertise("stage0", 1)
    dest.recv.begin("req", 5, [3], {0: "stage0"})
    new = _producer(mc, _source_regions(1, 8), staging_rows=16)
    new._landing_credits.sync("consumer:1", landing)
    request = _request(1, 4, 0, dest.regions)
    request["mla_landing"] = landing

    def unreachable(_path, _parts):
        raise RuntimeError("notify socket gone")

    new._send_on_socket = unreachable
    with pytest.raises(RuntimeError):
        mc.MooncakeConnector._execute_block_transfer(
            new, request, "consumer:1", [0, 1, 2, 3], [3], "req", object()
        )
    assert [label for label, _ in new._nic.labels] == ["landed-kv"]

    # What _execute_transfer's handler then sends.
    sent = []
    new._send_on_socket = lambda _path, parts, repeat=1: sent.append(parts)
    new._notify_transfer_result(request, success=False)
    done = msgpack.loads(sent[0][1])
    assert done["landed_slots"] == landing["slots"]
    dest.recv.stage_done(
        "req", done["pp_rank"], done["write_nonce"], False, done["landed_slots"]
    )
    assert dest.finished == [("req", True)]
    for _addr, slots in dest.credits():
        new._landing_credits.release("consumer:1", landing["epoch"], slots)
    assert new._landing_credits.acquire("consumer:1", landing["epoch"], 0) == 0


@pytest.mark.parametrize(
    "outcome", ["failed", "past-deadline", "deadline-while-waiting-for-staging"]
)
def test_a_failed_landed_write_keeps_its_slot_out_of_use(monkeypatch, outcome):
    # Mooncake gives up on a sync write without cancelling what it posted, so
    # a failed write may still land in the slot. Reused at once, another
    # request's rows written and announced there could be overwritten before
    # their scatter. A write the deadline stopped before anything was sent,
    # including one whose deadline passed while it waited for a staging slot,
    # leaves the slot usable.
    monkeypatch.setenv("ATOM_PD_FAILED_WRITE_HOLD_S", "60")
    monkeypatch.setattr(mc.torch.cuda, "stream", lambda _s: nullcontext())
    monkeypatch.setattr(mc, "LANDING_MIN_SLOTS", 1)
    dest = _Dest(num_regions=1, pool_slots=2, slot_rows=16)
    landing = dest.recv.advertise("stage0", 1)
    new = _producer(mc, _source_regions(1, 8), staging_rows=16)
    new._landing_credits.sync("consumer:1", landing)
    request = _request(1, 4, 0, dest.regions)
    request["mla_landing"] = landing
    if outcome == "failed":
        new._rdma_write = lambda *_a, **_k: False
    elif outcome == "past-deadline":
        request["_deadline"] = time.monotonic() - 1
    else:
        request["_deadline"] = time.monotonic() + 0.05
        acquire = new._kv_staging_slots.acquire

        def acquire_late():
            time.sleep(0.1)  # the other send workers hold every staging slot
            return acquire()

        new._kv_staging_slots.acquire = acquire_late
        new._rdma_write = mc.MooncakeConnector._rdma_write.__get__(new)
        new.transfer_engine = None  # never reached: the deadline passed
    assert not mc.MooncakeConnector._execute_block_transfer(
        new, request, "consumer:1", [0, 1, 2, 3], [3], "req", object()
    )
    assert "_landed_slots" not in request  # nothing to announce
    credits = new._landing_credits
    got = {credits.acquire("consumer:1", landing["epoch"], 0) for _ in range(3)}
    if outcome == "failed":
        assert got == {landing["slots"][0], None}
    else:
        assert got == set(landing["slots"]) | {None}
    assert new._kv_staging_slots.free  # the source slot goes back either way


def test_a_request_from_before_a_decode_restart_keeps_the_new_partition(
    monkeypatch,
):
    # The write listener adopts a partition when its request arrives. A
    # request queued before the decode restarted still names the old epoch;
    # its transfer must not bring that epoch back, or the next request from
    # the restarted decode would find the new epoch's in-flight slot free.
    monkeypatch.setattr(mc.torch.cuda, "stream", lambda _s: nullcontext())
    monkeypatch.setattr(mc, "LANDING_MIN_SLOTS", 1)
    new = _producer(mc, _source_regions(1, 8), staging_rows=16)
    new._send_on_socket = lambda *_a, **_k: None
    pool = torch.zeros((2, 16 * TOKEN_BYTES), dtype=torch.uint8)
    offer = {"base": pool.data_ptr(), "slot_bytes": 16 * TOKEN_BYTES, "slots": [0, 1]}
    restarted = {**offer, "epoch": 2}
    credits = new._landing_credits
    credits.sync("consumer:1", restarted)
    in_flight = credits.acquire("consumer:1", 2, 0)
    request = _request(1, 4, 0, [torch.zeros(8, PAGE_BYTES, dtype=torch.uint8)])
    request["mla_landing"] = {**offer, "epoch": 1}
    assert mc.MooncakeConnector._execute_block_transfer(
        new, request, "consumer:1", [0, 1, 2, 3], [3], "req", object()
    )
    # No credit under the old epoch: the rows went straight to the pages.
    assert [label for label, _ in new._nic.labels] == ["staged-kv"]
    assert "_landed_slots" not in request
    credits.sync("consumer:1", restarted)  # the restarted decode's next request
    assert credits.acquire("consumer:1", 2, 0) == 1 - in_flight
    assert credits.acquire("consumer:1", 2, 0) is None


# ---------------------------------------------------------------------------
# connector wiring
# ---------------------------------------------------------------------------


def test_write_done_reports_landed_slots_only_when_offered():
    conn = object.__new__(mc.MooncakeConnector)
    conn.pp_rank = 2
    conn.tp_rank = 0
    conn._kv_staging = torch.empty(0, dtype=torch.uint8)
    sent = []
    conn._send_on_socket = lambda path, parts, repeat=1: sent.append(parts)
    base = {"notify_host": "h", "notify_port": 1, "request_id": "r"}
    conn._notify_transfer_result(dict(base), success=True)
    conn._notify_transfer_result(
        {**base, "mla_landing": {}, "_landed_slots": [4, 4, 5]}, success=True
    )
    conn._notify_transfer_result({**base, "mla_landing": {}}, success=True)
    # A None offer is no offer, as for the write listener and the transfer.
    conn._notify_transfer_result({**base, "mla_landing": None}, success=True)
    # A stage without an MLA staging pool cannot land, offer or not.
    conn._kv_staging = None
    conn._notify_transfer_result({**base, "mla_landing": {}}, success=True)
    landed = [msgpack.loads(p[1])["landed_slots"] for p in sent]
    assert landed == [None, [4, 4, 5], [], None, None]


def test_landing_requests_complete_through_the_receiver():
    dest = _Dest()
    conn = object.__new__(mc.MooncakeConnector)
    conn._landing = dest.recv
    conn._completion_lock = threading.Lock()
    conn._fence_lock = threading.Lock()
    conn._blocks_pending_fence = []
    conn._pending_recv = {"r"}
    conn._pending_recv_blocks = {"r": [1]}
    conn._pending_recv_slots = {}
    # A landing request is not in the write-done tables: the receiver has it.
    conn._pending_recv_expected = {}
    conn._pending_handoffs = {}
    conn._pending_recv_stages = {}
    conn._pending_recv_failed = set()
    conn._pending_recv_started_writes = set()
    conn._pending_recv_nonce = {}
    conn._pending_recv_acks = {}
    conn._release_targets = {}
    conn.done_recving = set()
    conn.failed_recving = set()
    dest.recv._finish = conn._complete_recv
    s0 = dest.recv.advertise("stage0", 1)["slots"]
    dest.recv.begin("r", 5, [1], {0: "stage0"})
    rows = torch.zeros((4, TOKEN_BYTES), dtype=torch.uint8)
    dest.recv.on_ready(_ready("r", s0[0], 0, _land(dest, s0[0], 0, 0, rows)))
    conn._record_write_done("r", 0, 0, 5, success=True, landed_slots=[s0[0]])
    assert conn.done_recving == set()  # scatter still queued
    dest.pump()
    assert conn.done_recving == {"r"}
    assert conn._pending_recv == set()
    assert conn._pending_recv_stages == {}


def test_a_socket_whose_send_raised_is_not_reused():
    # A failed READY used to leave the cached socket in place, so the failure
    # write-done that follows it was sent on the same broken socket.
    conn = object.__new__(mc.MooncakeConnector)
    conn._notify_sockets_lock = threading.Lock()
    conn._notify_sockets = {}
    sockets = []

    class _Socket:
        def __init__(self):
            self.sent, self.closed = [], False

        def setsockopt(self, *_args):
            pass

        def connect(self, _addr):
            pass

        def send_multipart(self, parts):
            if self is sockets[0]:
                raise RuntimeError("socket gone")
            self.sent.append(parts)

        def close(self):
            self.closed = True

    class _Context:
        def socket(self, _kind):
            sockets.append(_Socket())
            return sockets[-1]

    conn.zmq_context = _Context()
    with pytest.raises(RuntimeError):
        conn._send_on_socket("tcp://decode:1", [b"ready"])
    conn._send_on_socket("tcp://decode:1", [b"write-done"], repeat=2)
    assert sockets[0].closed
    assert sockets[1].sent == [[b"write-done"], [b"write-done"]]


def _listen(monkeypatch, mc, listener, messages):
    """Run a connector's listener loop over ``(type, payload)`` messages."""

    class _Stop(Exception):
        pass

    class _Socket:
        def poll(self, timeout):
            if not messages:
                raise _Stop
            return mc.zmq.POLLIN

        def getsockopt(self, _option):
            return b"tcp://0.0.0.0:1"

        def recv_multipart(self):
            if not messages:
                raise _Stop
            return [b"peer", *messages.pop(0)]

    conn = listener.__self__
    conn._completed_prefills_lock = threading.Lock()
    conn._pending_chunked_requests = []
    conn._chunked_admissions = {}
    conn._chunked_local_ids = {}
    conn._listener_bound = threading.Event()
    conn._listener_error = None
    if listener.__name__ == "_write_listener":
        # A producer's: each poll also sweeps its unpulled sources.
        conn.is_producer = True
        conn.pp_size = 1
        conn._unpulled = mc._UnpulledSends()
    monkeypatch.setattr(mc, "zmq_socket_ctx", lambda *_a, **_k: nullcontext(_Socket()))
    with pytest.raises(_Stop):
        listener()


def _consumer(mc, dest):
    conn = object.__new__(mc.MooncakeConnector)
    conn._landing = dest.recv
    conn._completion_lock = threading.Lock()
    conn._pending_handoffs = {}
    return conn


def test_an_unreadable_ready_does_not_stop_the_listener(monkeypatch):
    # The READY behind unreadable ones is still received. One with no good
    # copy counts as lost: write-done fails the request and returns its slot.
    dest = _Dest()
    s0 = dest.recv.advertise("stage0", 1)["slots"]
    dest.recv.begin("r", 5, [1], {0: "stage0"})
    rows = torch.zeros((4, TOKEN_BYTES), dtype=torch.uint8)
    ready = _ready("r", s0[0], 0, _land(dest, s0[0], 0, 0, rows))
    no_request_id = dict(ready)
    del no_request_id["request_id"]
    lost = _ready("r", s0[1], 1, [[0, 0, 4, 0]])
    payloads = [
        b"\xc1",  # not msgpack
        msgpack.dumps([ready]),  # not a dict
        msgpack.dumps(no_request_id),
        msgpack.dumps({**ready, "slot": "x"}),
        msgpack.dumps(ready),
        msgpack.dumps({**lost, "seq": "x"}),  # its only copy
    ]
    _listen(
        monkeypatch,
        mc,
        _consumer(mc, dest)._notification_listener,
        [(MSG_LANDING_READY, payload) for payload in payloads],
    )
    assert dest.recv._requests["r"].pending == 1  # the good READY was queued
    dest.pump()
    assert dest.credits() == [("stage0", [s0[0]])]
    dest.recv.stage_done("r", 0, 5, True, [s0[0], s0[1]])
    assert dest.finished == [("r", True)]
    assert dest.credits() == [("stage0", [s0[1]])]


def test_an_unreadable_write_done_does_not_stop_the_listener(monkeypatch):
    # Every later receive on the rank needs the listener.
    dest = _Dest()
    dest.recv.advertise("stage0", 1)
    dest.recv.begin("r", 5, [1], {0: "stage0"})
    done = {"request_id": "r", "pp_rank": 0, "write_nonce": 5, "landed_slots": []}
    no_request_id = dict(done)
    del no_request_id["request_id"]
    payloads = [
        b"\xc1",  # not msgpack
        msgpack.dumps([done]),  # not a dict
        msgpack.dumps(no_request_id),
        msgpack.dumps(done),
    ]
    _listen(
        monkeypatch,
        mc,
        _consumer(mc, dest)._notification_listener,
        [(mc.MSG_WRITE_DONE, payload) for payload in payloads],
    )
    assert dest.finished == [("r", False)]


def test_the_write_listener_acknowledges_a_request_that_asks(monkeypatch):
    # The ack starts the consumer's receive deadline for this rank, so it goes
    # out only after this rank's own transfer deadline was stamped.
    conn = object.__new__(mc.MooncakeConnector)
    conn._side_channel_port = 1
    conn.pp_rank, conn.tp_rank = 2, 1
    sent, submitted = [], []

    def send(path, parts, repeat=1):
        assert submitted == [] or "_deadline" in submitted[-1]
        sent.append((path, parts))

    class _Executor:
        def submit(self, _fn, request_data):
            submitted.append(request_data)

    conn._send_on_socket = send
    conn._send_executor = _Executor()
    request = {
        "request_id": "r",
        "write_nonce": 7,
        "notify_host": "decode",
        "notify_port": 9,
        "consumer_host": "d",
        "consumer_rpc_port": 1,
    }
    _listen(
        monkeypatch,
        mc,
        conn._write_listener,
        [
            (mc.MSG_WRITE_REQUEST, msgpack.dumps(request)),  # an older consumer
            (mc.MSG_WRITE_REQUEST, msgpack.dumps({**request, "write_ack": True})),
        ],
    )
    assert len(submitted) == 2 and all("_deadline" in r for r in submitted)
    [(path, (kind, payload))] = sent
    assert path == "tcp://decode:9" and kind == mc.MSG_WRITE_ACK
    assert msgpack.loads(payload) == {
        "request_id": "r",
        "write_nonce": 7,
        "pp_rank": 2,
        "tp_rank": 1,
        "write_window_s": mc._write_window_s(),
    }


def test_the_notification_listener_starts_a_landing_stage_window(monkeypatch):
    dest = _Dest()
    dest.recv.advertise("stage0", 1)
    dest.recv.begin("r", 5, [1], {0: "stage0"})
    ack = {"request_id": "r", "write_nonce": 5, "pp_rank": 0, "write_window_s": 60}
    _listen(
        monkeypatch,
        mc,
        _consumer(mc, dest)._notification_listener,
        [(mc.MSG_WRITE_ACK, b"\xc1"), (mc.MSG_WRITE_ACK, msgpack.dumps(ack))],
    )
    window_end = dest.recv._requests["r"].stages[0].window_end
    assert window_end is not None and window_end > time.monotonic() + 50


def test_unreadable_landing_fields_do_not_stop_the_write_listener(monkeypatch):
    # Write requests arrive on the same thread as the credits.
    conn = object.__new__(mc.MooncakeConnector)
    conn._side_channel_port = 1
    conn._landing_credits = LandingCredits()
    conn._landing_credits.sync("d0", {"epoch": 1, "slots": [0]})
    assert conn._landing_credits.acquire("d0", 1, 0) == 0
    submitted = []

    class _Executor:
        def submit(self, _fn, request_data):
            submitted.append(request_data)

    conn._send_executor = _Executor()
    request = {
        "request_id": "r",
        "consumer_host": "d",
        "consumer_rpc_port": 1,
        "mla_landing": [1],  # not a partition
    }
    credit = {"consumer": "d0", "epoch": 1, "slots": [0]}
    before = time.monotonic()
    _listen(
        monkeypatch,
        mc,
        conn._write_listener,
        [
            (mc.MSG_WRITE_REQUEST, msgpack.dumps(request)),
            (MSG_LANDING_CREDIT, b"\xc1"),  # not msgpack
            (MSG_LANDING_CREDIT, msgpack.dumps({**credit, "slots": [[0]]})),
            (MSG_LANDING_CREDIT, msgpack.dumps(credit)),
        ],
    )
    # The transfer still reaches a send worker, which reports its outcome
    # before its transfer deadline.
    [sent] = submitted
    assert sent.pop("_deadline") > time.monotonic()
    assert before <= sent.pop("_received_at") <= time.monotonic()
    assert sent == request
    assert conn._landing_credits.acquire("d0", 1, 0) == 0


def test_a_chunked_write_request_adopts_its_landing_partition_on_arrival(
    monkeypatch,
):
    # A chunked PAGE transfer waits for P's admission before a send worker
    # takes it, and no worker adopts a partition: the listener does, as the
    # request arrives, as for any other request.
    conn = object.__new__(mc.MooncakeConnector)
    conn._side_channel_port = 1
    conn._landing_credits = LandingCredits()
    conn._dispatch_ready_chunked_requests = lambda: None
    request = {
        "request_id": "r",
        "consumer_host": "d",
        "consumer_rpc_port": 1,
        "chunked_transfer": True,
        "mla_landing": {"epoch": 7, "base": 0, "slot_bytes": 64, "slots": [3]},
    }
    _listen(
        monkeypatch,
        mc,
        conn._write_listener,
        [(mc.MSG_WRITE_REQUEST, msgpack.dumps(request))],
    )
    [(queued, _)] = conn._pending_chunked_requests
    assert queued == request
    assert conn._landing_credits.acquire("d:1", 7, 0) == 3


# ---------------------------------------------------------------------------
# KV budget reserve
# ---------------------------------------------------------------------------


def test_landing_is_built_only_where_it_was_reserved(monkeypatch):
    # The reserve and the allocation share mla_landing_configured: a decode
    # with kv_role kv_both used to allocate the pool with nothing reserved.
    monkeypatch.delenv("ATOM_PD_MLA_LANDING", raising=False)
    conn = object.__new__(mc.MooncakeConnector)
    conn._block_region_roles = [MLA_KV_ROLE]
    conn._has_slot_regions = False
    both = {"kv_connector": "mooncake", "kv_role": "kv_both"}
    conn._landing_spec = landing_spec(_config(both))  # as __init__ sets it
    assert conn._build_landing() is None  # nothing reserved
    assert not mla_landing_configured(_config(both))
    consumer = _config({"kv_connector": "mooncake", "kv_role": "kv_consumer"})
    assert mla_landing_configured(consumer)
    assert mla_landing_table_segments(consumer) * 24 + (256 << 20) == (LANDING_RESERVE)


def test_mooncake_answers_the_runner_kv_budget_reserve(monkeypatch):
    """The runner asks the factory; Mooncake answers with its two MLA pools
    (the factory reaches the worker class this module imports)."""
    from atom.kv_transfer.disaggregation import KVConnectorFactory

    def reserve(transfer, **overrides):
        return KVConnectorFactory.kv_budget_reserve_bytes(
            _config(transfer, **overrides)
        )

    producer = {
        "kv_connector": "mooncake",
        "kv_role": "kv_producer",
        "num_worker_threads": 16,
    }
    consumer = {"kv_connector": "mooncake", "kv_role": "kv_consumer"}
    offload = {"kv_connector": "lmcache_mp", "kv_role": "offload"}
    monkeypatch.delenv("ATOM_PD_MLA_STAGING", raising=False)
    monkeypatch.delenv("ATOM_PD_MLA_LANDING", raising=False)
    # A prefill without DCP stages: one 8 MiB slot per send worker.
    assert reserve(producer, dcp=1) == 128 << 20
    # A DCP decode rank lands into its whole pool; the offload sub adds nothing.
    assert reserve(consumer) == LANDING_RESERVE
    assert reserve({"kv_connector": "multi", "connectors": [consumer, offload]}) == (
        LANDING_RESERVE
    )
    monkeypatch.setenv("ATOM_PD_MLA_LANDING", "0")
    assert reserve(consumer) == 0
