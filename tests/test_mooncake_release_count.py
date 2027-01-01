# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A Mooncake prefill's source is freed once each of its (stage-0) TP ranks reported
it: with the releases the rank waits for at PP, with its last write or the release it
gets instead without PP. The real connectors, on the AITER stand-ins."""

import threading
import time

import pytest
from aiter_stub import stubbed_aiter

with stubbed_aiter():
    from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc

P_PORT = 6301


def worker(*, producer, tp, pp=(0, 1)):
    """A rank as `__init__` leaves it, less its engine, GPU and threads. What it
    sends is on ``sent``."""
    conn = object.__new__(mc.MooncakeConnector)
    conn.is_producer = producer
    conn._init_transfer_state()
    (conn.tp_rank, conn.tp_size), (conn.pp_rank, conn.pp_size) = tp, pp
    conn.dp_rank = conn.dcp_rank = conn._num_local_layers = 0
    conn.dp_size = conn.dcp_size = conn.dcp_interleave_size = 1
    conn.local_ip, conn.rpc_port, conn.ib_device = "10.0.0.2", 42000, None
    conn.base_handshake_port, conn._notification_port = P_PORT, 42001
    conn._record_write_fence = lambda: None
    conn.sent = []
    conn._enqueue_write_requests = lambda requests, _: conn.sent.extend(requests)
    conn._send_on_socket = lambda addr, parts, repeat=1: conn.sent.append((addr, parts))
    # A write itself; its engine and its peer are not here.
    conn.transfer_engine = object()
    conn._execute_block_transfer = lambda *args, **kwargs: True
    conn._notify_transfer_result = lambda request, *, success: None
    return conn


def save(conn):
    """The save of transfer 7 reaches this prefill rank."""
    conn._kv_cache_ready_events[7] = object()
    if conn.pp_size > 1:
        conn._await_release({7: 7})
    else:
        conn.cache_saved_prefills({7: {"block_ids": [0], "slot_index": -1}})


@pytest.mark.parametrize(
    "pp, p_tp, d_tp", [(2, 2, 2), (2, 2, 1), (2, 1, 2), (1, 2, 1), (1, 2, 3)]
)
def test_a_source_is_freed_once_the_last_decode_rank_has_its_kv(pp, p_tp, d_tp):
    head = {}  # the ranks that report the source, by the port each listens on
    for rank in range(p_tp):
        head[P_PORT + rank] = worker(producer=True, tp=(rank, p_tp), pp=(0, pp))
        save(head[P_PORT + rank])
    meta = mc.ConnectorMetadata()
    answer = {
        "transfer_id": 7,
        "tp_size": p_tp,
        "remote_pp_size": pp,
        "remote_host": "10.0.0.1",
        "remote_handshake_port": P_PORT,
        "remote_block_ids": [0],
    }
    meta.add_new_req_to_recv(1, [0], answer)

    for rank in range(d_tp):
        assert not all(conn.done_sending for conn in head.values())
        decode = worker(producer=False, tp=(rank, d_tp))
        decode.start_load_kv(meta)
        nonce = decode._pending_recv_nonce[1]
        for stage in range(pp):
            assert all(parts[0] != mc.MSG_RELEASE for _, parts in decode.sent)
            decode._record_write_done(1, stage, rank % p_tp, nonce)
        assert not decode._release_targets
        for addr, (kind, payload) in decode.sent:
            conn = head.get(int(addr.rpartition(":")[2]))
            message = mc.msgpack.loads(payload)
            if kind == mc.MSG_RELEASE:
                conn._on_release(7, message["consumer_tp_size"])
            elif conn is not None:  # a later stage's write frees nothing
                conn._execute_transfer(message)
    assert all(conn.done_sending for conn in head.values())


@pytest.mark.parametrize("pp", [2, 1])
def test_releases_ahead_of_their_save_wait_for_it(pp, monkeypatch):
    """A rank that no decode rank asks for KV has no write that waits for its save."""
    monkeypatch.setattr(mc, "PREFILL_LOOKUP_TIMEOUT", 2)
    conn = worker(producer=True, tp=(1, 2), pp=(0, pp))
    start = time.monotonic()
    for transfer_id in ["of a prefill before", *[7] * pp]:  # two of 7 at PP
        conn._on_release(transfer_id, pp)
    save(conn)
    while not conn.done_sending and time.monotonic() < start + 1:
        time.sleep(0.01)
    assert conn.done_sending == {7}
    conn._on_release("never saved", 1, deadline=start)  # waited long enough
    assert time.monotonic() - start < mc.PREFILL_LOOKUP_TIMEOUT / 2


def test_a_release_of_a_retired_source_reports_nothing_and_does_not_wait():
    """An abort retires it at once, as no write of it runs on an unserved rank."""
    conn = worker(producer=True, tp=(1, 2))
    save(conn)
    conn._abort_unpulled_sends([7])
    conn.done_sending.clear()
    conn._on_release(7, 1)
    assert not conn.done_sending and not conn._release_waits._threads


class AbortsOnRelease:
    """A lock that lets the abort of source 7 in as soon as its first holder is done."""

    def __init__(self, conn):
        self.conn, self.lock, self.armed = conn, threading.Lock(), True

    def __enter__(self):
        self.lock.acquire()

    def __exit__(self, *exc):
        self.lock.release()
        if self.armed:
            self.armed = False
            self.conn._abort_unpulled_sends([7])


def test_an_abort_during_a_release_does_not_report_the_source_again():
    conn, reports = worker(producer=True, tp=(1, 2)), []
    conn._mark_done_sending = reports.append
    save(conn)
    conn._completed_prefills_lock = AbortsOnRelease(conn)
    conn._release_unserved(7)
    assert not conn._completed_prefills_lock.armed and reports == [7]
    assert not conn._kv_cache_ready_events
