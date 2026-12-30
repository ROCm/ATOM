# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""How many decode ranks each TP rank of a Mooncake prefill waits for.

A pipeline-parallel prefill holds a finished request's blocks until the decode has
the KV from every stage. Each decode rank then releases to the stage-0 TP rank that
serves it, and to any that would hear from no decode rank, and the source is freed
once every stage-0 rank has the releases it waits for. Without PP a rank reports its
source sent with its last write, and one that no decode rank asks for KV with the
release it gets instead.

The real schedulers and connectors, on the AITER stand-ins.
"""

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import pytest
from aiter_stub import stubbed_aiter
from conftest import MockConfig

from atom.kv_transfer.disaggregation.aggregator import KVOutputAggregator
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence
from atom.sampling_params import SamplingParams

with stubbed_aiter():
    from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc

P_HOST, P_PORT, PP = "10.0.0.1", 6301, 2
PROMPT = [1, 2, 3, 4]


def engine_scheduler(role, tp, pp=1):
    config = MockConfig(
        tensor_parallel_size=tp,
        pipeline_parallel_size=pp,
        parallel_config=SimpleNamespace(data_parallel_size=1, data_parallel_rank=0),
        num_kvcache_blocks=100,
    )
    # Built by hand below: the factory would import the connector anew.
    sched = Scheduler(config)
    config.kv_transfer_config = {"kv_role": role, "handshake_port": P_PORT}
    with mock.patch.object(mc, "get_ip", lambda: P_HOST):
        sched.kv_connector = mc.MooncakeConnectorScheduler(config)
    return sched


def worker(*, producer, tp, pp=(0, 1)):
    """A rank as `__init__` leaves it, less its engine, GPU and threads. What it
    sends is on ``sent``."""
    conn = object.__new__(mc.MooncakeConnector)
    conn.is_producer = producer
    conn._init_transfer_state()
    (conn.tp_rank, conn.tp_size), (conn.pp_rank, conn.pp_size) = tp, pp
    conn.dp_rank = conn.dcp_rank = 0
    conn.dcp_size = conn.dcp_interleave_size = 1
    conn.local_ip, conn.rpc_port, conn.ib_device = "10.0.0.2", 42000, None
    conn.base_handshake_port, conn.dp_size = P_PORT, 1
    conn._side_channel_port = P_PORT + mc._port_offset(0, *tp, *pp, 1)
    conn._notification_port, conn._num_local_layers = 42001, 0
    conn._write_request_error = None
    conn.asked = []
    conn._enqueue_write_requests = lambda requests, fence: conn.asked.extend(requests)
    conn._record_write_fence = lambda: None
    conn.sent = []
    conn._send_on_socket = lambda addr, parts, repeat=1: conn.sent.append((addr, parts))
    return conn


def prefilled(sched):
    """Run one request through its prefill and hand it off: the request, and the
    metadata by which its ranks save it."""
    seq = Sequence(
        PROMPT,
        4,
        sampling_params=SamplingParams(max_tokens=1),
        kv_transfer_params={"do_remote_decode": True},
    )
    sched.add(seq)
    sched.schedule()
    sched.postprocess(
        list(sched.running),
        ScheduledBatchOutput(
            req_ids=[seq.id],
            token_ids=[(10,)],
            num_rejected=None,
            num_bonus=None,
            draft_token_ids=None,
        ),
    )
    meta = sched.kv_connector.build_connector_meta()
    assert seq.id in meta.reqs_to_save and seq.id in sched.deferred_free_blocks
    return seq, meta


def deliver(sent, ranks):
    """Each message reaches the prefill rank that listens where it was sent."""
    for addr, (kind, payload) in sent:
        port = int(addr.rpartition(":")[2])
        (conn,) = (r for r in ranks if r._side_channel_port == port)
        message = mc.msgpack.loads(payload)
        if kind == mc.MSG_WRITE_REQUEST:
            conn._execute_transfer(message)
        elif kind == mc.MSG_RETIRE_SOURCE:
            conn._on_retire_source(message["transfer_id"], message["answer"])
        elif kind == mc.MSG_SOURCE_RETIRED:
            conn._on_source_retired(message["transfer_id"], message["pp_rank"])
        else:
            assert kind == mc.MSG_RELEASE
            conn._on_release(message["transfer_id"], message["consumer_tp_size"])


def pp_ranks(p_tp):
    """The ranks of a prefill of two stages, stage 0 first."""
    return [
        worker(producer=True, tp=(rank, p_tp), pp=(stage, PP))
        for stage in range(PP)
        for rank in range(p_tp)
    ]


def received(p_seq, d_tp):
    """The metadata a decode's workers get for the source of ``p_seq``."""
    decode = engine_scheduler("kv_consumer", d_tp)
    params = dict(p_seq.kv_transfer_params_output)
    params["remote_dp_rank"] = params.pop("dp_rank")
    d_seq = Sequence(PROMPT, 4, kv_transfer_params=params)
    decode.add(d_seq)
    batch, _ = decode.schedule()
    return d_seq, batch.connector_meta_output


@pytest.mark.parametrize(
    "p_tp, d_tp", [(1, 2), (2, 2), (2, 3), (2, 4), (2, 1), (4, 2), (3, 2)]
)
def test_a_pp_prefill_frees_a_source_with_the_last_decode_ranks_release(p_tp, d_tp):
    prefill = engine_scheduler("kv_producer", p_tp, PP)
    ranks = pp_ranks(p_tp)
    head = ranks[:p_tp]
    p_seq, save = prefilled(prefill)
    for conn in ranks:
        conn.start_load_kv(save)

    d_seq, meta = received(p_seq, d_tp)
    aggregator = KVOutputAggregator(p_tp)
    for rank in range(d_tp):
        assert p_seq.block_table
        d_rank = worker(producer=False, tp=(rank, d_tp))
        d_rank.start_load_kv(meta)
        nonce = d_rank._pending_recv_nonce[d_seq.id]
        for stage in range(PP):
            assert not d_rank.sent
            d_rank._record_write_done(d_seq.id, stage, rank % p_tp, nonce)
        deliver(d_rank.sent, ranks)
        assert not d_rank._release_targets
        done = aggregator.aggregate([conn.get_finished() for conn in head])
        prefill._update_from_kv_xfer_finished(done)
    assert not p_seq.block_table and not prefill.deferred_free_blocks


@pytest.mark.parametrize("p_tp, d_tp", [(2, 1), (4, 2), (2, 3), (2, 4)])
def test_releases_ahead_of_their_save_count_when_it_comes(p_tp, d_tp):
    """A rank that no decode rank asks for KV has no write to wait for its save. The
    others have, but a receive can fail before."""
    prefill, ranks = engine_scheduler("kv_producer", p_tp, PP), pp_ranks(p_tp)
    p_seq, save = prefilled(prefill)
    d_seq, meta = received(p_seq, d_tp)
    releases = []
    for rank in range(d_tp):
        d_rank = worker(producer=False, tp=(rank, d_tp))
        d_rank.start_load_kv(meta)
        d_rank._fail_recv(d_seq.id)
        releases += d_rank.sent
    last, *early = releases  # the first goes to a rank that is asked for KV
    deliver(early, ranks)
    for conn in ranks:
        conn.start_load_kv(save)
    aggregator = KVOutputAggregator(p_tp)

    def poll():
        done = aggregator.aggregate([conn.get_finished() for conn in ranks[:p_tp]])
        prefill._update_from_kv_xfer_finished(done)

    poll()
    assert p_seq.block_table  # one release is still to come
    deliver([last], ranks)
    poll()
    assert not p_seq.block_table and not prefill.deferred_free_blocks
    for conn in ranks[:p_tp]:
        deliver(conn.sent, ranks)
    assert not any(conn._unpulled.held for conn in ranks)


@pytest.mark.parametrize("freed_by", ["release", "abort"])
def test_a_release_after_its_source_was_freed_is_not_kept(freed_by):
    ranks = pp_ranks(1)
    p_seq, save = prefilled(engine_scheduler("kv_producer", 1, PP))
    for conn in ranks:
        conn.start_load_kv(save)
    transfer_id = save.reqs_to_save[p_seq.id].transfer_id
    head, stage1 = ranks
    if freed_by == "release":
        head._on_release(transfer_id, 1)
    else:
        head._abort_unpulled_sends([p_seq.id])
        deliver(head.sent, ranks)
        deliver(stage1.sent, ranks)
    assert head.get_finished().finished_sending == {p_seq.id}
    head._on_release(transfer_id, 1)
    assert not head.get_finished().finished_sending
    assert not head._unpulled.early_releases


def test_a_release_whose_save_does_not_come_is_forgotten(monkeypatch):
    monkeypatch.setattr(mc, "PP_LET_GO_LIMIT", 4)
    p_seq, save = prefilled(engine_scheduler("kv_producer", 1, PP))
    head, _ = pp_ranks(1)
    for transfer_id in ("a", "b", "c", "d", "e"):
        head._on_release(transfer_id, 1)
    assert list(head._unpulled.early_releases) == ["b", "c", "d", "e"]
    # Nor does it free a source saved later than a write request waits for it.
    monkeypatch.setattr(mc, "PREFILL_LOOKUP_TIMEOUT", -1)
    head._on_release(save.reqs_to_save[p_seq.id].transfer_id, 1)
    head.start_load_kv(save)
    assert not head.get_finished().finished_sending


@pytest.mark.parametrize(
    "p_tp, d_tp", [(1, 2), (2, 2), (2, 3), (2, 4), (2, 1), (4, 2), (3, 2)]
)
def test_a_prefill_without_pp_frees_a_source_with_its_last_write(p_tp, d_tp):
    prefill = engine_scheduler("kv_producer", p_tp)
    ranks = [worker(producer=True, tp=(rank, p_tp)) for rank in range(p_tp)]
    for conn in ranks:  # the write itself; its engine and its peer are not here
        conn.transfer_engine = object()
        conn._execute_block_transfer = lambda *args, **kwargs: True
        conn._notify_transfer_result = lambda request, *, success: None
        conn._send_executor = SimpleNamespace(submit=lambda job, *args: job(*args))
    p_seq, save = prefilled(prefill)
    for conn in ranks:
        conn.start_load_kv(save)

    d_seq, meta = received(p_seq, d_tp)
    aggregator = KVOutputAggregator(p_tp)
    for rank in range(d_tp):
        assert p_seq.block_table  # this rank's KV is still to be written
        d_rank = worker(producer=False, tp=(rank, d_tp))
        d_rank.start_load_kv(meta)
        nonce = d_rank._pending_recv_nonce[d_seq.id]
        deliver(d_rank.asked, ranks)
        assert not d_rank.sent
        d_rank._record_write_done(d_seq.id, 0, rank % p_tp, nonce)
        deliver(d_rank.sent, ranks)
        assert not d_rank._release_targets
        done = aggregator.aggregate([conn.get_finished() for conn in ranks])
        prefill._update_from_kv_xfer_finished(done)
    assert not p_seq.block_table and not prefill.deferred_free_blocks


class ListenerStopped(Exception):
    """The socket of `listen` has no more messages."""


def listen(monkeypatch, conn, *messages):
    """Run the prefill rank's write listener over these messages."""
    inbox = [[b"decode", kind, mc.msgpack.dumps(body)] for kind, body in messages]

    def poll(timeout):
        if not inbox:
            raise ListenerStopped
        return True

    sock = SimpleNamespace(poll=poll, recv_multipart=lambda: inbox.pop(0))
    monkeypatch.setattr(mc, "zmq_socket_ctx", lambda *a, **k: nullcontext(sock))
    conn._publish_listener_state = lambda exc=None: None
    with pytest.raises(ListenerStopped):
        conn._write_listener()


@pytest.mark.parametrize("saved", [True, False])
def test_a_release_waits_for_its_save_off_the_listener(monkeypatch, saved):
    """The decode can be done with the other ranks before this one has its save. A
    source that is gone for good is not reported."""
    monkeypatch.setattr(mc, "PREFILL_LOOKUP_TIMEOUT", 30 if saved else 0.05)
    conn = worker(producer=True, tp=(1, 2))
    with ThreadPoolExecutor(1) as conn._send_executor:
        listen(monkeypatch, conn, (mc.MSG_RELEASE, {"transfer_id": 7}))
        assert not conn.done_sending  # and the listener is free again
        if saved:
            conn.cache_saved_prefills({7: {"block_ids": [0], "slot_index": -1}})
    assert conn.done_sending == ({7} if saved else set())
    assert not conn._completed_prefills


SAVED = {7: {"block_ids": [0], "slot_index": -1}}


@pytest.mark.parametrize("retired", ["before", "while-it-waits"])
def test_a_release_of_a_retired_source_reports_nothing_and_does_not_wait(retired):
    """No write runs on a rank that no decode rank asks for KV, so an abort retires
    its source at once. The decode releases it all the same."""
    conn, reports = worker(producer=True, tp=(1, 2)), []
    conn._mark_done_sending = reports.append

    def saved_then_aborted():
        conn.cache_saved_prefills(SAVED)
        conn._abort_unpulled_sends([7])

    with ThreadPoolExecutor(1) as conn._send_executor:
        if retired == "before":
            saved_then_aborted()
        conn._on_release(7, 1)
        if retired == "while-it-waits":
            saved_then_aborted()
        conn._send_executor.submit(int).result(timeout=10)
    assert reports == [7]


class AbortsOnRelease:
    """A lock that lets the abort of source 7 in as soon as its next holder is done."""

    def __init__(self, conn):
        self.conn, self.lock, self.armed = conn, threading.Lock(), False
        self.acquire = self.lock.acquire

    def release(self):
        self.lock.release()
        if self.armed:
            self.armed = False
            self.conn._abort_unpulled_sends([7])

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()


def test_an_abort_during_a_release_does_not_report_the_source_again():
    conn, reports = worker(producer=True, tp=(1, 2)), []
    conn._mark_done_sending = reports.append
    lock = conn._completed_prefills_lock = AbortsOnRelease(conn)
    conn._completed_prefills_cv = threading.Condition(lock)
    conn.cache_saved_prefills(SAVED)
    conn._kv_cache_ready_events[7] = object()
    lock.armed = True
    conn._release_unserved(7)
    assert not lock.armed and reports == [7]
    assert not conn._completed_prefills and not conn._kv_cache_ready_events
