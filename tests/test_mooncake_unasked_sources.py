# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A Mooncake prefill's source that no decode takes (non-chunked handoff).

The source of a finished prefill, its blocks and its state slot, is held until
a decode has it. A decode that ends the request before allocating its receive
releases it; one that cannot (it crashed, or was never reached) or whose
transfer failed leaves it to the prefill, which withdraws it after a while:
every rank of every stage refuses later write requests, finishes the ones it is
serving, and reports the source safe, and only then is it freed.

The real schedulers and connectors, on the AITER stand-ins.
"""

from __future__ import annotations

import sys
import threading
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import msgpack
import pytest
from aiter_stub import stubbed_aiter
from conftest import MockConfig

from atom.kv_transfer.disaggregation.aggregator import KVOutputAggregator
from atom.kv_transfer.disaggregation.mooncake import send_process
from atom.kv_transfer.disaggregation.pp_kv_aggregator import PPKVAggregator
from atom.kv_transfer.disaggregation.types import (
    ConnectorCompletion,
    KVConnectorOutput,
)
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence
from atom.sampling_params import SamplingParams

with stubbed_aiter():
    from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc
    from atom.model_engine.engine_core import EngineCore

TIMEOUT_S = 30.0
P_HOST, P_PORT = "10.0.0.1", 6301


@pytest.fixture
def clock(monkeypatch):
    """The connector module's clock, moved by hand (`clock.now`)."""
    monkeypatch.setenv("ATOM_PD_SOURCE_TIMEOUT_S", str(TIMEOUT_S))
    now = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(mc, "time", SimpleNamespace(monotonic=lambda: now.now))
    return now


def engine_scheduler(role, **overrides):
    """A real scheduler with its real Mooncake half."""
    fields = {
        "tensor_parallel_size": 1,
        "parallel_config": SimpleNamespace(data_parallel_size=1, data_parallel_rank=0),
        "num_kvcache_blocks": 100,
    }
    config = MockConfig(**{**fields, **overrides})
    # Built by hand below: the factory would import the connector anew.
    sched = Scheduler(config)
    config.kv_transfer_config = {"kv_role": role, "handshake_port": P_PORT}
    with mock.patch.object(mc, "get_ip", lambda: P_HOST):
        sched.kv_connector = mc.MooncakeConnectorScheduler(config)
    return sched


# One state slot, so a held source blocks admission.
ONE_STATE_SLOT = {"pool_entries": {"state": 1}, "pool_entries_per_req": {"state": 1}}


@pytest.fixture
def prefill(clock):
    return engine_scheduler("kv_producer", **ONE_STATE_SLOT)


def rank(*, producer, pp=(0, 1), tp=(0, 1), cls=mc.MooncakeConnector):
    """A worker as `__init__` leaves it, less its engine and threads. What it
    sends is on ``sent``, and the write requests it transfers for on ``served``."""
    conn = object.__new__(cls)
    conn.is_producer = producer
    conn._init_transfer_state()
    conn.pp_rank, conn.pp_size = pp
    conn.tp_rank, conn.tp_size = tp
    conn.dp_rank = 0
    conn._side_channel_port = P_PORT + mc._port_offset(0, *tp, *pp, 1)
    conn._landing = None
    conn._index_staging_pool_size = 0
    conn._write_request_error = None
    conn.sent, conn.served = [], []
    conn._send_on_socket = lambda addr, parts, repeat=1: conn.sent.append((addr, parts))
    conn._execute_transfer = conn.served.append
    return conn


def decode_rank(tp=(0, 1)):
    """A decode rank with what its write requests name."""
    conn = rank(producer=False, tp=tp)
    conn.dcp_rank, conn.dcp_size, conn.dcp_interleave_size = 0, 1, 1
    conn.local_ip, conn.rpc_port, conn.ib_device = "10.0.0.2", 42000, None
    conn._notification_port = 42001
    conn._num_local_layers = 0
    conn._enqueue_write_requests = lambda requests, fence: None
    conn._record_write_fence = lambda: None
    return conn


def write_request(seq):
    return {
        "request_id": "d1",
        "transfer_id": seq.kv_transfer_params_output["transfer_id"],
        "notify_host": "10.0.0.2",
        "notify_port": 42001,
        "write_nonce": 3,
    }


class _Stop(Exception):
    """Ends `ask`'s run of the write listener."""


def hear(conn, parts):
    """A decode's message reaches ``conn``'s write listener, which handles it."""
    frames = [[b"d", *parts]]

    class Socket:
        def poll(self, timeout):
            return True

        def recv_multipart(self):
            if not frames:
                raise _Stop
            return frames.pop()

    @contextmanager
    def socket(*args, **kwargs):
        yield Socket()

    conn._send_executor = SimpleNamespace(submit=lambda fn, *args: fn(*args))
    with mock.patch.object(mc, "zmq_socket_ctx", socket), pytest.raises(_Stop):
        conn._write_listener()


def ask(conn, seq):
    """A decode asks ``conn`` for the KV the prefill answered ``seq`` with."""
    hear(conn, [mc.MSG_WRITE_REQUEST, msgpack.dumps(write_request(seq))])


def refusal_of(conn) -> bool:
    """Whether ``conn`` told the decode that it wrote nothing and will not."""
    ((_, parts),) = conn.sent
    report = msgpack.loads(parts[1])
    return (report["success"], report["started_writes"]) == (False, False)


def deliver(sent, ranks):
    """What a decode rank sent reaches the prefill rank listening there."""
    for addr, parts in sent:
        port = int(addr.removeprefix(f"tcp://{P_HOST}:"))
        (conn,) = (r for r in ranks if r._side_channel_port == port)
        hear(conn, parts)


def tell(meta, ranks):
    """The engine's dispatch: metadata without work is dropped."""
    if meta.has_work():
        for conn in ranks:
            conn.start_load_kv(meta)


def prefilled(sched, *ranks, req_id=None):
    """Run one request through its prefill and hand it off."""
    seq = Sequence(
        [1, 2, 3, 4],
        4,
        sampling_params=SamplingParams(max_tokens=1),
        has_per_req_cache=True,
        kv_transfer_params={"do_remote_decode": True},
        id=req_id,
    )
    sched.add(seq)
    batch, _ = sched.schedule()
    tell(batch.connector_meta_output, ranks)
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
    assert seq.block_table and seq.id in sched.deferred_free_blocks
    return seq


def admits_another(sched) -> bool:
    seq = Sequence([5, 6, 7, 8], 4, has_per_req_cache=True)
    return sched.block_manager.can_allocate(seq, record=False) >= 0


def received(seq, prompt=range(8), **params):
    """The decode's request, with the prefill's answer as the router relays it."""
    relayed = dict(seq.kv_transfer_params_output)
    relayed["remote_dp_rank"] = relayed.pop("dp_rank")
    return Sequence(list(prompt), 4, kv_transfer_params={**relayed, **params})


def decode_messages(seq, dropped) -> list:
    """What a TP1 decode sends the prefill's stage 0 about ``seq`` at the end:
    of a request it dropped, or of a receive."""
    decode, d_rank = engine_scheduler("kv_consumer"), decode_rank()
    d_seq = received(seq)
    decode.add(d_seq)
    if dropped:
        assert decode.abort_request(d_seq.id)
    batch, _ = decode.schedule()
    d_rank.start_load_kv(batch.connector_meta_output)
    if not dropped:
        for stage in range(2):
            nonce = d_rank._pending_recv_nonce[d_seq.id]
            d_rank._record_write_done(d_seq.id, stage, 0, nonce)
    return d_rank.sent


def poll(sched, *ranks):
    """One idle tick of the prefill: its metadata reaches every rank, and what
    all of them completed reaches the scheduler."""
    tell(sched.kv_connector.build_connector_meta(), ranks)
    stages = {}
    for conn in ranks:
        stages.setdefault(conn.pp_rank, []).append(conn.get_finished())
    quorum = PPKVAggregator(len(stages))
    done = KVConnectorOutput()
    for stage, outs in stages.items():
        out = KVOutputAggregator(len(outs)).aggregate(outs)
        done.finished_sending |= out.finished_sending
        out.finished_sending = set()
        merged = quorum.ingest(stage, out)
        done.connector_completions |= merged.connector_completions
    sched._update_from_kv_xfer_finished(done)


# -- The decode releases it --------------------------------------------------


@pytest.mark.parametrize("pp_size", [1, 2])
@pytest.mark.parametrize("how", ["aborted", "unschedulable"])
def test_a_receive_ended_before_allocation_releases_its_source(clock, how, pp_size):
    prefill = engine_scheduler(
        "kv_producer", pipeline_parallel_size=pp_size, **ONE_STATE_SLOT
    )
    ranks = [rank(producer=True, pp=(i, pp_size)) for i in range(pp_size)]
    p_seq = prefilled(prefill, *ranks)
    assert not admits_another(prefill)

    decode = engine_scheduler("kv_consumer")
    d_seq = received(p_seq, prompt=range(80 if how == "unschedulable" else 8))
    decode.add(d_seq)
    if how == "aborted":
        assert decode.abort_request(d_seq.id)
    batch, _ = decode.schedule()
    assert decode.take_rejected() == [d_seq]
    meta = batch.connector_meta_output
    assert meta.has_work()

    d_rank = rank(producer=False)
    d_rank.start_load_kv(meta)
    assert not d_rank.failed_recving  # the scheduler has finished the request
    assert not decode.kv_connector.has_pending_work()

    # It can beat the metadata that tells the prefill's worker of the handoff.
    deliver(d_rank.sent, ranks)
    assert ranks[0].done_sending == {p_seq.id}
    poll(prefill, *ranks)
    assert not p_seq.block_table and admits_another(prefill)
    assert not ranks[0]._completed_prefills


@pytest.mark.parametrize("dropped", [False, True])
@pytest.mark.parametrize("pp_size", [1, 2])
@pytest.mark.parametrize("p_tp, d_tp", [(1, 4), (2, 2), (2, 3), (2, 4), (2, 1), (3, 2)])
def test_every_prefill_rank_gets_its_source_back(clock, p_tp, d_tp, pp_size, dropped):
    """However the TP sizes pair up, each prefill rank hears from every decode
    rank it serves, or from one if it serves none, and waits for no more: after
    a receive, and for a request the decode dropped."""
    prefill = engine_scheduler(
        "kv_producer",
        tensor_parallel_size=p_tp,
        pipeline_parallel_size=pp_size,
        **ONE_STATE_SLOT,
    )
    ranks = [
        rank(producer=True, pp=(stage, pp_size), tp=(r, p_tp))
        for stage in range(pp_size)
        for r in range(p_tp)
    ]
    p_seq = prefilled(prefill, *ranks)
    poll(prefill, *ranks)
    decode = engine_scheduler("kv_consumer", tensor_parallel_size=d_tp)
    d_seq = received(p_seq)
    decode.add(d_seq)
    if dropped:
        assert decode.abort_request(d_seq.id)
    batch, _ = decode.schedule()
    for r in range(d_tp):
        # Not before the last decode rank has all of it.
        assert not all(conn.done_sending for conn in ranks[:p_tp])
        d_rank = decode_rank(tp=(r, d_tp))
        d_rank.start_load_kv(batch.connector_meta_output)
        if not dropped:
            nonce = d_rank._pending_recv_nonce[d_seq.id]
            for stage in range(pp_size):
                assert not d_rank.sent
                d_rank._record_write_done(d_seq.id, stage, r % p_tp, nonce)
            assert d_rank.done_recving == {d_seq.id}
        deliver(d_rank.sent, ranks)
    if pp_size == 1 and not dropped:
        # Without PP a rank is done with its own last write.
        for conn in ranks[:d_tp]:
            assert not conn.done_sending
            conn._mark_done_sending(p_seq.id)
    poll(prefill, *ranks)
    assert not p_seq.block_table and admits_another(prefill)


def test_an_allocated_receive_is_not_released(clock, prefill):
    decode = engine_scheduler("kv_consumer")
    d_seq = received(prefilled(prefill))
    decode.add(d_seq)
    batch, _ = decode.schedule()
    assert set(batch.connector_meta_output.reqs_to_recv) == {d_seq.id}
    decode.kv_connector.request_finished(d_seq)
    assert not decode.kv_connector.has_pending_work()


def test_a_dropped_chunked_receive_sends_no_release(clock, prefill):
    """Its producer has its own way to give the source back."""
    decode = engine_scheduler("kv_consumer")
    d_seq = received(prefilled(prefill), chunked_transfer=True)
    decode.add(d_seq)
    assert decode.abort_request(d_seq.id)
    assert not decode.kv_connector.has_pending_work()
    assert not decode.kv_connector.build_connector_meta().has_work()


def test_a_release_that_fails_does_not_stop_the_next(clock, prefill, caplog):
    decode = engine_scheduler("kv_consumer")
    d_rank, p_rank = rank(producer=False), rank(producer=True)
    p_seq = prefilled(prefill, p_rank)
    bad, good = received(p_seq, remote_handshake_port=None), received(p_seq)
    for d_seq in (bad, good):
        decode.add(d_seq)
        assert decode.abort_request(d_seq.id)
    d_rank.start_load_kv(decode.kv_connector.build_connector_meta())
    assert f"req {bad.id}: could not release its source" in caplog.text
    deliver(d_rank.sent, [p_rank])
    assert p_rank.done_sending == {p_seq.id}


@pytest.mark.parametrize("message", ["dropped", "received", "write request"])
@pytest.mark.parametrize("before_handoff", [True, False])
def test_nothing_from_before_a_restart_touches_another_request(
    clock, monkeypatch, message, before_handoff
):
    """Request ids start over with the prefill, so what a decode still sends for
    a request of the prefill before it carries the id of another request now."""
    monkeypatch.setattr(mc, "new_start_id", iter([5, 6, 7, 8]).__next__)
    pp2 = {"pipeline_parallel_size": 2, **ONE_STATE_SLOT}

    def started():
        ranks = [rank(producer=True, pp=(stage, 2)) for stage in range(2)]
        return engine_scheduler("kv_producer", **pp2), ranks

    prefill, ranks = started()
    old = prefilled(prefill, *ranks)
    stale = decode_messages(old, dropped=message == "dropped")
    prefill, ranks = started()

    def hear_stale():
        if message == "write request":
            for conn in ranks:
                ask(conn, old)
                assert not conn.served and refusal_of(conn)
        else:
            deliver(stale, ranks)
        assert not any(conn.done_sending for conn in ranks)

    if before_handoff:  # it waited in the socket for the prefill to be back
        hear_stale()
    seq = prefilled(prefill, *ranks, req_id=old.id)
    poll(prefill, *ranks)
    if not before_handoff:
        hear_stale()
        poll(prefill, *ranks)
    assert seq.block_table and not admits_another(prefill)
    # And its own decode still gets it, and gives it back.
    ask(ranks[1], seq)
    assert ranks[1].served
    deliver(decode_messages(seq, dropped=False), ranks)
    poll(prefill, *ranks)
    assert not seq.block_table and admits_another(prefill)


def test_only_the_newest_releases_are_remembered(clock, prefill, monkeypatch):
    monkeypatch.setattr(mc, "KV_CACHE_READY_EXPIRED_MAX", 1)
    conn = rank(producer=True)
    seqs = []
    for _ in range(2):
        seqs.append(prefilled(prefill))
        conn._record_release(seqs[-1].id, 1)
        poll(prefill, conn)
        assert not seqs[-1].block_table
    assert list(conn._released_transfers) == [seqs[1].id]
    held = prefilled(prefill)
    for seq in seqs:  # a repeat, remembered or not, frees nothing
        conn._record_release(seq.id, 1)
    poll(prefill, conn)
    assert held.block_table and list(prefill.deferred_free_blocks) == [held.id]


def test_params_naming_no_producer_do_not_stop_the_decode(caplog):
    decode = engine_scheduler("kv_consumer")
    params = {"do_remote_prefill": True, "remote_dp_rank": "first"}
    d_seq = Sequence(list(range(8)), 4, kv_transfer_params=params)
    decode.add(d_seq)
    assert decode.abort_request(d_seq.id)
    assert not decode.kv_connector.has_pending_work()
    assert "name no producer" in caplog.text


def test_an_idle_decode_still_sends_its_releases(clock, prefill):
    """No step follows the abort: the idle drain builds the metadata."""
    decode = engine_scheduler("kv_consumer")
    d_seq = received(prefilled(prefill))
    decode.add(d_seq)
    assert decode.abort_request(d_seq.id)
    core = object.__new__(EngineCore)
    core.kv_transfer_enabled = True
    core.scheduler = decode
    core.runner_mgr = mock.MagicMock()
    assert core.has_pending_kv_work()
    core._dispatch_idle_offload_work()
    (_, meta), _ = core.runner_mgr.call_func.call_args
    assert set(meta.reqs_to_release) == {d_seq.id}
    assert not core.has_pending_kv_work()


# -- The prefill withdraws it ------------------------------------------------


@pytest.mark.parametrize("pp_size", [1, 2])
def test_a_source_no_decode_takes_is_withdrawn(clock, caplog, pp_size):
    prefill = engine_scheduler(
        "kv_producer", pipeline_parallel_size=pp_size, **ONE_STATE_SLOT
    )
    ranks = [rank(producer=True, pp=(i, pp_size)) for i in range(pp_size)]
    seq = prefilled(prefill, *ranks)
    poll(prefill, *ranks)
    clock.now += TIMEOUT_S - 1
    poll(prefill, *ranks)
    assert seq.block_table and not admits_another(prefill)
    clock.now += 1
    poll(prefill, *ranks)
    assert not seq.block_table and seq.id not in prefill.deferred_free_blocks
    assert admits_another(prefill)
    assert "ATOM_PD_SOURCE_TIMEOUT_S" in caplog.text
    # No rank keeps its addresses, and each refuses a late write request.
    for conn in ranks:
        assert not conn._completed_prefills
        ask(conn, seq)
        assert not conn.served and refusal_of(conn)


def test_it_is_freed_only_once_no_stage_is_writing_it(clock):
    """A stage serving a write request in time keeps the whole source."""
    prefill = engine_scheduler(
        "kv_producer", pipeline_parallel_size=2, **ONE_STATE_SLOT
    )
    ranks = [rank(producer=True, pp=(i, 2)) for i in range(2)]
    seq = prefilled(prefill, *ranks)
    poll(prefill, *ranks)
    writing, finish = threading.Event(), threading.Event()

    def transfer(request):
        writing.set()
        assert finish.wait(10)

    ranks[1]._execute_transfer = transfer
    sender = threading.Thread(
        target=ranks[1]._serve_write_request, args=(write_request(seq),)
    )
    sender.start()
    assert writing.wait(10)
    aggregator = PPKVAggregator(2)

    def tick():
        meta = prefill.kv_connector.build_connector_meta()
        for conn in ranks:
            conn.start_load_kv(meta)
        for stage, conn in enumerate(ranks):
            prefill._update_from_kv_xfer_finished(
                aggregator.ingest(stage, conn.get_finished())
            )

    clock.now += TIMEOUT_S
    tick()
    assert seq.block_table and not admits_another(prefill)
    finish.set()
    sender.join(10)
    tick()
    assert not seq.block_table and admits_another(prefill)


def test_a_source_whose_transfer_failed_is_withdrawn_too(clock, prefill):
    """Without PP nothing else releases it: the decode aborts the request."""
    conn = rank(producer=True)
    seq = prefilled(prefill, conn)
    poll(prefill, conn)
    ask(conn, seq)  # ends without a done mark
    assert conn.served and not conn._send_readers
    poll(prefill, conn)
    assert seq.block_table
    clock.now += TIMEOUT_S
    poll(prefill, conn)
    assert not seq.block_table and admits_another(prefill)


def test_a_source_taken_in_time_is_not_withdrawn(clock, prefill, caplog):
    conn = rank(producer=True)
    seq = prefilled(prefill, conn)
    poll(prefill, conn)
    conn.done_sending.add(seq.id)
    poll(prefill, conn)
    assert not seq.block_table and not prefill.kv_connector._source_expiry
    clock.now += 1e6
    assert not prefill.kv_connector.build_connector_meta().withdrawn_sends
    assert "Withdrawing" not in caplog.text


def test_zero_keeps_a_source_until_it_is_taken(clock, monkeypatch):
    monkeypatch.setenv("ATOM_PD_SOURCE_TIMEOUT_S", "0")
    prefill = engine_scheduler("kv_producer", **ONE_STATE_SLOT)
    conn = rank(producer=True)
    seq = prefilled(prefill)
    clock.now += 1e6
    poll(prefill, conn)
    assert seq.id in prefill.deferred_free_blocks


@pytest.mark.parametrize("value", ["-1", "inf", "never"])
def test_a_bad_timeout_fails_the_prefills_start_only(monkeypatch, value):
    monkeypatch.setenv("ATOM_PD_SOURCE_TIMEOUT_S", value)
    with pytest.raises(ValueError, match="ATOM_PD_SOURCE_TIMEOUT_S"):
        engine_scheduler("kv_producer")
    engine_scheduler("kv_consumer")


def test_a_send_process_withdraws_for_its_stage(monkeypatch):
    """`ATOM_PD_SEND_PROCESS`: the send process serves the write requests, so it
    is told, and its report comes back through the stage."""
    import atom.kv_transfer.disaggregation.mooncake as package

    monkeypatch.setitem(sys.modules, mc.__name__, mc)
    monkeypatch.setattr(package, "mooncake_connector", mc, raising=False)
    child = rank(producer=True, cls=send_process._connector_class())
    child._ready = send_process.ReadyTable(4)
    reports = []
    child._done = reports.append
    # Past its cache, which would keep this file's copy of the connector.
    stage = rank(producer=True, cls=send_process.stage_class.__wrapped__())
    link = object.__new__(send_process.StageLink)
    link._queue = mock.MagicMock()
    link.poll_done = lambda: {reports.pop() for _ in list(reports)}
    stage._send_process = link

    meta = mc.MooncakeConnectorMetadata()
    meta.withdrawn_sends = {9}
    stage.start_load_kv(meta)
    assert not stage.get_finished().connector_completions
    (message,), _ = link._queue.put.call_args
    messages = iter([message, (send_process.STOP, None)])
    send_process._follow_stage(child, SimpleNamespace(recv=lambda: next(messages)))
    out = stage.get_finished()
    assert out.connector_completions == {ConnectorCompletion("pd_source_safe", 9, True)}
    assert not out.finished_sending
