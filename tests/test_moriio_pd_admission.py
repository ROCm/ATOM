# SPDX-License-Identifier: MIT
"""MoRIIO admission follows the worker's receive ownership on CPU stand-ins."""

from collections import defaultdict
from types import SimpleNamespace
from unittest import mock

import msgpack
import pytest
import test_moriio_unasked_sends as unasked
from test_moriio_unasked_sends import (
    Clock,
    at,
    remote_params,
)

from atom.kv_transfer.disaggregation.pd_admission import (
    PdAdmissionController,
    ReceivePlan,
)

moriio = unasked.moriio
write_path = unasked.write_path


@pytest.fixture
def scheduler(moriio, monkeypatch):
    monkeypatch.setattr(moriio, "get_open_port", lambda: 30000)
    monkeypatch.setattr(moriio, "get_ip", lambda: "127.0.0.1")

    def make(*, mode="write", protocol="fabric", producer=False, incremental=True):
        monkeypatch.setattr(moriio.envs, "ATOM_MORIIO_INCREMENTAL_PUSH", incremental)
        config = SimpleNamespace(
            kv_transfer_config={
                "kv_connector": "moriio",
                "kv_role": "kv_producer" if producer else "kv_consumer",
                "protocol": protocol,
                "moriio_mode": mode,
                "handshake_port": 7301,
            },
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            parallel_config=SimpleNamespace(data_parallel_size=1, data_parallel_rank=0),
            kv_cache_block_size=4,
            decode_context_parallel_size=1,
            state_transfer_slots=0,
            speculative_config=None,
        )
        return moriio.MoRIIOConnectorScheduler(config)

    return make


def sequence(*, cached=8, state=False, stages=1):
    return SimpleNamespace(
        id=17,
        block_table=[0, 1, 2, 3],
        state_slot=3 if state else -1,
        num_cached_tokens=cached,
        has_per_req_cache=state,
        kv_transfer_params=remote_params(
            91,
            pp_size=stages,
            remote_block_ids=[4, 5, 6, 7],
            remote_slot_index=2 if state else -1,
        ),
        output_tokens=[],
    )


def allocate(conn, seq):
    """Commit credit before giving the connector its allocated destination."""
    offset = conn.pd_receive_block_offset(seq, 4, seq.num_cached_tokens // 4)
    policy = PdAdmissionController(None, 1024, conn, SimpleNamespace())
    policy.commit(seq, ReceivePlan(offset, 4))
    conn.update_state_after_alloc(seq)
    return policy


def worker(write_path, *, mode="write", fabric=True):
    conn = write_path.make(producer=False)
    conn.tp_size, conn.tp_rank = 1, 0
    conn.transfer_mode = mode
    conn.protocol = "fabric" if fabric else "rdma"
    conn.use_fabric = fabric
    return conn


@pytest.mark.parametrize(
    "mode,protocol", [("read", "rdma"), ("write", "rdma"), ("write", "fabric")]
)
@pytest.mark.parametrize("producer", [False, True])
def test_capability_follows_consumer_role(scheduler, mode, protocol, producer):
    conn = scheduler(mode=mode, protocol=protocol, producer=producer)
    assert conn.supports_pd_admission is not producer
    assert conn.cancels_undispatched_loads is not producer
    if producer:
        assert conn.pd_receive_block_offset(sequence(), 4, 2) is None
        assert not conn.cancel_undispatched_load(sequence())


@pytest.mark.parametrize(
    "mode,incremental,offset",
    [("write", True, 2), ("write", False, 0), ("read", True, 0), ("read", False, 0)],
)
def test_allocation_and_metadata_agree_on_destination(
    scheduler, mode, incremental, offset
):
    conn = scheduler(mode=mode, protocol="rdma", incremental=incremental)
    seq = sequence()
    assert conn.pd_receive_block_offset(seq, 4, 2) == offset
    policy = allocate(conn, seq)
    meta = conn.build_connector_meta().reqs_to_recv[seq.id]
    assert meta.num_computed_blocks == offset
    assert policy.pending[str(seq.id)].blocks == frozenset(seq.block_table[offset:])
    assert policy.pending_bytes == (4 - offset) * 1024


@pytest.mark.parametrize("mode", ["read", "write"])
@pytest.mark.parametrize("stages", [1, 2])
def test_cancel_before_metadata_releases_only_the_producer_source(
    scheduler, moriio, write_path, mode, stages
):
    conn = scheduler(mode=mode, protocol="rdma")
    seq = sequence(state=True, stages=stages)
    policy = allocate(conn, seq)
    policy.cancel(seq)
    # A request id alone never permits cancelling a different sequence.
    assert not conn.cancel_undispatched_load(SimpleNamespace(id=seq.id))
    assert conn.cancel_undispatched_load(seq)
    assert not conn.cancel_undispatched_load(seq)
    # The scheduler's cleanup removes the mapping before idle dispatch.
    conn.request_finished(seq)
    policy.release(seq)
    assert policy.pending_bytes == 0
    assert conn.has_pending_work()
    meta = conn.build_connector_meta()
    assert not meta.reqs_to_recv
    assert not meta.request_id_to_transfer_id
    release = meta.reqs_to_release[seq.id]
    assert release.local_block_ids == []
    assert release.transfer_id == 91
    assert release.remote_host == "10.0.0.1"
    assert release.remote_handshake_port == 7301
    assert not conn.has_pending_work()

    rank = worker(write_path, mode=mode, fabric=False)
    rank.start_load_kv(meta)
    if stages == 1:
        assert rank.notified == [(91, "10.0.0.1", 7301)]
    else:
        [(frames, host, port)] = rank.sent
        assert frames[0] == moriio.MoRIIOConstants.RELEASE
        assert msgpack.loads(frames[1])["transfer_id"] == 91
        assert (host, port) == ("10.0.0.1", 7301)
    out = rank.get_finished()
    assert not out.finished_recving and not out.failed_recving
    assert not rank._awaiting_write and not rank._awaiting_handshake


@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.parametrize("success", [False, True])
def test_fabric_waits_for_every_stage_and_preserves_the_state_slot(
    scheduler, moriio, write_path, monkeypatch, cancel, success
):
    monkeypatch.setattr(moriio.envs, "ATOM_PD_FAILED_WRITE_HOLD_S", 5)
    conn = scheduler()
    conn._state_moves_as_slots = True
    seq = sequence(state=True, stages=2)
    policy = allocate(conn, seq)
    meta = conn.build_connector_meta()
    assert not conn.cancel_undispatched_load(seq)
    if cancel:
        policy.cancel(seq)
    rank = worker(write_path)
    rank._slot_table = ((0, 32, "draft"),)
    clock = Clock()
    with at(moriio, clock):
        rank.start_load_kv(meta)
        requests = [msgpack.loads(frames[1]) for frames, _, _ in rank.sent]
        assert len(requests) == 2
        for request in requests:
            assert request["dst_block_ids"] == [2, 3]
            assert request["src_block_ids"] == [6, 7]
            assert request["src_slot_index"] == 2
            assert request["dst_slot_index"] == 3
        assert policy.pending_bytes == 2048
        rank._record_write_report(seq.id, True, stage=0)
        rank._record_write_report(seq.id, True, stage=0)  # duplicate stage
        clock.now += 10000
        for _ in range(2):
            out = rank.get_finished()
            assert not out.finished_recving and not out.failed_recving
            assert seq.id in rank._awaiting_write
            assert policy.pending_bytes == 2048
            assert seq.state_slot == 3
        rank._record_write_report(seq.id, success, stage=1)
        out = rank.get_finished()
        if not success:
            assert not out.finished_recving and not out.failed_recving
            assert policy.pending_bytes == 2048
            clock.now += 5
            out = rank.get_finished()
        assert out.finished_recving == ({seq.id} if success else set())
        assert out.failed_recving == (set() if success else {seq.id})
        if success and not cancel:
            policy.received(seq.id)
            assert policy.pending_bytes == 2048
            policy.scheduled([seq])
        else:
            policy.release(seq)
        assert policy.pending_bytes == 0
        # A repeated late report cannot resurrect a completed receive.
        rank._record_write_report(seq.id, success, stage=1)
        out = rank.get_finished()
        assert not out.finished_recving and not out.failed_recving


def test_fabric_ambiguous_send_keeps_credit_and_destination(
    scheduler, moriio, write_path, monkeypatch
):
    monkeypatch.setattr(moriio.envs, "ATOM_PD_FAILED_WRITE_HOLD_S", 5)
    conn = scheduler()
    seq = sequence()
    policy = allocate(conn, seq)
    meta = conn.build_connector_meta()
    rank = worker(write_path)
    rank.moriio_wrapper.send_message = mock.Mock(side_effect=OSError("ambiguous send"))
    clock = Clock()
    with at(moriio, clock):
        rank.start_load_kv(meta)
        policy.cancel(seq)
        assert not conn.cancel_undispatched_load(seq)
        clock.now += 10000
        out = rank.get_finished()
        assert not out.finished_recving and not out.failed_recving
        assert seq.id in rank._awaiting_write
        assert policy.pending_bytes == 2048
        rank._record_write_report(seq.id, True)
        assert rank.get_finished().finished_recving == {seq.id}
        policy.release(seq)
        assert not policy.pending


def test_cancel_after_metadata_keeps_credit_while_write_is_gated(
    scheduler, moriio, write_path
):
    conn = scheduler()
    seq = sequence()
    policy = allocate(conn, seq)
    meta = conn.build_connector_meta()
    rank = worker(write_path)
    event = SimpleNamespace(record=lambda stream: None, query=lambda: False)
    with at(moriio, Clock()), mock.patch("torch.cuda.Event", lambda: event):
        rank.start_load_kv(meta)
        policy.cancel(seq)
        assert not conn.cancel_undispatched_load(seq)
        assert rank._gated_writes and not rank.sent
        out = rank.get_finished()
        assert not out.finished_recving and not out.failed_recving
        assert policy.pending_bytes == 2048
        event.query = lambda: True
        rank.get_finished()
        assert not rank._gated_writes and rank.sent
        rank._record_write_report(seq.id, True)
        assert rank.get_finished().finished_recving == {seq.id}
        policy.release(seq)
        assert not policy.pending


@pytest.mark.parametrize("outcome", ["ok", "failed", "post_error"])
def test_read_waits_for_all_posted_batches_before_reporting(
    scheduler, moriio, write_path, monkeypatch, outcome
):
    monkeypatch.setattr(moriio.envs, "ATOM_PD_FAILED_WRITE_HOLD_S", 5)
    conn = scheduler(mode="read", protocol="rdma")
    seq = sequence()
    policy = allocate(conn, seq)
    meta = conn.build_connector_meta()
    rank = worker(write_path, mode="read", fabric=False)
    peer = rank._engine_name_with_dp("10.0.0.1:7301", 0)
    rank._remote_agents[peer] = {"known"}
    rank._recving_transfers = defaultdict(list)
    rank._get_or_build_sessions = lambda engine: (
        [({(0, 1): "layer0"}, {}), ({(0, 1): "layer1"}, {})],
        None,
    )
    posted = []

    def read(sizes, local, remote, session):
        if posted and outcome == "post_error":
            raise RuntimeError("second batch could not be posted")
        status = write_path.FakeStatus()
        posted.append(status)
        return status

    rank.moriio_wrapper.read_remote_data = read
    clock = Clock()
    with at(moriio, clock):
        rank.start_load_kv(meta)
        assert len(posted) == (1 if outcome == "post_error" else 2)
        assert policy.pending_bytes == 4096
        assert not conn.cancel_undispatched_load(seq)
        policy.cancel(seq)
        assert not rank.get_finished().finished_recving
        if outcome != "post_error":
            posted[1].state = "ok" if outcome == "ok" else "failed"
            out = rank.get_finished()
            assert not out.finished_recving and not out.failed_recving
        posted[0].state = "ok"
        out = rank.get_finished()
        if outcome != "ok":
            assert not out.finished_recving and not out.failed_recving
            assert policy.pending_bytes == 4096
            clock.now += 5
            out = rank.get_finished()
        assert out.finished_recving == ({seq.id} if outcome == "ok" else set())
        assert out.failed_recving == (set() if outcome == "ok" else {seq.id})
        assert rank.notified == [(91, "10.0.0.1", "7301")]
        policy.release(seq)
        assert not policy.pending


def test_cancel_after_metadata_awaits_read_handshake_failure(
    scheduler, moriio, write_path
):
    conn = scheduler(mode="read", protocol="rdma")
    seq = sequence()
    policy = allocate(conn, seq)
    meta = conn.build_connector_meta()
    rank = worker(write_path, mode="read", fabric=False)
    rank._initiate_background_handshake = mock.Mock()
    clock = Clock()
    with at(moriio, clock):
        rank.start_load_kv(meta)
        policy.cancel(seq)
        assert not conn.cancel_undispatched_load(seq)
        assert seq.id in rank._awaiting_handshake
        assert policy.pending_bytes == 4096
        clock.now += rank._handshake_timeout_s
        out = rank.get_finished()
        assert out.failed_recving == {seq.id}
        assert rank.notified == [(91, "10.0.0.1", 7301)]
        policy.release(seq)
        assert not policy.pending
