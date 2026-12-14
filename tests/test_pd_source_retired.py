# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A retired P/D producer (`source_retired`, `pd_source_retired`): D stops
pulling the requests whose write request has not gone out and prefills them
itself, from the Store where it can; P frees their sources. On CPU."""

import queue
from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter
from test_pd_store_local_load import (
    CHUNK,
    _consumer,
    _decode,
    _Lookup,
    _remote_receive,
)


@pytest.fixture(scope="module", autouse=True)
def _aiter_stand_ins():
    with stubbed_aiter("aiter.ops", "aiter.ops.communication"):
        yield


@pytest.fixture(autouse=True)
def _no_store_resume_wait(monkeypatch):
    # Loaded as found (`lookup_pending`'s wait is tested on its own).
    monkeypatch.setenv("ATOM_PD_STORE_RESUME_WAIT_S", "0")


def _from(seq, port):
    seq.kv_transfer_params["remote_handshake_port"] = port
    seq.kv_transfer_params["remote_port"] = port
    return seq


def _retire_one_of_three(sched):
    """``pulling`` was allocated (its write request is out), ``waiting`` waits
    for its allocation; both pull from 127.0.0.1:30000, ``other`` from :31000."""
    from atom.model_engine.sequence import SequenceStatus

    pulling = _remote_receive()
    sched.add(pulling)
    sched.schedule()
    assert pulling.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    waiting, other = _remote_receive(), _from(_remote_receive(), 31000)
    sched.add(waiting)
    sched.add(other)
    assert sched.pd_source_retired("127.0.0.1", 30000) == {"resumed": 1, "pulling": 1}
    return pulling, waiting, other


def test_an_unsent_receive_of_a_retired_source_resumes_from_the_store(monkeypatch):
    from atom.kv_transfer.disaggregation.types import KVConnectorOutput
    from atom.model_engine.sequence import SequenceStatus

    sched, conn = _decode(monkeypatch)
    conn._store_resume_lookup = lookup = _Lookup(held=3)
    pulling, seq, other = _retire_one_of_three(sched)
    params = seq.kv_transfer_params
    assert not params["do_remote_prefill"] and "store_owners" not in params
    assert params["store_resume"] == {"namespace": "ns", "world": 2, "chunk_tokens": 8}
    assert other.kv_transfer_params["do_remote_prefill"]

    batch, _ = sched.schedule()
    meta = batch.connector_meta_output
    # P's source is released by every worker rank.
    assert meta.sources_to_release == [
        {
            "transfer_id": f"t-{seq.id}",
            "host": "127.0.0.1",
            "handshake_port": 30000,
            "dp_rank": 0,
            "dp_size": 1,
            "tp_size": 1,
            "pp_size": 2,
        }
    ]
    assert meta.has_work()
    # The leading chunks the Store holds (at most up to the last prompt token)
    # load; the other source's receive goes on as before.
    assert lookup.asked == [("ns", 2, 16 * 4, 3)]
    recv = meta.reqs_to_recv[seq.id]
    assert recv.store_resume and recv.store_plan["local"] == [[0, 1, 2]] * 2
    assert not meta.reqs_to_recv[other.id].store_resume
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert conn.resumes_prefill_after_load(seq)
    assert not conn.has_pending_source_releases()

    sched._update_from_kv_xfer_finished(KVConnectorOutput(finished_recving={seq.id}))
    batch, seqs = sched.schedule()
    assert seq.id in seqs and seq.status == SequenceStatus.RUNNING
    assert seq.num_cached_tokens == 3 * CHUNK
    assert batch.num_scheduled_tokens[list(seqs).index(seq.id)] == 32 - 3 * CHUNK
    # The request that was already pulling still is.
    assert pulling.status == SequenceStatus.WAITING_FOR_REMOTE_KVS


def test_without_a_store_a_retired_receive_recomputes(monkeypatch):
    from atom.model_engine.sequence import SequenceStatus

    sched, _ = _decode(monkeypatch, store=False)
    _, seq, _ = _retire_one_of_three(sched)
    assert "store_resume" not in seq.kv_transfer_params
    batch, seqs = sched.schedule()
    assert len(batch.connector_meta_output.sources_to_release) == 1
    assert seq.id not in batch.connector_meta_output.reqs_to_recv
    assert seq.id in seqs and seq.status == SequenceStatus.RUNNING
    assert seq.num_cached_tokens == 0
    assert batch.num_scheduled_tokens[list(seqs).index(seq.id)] == 32


def test_chunked_and_media_receives_keep_pulling(monkeypatch):
    _, conn = _decode(monkeypatch, store=False)
    chunked, media = _remote_receive(), _remote_receive()
    chunked.kv_transfer_params["chunked_transfer"] = True
    media.kv_transfer_params["cache_seed"] = 7
    result = conn.source_retired("127.0.0.1", 30000, [chunked, media])
    assert result == {"resumed": [], "pulling": [str(chunked.id), str(media.id)]}
    assert not conn.has_pending_source_releases()
    assert chunked.kv_transfer_params["do_remote_prefill"]


def test_release_targets_cover_every_producer_rank():
    from atom.kv_transfer.disaggregation.mooncake.mooncake_connector import (
        _source_release_targets,
    )

    # TP4 D over a TP1 P: every D rank releases to P rank 0, which counts 4.
    assert [_source_release_targets(r, 4, 1) for r in range(4)] == [[(0, 4)]] * 4
    assert _source_release_targets(3, 4, 2) == [(1, 2)]
    # A wider P: each of its ranks hears from one D rank.
    assert _source_release_targets(1, 2, 4) == [(1, 1), (3, 1)]


def test_each_worker_rank_releases_the_source_to_ps_stage_0(monkeypatch):
    mc, conn = _consumer(monkeypatch)
    conn.tp_rank, conn.tp_size = 2, 4
    release = {
        "transfer_id": "t-1",
        "host": "10.0.0.9",
        "handshake_port": 30000,
        "dp_rank": 0,
        "dp_size": 1,
        "tp_size": 1,
        "pp_size": 4,
    }
    conn.start_load_kv(
        SimpleNamespace(
            request_id_to_transfer_id={},
            reqs_to_recv={},
            sources_to_release=[release],
        )
    )
    ((addr, parts), _), *rest = [
        (call.args, call.kwargs) for call in conn._send_on_socket.call_args_list
    ]
    assert not rest
    assert addr == "tcp://10.0.0.9:30000"  # stage 0 of P rank 0
    assert parts[0] == mc.MSG_RELEASE
    assert mc.msgpack.loads(parts[1]) == {"transfer_id": "t-1", "consumer_tp_size": 4}


def test_a_released_unpulled_source_is_given_up_once(monkeypatch):
    from test_mha_landing import mc

    monkeypatch.setenv("ATOM_PD_UNPULLED_SOURCE_S", "600")
    c = object.__new__(mc.MooncakeConnector)
    c.is_producer, c.is_consumer = True, False
    c._init_transfer_state()
    c.pp_rank = 0
    c._track_unpulled(["a"])
    c._record_release("a", 2)
    assert c.done_sending == set()
    c._record_release("a", 2)
    assert c.done_sending == {"a"}
    c.done_sending.clear()
    # A late write request is refused, and the clock that would report the
    # source sent a second time has stopped.
    assert c._claim_unpulled("a") is False
    monkeypatch.setattr(mc.time, "monotonic", lambda: 10**9)
    c._expire_unpulled_sources()
    assert c.done_sending == set()


def test_a_refused_write_request_is_reported_refused(monkeypatch):
    from atom.kv_transfer.disaggregation.types import ConnectorCompletion

    mc, conn = _consumer(monkeypatch)
    conn._pending_recv.add("r")
    conn._pending_recv_expected["r"] = 1
    conn._pending_recv_nonce["r"] = 5
    conn._note_refused_recv("r")
    conn._note_refused_recv("stale")  # not pending: ignored
    conn._record_write_done("r", 0, 0, 5, success=False, started_writes=False)
    out = conn.get_finished()
    assert out.failed_recving == {"r"}
    assert ConnectorCompletion("pd_recv_refused", "r", True) in (
        out.connector_completions
    )
    assert not conn._refused_recv_marks and not conn._refused_recving

    # P marks the refusal in its write-done.
    sent = []
    monkeypatch.setattr(
        conn, "_send_on_socket", lambda addr, parts, repeat=1: sent.append(parts)
    )
    conn._send_write_done("h", 1, "r", 0, success=False, started_writes=False)
    conn._send_write_done(
        "h", 1, "r", 0, success=False, started_writes=False, refused=True
    )
    first, second = (mc.msgpack.loads(parts[1]) for parts in sent)
    assert "refused" not in first and second["refused"] is True


@pytest.mark.parametrize("store", [True, False])
def test_a_refused_receive_prefills_here_instead_of_aborting(monkeypatch, store):
    from atom.kv_transfer.disaggregation.types import (
        ConnectorCompletion,
        KVConnectorOutput,
    )
    from atom.model_engine.sequence import SequenceStatus

    sched, conn = _decode(monkeypatch, store=store)
    conn._store_resume_lookup = _Lookup(held=2)
    seq = _remote_receive()
    sched.add(seq)
    sched.schedule()
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS and seq.block_table
    free = sched.block_manager.kv.num_free
    sched._update_from_kv_xfer_finished(
        KVConnectorOutput(
            failed_recving={seq.id},
            connector_completions={
                ConnectorCompletion("pd_recv_refused", seq.id, True)
            },
        )
    )
    assert seq.status == SequenceStatus.WAITING and seq in sched.waiting
    assert not seq.block_table
    assert sched.block_manager.kv.num_free > free
    assert sched._num_parked_remote_kv == 0
    batch, seqs = sched.schedule()
    if store:
        recv = batch.connector_meta_output.reqs_to_recv[seq.id]
        assert recv.store_resume and recv.store_plan["local"] == [[0, 1]] * 2
    else:
        assert seq.id in seqs and seq.status == SequenceStatus.RUNNING
        assert seq.num_cached_tokens == 0


def test_an_unrefused_failed_receive_still_aborts(monkeypatch):
    from atom.kv_transfer.disaggregation.types import KVConnectorOutput
    from atom.model_engine.sequence import SequenceStatus

    sched, _ = _decode(monkeypatch)
    seq = _remote_receive()
    sched.add(seq)
    sched.schedule()
    sched._update_from_kv_xfer_finished(KVConnectorOutput(failed_recving={seq.id}))
    assert seq.status == SequenceStatus.FINISHED and seq not in sched.waiting
    assert seq.leave_reason == "aborted"


def test_the_utility_command_runs_on_the_scheduler():
    from atom.model_engine.engine_utility import (
        PD_SOURCE_RETIRED_CMD,
        EngineUtilityHandler,
    )

    asked = []
    scheduler = SimpleNamespace(
        pd_source_retired=lambda host, port, still_served=(): asked.append(
            (host, port, list(still_served))
        )
        or {"resumed": 2, "pulling": 1}
    )
    out = queue.Queue()
    handler = EngineUtilityHandler(None, out, scheduler=scheduler)
    assert PD_SOURCE_RETIRED_CMD == "pd_source_retired"
    assert handler._UTILITY_HANDLERS[PD_SOURCE_RETIRED_CMD] == (
        "_handle_pd_source_retired"
    )
    reply = handler._handle_pd_source_retired(
        {"host": "10.0.0.9", "handshake_port": 30000}
    )
    assert reply == {
        "cmd": "pd_source_retired",
        "result": {"resumed": 2, "pulling": 1},
    }
    assert asked == [("10.0.0.9", 30000, [])]
    assert out.get_nowait() == ("UTILITY_RESPONSE", reply)
    bad = handler._handle_pd_source_retired({"host": "10.0.0.9"})
    assert "error" in bad and asked == [("10.0.0.9", 30000, [])]


# -- P's key layout from P's own handoff (`store_layout`), no router owners ----


def test_ps_handoff_layout_alone_makes_a_retired_receive_a_store_resume(monkeypatch):
    sched, conn = _decode(monkeypatch)
    conn._store_resume_lookup = _Lookup(held=3)
    seq = _remote_receive()
    params = seq.kv_transfer_params
    del params["store_owners"]
    params["store_layout"] = {"namespace": "ns", "world": 2, "chunk_tokens": CHUNK}
    sched.add(seq)
    assert sched.pd_source_retired("127.0.0.1", 30000) == {"resumed": 1, "pulling": 0}
    assert params["store_resume"] == {"namespace": "ns", "world": 2, "chunk_tokens": 8}
    batch, _ = sched.schedule()
    recv = batch.connector_meta_output.reqs_to_recv[seq.id]
    assert recv.store_resume and recv.store_plan["local"] == [[0, 1, 2]] * 2


def test_ps_handoff_layout_is_kept_for_a_resume_after_the_receive(monkeypatch):
    sched, _ = _decode(monkeypatch)
    seq = _remote_receive()
    params = seq.kv_transfer_params
    del params["store_owners"]
    params["store_layout"] = {"namespace": "ns", "world": 2, "chunk_tokens": CHUNK}
    sched.add(seq)
    batch, _ = sched.schedule()
    assert params["store_resume"]["namespace"] == "ns"
    # No owner table: nothing loads before P sends.
    assert batch.connector_meta_output.reqs_to_recv[seq.id].store_plan is None


def test_a_producer_beside_a_store_names_its_layout_in_the_handoff(monkeypatch):
    from atom.kv_transfer.disaggregation.multi import multi_connector as multi

    layout = {"namespace": "p-ns", "world": 4, "chunk_tokens": 256}
    report = {**layout, "backend": "mooncake_store", "masters": ["m:1"]}
    monkeypatch.setattr(
        "atom.kv_transfer.offload.report.offload_report", lambda config: report
    )
    producer = SimpleNamespace(is_producer=True, store_layout=None)
    consumer = SimpleNamespace(is_producer=False, store_layout=None)
    other = SimpleNamespace(is_producer=False)
    monkeypatch.setattr(
        multi,
        "_build_subconnectors",
        lambda config, role: [producer, consumer, other],
    )
    for c in (producer, consumer, other):
        c.is_offload = c is other
        c.cancels_undispatched_loads = False
    multi.MultiConnectorScheduler(SimpleNamespace())
    assert producer.store_layout == layout and consumer.store_layout is None

    def broken(config):
        raise RuntimeError("no gfx")

    monkeypatch.setattr("atom.kv_transfer.offload.report.offload_report", broken)
    producer.store_layout = None
    multi.MultiConnectorScheduler(SimpleNamespace())
    assert producer.store_layout is None


def test_the_producer_handoff_carries_the_layout(monkeypatch):
    from conftest import MockConfig

    from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc
    from atom.model_engine.sequence import Sequence

    monkeypatch.setattr(mc, "get_ip", lambda: "127.0.0.1")
    monkeypatch.setattr(mc, "get_open_port", lambda: 6400)
    config = MockConfig(
        kv_cache_block_size=4,
        num_kvcache_blocks=16,
        tensor_parallel_size=1,
        parallel_config=SimpleNamespace(data_parallel_size=1, data_parallel_rank=0),
        kv_transfer_config={"kv_connector": "mooncake", "kv_role": "kv_producer"},
    )
    conn = mc.MooncakeConnectorScheduler(config)
    seq = Sequence(list(range(8)), 4)
    seq.kv_transfer_params = {"do_remote_decode": True}
    seq.append_token(5)
    seq.prefill_completed = True
    conn.request_finished(seq)
    assert "store_layout" not in seq.kv_transfer_params_output
    conn.store_layout = {"namespace": "p-ns", "world": 4, "chunk_tokens": 256}
    conn.request_finished(seq)
    assert seq.kv_transfer_params_output["store_layout"] == conn.store_layout
