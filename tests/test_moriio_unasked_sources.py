# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A MoRIIO prefill's source that no decode asks for.

The source of a finished prefill, its blocks and its state slot, is held until
a decode releases it. A decode that ends the request before allocating its
receive says so. For one that cannot (it crashed, or was never reached) the
prefill gives the source back after a while. It starts no push of it then, and a
decode starts no read past the deadline in the prefill's answer.

The real schedulers and connectors, on the AITER stand-ins.
"""

from __future__ import annotations

import threading
import unittest
from functools import partial
from types import SimpleNamespace
from unittest import mock

import msgpack
import pytest
import torch
from aiter_stub import stubbed_aiter
from conftest import MockConfig
from test_moriio_fabric import (
    MoRIIOConnector,
    MoRIIOConnectorScheduler,
    MoRIIOConstants,
    MoRIIOFabricConnector,
    build_worker,
    make_config,
    moriio_connector,
    moriio_engine,
)

from atom.kv_transfer.disaggregation.types import (
    ConnectorMetadata,
    KVConnectorOutput,
)
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence
from atom.sampling_params import SamplingParams

with stubbed_aiter():
    from atom.model_engine.engine_core import EngineCore

TIMEOUT_S, WRITE_TIMEOUT_S, HOLD_S = 30.0, 10.0, 5.0
DRAIN_S = WRITE_TIMEOUT_S + HOLD_S
P_HOST, P_PORT = "10.0.0.1", 7301
# The prefill's `server_instance_id`, and its next one after a restart.
P_ID, NEXT_ID = "5f0c", "a91e"


class Clock:
    """Stands in for the connector module's `time`."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    perf_counter = monotonic

    def time(self) -> float:
        # Unlike `monotonic`, so a test sees which one a deadline is on.
        return self.now + 5e8


@pytest.fixture
def clock(monkeypatch):
    monkeypatch.setenv("ATOM_MORIIO_ABORT_REQUEST_TIMEOUT_S", str(TIMEOUT_S))
    monkeypatch.setenv("ATOM_MORIIO_WRITE_TIMEOUT_S", str(WRITE_TIMEOUT_S))
    monkeypatch.setenv("ATOM_PD_FAILED_WRITE_HOLD_S", str(HOLD_S))
    now = Clock()
    with mock.patch.object(moriio_connector, "time", now):
        yield now


def kv_config(role, mode="write", server_id=P_ID):
    config = make_config(
        {"kv_role": role, "moriio_mode": mode, "handshake_port": P_PORT},
        tensor_parallel_size=1,
    )
    is_producer = role == "kv_producer"
    config.parallel_config.server_instance_id = server_id if is_producer else "d1d1"
    return config


def engine_scheduler(role, server_id=P_ID, **overrides):
    """A real scheduler with its real MoRIIO half."""
    sched = Scheduler(MockConfig(**overrides))
    with mock.patch.object(moriio_connector, "get_ip", lambda: P_HOST):
        config = kv_config(role, server_id=server_id)
        sched.kv_connector = MoRIIOConnectorScheduler(config)
    return sched


ONE_STATE_SLOT = {"pool_entries": {"state": 1}, "pool_entries_per_req": {"state": 1}}


@pytest.fixture
def prefill(clock):
    """A prefill with one state slot, so a held source blocks admission."""
    return engine_scheduler("kv_producer", **ONE_STATE_SLOT)


@pytest.fixture
def worker():
    """Builds an engine's worker; the frames of what it sends are on ``sent``."""
    case = unittest.TestCase()

    def build(role, cls=MoRIIOConnector, mode="write", server_id=P_ID):
        config = kv_config(role, mode, server_id)
        conn, wrapper = build_worker(case, config, cls=cls)
        conn.sent = []
        real = object.__new__(moriio_engine.MoRIIOWrapper)
        socket = SimpleNamespace(send_multipart=conn.sent.append)
        real._dealer = lambda host, port: ((0, f"{host}:{port}"), socket)
        wrapper.send_notify.side_effect = real.send_notify
        wrapper.send_message.side_effect = real.send_message
        return conn

    yield build
    case.doCleanups()


class _Stop(Exception):
    """Ends `hear`'s run of the listener."""


def hear(conn, messages) -> list:
    """``messages`` reach ``conn``'s handshake listener; what it answers."""
    socket = mock.MagicMock()
    received = [[b"peer", *frames] for frames in messages]
    socket.__enter__.return_value.recv_multipart.side_effect = [*received, _Stop]
    with (
        mock.patch.object(moriio_connector, "_zmq_ctx", return_value=socket),
        pytest.raises(_Stop),
    ):
        conn._handshake_listener(
            getattr(conn, "metadata", None), threading.Event(), P_PORT, 0, 0, {}
        )
    sends = socket.__enter__.return_value.send_multipart.call_args_list
    return [list(call.args[0][1:]) for call in sends]


def shake_hands(d_rank, p_rank):
    """``d_rank``'s handshake with a prefill that registered one layer."""
    p_rank._start_handshake_listener = partial(setattr, p_rank, "metadata")
    layer = SimpleNamespace(
        per_request_state=False, k_cache=torch.zeros(4, 8), v_cache=torch.zeros(4, 8)
    )
    p_rank.register_kv_caches({"layer": layer})
    socket = mock.MagicMock()
    socket.__enter__.return_value.recv_multipart.side_effect = hear(
        p_rank, [[MoRIIOConstants.GET_META_MSG]]
    )
    with mock.patch.object(moriio_connector, "_zmq_ctx", return_value=socket):
        peer = d_rank._engine_name_with_dp(f"{P_HOST}:{P_PORT}", 0)
        d_rank._execute_handshake(P_HOST, P_PORT, 1, peer)


def prefilled(sched, abort=False, req_id=None):
    """Run one request through its prefill and hand it off."""
    seq = Sequence(
        [1, 2, 3, 4],
        4,
        sampling_params=SamplingParams(max_tokens=1),
        has_per_req_cache=True,
        id=req_id,
    )
    sched.add(seq)
    sched.schedule()
    if abort:
        sched.abort_request(seq.id)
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
    return seq


def admits_another(sched) -> bool:
    seq = Sequence([5, 6, 7, 8], 4, has_per_req_cache=True)
    return sched.block_manager.can_allocate(seq, record=False) >= 0


def relayed(seq) -> dict:
    """The prefill's answer as the router hands it to the decode."""
    params = dict(seq.kv_transfer_params_output)
    params["remote_dp_rank"] = params.pop("dp_rank")
    params["remote_dp_size"] = 1
    return params


def poll(sched, output=None):
    """The engine's completion poll, with what the workers reported."""
    sched._update_from_kv_xfer_finished(output or KVConnectorOutput())


# -- The decode says so ------------------------------------------------------


@pytest.mark.parametrize("cls", [MoRIIOConnector, MoRIIOFabricConnector])
@pytest.mark.parametrize("how", ["aborted", "unschedulable"])
def test_a_receive_ended_before_allocation_releases_its_source(
    clock, prefill, worker, cls, how
):
    p_seq = prefilled(prefill)
    assert not admits_another(prefill)

    decode = engine_scheduler("kv_consumer", num_kvcache_blocks=100)
    prompt = list(range(80 if how == "unschedulable" else 8))
    d_seq = Sequence(prompt, 4, kv_transfer_params=relayed(p_seq))
    decode.add(d_seq)
    if how == "aborted":
        assert decode.abort_request(d_seq.id)
    batch, _ = decode.schedule()
    assert decode.take_rejected() == [d_seq]
    meta = batch.connector_meta_output
    assert meta.has_work()

    conn = worker("kv_consumer", cls)
    with mock.patch.object(conn, "_request_write") as asked:
        conn.start_load_kv(meta)
    asked.assert_not_called()
    transfer_id = p_seq.kv_transfer_params_output["transfer_id"]
    conn.moriio_wrapper.send_notify.assert_called_once_with(transfer_id, P_HOST, P_PORT)
    # The scheduler has finished the request, so no failure is reported.
    assert not conn._failed_before_read
    # Once.
    assert not decode.kv_connector.has_pending_work()
    assert not decode.kv_connector.build_connector_meta().has_work()

    poll(prefill, KVConnectorOutput(finished_sending={p_seq.id}))
    assert not p_seq.block_table and admits_another(prefill)


def test_a_receive_that_was_allocated_is_released_by_its_transfer(clock, prefill):
    decode = engine_scheduler("kv_consumer", num_kvcache_blocks=100)
    d_seq = Sequence(list(range(8)), 4, kv_transfer_params=relayed(prefilled(prefill)))
    decode.add(d_seq)
    batch, _ = decode.schedule()
    assert set(batch.connector_meta_output.reqs_to_recv) == {d_seq.id}
    decode.kv_connector.request_finished(d_seq)
    assert not decode.kv_connector.has_pending_work()


def test_params_naming_no_producer_do_not_stop_the_decode(clock, caplog):
    decode = engine_scheduler("kv_consumer", num_kvcache_blocks=100)
    params = {"do_remote_prefill": True, "remote_dp_rank": "first"}
    d_seq = Sequence(list(range(8)), 4, kv_transfer_params=params)
    decode.add(d_seq)
    assert decode.abort_request(d_seq.id)
    assert not decode.kv_connector.has_pending_work()
    assert "name no producer" in caplog.text


def test_an_idle_decode_still_sends_its_releases(clock, prefill):
    """No step follows the abort: the idle drain builds the metadata."""
    decode = engine_scheduler("kv_consumer", num_kvcache_blocks=100)
    d_seq = Sequence(list(range(8)), 4, kv_transfer_params=relayed(prefilled(prefill)))
    decode.add(d_seq)
    assert decode.abort_request(d_seq.id)
    core = object.__new__(EngineCore)
    core.kv_transfer_enabled = True
    core.scheduler = decode
    core.runner_mgr = mock.MagicMock()
    assert core.has_pending_kv_work()
    core._dispatch_idle_offload_work()
    (name, meta), _ = core.runner_mgr.call_func.call_args
    assert name == "process_kvconnector_output"
    assert set(meta.reqs_to_release) == {d_seq.id}
    assert not core.has_pending_kv_work()
    # Nothing left: the drain does not build for a decode again.
    core._dispatch_idle_offload_work()
    core.runner_mgr.call_func.assert_called_once()


# -- The decode cannot -------------------------------------------------------


def test_a_source_no_decode_asks_for_comes_back_after_the_deadline(
    clock, prefill, caplog
):
    seq = prefilled(prefill)
    clock.now += TIMEOUT_S + DRAIN_S - 1
    poll(prefill)
    assert seq.block_table and not admits_another(prefill)
    clock.now += 1
    poll(prefill)
    assert not seq.block_table and seq.id not in prefill.deferred_free_blocks
    assert admits_another(prefill)
    assert "ATOM_MORIIO_ABORT_REQUEST_TIMEOUT_S" in caplog.text
    # A late word from the decode finds nothing to free.
    nxt = prefilled(prefill)
    poll(prefill, KVConnectorOutput(finished_sending={seq.id}))
    assert nxt.block_table and nxt.id in prefill.deferred_free_blocks


def test_a_source_taken_in_time_is_released_once(clock, prefill, caplog):
    seq = prefilled(prefill)
    poll(prefill, KVConnectorOutput(finished_sending={seq.id}))
    assert not seq.block_table and not prefill.kv_connector._source_expiry
    clock.now += 1e6
    poll(prefill)
    assert "no decode took" not in caplog.text


def test_only_the_sources_past_their_own_deadline_come_back(clock):
    conn = engine_scheduler("kv_producer").kv_connector
    for seq_id in (7, 8):
        conn.request_finished(
            SimpleNamespace(
                id=seq_id,
                block_table=[seq_id],
                output_tokens=[42],
                prefill_completed=True,
                leave_reason="max_tokens",
            )
        )
        clock.now += 10
    clock.now += TIMEOUT_S + DRAIN_S - 20
    assert conn.process_pd_completions(KVConnectorOutput()).finished_sending == {"7"}


def test_an_aborted_prefill_names_no_deadline_and_keeps_no_claim(clock, prefill):
    seq = prefilled(prefill, abort=True)
    assert seq.kv_transfer_params_output is None
    assert not prefill.kv_connector._source_expiry


@pytest.mark.parametrize("value", ["-1", "inf", "never"])
def test_a_bad_timeout_fails_the_prefills_start_only(monkeypatch, value):
    monkeypatch.setenv("ATOM_MORIIO_ABORT_REQUEST_TIMEOUT_S", value)
    with pytest.raises(ValueError, match="ATOM_MORIIO_ABORT_REQUEST_TIMEOUT_S"):
        engine_scheduler("kv_producer")
    # A decode does not read it, at its start or later.
    decode = engine_scheduler("kv_consumer").kv_connector
    decode.request_finished(
        SimpleNamespace(
            id=7, block_table=[1], output_tokens=[42], kv_transfer_params=None
        )
    )


def test_zero_keeps_a_source_until_it_is_released(clock, worker, monkeypatch):
    monkeypatch.setenv("ATOM_MORIIO_ABORT_REQUEST_TIMEOUT_S", "0")
    prefill = engine_scheduler("kv_producer", **ONE_STATE_SLOT)
    p_rank = worker("kv_producer")
    seq = prefilled(prefill)
    assert "source_deadline" not in seq.kv_transfer_params_output
    clock.now += 1e6
    poll(prefill)
    assert seq.id in prefill.deferred_free_blocks

    # A decode still reads it, and still has it pushed.
    receive = ConnectorMetadata._build_req_meta("d1", [5], relayed(seq))
    reader, d_rank = worker("kv_consumer", mode="read"), worker("kv_consumer")
    with mock.patch.object(reader, "_read_blocks") as read:
        reader._issue_read_for_req("d1", receive)
    read.assert_called_once()
    d_rank._request_write("d1", receive)
    hear(p_rank, d_rank.sent)
    with mock.patch.multiple(
        p_rank, _write_target_ready=lambda _: True, _write_blocks=lambda *_: []
    ):
        assert p_rank.get_finished().finished_sending == {seq.id}


def test_a_hold_of_zero_leaves_a_last_push_time_to_finish(clock, monkeypatch):
    """Every other use of the hold allows 0, on a prefill too."""
    monkeypatch.setenv("ATOM_PD_FAILED_WRITE_HOLD_S", "0")
    prefill = engine_scheduler("kv_producer", **ONE_STATE_SLOT)
    seq = prefilled(prefill)
    clock.now += TIMEOUT_S + WRITE_TIMEOUT_S + 59
    poll(prefill)
    assert seq.block_table
    clock.now += 1
    poll(prefill)
    assert not seq.block_table


@pytest.mark.parametrize("cls", [MoRIIOConnector, MoRIIOFabricConnector])
@pytest.mark.parametrize(
    "asked, ready, starts",
    [
        # Past the deadline: until the write timeout has passed too, and then the
        # push has the hold to finish.
        (TIMEOUT_S + 5, TIMEOUT_S + WRITE_TIMEOUT_S, True),
        (TIMEOUT_S + 5, TIMEOUT_S + WRITE_TIMEOUT_S + 1, False),
        # The source is given back.
        (TIMEOUT_S + DRAIN_S, TIMEOUT_S + DRAIN_S, False),
        (1e8, 1e8, False),
    ],
)
def test_the_prefill_starts_no_push_it_could_not_finish(
    clock, prefill, worker, cls, asked, ready, starts
):
    """It has the time of its answer from the transfer id, so this holds for an
    older decode, which knows no deadline, and for one whose clock is off."""
    p_rank, d_rank = worker("kv_producer", cls), worker("kv_consumer", cls)
    seq, answered = prefilled(prefill), clock.now
    receive = ConnectorMetadata._build_req_meta("d1", [5], relayed(seq))
    clock.now = answered + asked
    poll(prefill)
    given_back = not seq.block_table
    assert given_back == (asked >= TIMEOUT_S + DRAIN_S)
    d_rank._request_write("d1", receive)
    hear(p_rank, d_rank.sent)
    # Refused by the listener: with nothing held, the engine may be idle and
    # poll its workers no more.
    assert bool(p_rank.sent) == given_back
    pushed = mock.MagicMock(return_value=[])
    p_rank._handshake_timeout_s = 1e9
    with mock.patch.multiple(
        p_rank, _write_target_ready=lambda _: None, _write_blocks=pushed
    ):
        first = p_rank.get_finished()  # not shaken hands with the decode yet
        assert not first.finished_sending & {seq.id}
        clock.now = answered + ready
        p_rank._write_target_ready = lambda _: True
        last = p_rank.get_finished()
    assert pushed.called == starts
    # Freed by its request only while it still holds the source.
    assert last.finished_sending == (set() if given_back else {seq.id})
    ((kind, report),) = p_rank.sent
    assert kind == MoRIIOConstants.WRITE_DONE
    assert msgpack.loads(report)["ok"] == starts


@pytest.mark.parametrize(
    "answered_by, running",
    [(P_ID, P_ID), ("", ""), (P_ID, NEXT_ID), (None, NEXT_ID)],
    ids=["same", "no-server-id", "restarted", "upgraded"],
)
@pytest.mark.parametrize(
    "message, cls",
    [
        ("release", MoRIIOConnector),
        ("push", MoRIIOConnector),
        ("push", MoRIIOFabricConnector),
    ],
)
def test_a_message_counts_only_for_the_prefill_that_answered(
    clock, worker, message, cls, answered_by, running
):
    """After a restart the blocks and the request id a decode kept are another
    request's, on whatever clock."""
    prefill = engine_scheduler("kv_producer", answered_by, **ONE_STATE_SLOT)
    p_rank = worker("kv_producer", cls, server_id=running)
    d_rank = worker("kv_consumer", cls)
    seq = prefilled(prefill)
    params = relayed(seq)
    if answered_by is None:  # before this check: the request id alone
        params["transfer_id"] = seq.id
    restarted = answered_by != running
    if restarted:
        prefill = engine_scheduler("kv_producer", running, **ONE_STATE_SLOT)
        seq = prefilled(prefill, req_id=seq.id)
    if message == "release":
        decode = engine_scheduler("kv_consumer", num_kvcache_blocks=100)
        d_seq = Sequence(list(range(8)), 4, kv_transfer_params=params)
        decode.add(d_seq)
        assert decode.abort_request(d_seq.id)
        d_rank.start_load_kv(decode.kv_connector.build_connector_meta())
    else:
        receive = ConnectorMetadata._build_req_meta("d1", [5], params)
        d_rank._request_write("d1", receive)
    hear(p_rank, d_rank.sent)
    assert bool(p_rank.sent) == (message == "push" and restarted)
    pushed = mock.MagicMock(return_value=[])
    with mock.patch.multiple(
        p_rank, _write_target_ready=lambda _: True, _write_blocks=pushed
    ):
        poll(prefill, p_rank.get_finished())
    assert pushed.called == (message == "push" and not restarted)
    if message == "push":
        ((_, report),) = p_rank.sent
        assert msgpack.loads(report)["ok"] != restarted
    assert bool(seq.block_table) == restarted
    assert admits_another(prefill) != restarted


def test_the_listener_and_the_worker_thread_have_a_socket_each():
    """Both report pushes to a decode, and a ZMQ socket is not thread-safe."""
    wrapper = moriio_engine.MoRIIOWrapper()
    with mock.patch.object(
        moriio_engine, "make_zmq_socket", side_effect=lambda **_: mock.MagicMock()
    ) as made:
        listener = threading.Thread(
            target=wrapper.send_message, args=([b"refused"], P_HOST, P_PORT)
        )
        listener.start()
        for frame in (b"done", b"done too"):
            wrapper.send_message([frame], P_HOST, P_PORT)
        listener.join()
    assert made.call_count == 2
    sockets = list(wrapper._sockets.values())
    assert sorted(s.send_multipart.call_count for s in sockets) == [1, 2]
    wrapper.shutdown()
    assert all(s.close.called for s in sockets) and not wrapper._sockets


def test_a_transfer_id_the_prefill_cannot_read_is_dropped(clock, prefill, worker):
    p_rank, d_rank = worker("kv_producer"), worker("kv_consumer")
    seq = prefilled(prefill)
    ours = seq.kv_transfer_params_output["transfer_id"].encode()
    params = relayed(seq) | {"transfer_id": "none"}
    receive = ConnectorMetadata._build_req_meta("d1", [5], params)
    d_rank._request_write("d1", receive)
    kind = MoRIIOConstants.POP_DONE_RECV
    hear(p_rank, [*d_rank.sent, [kind, b"none"], [kind, b"\xff"], [kind, ours]])
    assert p_rank.get_finished().finished_sending == {seq.id}
    assert not p_rank.sent


def test_a_decode_reads_only_what_the_running_prefill_answered(clock, worker):
    """The prefill cannot refuse a read, so its handshake names its server. A
    decode that shook hands before a restart does so again."""
    d_rank = worker("kv_consumer", mode="read")
    d_rank._read_blocks = mock.MagicMock()
    peer = d_rank._engine_name_with_dp(f"{P_HOST}:{P_PORT}", 0)

    def shaken(server_id):
        shake_hands(d_rank, worker("kv_producer", server_id=server_id))
        d_rank._remote_agents[peer] = {"agent"}

    def shaken_again(req_id, _, receive):
        shaken(NEXT_ID)
        d_rank._ready_requests.put((req_id, receive, None))

    d_rank._initiate_background_handshake = shaken_again
    shaken(P_ID)
    d_rank._built_sessions[peer] = [("to the old prefill", None)]
    meta = ConnectorMetadata()
    for req_id, server_id in (("new", NEXT_ID), ("old", P_ID)):
        seq = prefilled(engine_scheduler("kv_producer", server_id, **ONE_STATE_SLOT))
        meta.reqs_to_recv[req_id] = ConnectorMetadata._build_req_meta(
            req_id, [5], relayed(seq)
        )
    d_rank.start_load_kv(meta)
    assert d_rank.get_finished().failed_recving == {"old"}
    (read,) = d_rank._read_blocks.call_args_list
    assert read.kwargs["request_id"] == "new"
    assert peer not in d_rank._built_sessions


def test_a_decode_reads_nothing_past_the_deadline(clock, prefill, worker):
    receive = ConnectorMetadata._build_req_meta("d1", [5], relayed(prefilled(prefill)))
    conn = worker("kv_consumer", mode="read")
    conn._read_blocks = mock.MagicMock()
    clock.now += TIMEOUT_S
    conn._issue_read_for_req("d1", receive)
    conn._read_blocks.assert_called_once()
    clock.now += 1
    conn._issue_read_for_req("d2", receive)
    conn._read_blocks.assert_called_once()
    assert conn._failed_before_read == {"d2"}
    # And the prefill is told, so it need not wait for the timeout.
    conn.moriio_wrapper.send_notify.assert_called_once()


@pytest.mark.parametrize("bad", [{"source_deadline": "soon"}, {"transfer_id": "none"}])
def test_an_answer_the_decode_cannot_read_fails_its_receive_only(
    clock, prefill, worker, bad
):
    params = relayed(prefilled(prefill)) | bad
    receive = ConnectorMetadata._build_req_meta("d1", [5], params)
    receive.remote_engine_id = f"{P_HOST}:{P_PORT}"
    conn = worker("kv_consumer", mode="read")
    conn._read_blocks = mock.MagicMock()
    shake_hands(conn, worker("kv_producer"))
    conn._issue_read_for_req("d1", receive)
    conn._read_blocks.assert_not_called()
    assert conn._failed_before_read == {"d1"}
