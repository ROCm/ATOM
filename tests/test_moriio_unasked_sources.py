# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A MoRIIO prefill's source that no decode asks for.

The source of a finished prefill, its blocks and its state slot, is held until
a decode releases it. A decode that ends the request before allocating its
receive says so; for one that cannot (it crashed, or was never reached) the
prefill gives the source back past a deadline it names in its answer, and a
decode starts no receive after that deadline.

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


class Clock:
    """Stands in for the connector module's `time`."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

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


def kv_config(role, mode="write"):
    return make_config(
        {"kv_role": role, "moriio_mode": mode, "handshake_port": P_PORT},
        tensor_parallel_size=1,
    )


def engine_scheduler(role, **overrides):
    """A real scheduler with its real MoRIIO half."""
    sched = Scheduler(MockConfig(**overrides))
    with mock.patch.object(moriio_connector, "get_ip", lambda: P_HOST):
        sched.kv_connector = MoRIIOConnectorScheduler(kv_config(role))
    return sched


ONE_STATE_SLOT = {"pool_entries": {"state": 1}, "pool_entries_per_req": {"state": 1}}


@pytest.fixture
def prefill(clock):
    """A prefill with one state slot, so a held source blocks admission."""
    return engine_scheduler("kv_producer", **ONE_STATE_SLOT)


@pytest.fixture
def worker():
    """Builds an engine's worker; the messages it sends are on its wrapper."""
    case = unittest.TestCase()

    def build(role, cls=MoRIIOConnector, mode="write"):
        return build_worker(case, kv_config(role, mode), cls=cls)

    yield build
    case.doCleanups()


@pytest.fixture
def decode_rank(worker):
    return partial(worker, "kv_consumer")


def sent_by(wrapper) -> list:
    """The frames of each message ``wrapper`` sends, as they go out."""
    sent = []
    real = object.__new__(moriio_engine.MoRIIOWrapper)
    socket = SimpleNamespace(send_multipart=sent.append)
    real._dealer = lambda host, port: (f"{host}:{port}", socket)
    wrapper.send_notify.side_effect = real.send_notify
    wrapper.send_message.side_effect = real.send_message
    return sent


class _Stop(Exception):
    """Ends `hear`'s run of the listener."""


def hear(conn, messages):
    """``messages`` reach ``conn``'s handshake listener."""
    socket = mock.MagicMock()
    received = [[b"peer", *frames] for frames in messages]
    socket.__enter__.return_value.recv_multipart.side_effect = [*received, _Stop]
    with (
        mock.patch.object(moriio_connector, "_zmq_ctx", return_value=socket),
        pytest.raises(_Stop),
    ):
        conn._handshake_listener(None, threading.Event(), P_PORT, 0, 0, {})


def prefilled(sched, *ranks, abort=False, req_id=None):
    """Run one request through its prefill and hand it off."""
    seq = Sequence(
        [1, 2, 3, 4],
        4,
        sampling_params=SamplingParams(max_tokens=1),
        has_per_req_cache=True,
        id=req_id,
    )
    sched.add(seq)
    batch, _ = sched.schedule()
    if batch.connector_meta_output.has_work():  # else the engine drops it
        for conn in ranks:
            conn.start_load_kv(batch.connector_meta_output)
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
    clock, prefill, decode_rank, cls, how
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

    conn, wrapper = decode_rank(cls)
    with mock.patch.object(conn, "_request_write") as asked:
        conn.start_load_kv(meta)
    asked.assert_not_called()
    transfer_id = p_seq.kv_transfer_params_output["transfer_id"]
    wrapper.send_notify.assert_called_once_with(transfer_id, P_HOST, P_PORT)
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


@pytest.mark.parametrize("cls", [MoRIIOConnector, MoRIIOFabricConnector])
@pytest.mark.parametrize("how", ["dropped", "too late", "push"])
@pytest.mark.parametrize("restarted", [False, True])
def test_a_message_counts_only_for_the_prefill_that_answered(
    clock, worker, monkeypatch, cls, how, restarted
):
    """Request ids start over with the prefill, so what a decode still sends for
    a request of the prefill before it carries the id of another request now."""
    monkeypatch.setattr(moriio_connector, "new_start_id", iter([5, 6, 7]).__next__)
    prefill = engine_scheduler("kv_producer", **ONE_STATE_SLOT)
    (p_rank, p_wrapper), (d_rank, d_wrapper) = map(
        partial(worker, cls=cls), ("kv_producer", "kv_consumer")
    )
    seq = prefilled(prefill, p_rank)
    params = relayed(seq)
    if restarted:
        prefill = engine_scheduler("kv_producer", **ONE_STATE_SLOT)
        p_rank, p_wrapper = worker("kv_producer", cls=cls)
        seq = prefilled(prefill, p_rank, req_id=seq.id)

    sent = sent_by(d_wrapper)
    if how == "dropped":
        decode = engine_scheduler("kv_consumer", num_kvcache_blocks=100)
        d_seq = Sequence(list(range(8)), 4, kv_transfer_params=params)
        decode.add(d_seq)
        assert decode.abort_request(d_seq.id)
        d_rank.start_load_kv(decode.kv_connector.build_connector_meta())
    else:
        clock.now += TIMEOUT_S + 1 if how == "too late" else 0
        receive = ConnectorMetadata._build_req_meta("d1", [5], params)
        d_rank._request_write("d1", receive)
    assert len(sent) == 1
    hear(p_rank, sent)
    with (
        mock.patch.object(p_rank, "_write_target_ready", return_value=True),
        mock.patch.object(p_rank, "_write_blocks", return_value=[]) as pushed,
    ):
        poll(prefill, p_rank.get_finished())
    assert pushed.called == (how == "push" and not restarted)
    if how == "push":
        (frames, *_), _ = p_wrapper.send_message.call_args
        assert msgpack.loads(frames[1])["ok"] != restarted
    assert bool(seq.block_table) == restarted
    assert admits_another(prefill) != restarted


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


def test_zero_keeps_a_source_until_it_is_released(clock, monkeypatch):
    monkeypatch.setenv("ATOM_MORIIO_ABORT_REQUEST_TIMEOUT_S", "0")
    prefill = engine_scheduler("kv_producer", **ONE_STATE_SLOT)
    seq = prefilled(prefill)
    assert "source_deadline" not in seq.kv_transfer_params_output
    clock.now += 1e6
    poll(prefill)
    assert seq.id in prefill.deferred_free_blocks


@pytest.mark.parametrize("cls", [MoRIIOConnector, MoRIIOFabricConnector])
def test_a_decode_asks_for_no_push_past_the_deadline(clock, prefill, decode_rank, cls):
    params = relayed(prefilled(prefill))
    assert params["source_deadline"] == clock.time() + TIMEOUT_S
    receive = ConnectorMetadata._build_req_meta("d1", [5], params)
    conn, wrapper = decode_rank(cls)
    clock.now += TIMEOUT_S
    conn._request_write("d1", receive)
    (frames, *_), _ = wrapper.send_message.call_args
    assert frames[0] == MoRIIOConstants.WRITE_REQ
    # The prefill keeps the source until that push must have finished.
    push_deadline = msgpack.loads(frames[1])["deadline"]
    assert push_deadline + HOLD_S == params["source_deadline"] + DRAIN_S

    wrapper.reset_mock()
    clock.now += 1
    conn._request_write("d2", receive)
    wrapper.send_message.assert_not_called()
    assert conn._failed_before_read == {"d2"}
    # And the prefill is told, so it need not wait for the timeout.
    wrapper.send_notify.assert_called_once()


def test_a_decode_reads_nothing_past_the_deadline(clock, prefill, decode_rank):
    receive = ConnectorMetadata._build_req_meta("d1", [5], relayed(prefilled(prefill)))
    conn, wrapper = decode_rank(mode="read")
    conn._read_blocks = mock.MagicMock()
    clock.now += TIMEOUT_S
    conn._issue_read_for_req("d1", receive)
    conn._read_blocks.assert_called_once()
    clock.now += 1
    conn._issue_read_for_req("d2", receive)
    conn._read_blocks.assert_called_once()
    assert conn._failed_before_read == {"d2"}
    wrapper.send_notify.assert_called_once()
