# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A MoRIIO prefill's source that no decode asks for.

The source of a finished prefill, its blocks and its state slot, is held until a
decode releases it. A decode that ends the request before allocating its receive
says so. For one that cannot (it crashed, or was never reached) the prefill gives the
source back after a while. It starts no push of it then, and a decode starts no read
past the time the prefill's answer names.

The real schedulers and connectors, on the AITER stand-ins.
"""

from unittest import mock

import msgpack
import pytest
import test_moriio_prefill_restart as restart
from aiter_stub import stubbed_aiter
from test_mooncake_prefill_restart import prefilled
from test_moriio_prefill_restart import (
    P_HOST,
    P_ID,
    P_PORT,
    MoRIIOConnector,
    MoRIIOConstants,
    MoRIIOFabricConnector,
    engine_scheduler,
    hear,
    moriio_connector,
    prefill_scheduler,
    receive_of,
    shaken,
)

from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.model_engine.sequence import Sequence

with stubbed_aiter():
    from atom.model_engine.engine_core import EngineCore

worker, d_rank = restart.worker, restart.d_rank
BACKENDS = pytest.mark.parametrize("cls", [MoRIIOConnector, MoRIIOFabricConnector])
# One state slot, so a held source blocks admission.
ONE_STATE_SLOT = {"pool_entries": {"state": 1}, "pool_entries_per_req": {"state": 1}}
TIMEOUT_S, WRITE_TIMEOUT_S, HOLD_S = 30.0, 10.0, 5.0
DRAIN_S = WRITE_TIMEOUT_S + HOLD_S


class Clock:
    """Stands in for the connector module's `time`."""

    now = 1000.0

    def monotonic(self) -> float:
        return self.now

    perf_counter = monotonic

    def time(self) -> float:
        # Unlike `monotonic`, so a test sees which one a deadline is on.
        return self.now + 5e8


@pytest.fixture
def clock(monkeypatch):
    monkeypatch.setenv("ATOM_PD_SEND_TIMEOUT_S", str(TIMEOUT_S))
    monkeypatch.setenv("ATOM_MORIIO_WRITE_TIMEOUT_S", str(WRITE_TIMEOUT_S))
    monkeypatch.setenv("ATOM_PD_FAILED_WRITE_HOLD_S", str(HOLD_S))
    now = Clock()
    monkeypatch.setattr(moriio_connector, "time", now)
    return now


@pytest.fixture
def prefill(clock):
    return prefill_scheduler(**ONE_STATE_SLOT)


@pytest.fixture
def decode():
    return engine_scheduler("kv_consumer", num_kvcache_blocks=100)


def answered(sched):
    """A request the prefill finished and answered."""
    return prefilled(sched, has_per_req_cache=True)


def admits_another(sched) -> bool:
    seq = Sequence([5, 6, 7, 8], 4, has_per_req_cache=True)
    return sched.block_manager.can_allocate(seq, record=False) >= 0


def relayed(seq, prompt=range(8), **changed):
    """The decode's request, with the prefill's answer as the router relays it."""
    params = {**seq.kv_transfer_params_output, **changed}
    params["remote_dp_rank"] = params.pop("dp_rank")
    return Sequence(list(prompt), 4, kv_transfer_params=params)


def poll(sched, finished_sending=()):
    """The engine's completion poll, with what the workers reported."""
    output = KVConnectorOutput(finished_sending=set(finished_sending))
    sched._update_from_kv_xfer_finished(output)


# -- The decode says so ------------------------------------------------------


@BACKENDS
@pytest.mark.parametrize("how", ["aborted", "unschedulable"])
def test_a_receive_ended_before_allocation_releases_its_source(
    prefill, decode, worker, cls, how
):
    p_seq = answered(prefill)
    assert not admits_another(prefill)

    d_seq = relayed(p_seq, prompt=range(80 if how == "unschedulable" else 8))
    decode.add(d_seq)
    if how == "aborted":
        assert decode.abort_request(d_seq.id)
    batch, _ = decode.schedule()
    assert decode.take_rejected() == [d_seq]
    meta = batch.connector_meta_output
    assert meta.has_work()

    p_rank, d_rank = worker("kv_producer", cls), worker("kv_consumer", cls)
    d_rank.start_load_kv(meta)
    assert len(d_rank.sent) == 1 and not d_rank._awaiting_write
    # The scheduler has finished the request, so no failure is reported.
    assert not d_rank.get_finished().failed_recving
    # Once.
    assert not decode.kv_connector.build_connector_meta().has_work()

    hear(p_rank, d_rank.sent)
    poll(prefill, p_rank.get_finished().finished_sending)
    assert not p_seq.block_table and admits_another(prefill)


def test_a_receive_that_was_allocated_is_released_by_its_transfer(prefill, decode):
    d_seq = relayed(answered(prefill))
    decode.add(d_seq)
    batch, _ = decode.schedule()
    assert set(batch.connector_meta_output.reqs_to_recv) == {d_seq.id}
    decode.kv_connector.request_finished(d_seq)
    assert not decode.kv_connector.has_pending_work()


def test_params_naming_no_producer_do_not_stop_the_decode(prefill, decode, caplog):
    d_seq = relayed(answered(prefill), dp_rank="first")
    decode.add(d_seq)
    assert decode.abort_request(d_seq.id)
    assert not decode.kv_connector.has_pending_work()
    assert "name no producer" in caplog.text


def test_an_idle_decode_still_sends_its_releases(prefill, decode):
    """No step follows the abort: the idle drain builds the metadata."""
    d_seq = relayed(answered(prefill))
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


def test_a_source_no_decode_asks_for_comes_back_after_the_timeout(
    clock, prefill, caplog
):
    seq = answered(prefill)
    clock.now += TIMEOUT_S + DRAIN_S - 1
    poll(prefill)
    assert seq.block_table and not admits_another(prefill)
    clock.now += 1
    poll(prefill)
    assert not seq.block_table and seq.id not in prefill.deferred_free_blocks
    assert admits_another(prefill)
    assert "ATOM_PD_SEND_TIMEOUT_S" in caplog.text
    # A late word from the decode finds nothing to free.
    nxt = answered(prefill)
    poll(prefill, {seq.id})
    assert nxt.block_table and nxt.id in prefill.deferred_free_blocks


def test_a_source_taken_in_time_is_released_once(clock, prefill, caplog):
    seq = answered(prefill)
    poll(prefill, {seq.id})
    assert not seq.block_table
    clock.now += 1e6
    poll(prefill)
    assert "no decode took" not in caplog.text


def test_only_the_sources_past_their_own_timeout_come_back(clock):
    prefill = prefill_scheduler(
        pool_entries={"state": 2}, pool_entries_per_req={"state": 1}
    )
    first = answered(prefill)
    clock.now += 10
    second = answered(prefill)
    clock.now += TIMEOUT_S + DRAIN_S - 10
    poll(prefill)
    assert list(prefill.deferred_free_blocks) == [second.id]
    assert not first.block_table


def test_an_aborted_prefill_holds_nothing_to_give_back(clock, prefill, caplog):
    seq = Sequence([1, 2, 3, 4], 4, has_per_req_cache=True)
    prefill.add(seq)
    assert prefill.abort_request(seq.id)
    prefill.schedule()
    assert seq.kv_transfer_params_output is None
    clock.now += 1e6
    poll(prefill)
    assert "no decode took" not in caplog.text


@pytest.mark.parametrize("value", ["0", "-1", "inf"])
def test_without_a_timeout_a_source_stays_until_it_is_released(
    clock, worker, d_rank, monkeypatch, value
):
    monkeypatch.setenv("ATOM_PD_SEND_TIMEOUT_S", value)
    prefill = prefill_scheduler(**ONE_STATE_SLOT)
    p_rank, asks = worker("kv_producer"), worker("kv_consumer")
    seq = answered(prefill)
    clock.now += 1e6
    poll(prefill)
    assert seq.id in prefill.deferred_free_blocks

    # A decode still reads it, and still has it pushed.
    receive = receive_of(seq)
    shaken(d_rank, p_rank)
    receive.remote_engine_id = f"{P_HOST}:{P_PORT}"
    d_rank._issue_read_for_req("d1", receive)
    d_rank._read_blocks.assert_called_once()
    asks._request_write("d1", receive)
    hear(p_rank, asks.sent)
    with mock.patch.multiple(
        p_rank, _write_target_ready=lambda _: True, _write_blocks=lambda *_: []
    ):
        assert p_rank.get_finished().finished_sending == {seq.id}


def test_a_hold_of_zero_leaves_a_last_push_time_to_finish(clock, monkeypatch):
    """Every other use of the hold allows 0, on a prefill too."""
    monkeypatch.setenv("ATOM_PD_FAILED_WRITE_HOLD_S", "0")
    prefill = prefill_scheduler(**ONE_STATE_SLOT)
    seq = answered(prefill)
    clock.now += TIMEOUT_S + WRITE_TIMEOUT_S + 59
    poll(prefill)
    assert seq.block_table
    clock.now += 1
    poll(prefill)
    assert not seq.block_table


@BACKENDS
@pytest.mark.parametrize(
    "asked, ready, starts",
    [
        # Past the timeout: until the write timeout has passed too, and then the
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
    """It has the time from its own transfer id, so this holds for an older decode,
    which knows no such time, and for one whose clock is off."""
    p_rank, d_rank = worker("kv_producer", cls), worker("kv_consumer", cls)
    seq, answered_at = answered(prefill), clock.now
    clock.now = answered_at + asked
    poll(prefill)
    given_back = not seq.block_table
    assert given_back == (asked >= TIMEOUT_S + DRAIN_S)
    d_rank._request_write("d1", receive_of(seq))
    hear(p_rank, d_rank.sent)
    # Refused by the listener: with nothing held, the engine may be idle and poll
    # its workers no more.
    assert bool(p_rank.sent) == given_back
    pushed = mock.MagicMock(return_value=[])
    p_rank._handshake_timeout_s = 1e9
    with mock.patch.multiple(
        p_rank, _write_target_ready=lambda _: None, _write_blocks=pushed
    ):
        first = p_rank.get_finished()  # not shaken hands with the decode yet
        assert not first.finished_sending
        clock.now = answered_at + ready
        p_rank._write_target_ready = lambda _: True
        last = p_rank.get_finished()
    assert pushed.called == starts
    # Freed by its request only while it still holds the source.
    assert last.finished_sending == (set() if given_back else {seq.id})
    ((kind, report),) = p_rank.sent
    assert kind == MoRIIOConstants.WRITE_DONE
    assert msgpack.loads(report)["ok"] == starts


@pytest.mark.parametrize("asked_by", ["decode", "older-decode"])
def test_a_push_keeps_the_earlier_of_the_two_deadlines(
    clock, prefill, worker, asked_by
):
    p_rank, d_rank = worker("kv_producer"), worker("kv_consumer")
    d_rank._request_write("d1", receive_of(answered(prefill)))
    ((kind, asked),) = d_rank.sent
    request = msgpack.loads(asked)
    if asked_by == "older-decode":
        del request["deadline"]
    hear(p_rank, [[kind, msgpack.dumps(request)]])
    until = {"decode": 0, "older-decode": TIMEOUT_S}[asked_by] + WRITE_TIMEOUT_S
    assert p_rank._write_requests.get_nowait()["deadline"] == clock.time() + until


def test_a_decode_reads_nothing_past_the_timeout(clock, prefill, worker, d_rank):
    receive = receive_of(answered(prefill))
    receive.remote_engine_id = f"{P_HOST}:{P_PORT}"
    shaken(d_rank, worker("kv_producer"))
    clock.now += TIMEOUT_S
    d_rank._issue_read_for_req("d1", receive)
    d_rank._read_blocks.assert_called_once()
    clock.now += 1
    d_rank._issue_read_for_req("d2", receive)
    d_rank._read_blocks.assert_called_once()
    assert d_rank.get_finished().failed_recving == {"d2"}
    # And the prefill is told, so it need not wait for the timeout.
    d_rank.moriio_wrapper.send_notify.assert_called_once()


def test_an_id_the_decode_cannot_read_fails_its_receive_only(
    clock, prefill, worker, d_rank
):
    receive = receive_of(answered(prefill), transfer_id=f"none@{P_ID}")
    receive.remote_engine_id = f"{P_HOST}:{P_PORT}"
    shaken(d_rank, worker("kv_producer"))
    d_rank._issue_read_for_req("d1", receive)
    d_rank._read_blocks.assert_not_called()
    assert d_rank.get_finished().failed_recving == {"d1"}
