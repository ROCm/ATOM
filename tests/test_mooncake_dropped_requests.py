# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A Mooncake prefill's source whose request the decode drops (non-chunked handoff).

The source of a finished prefill, its blocks and its state slot, is held until the
decode asked for its KV and has it. A decode that ends the request before it asks,
aborted or refused while it waited, says so, and the prefill gives the source back.

The real schedulers and connectors, on the AITER stand-ins.
"""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import mock

import msgpack
import pytest
from aiter_stub import stubbed_aiter
from test_mooncake_prefill_restart import (
    P_HOST,
    P_PORT,
    deliver,
    engine_scheduler,
    mc,
    prefilled,
    receive,
    started,
    worker,
)

from atom.kv_transfer.disaggregation.aggregator import KVOutputAggregator
from atom.model_engine.sequence import Sequence

with stubbed_aiter():
    from atom.model_engine.engine_core import EngineCore

# One state slot, so a held source blocks admission.
ONE_STATE_SLOT = {"pool_entries": {"state": 1}, "pool_entries_per_req": {"state": 1}}


@pytest.fixture
def decode():
    return engine_scheduler("kv_consumer")


def prefill(pp=1, tp=1, server_id="5f0c"):
    return started(server_id, pp, tp, **ONE_STATE_SLOT)


def answered(sched, ranks, **fields):
    """A request the prefill finished and answered; its workers have the save."""
    return prefilled(sched, ranks, has_per_req_cache=True, **fields)


def admits_another(sched) -> bool:
    seq = Sequence([5, 6, 7, 8], 4, has_per_req_cache=True)
    return sched.block_manager.can_allocate(seq, record=False) >= 0


def relayed(seq, prompt=range(8), **changed):
    """The decode's request, with the prefill's answer as the router relays it."""
    params = {**seq.kv_transfer_params_output, **changed}
    params["remote_dp_rank"] = params.pop("dp_rank")
    return Sequence(list(prompt), 4, kv_transfer_params=params)


def drop(decode, *seqs):
    """The decode's requests are aborted while they wait; its next metadata."""
    for seq in seqs:
        decode.add(seq)
        assert decode.abort_request(seq.id)
    return decode.kv_connector.build_connector_meta()


def drained_idle(decode, d_seq):
    """The metadata an engine sends its workers after ``d_seq``, its last request, was
    aborted while it waited: no step follows, so the idle drain builds it, once."""
    decode.add(d_seq)
    assert decode.abort_request(d_seq.id)
    core = object.__new__(EngineCore)
    core.kv_transfer_enabled = True
    core.scheduler = decode
    core.runner_mgr = mock.MagicMock()
    assert core.has_pending_kv_work()
    core._dispatch_idle_offload_work()
    assert not core.has_pending_kv_work()
    core._dispatch_idle_offload_work()
    core.runner_mgr.call_func.assert_called_once()
    (name, meta), _ = core.runner_mgr.call_func.call_args
    assert name == "process_kvconnector_output"
    return meta


def notices(meta, tp=1):
    """What the decode's ranks send for ``meta``."""
    sent = []
    for rank in range(tp):
        conn = worker(producer=False, tp=(rank, tp))
        conn.start_load_kv(meta)
        assert not conn.failed_recving  # the scheduler has finished the request
        sent += conn.sent
    return sent


def settle(sched, ranks):
    """The stages' messages to each other arrive, then the engine polls."""
    while any(conn.sent for conn in ranks):
        for conn in ranks:
            deliver(conn.sent, ranks)
    heads = [conn.get_finished() for conn in ranks if conn.pp_rank == 0]
    sched._update_from_kv_xfer_finished(KVOutputAggregator(len(heads)).aggregate(heads))


@pytest.mark.parametrize("pp", [1, 2])
@pytest.mark.parametrize("p_tp, d_tp", [(1, 1), (2, 1), (1, 2), (2, 3)])
def test_a_dropped_request_gives_its_source_back(decode, pp, p_tp, d_tp):
    sched, ranks = prefill(pp, p_tp)
    seq = answered(sched, ranks)
    assert not admits_another(sched)
    sent = notices(drop(decode, relayed(seq)), d_tp)
    # Each stage-0 rank hears it, and once.
    ports = [f"tcp://{P_HOST}:{P_PORT + rank}" for rank in range(p_tp)]
    assert [addr for addr, _ in sent] == ports
    deliver(sent, ranks)
    settle(sched, ranks)
    assert not seq.block_table and admits_another(sched)

    # No stage writes from the blocks any more, whoever asks.
    d_rank = receive(seq, ranks)
    assert len(d_rank.failed_recving) == 1
    assert not any(conn.written for conn in ranks)


def test_a_request_refused_as_unschedulable_gives_its_source_back(decode):
    sched, ranks = prefill()
    seq = answered(sched, ranks)
    d_seq = relayed(seq, prompt=range(80))
    decode.add(d_seq)
    batch, _ = decode.schedule()
    assert decode.take_rejected() == [d_seq]
    assert batch.connector_meta_output.has_work()
    deliver(notices(batch.connector_meta_output), ranks)
    settle(sched, ranks)
    assert not seq.block_table and admits_another(sched)


@pytest.mark.parametrize("pp", [1, 2])
def test_a_notice_ahead_of_the_save_waits_for_it(decode, pp):
    """The answer goes out as the prefill ends, the save with the next metadata."""
    sched, ranks = prefill(pp)
    saves = []
    seq = answered(sched, [SimpleNamespace(start_load_kv=saves.append)])
    waiting, saved = threading.Event(), ranks[0]._completed_prefills_cv
    wait = saved.wait
    saved.wait = lambda timeout: waiting.set() or wait(timeout)
    with ThreadPoolExecutor(1) as senders:
        ranks[0]._send_executor = senders
        deliver(notices(drop(decode, relayed(seq))), ranks)
        assert waiting.wait(30)
        for conn in ranks:
            conn.start_load_kv(*saves)
    settle(sched, ranks)
    assert not seq.block_table and admits_another(sched)


@pytest.mark.parametrize("pp", [1, 2])
def test_a_notice_of_a_source_given_back_already_holds_no_send_worker(decode, pp):
    """As when an abort at the prefill, or the timeout, came first."""
    sched, ranks = prefill(pp)
    seq = answered(sched, ranks)
    assert sched.abort_request(seq.id)
    aborted = sched.kv_connector.build_connector_meta()
    for conn in ranks:
        conn.start_load_kv(aborted)
    settle(sched, ranks)
    assert not seq.block_table

    ranks[0]._completed_prefills_cv.wait = mock.MagicMock(side_effect=AssertionError)
    deliver(notices(drop(decode, relayed(seq))), ranks)
    assert not ranks[0].get_finished().finished_sending


def test_a_notice_from_before_a_restart_drops_nobody_elses_source(decode):
    """Request ids start over with the prefill."""
    old = answered(*prefill())
    sched, ranks = prefill(server_id="a91e")
    new = answered(sched, ranks, req_id=old.id)
    deliver(notices(drop(decode, relayed(old))), ranks)
    settle(sched, ranks)
    assert new.block_table and not admits_another(sched)
    assert receive(new, ranks).done_recving


def test_a_request_that_asked_for_its_kv_is_not_dropped(decode):
    d_seq = relayed(answered(*prefill()))
    decode.add(d_seq)
    batch, _ = decode.schedule()
    assert set(batch.connector_meta_output.reqs_to_recv) == {d_seq.id}
    decode.kv_connector.request_finished(d_seq)
    assert not decode.kv_connector.has_pending_work()


def test_a_dropped_chunked_receive_sends_no_notice(decode):
    """Its producer has a timeout of its own for it."""
    d_seq = relayed(answered(*prefill()), chunked_transfer=True)
    assert not drop(decode, d_seq).has_work()


def test_a_notice_that_fails_does_not_stop_the_next(decode, caplog):
    sched, ranks = prefill()
    seq = answered(sched, ranks)
    bad, good = relayed(seq, remote_handshake_port=None), relayed(seq)
    ((_, (kind, payload)),) = notices(drop(decode, bad, good))
    assert f"req {bad.id}: could not tell its prefill" in caplog.text
    assert kind == mc.MSG_SOURCE_DROPPED
    assert msgpack.loads(payload) == {
        "transfer_id": seq.kv_transfer_params_output["transfer_id"]
    }


def test_params_naming_no_producer_do_not_stop_the_decode(decode, caplog):
    d_seq = relayed(answered(*prefill()), dp_rank="first")
    assert not drop(decode, d_seq).has_work()
    assert "name no producer" in caplog.text


def test_an_idle_decode_still_sends_its_notices(decode):
    d_seq = relayed(answered(*prefill()))
    assert set(drained_idle(decode, d_seq).reqs_to_release) == {d_seq.id}
