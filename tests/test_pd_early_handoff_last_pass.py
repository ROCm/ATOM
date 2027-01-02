# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_PD_EARLY_HANDOFF_LAST_PASS: a P/D producer hands a request over from the pass on
that ends its prompt. The parts one by one, on CPU: when P answers, what it says, what a
decode asks for, how a stage and the last stage end their part, and which threads wait.
"""

from __future__ import annotations

import contextlib
import ctypes
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
from aiter_stub import atom_without_aiter, stubbed_aiter
from test_pd_chunked_transfer import (
    Event,
    consumer,
    idle_producer,
    post_write_requests,
    producer,
    publish,
)
from test_pd_early_handoff import (
    _d_scheduler,
    _p_scheduler,
    _pair,
    _wire,
    decode_worker,
    make_scheduler_connector,
    mc,
    p_params,
)
from wait_helpers import WAIT_S, wait_until

from atom.kv_transfer.disaggregation.multi.multi_connector import (
    MultiConnector,
    MultiConnectorScheduler,
)
from atom.kv_transfer.disaggregation.types import ConnectorMetadata
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import SequenceStatus, new_block_table
from atom.utils import envs

with stubbed_aiter():
    from atom.model_engine import pp_engine_core

LAST_PASS = "ATOM_PD_EARLY_HANDOFF_LAST_PASS"
STAGES = 8
HANDOFF = {"first_token_id": 42, "draft_token_ids": [], "prefix_cache_hit_tokens": 4}


@pytest.fixture(autouse=True)
def _holds_are_tested_elsewhere(monkeypatch):
    monkeypatch.setenv("ATOM_PD_FAILED_WRITE_HOLD_S", "0")


@pytest.mark.parametrize(
    "raw, value", [(None, None), ("", None), ("0", 0), ("3", 3), ("24", 24)]
)
def test_the_setting(monkeypatch, raw, value):
    if raw is None:
        monkeypatch.delenv(LAST_PASS, raising=False)
    else:
        monkeypatch.setenv(LAST_PASS, raw)
    assert envs.ATOM_PD_EARLY_HANDOFF_LAST_PASS == value


@pytest.mark.parametrize("raw", ["-1", "all", "1.5"])
def test_a_setting_that_is_no_number_of_passes_is_refused(monkeypatch, raw):
    monkeypatch.setenv(LAST_PASS, raw)
    with pytest.raises(ValueError, match=LAST_PASS):
        _ = envs.ATOM_PD_EARLY_HANDOFF_LAST_PASS


# --- when P answers -----------------------------------------------------------------


def _producer(monkeypatch, last_pass, stages=STAGES):
    if last_pass is None:
        monkeypatch.delenv(LAST_PASS, raising=False)
    else:
        monkeypatch.setenv(LAST_PASS, str(last_pass))
    p = make_scheduler_connector(monkeypatch, True, early=True)
    p.pp_size = stages
    return p


def _prompt(seq_factory, name, tokens=16, start=0):
    seq = seq_factory(
        list(range(start, start + tokens)), kv_transfer_params=p_params(name)
    )
    seq.block_table = new_block_table(range(-(-tokens // 4)))
    return seq


def _pass(p, *rows):
    """The head puts a pass of `(seq, tokens)` together and launches it; what it sends
    with it."""
    p.note_scheduled_tokens({seq.id: seq for seq, _ in rows}, [n for _, n in rows])
    meta = p.build_connector_meta()
    for seq, n in rows:
        seq.num_cached_tokens += n
    if p.pp_size > 1:
        p.note_pass_launched()
    return meta


def test_nobody_knows_of_a_prompt_before_its_last_pass(monkeypatch, seq_factory):
    p = _producer(monkeypatch, 24)
    seq = _prompt(seq_factory, "a")
    assert p.admission_ready(seq)
    p.update_state_after_alloc(seq)
    p.cancel_preadmission(seq)  # taken back, and allocated once more
    p.update_state_after_alloc(seq)
    assert not p.build_connector_meta().has_work()
    assert not _pass(p, (seq, 12)).has_work() and not p._early_answer.sent
    # Until then it holds nothing a request without early handoff would not.
    assert not p.should_defer_free(seq) and not p._pinned_pages and not p._early_sources
    seq.prefix_cache_hit_tokens = 8
    seq.block_table = new_block_table([7, 6, 5, 4])  # a failed load changed it
    meta = _pass(p, (seq, 4))
    assert p._early_answer.sent == ["a"] and p.should_defer_free(seq)
    assert meta.chunked_admissions == {seq.id: "a"}
    source = meta.reqs_to_save[seq.id]
    assert source.local_block_ids == [7, 6, 5, 4] and source.prefill_handoff is None
    assert (source.num_prefilled_tokens, source.prefill_cache_hit_tokens) == (12, 8)


@pytest.mark.parametrize("last_pass", [0, 1, 3, 24])
def test_the_answer_waits_until_few_enough_passes_are_in_front(
    monkeypatch, seq_factory, last_pass
):
    p = _producer(monkeypatch, last_pass)
    long, seq = _prompt(seq_factory, "long", 400), _prompt(seq_factory, "a", start=1000)
    for _ in range(5):
        _pass(p, (long, 4))
    meta = _pass(p, (long, 4), (seq, 16))  # five are in front
    assert seq.id in meta.reqs_to_save, "the stages get the source at once"
    for _ in range(4):
        _pass(p, (long, 4))  # what is launched behind it is not in its way
    in_front = 5
    while in_front > last_pass:
        assert not p._early_answer.sent
        p.note_pass_ended()
        in_front -= 1
    assert p._early_answer.sent == ["a"] and p._answered == {seq.id}
    for _ in range(in_front + 5):
        p.note_pass_ended()
    assert p._early_answer.sent == ["a"] and not p._answers_due


def test_answers_come_due_in_the_order_of_the_passes(monkeypatch, seq_factory):
    p = _producer(monkeypatch, 1)
    seqs = [_prompt(seq_factory, name, start=100 * i) for i, name in enumerate("abcd")]
    for seq in seqs:
        _pass(p, (seq, 16))
    assert p._early_answer.sent == ["a", "b"]
    p.note_pass_ended()
    assert p._early_answer.sent == ["a", "b", "c"]
    p.note_pass_ended()
    assert p._early_answer.sent == ["a", "b", "c", "d"]


@pytest.mark.parametrize("finished", [False, True])
def test_a_request_that_goes_away_before_its_answer_gets_none(
    monkeypatch, seq_factory, finished
):
    p = _producer(monkeypatch, 0)
    first, seq = _prompt(seq_factory, "first"), _prompt(seq_factory, "a", start=100)
    _pass(p, (first, 16))
    _pass(p, (seq, 16))
    seq.status, seq.leave_reason = SequenceStatus.ABORTED, "aborted"
    if finished:  # else the head takes note of it with the next batch it gets back
        p.request_finished(seq)
        assert p.build_connector_meta().reqs_to_save[seq.id].prefill_aborted
    p.note_pass_ended()
    assert p._early_answer.sent == ["first"] and not p._answers_due


def test_an_abort_before_the_last_pass_sends_nothing(monkeypatch, seq_factory):
    p = _producer(monkeypatch, 24)
    seq = _prompt(seq_factory, "a")
    p.update_state_after_alloc(seq)
    _pass(p, (seq, 4))
    seq.leave_reason = "aborted"
    p.request_finished(seq)
    assert not p.build_connector_meta().has_work() and not p.should_defer_free(seq)


@pytest.mark.parametrize("ends_as", ["max_tokens", "aborted"])
def test_the_stages_may_have_sent_all_before_the_head_learns_of_the_end(
    monkeypatch, seq_factory, ends_as
):
    """Each of them says so by itself, so the claim may be gone by then."""
    p = _producer(monkeypatch, 24)
    seq = _prompt(seq_factory, "a")
    _pass(p, (seq, 16))
    p.send_finished(seq.id)
    assert not p.should_defer_free(seq)
    seq.prefill_completed, seq.leave_reason = True, ends_as
    seq.append_token(42)
    p.request_finished(seq)
    assert not p.should_defer_free(seq)
    p.build_connector_meta()
    for kept in (
        p._answered,
        p._source_tables,
        p._early_sources,
        p._pending_early_answers,
        p._spec_pins,
        p._reqs_need_save,
    ):
        assert not kept


def test_a_prompt_with_all_but_its_end_in_the_cache_has_one_pass(
    monkeypatch, seq_factory
):
    """It is its first and its last, and the only one there is to answer with."""
    p = _producer(monkeypatch, 24)
    seq = _prompt(seq_factory, "a")
    seq.num_cached_tokens = 15
    p.note_scheduled_tokens({seq.id: seq}, [0])  # a step that computes nothing of it
    assert not p._early_answer.sent and not p.should_defer_free(seq)
    meta = _pass(p, (seq, 1))
    assert p._early_answer.sent == ["a"]
    assert meta.reqs_to_save[seq.id].num_prefilled_tokens == 15


def test_a_server_without_a_pipeline_answers_with_the_last_pass(
    monkeypatch, seq_factory
):
    p = _producer(monkeypatch, 0, stages=1)
    for i in range(3):  # nobody reports their ends, and nothing waits for one
        seq = _prompt(seq_factory, f"r{i}", start=100 * i)
        _pass(p, (seq, 12))
        assert len(p._early_answer.sent) == i
        _pass(p, (seq, 4))
    assert p._early_answer.sent == ["r0", "r1", "r2"] and not p._answers_due


def test_a_decode_first_request_keeps_its_gate(monkeypatch, seq_factory):
    p = _producer(monkeypatch, 24)
    seq = seq_factory(list(range(16)), kv_transfer_params=p_params("d", early=False))
    assert not p.admission_ready(seq) and seq.id in p._chunked_waiting


# --- what P says and what a decode asks for -------------------------------------------


@pytest.mark.parametrize(
    "last_pass, stages, router_chunked",
    [(None, 8, False), (24, 8, False), (24, 1, False), (24, 8, True)],
)
def test_the_answer_names_the_last_stage(
    monkeypatch, last_pass, stages, router_chunked
):
    from atom.entrypoints.openai import api_server as api

    if last_pass is None:
        monkeypatch.delenv(LAST_PASS, raising=False)
    else:
        monkeypatch.setenv(LAST_PASS, str(last_pass))
    endpoint = {"remote_host": "10.0.0.1", "remote_pp_size": stages}
    monkeypatch.setattr(api, "_early_handoff_endpoint", lambda: endpoint)
    sub = {"kv_connector": "mooncake", "enable_chunked_transfer": router_chunked}
    config = SimpleNamespace(kv_transfer_config=sub)
    monkeypatch.setattr(api, "engine", SimpleNamespace(config=config))
    answer = api._early_handoff_answer("t", 0)
    alone = answer.pop("handoff_from_last_stage", None)
    asked = last_pass is not None and stages > 1 and not router_chunked
    assert alone is (True if asked else None)
    assert answer == {
        **endpoint,
        "do_remote_prefill": True,
        "do_remote_decode": False,
        "chunked_transfer": True,
        "transfer_id": "t",
        "dp_rank": 0,
    }


def _receive(monkeypatch, *, offered, landing=None):
    """A decode asks eight stages; its worker and the write requests it sent."""
    c = decode_worker((ctypes.c_ubyte * 48)())
    c._landing_spec = None
    if landing:
        c._landing = MagicMock()
        c._landing.advertise.return_value = None
        c._landing_spec = SimpleNamespace(supports_chunks=landing == "chunks")
    params = {
        "chunked_transfer": True,
        "transfer_id": "xfer-a",
        "remote_host": "cpu",
        "remote_handshake_port": 6301,
        "remote_tp_size": 1,
        "remote_pp_size": STAGES,
    }
    if offered:
        params["handoff_from_last_stage"] = True
    meta = ConnectorMetadata()
    meta.add_new_req_to_recv(21, [2, 9, 4], params)
    c.start_load_kv(meta)
    post_write_requests(c, monkeypatch)
    calls = c._send_on_socket.call_args_list
    return c, [mc.msgpack.loads(sent.args[1][1]) for sent in calls]


@pytest.mark.parametrize(
    "offered, landing, asks",
    [
        (True, None, True),
        (False, None, False),
        (True, "chunks", False),
        (True, "whole prompts", True),  # this one does not land
    ],
)
def test_a_decode_asks_for_the_last_stages_handoff_where_p_offers_it(
    monkeypatch, offered, landing, asks
):
    _, requests = _receive(monkeypatch, offered=offered, landing=landing)
    assert len(requests) == STAGES
    assert [r.get("handoff_from_last_stage") for r in requests] == [
        True if asks else None
    ] * STAGES


@pytest.mark.parametrize("order", ["in_order", "last_stage_first"])
def test_a_receive_ends_with_every_stages_writes_and_the_last_ones_handoff(
    monkeypatch, order
):
    c, [request, *_] = _receive(monkeypatch, offered=True)
    ranks = list(range(STAGES))
    if order == "last_stage_first":
        ranks.reverse()
    for n, rank in enumerate(ranks):
        done = c._record_write_done(
            21, rank, 0, request["write_nonce"], handoff=HANDOFF if rank == 7 else None
        )
        assert done == (n == STAGES - 1)
    out = c.get_finished()
    assert out.finished_recving == {21} and not out.failed_recving
    assert out.received_handoffs[21].first_token_id == 42
    assert out.received_handoffs[21].prefix_cache_hit_tokens == 4


@pytest.mark.parametrize("fault", ["no handoff", "a stage fails", "not offered"])
def test_a_receive_without_the_first_token_fails(monkeypatch, fault):
    c, [request, *_] = _receive(monkeypatch, offered=fault != "not offered")
    for rank in range(STAGES):
        c._record_write_done(
            21,
            rank,
            0,
            request["write_nonce"],
            success=not (fault == "a stage fails" and rank == 3),
            handoff=HANDOFF if rank == 7 and fault != "no handoff" else None,
            started_writes=False,
        )
    out = c.get_finished()
    assert out.failed_recving == {21} and not out.finished_recving
    assert not out.received_handoffs and not c._pending_handoffs


# --- how a stage ends its part ----------------------------------------------------------


def _stage(rank, *, from_last_stage=True):
    """Stage `rank` of eight with a source whose last pass has run, and D's request."""
    c, source, request, *buffers = producer(rank, STAGES)
    c.buffers = buffers  # the addresses in the request are theirs
    source.last_pass, source.cache_hit_tokens = True, 4
    c._chunked_local_ids = {7: "xfer-a"}
    if from_last_stage:
        request["handoff_from_last_stage"] = True
    return c, source, request


def _dispatch(c, request):
    with c._completed_prefills_lock:
        c._pending_chunked_requests.append((request, time.monotonic()))
    c._dispatch_ready_chunked_requests()


@pytest.mark.parametrize("rank", [0, 6])
def test_a_stage_in_front_of_the_last_ends_with_its_own_writes(rank):
    c, source, request = _stage(rank)
    publish(source, 10)
    _dispatch(c, request)
    c._notify_transfer_result.assert_called_once_with(request, success=True)
    assert request["prefill_handoff"] is None
    # Its blocks are given back without the head's metadata, which comes later and finds
    # nothing to do.
    safe = mc.ConnectorCompletion("pd_source_safe", 7, True)
    assert c.get_finished().connector_completions == {safe}
    meta = ConnectorMetadata()
    meta.add_new_req_to_save(
        7,
        [5, 1, 8],
        {"transfer_id": "xfer-a", "chunked_transfer": True, "prefill_handoff": HANDOFF},
    )
    c.start_load_kv(meta)
    assert c.get_finished().is_empty() and not c._chunked_prefills


def test_the_last_stage_ends_with_the_first_token_it_sampled():
    c, source, request = _stage(STAGES - 1)
    c._send_executor = pool = ThreadPoolExecutor(1)
    try:
        publish(source, 10)
        _dispatch(c, request)
        wait_until(lambda: c.transfer_engine.writes.qsize() == 1, "its KV")
        time.sleep(0.02)
        c._notify_transfer_result.assert_not_called()
        c.note_first_tokens({99: 1})  # another server's business
        c._notify_transfer_result.assert_not_called()
        c.note_first_tokens({7: 42})
    finally:
        pool.shutdown(wait=True)
    c._notify_transfer_result.assert_called_once_with(request, success=True)
    assert request["prefill_handoff"] == HANDOFF
    assert mc.PrefillHandoff.from_wire("d", HANDOFF).first_token_id == 42


def test_a_stage_whose_decode_needs_every_handoff_waits_for_the_heads():
    c, source, request = _stage(0, from_last_stage=False)
    c._send_executor = pool = ThreadPoolExecutor(1)
    try:
        publish(source, 10)
        _dispatch(c, request)
        wait_until(lambda: c.transfer_engine.writes.qsize() == 1, "its KV")
        time.sleep(0.02)
        c._notify_transfer_result.assert_not_called()
        source.finish(HANDOFF)
    finally:
        pool.shutdown(wait=True)
    assert request["prefill_handoff"] == HANDOFF


def test_a_source_registered_at_its_allocation_takes_no_first_token():
    """Without the setting the head's metadata ends every part; a token sampled behind a
    middle piece must not."""
    c, source, _ = _stage(STAGES - 1)
    source.last_pass = False
    c.note_first_tokens({7: 42})
    assert source.handoff is None


def test_what_earlier_passes_left_goes_before_the_last_pass_ends(monkeypatch):
    """The source opens with its last pass, which waits for its turn on this stage: what
    is in front of it leaves meanwhile, once the passes launched before are done."""
    recorded = []

    class Recorded(Event):
        def record(self, _stream):
            recorded.append(self)

    monkeypatch.setattr(mc.torch.cuda, "Event", Recorded)
    monkeypatch.setattr(mc.torch.cuda, "current_stream", lambda *_: None)
    c, request, *_buffers = idle_producer(0, STAGES)
    c._handover_executor = pool = ThreadPoolExecutor(1)
    meta = ConnectorMetadata()
    meta.chunked_admissions = {7: "xfer-a"}
    meta.add_new_req_to_save(
        7,
        [5, 1, 8],
        {
            "transfer_id": "xfer-a",
            "chunked_transfer": True,
            "num_prompt_tokens": 10,
            "num_prefilled_tokens": 9,
        },
    )
    writes = c.transfer_engine.writes
    try:
        c.start_load_kv(meta)
        request["handoff_from_last_stage"] = True
        _dispatch(c, request)
        [before] = recorded
        assert before.waiting.wait(WAIT_S) and writes.empty()
        before.ready.set()
        assert sum(writes.get(timeout=WAIT_S)[2]) == 8  # the two whole blocks
        batch = SimpleNamespace(
            req_ids=[3, 7],
            total_seqs_num_prefill=2,
            context_lens=[4, 10],
            state_rows=[1],
            state_slots_committed=[5],
        )
        c.publish_prefill_chunks(batch)
        assert recorded[1].waiting.wait(WAIT_S) and writes.empty()
        recorded[1].ready.set()
        assert sum(writes.get(timeout=WAIT_S)[2]) == 4
    finally:
        pool.shutdown(wait=True)
    # The slot of the request's own row, not of the batch's first.
    assert c._chunked_prefills["xfer-a"].final_slot == 5
    c._notify_transfer_result.assert_called_once_with(request, success=True)


def test_a_cancelled_transfer_leaves_no_write_that_could_still_land():
    c, source, request = _stage(0)
    del c._notify_transfer_result
    c._kv_staging, c._send_write_done = None, MagicMock()
    c._send_executor = pool = ThreadPoolExecutor(1)
    try:
        publish(source, 8)
        _dispatch(c, request)
        wait_until(lambda: c.transfer_engine.writes.qsize() == 1, "its KV")
        source.cancel()
    finally:
        pool.shutdown(wait=True)
    [done] = c._send_write_done.call_args_list
    assert not done.kwargs["success"] and not done.kwargs["started_writes"]


def test_a_failed_write_still_keeps_the_decodes_pages():
    c, source, request = _stage(0)
    del c._notify_transfer_result
    c._kv_staging, c._send_write_done = None, MagicMock()
    c.transfer_engine.batch_transfer_sync_write = lambda *_: -1
    publish(source, 10)
    _dispatch(c, request)
    [done] = c._send_write_done.call_args_list
    assert not done.kwargs["success"] and done.kwargs["started_writes"]


# --- the threads ---------------------------------------------------------------------------


@pytest.fixture
def connector(monkeypatch):
    """`MooncakeConnector` as a server builds it, on a host without a GPU or a NIC."""

    def build(role="kv_producer", workers=1, **kv):
        from atom.utils import mooncake_hca

        monkeypatch.setattr(mc.torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(mc.torch.cuda, "set_device", lambda _: None)
        monkeypatch.setattr(mc, "gpu_pci_bdf", lambda i: "0000:65:00.0")
        monkeypatch.setattr(mooncake_hca, "rail_rdma_device", lambda bdf: "rdma0")
        monkeypatch.setattr(mooncake_hca, "ib_device_exists", lambda name: True)
        group = SimpleNamespace(rank_in_group=0, world_size=1)
        monkeypatch.setattr(mc, "get_tp_group", lambda: group)
        monkeypatch.setattr(mc, "get_dp_group", lambda: group)
        engine = MagicMock()
        engine.initialize.return_value = 0
        engine.get_rpc_port.return_value = 16578
        monkeypatch.setattr(mc, "_MOONCAKE_AVAILABLE", True)
        monkeypatch.setattr(mc, "TransferEngine", lambda: engine, raising=False)
        monkeypatch.setattr(mc, "get_open_port", lambda: 41000)
        monkeypatch.setattr(mc.zmq, "Context", MagicMock())
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_rank=0),
            pipeline_parallel_size=STAGES,
            tensor_parallel_size=1,
            hf_config=SimpleNamespace(num_hidden_layers=8, model_type="llama"),
            kv_cache_block_size=4,
            decode_context_parallel_size=1,
            dcp_config=SimpleNamespace(interleave_size=1),
            kv_transfer_config={
                "kv_role": role,
                "kv_connector": "mooncake",
                "protocol": "rdma",
                "num_worker_threads": workers,
                **kv,
            },
        )
        return mc.MooncakeConnector(config)

    return build


@pytest.mark.parametrize("last_pass", [None, "24"])
def test_only_the_setting_makes_threads_for_transfers(
    monkeypatch, connector, last_pass
):
    if last_pass is None:
        monkeypatch.delenv(LAST_PASS, raising=False)
    else:
        monkeypatch.setenv(LAST_PASS, last_pass)
    c = connector(workers=4)
    assert c._send_executor._max_workers == 4
    if last_pass is None:
        assert c._handover_executor is None
        assert isinstance(c._write_slots, contextlib.nullcontext)
        return
    assert c._handover_executor._max_workers == mc.HANDOVER_THREADS
    assert not c._handover_executor._threads  # started as they are needed
    assert c._write_slots._initial_value == 4
    assert connector(enable_chunked_transfer=True)._handover_executor is None
    monkeypatch.setenv("ATOM_PD_EARLY_HANDOFF", "0")
    assert connector()._handover_executor is None


@pytest.mark.parametrize("last_pass", [None, "24"])
def test_a_transfer_that_waits_holds_up_no_other(monkeypatch, connector, last_pass):
    """One send worker, three requests whose last pass is still to come, and one that is
    ready. Without the setting the three hold every worker there is."""
    if last_pass is not None:
        monkeypatch.setenv(LAST_PASS, last_pass)
    built = connector(workers=1)
    c, source, request, *_buffers = producer(0, STAGES)
    c._send_executor, c._write_slots = built._send_executor, built._write_slots
    c._handover_executor = built._handover_executor
    waiting = {}
    for name in ("w0", "w1", "w2"):
        waiting[name] = mc.ChunkedPrefill(name, [5, 1, 8], 10, 4)
        waiting[name].last_pass = last_pass is not None
        publish(waiting[name], 8)
        c._chunked_prefills[name] = waiting[name]
        _dispatch(c, dict(request, transfer_id=name, request_id=name))
    source.last_pass = last_pass is not None
    publish(source, 10)
    source.finish(HANDOFF)
    ready = threading.Event()
    c._notify_transfer_result.side_effect = lambda data, **_: (
        data is request and ready.set()
    )
    _dispatch(c, request)
    try:
        assert ready.wait(WAIT_S if last_pass else 0.3) == (last_pass is not None)
    finally:
        for source in waiting.values():
            source.cancel()
        for pool in (built._send_executor, built._handover_executor):
            if pool is not None:
                pool.shutdown(wait=True)
    assert ready.is_set()


def test_as_many_write_at_once_as_there_are_send_workers(monkeypatch, connector):
    monkeypatch.setenv(LAST_PASS, "24")
    built = connector(workers=2)
    c, _, request, *_buffers = producer(0, STAGES)
    c._send_executor, c._write_slots = built._send_executor, built._write_slots
    c._handover_executor = built._handover_executor
    request["handoff_from_last_stage"] = True
    lock, now, most, gate = threading.Lock(), [0], [0], threading.Event()

    def write(*_):
        with lock:
            now[0] += 1
            most[0] = max(most[0], now[0])
        gate.wait(WAIT_S)
        with lock:
            now[0] -= 1
        return 0

    c.transfer_engine.batch_transfer_sync_write = write
    for name in map(str, range(6)):
        source = c._chunked_prefills[name] = mc.ChunkedPrefill(name, [5, 1, 8], 10, 4)
        source.last_pass = True
        publish(source, 10)
        _dispatch(c, dict(request, transfer_id=name, request_id=name))
    wait_until(lambda: now[0] == 2, "two writers")
    time.sleep(0.05)
    assert now[0] == 2
    gate.set()
    built._handover_executor.shutdown(wait=True)
    assert most[0] == 2 and c._notify_transfer_result.call_count == 6


# --- the engine --------------------------------------------------------------------------


def _batch(*rows, ack=False):
    """`(request, whether the pass ends its prompt)` by row."""
    return SimpleNamespace(
        req_ids=[i for i, _ in rows],
        is_final_chunk=[final for _, final in rows],
        produces_output=lambda: any(final for _, final in rows),
        pp_completion_ack=ack,
    )


@pytest.mark.parametrize("ends", [True, False])
def test_the_last_stage_tells_its_own_connector_first(ends):
    """The first tokens of the prompts that end with the batch, by their rows: not what a
    prompt that goes on sampled, nor one that failed."""
    log = []
    stage = SimpleNamespace(
        _notes_first_tokens=ends,
        runner_mgr=SimpleNamespace(call_func=lambda *call: log.append(call)),
        pp_transport=SimpleNamespace(
            send_completion=lambda ids, out=None: log.append(("completion", ids, out))
        ),
    )
    batch = _batch((5, False), (6, True), (7, True), (8, True))
    out = ScheduledBatchOutput(
        batch.req_ids,
        [(1,), (2,), (3,), (4,)],
        None,
        None,
        None,
        constraint_errors={7: "refused"},
    )
    pp_engine_core.report_batch(stage, batch, out)
    told = [("note_first_tokens", {6: 2, 8: 4})] if ends else []
    assert log == [*told, ("completion", batch.req_ids, out)]
    log.clear()
    pp_engine_core.report_batch(stage, _batch((5, False), ack=True), None)
    pp_engine_core.report_batch(stage, _batch((5, False)), None)
    assert log == [("completion", [5], None)]


@pytest.mark.parametrize(
    "rank, last_pass, entry, notes",
    [
        (7, "24", {}, True),
        (7, None, {}, False),
        (6, "24", {}, False),
        (7, "24", {"kv_connector": "mooncake_store", "kv_role": "offload"}, False),
        (7, "24", {"enable_chunked_transfer": True}, False),
    ],
)
def test_which_stage_notes_first_tokens(monkeypatch, rank, last_pass, entry, notes):
    if last_pass is None:
        monkeypatch.delenv(LAST_PASS, raising=False)
    else:
        monkeypatch.setenv(LAST_PASS, last_pass)

    def engine_init(self, config, input_address, output_address):
        self.scheduler, self.label = MagicMock(), "stage"

    monkeypatch.setattr(pp_engine_core.EngineCore, "__init__", engine_init)
    monkeypatch.setattr(pp_engine_core, "PPStageTransport", MagicMock())
    producer = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_rank=rank, pp_meta_addrs=[], pp_token_addr=""
        ),
        pipeline_parallel_size=STAGES,
        tensor_parallel_size=1,
        prefill_context_parallel_size=1,
        kv_transfer_config={**producer, **entry},
        hf_config=SimpleNamespace(architectures=["KimiLinearForCausalLM"]),
    )
    stage = pp_engine_core.PPEngineCoreProc(config, "", "")
    assert stage._notes_first_tokens == notes


def test_the_connector_is_told_of_each_pass_the_head_launches_and_gets_back():
    sched = Scheduler.__new__(Scheduler)
    sched._inflight_token_block = {5}
    batch = SimpleNamespace(total_seqs_num_decode=0, is_final_chunk=[True], req_ids=[5])
    for connector in (None, SimpleNamespace()):  # none, and one that does not care
        sched.kv_connector = connector
        sched.mark_pp_inflight(batch)
        sched.release_pp_inflight(batch)
    told = sched.kv_connector = MagicMock()
    sched.mark_pp_inflight(batch)
    assert told.mock_calls == [call.note_pass_launched()]
    sched.release_pp_inflight(batch)
    assert told.mock_calls == [call.note_pass_launched(), call.note_pass_ended()]


def test_a_composite_connector_passes_them_on():
    p_d, tier = MagicMock(), SimpleNamespace()
    sched = MultiConnectorScheduler.__new__(MultiConnectorScheduler)
    worker = MultiConnector.__new__(MultiConnector)
    sched._connectors = worker._connectors = [p_d, tier]
    sched.note_pass_launched()
    sched.note_pass_ended()
    worker.note_first_tokens({7: 42})
    assert p_d.mock_calls == [
        call.note_pass_launched(),
        call.note_pass_ended(),
        call.note_first_tokens({7: 42}),
    ]


# --- one stage, both servers' schedulers and workers ---------------------------------------


@pytest.mark.parametrize("d_comes", ["at once", "after the prompt's end"])
def test_a_server_without_a_pipeline_hands_over_from_the_last_pass(
    monkeypatch, seq_factory, d_comes
):
    monkeypatch.setenv(LAST_PASS, "0")
    monkeypatch.setattr(mc.torch.cuda, "current_stream", lambda *_: None)

    class Done(Event):
        def record(self, _stream):
            self.ready.set()

    monkeypatch.setattr(mc.torch.cuda, "Event", Done)
    p, d = _p_scheduler(monkeypatch), _d_scheduler(monkeypatch)
    ps, ds = _pair(seq_factory, "early-xfer", list(range(10)))
    pw, _, src, destinations = idle_producer()
    dw = decode_worker(destinations[0])
    _wire(pw, dw)
    pw._send_executor = pool = ThreadPoolExecutor(1)
    p.extend([ps])

    def d_asks():
        d.extend([ds])
        batch, _ = d.schedule()
        dw.start_load_kv(batch.connector_meta_output)
        post_write_requests(dw, monkeypatch)

    try:
        for forward in range(3):  # of four tokens
            batch, seqs = p.schedule()
            assert list(seqs) == [ps.id]
            answered = p.kv_connector._early_answer.sent == ["early-xfer"]
            assert answered == (forward == 2)
            pw.start_load_kv(batch.connector_meta_output)
            assert bool(pw._chunked_prefills) == (forward == 2)
            if forward == 2 and d_comes == "at once":
                d_asks()
            pw.publish_prefill_chunks(batch)
            tokens = ScheduledBatchOutput([ps.id], [(42,)], None, None, None)
            p.postprocess(list(seqs.values()), tokens, batch=batch)
        pw.start_load_kv(p.kv_connector.build_connector_meta())
        if d_comes != "at once":
            d_asks()
    finally:
        pool.shutdown(wait=True)
    pw._send_executor = SimpleNamespace(submit=lambda fn, *a, **kw: fn(*a, **kw))
    for _ in range(2):
        p._update_from_kv_xfer_finished(pw.get_finished())
    assert not ps.block_table and not p.deferred_free_blocks
    assert not p.kv_connector._awaiting_send and not p.kv_connector._spec_pins
    d._update_from_kv_xfer_finished(dw.get_finished())
    _, seqs = d.schedule()
    assert list(seqs) == [ds.id] and ds.kv_transfer_params["first_token_id"] == 42
    # Every page once, and what arrived is what lay on P.
    moved = []
    while not pw.transfer_engine.writes.empty():
        moved += list(zip(*pw.transfer_engine.writes.get_nowait()))
    assert sum(size for _, _, size in moved) == 12
    from_p, to_d = pw.kv_caches_base_addr[0], dw.kv_caches_base_addr[0]
    for s, t, size in moved:
        s, t = s - from_p, t - to_d
        assert bytes(src[s : s + size]) == bytes(destinations[0][t : t + size])


def test_without_the_setting_nothing_on_the_wire_is_new(monkeypatch, seq_factory):
    monkeypatch.delenv(LAST_PASS, raising=False)
    p = _producer(monkeypatch, None)
    seq = _prompt(seq_factory, "a")
    p.update_state_after_alloc(seq)
    source = _pass(p, (seq, 4)).reqs_to_save[seq.id]
    assert p._early_answer.sent == ["a"]  # with its first pass
    assert source.num_prefilled_tokens is None and not source.handoff_from_last_stage
    assert not {"num_prefilled_tokens", "prefill_cache_hit_tokens"} & set(
        seq.kv_transfer_params
    )
    p.note_pass_ended()
    assert p._early_answer.sent == ["a"] and not p._answers_due
    c = consumer(1)
    assert not c._pending_handoffs[21].from_last_stage


def test_a_prompt_that_fails_on_its_first_token_is_cancelled(monkeypatch, seq_factory):
    """A grammar that refuses the first sample leaves no output token to hand off."""
    p = _producer(monkeypatch, 24)
    seq = _prompt(seq_factory, "a")
    p.update_state_after_alloc(seq)
    _pass(p, (seq, 16))
    seq.leave_reason, seq.prefill_completed = "structured_output_error", True
    del seq.output_tokens[:]
    p.request_finished(seq)
    assert p.build_connector_meta().reqs_to_save[seq.id].prefill_aborted


def test_a_cancellation_during_a_front_stages_last_write_is_no_success():
    c, source, request = _stage(0)
    write = c.transfer_engine.batch_transfer_sync_write

    def cancel_then_write(*args):
        source.cancel()
        return write(*args)

    c.transfer_engine.batch_transfer_sync_write = cancel_then_write
    publish(source, 10)
    _dispatch(c, request)
    c._notify_transfer_result.assert_called_once_with(request, success=False)


@pytest.mark.parametrize("composite", [False, True])
def test_a_prompt_handed_over_is_not_preempted_while_its_last_pass_is_out(
    monkeypatch, seq_factory, composite
):
    """The stages may have sent it, and its claim gone, before the head has it back."""
    p = _producer(monkeypatch, 24)
    seq = _prompt(seq_factory, "a")
    p.update_state_after_alloc(seq)
    _pass(p, (seq, 16))
    p.send_finished(seq.id)
    connector = p
    if composite:
        connector = MultiConnectorScheduler.__new__(MultiConnectorScheduler)
        tier = SimpleNamespace(is_offload=True, should_defer_free=lambda _: False)
        connector._connectors = [p, tier]
    sched = Scheduler.__new__(Scheduler)
    sched.is_deferred_out, sched.kv_connector = False, connector
    sched._inflight_token_block = {seq.id}
    assert not sched._is_preemptable(seq)
    sched._inflight_token_block = set()
    assert sched._is_preemptable(seq)


def test_a_legacy_write_takes_a_slot_too():
    """So the two kinds of transfer share one bound on the writers."""
    c, _, request, *_buffers = producer(0, STAGES)
    slots = c._write_slots = threading.BoundedSemaphore(1)
    taken = []
    c._execute_block_transfer = lambda *a, **kw: (
        taken.append(not slots.acquire(blocking=False)) or True
    )
    c._serve_transfer(
        dict(request, src_block_ids=[5, 1, 8], dst_block_ids=[1, 2, 3]), "legacy"
    )
    assert taken == [True]


def test_the_model_runner_hands_first_tokens_to_its_connector(monkeypatch):
    with atom_without_aiter():
        from atom.model_engine import model_runner

    got = []
    monkeypatch.setattr(
        model_runner,
        "get_kvconnector",
        lambda: SimpleNamespace(note_first_tokens=got.append),
    )
    model_runner.ModelRunner.note_first_tokens(None, {5: 1})
    assert got == [{5: 1}]
