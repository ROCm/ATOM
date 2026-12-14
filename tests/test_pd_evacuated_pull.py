# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A parallel switch evacuates a decode (ATOM_PD_EVACUATE_PULL): each streamed
request's KV stays on it and the decode that carries the stream on pulls it,
as from a prefill, then decodes on; a failed pull recomputes. On CPU."""

from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter
from test_pd_store_local_load import BLOCK, _consumer, _decode, _Lookup

from atom.model_engine.request import PARALLEL_SWITCH_EVACUATED, SERVER_ABORT_REASON

EVACUATED = SERVER_ABORT_REASON + PARALLEL_SWITCH_EVACUATED
LAYOUT = {"namespace": "ns", "world": 2, "chunk_tokens": 8}


@pytest.fixture(scope="module", autouse=True)
def _aiter_stand_ins():
    with stubbed_aiter("aiter.ops", "aiter.ops.communication"):
        yield


@pytest.fixture(autouse=True)
def _no_store_resume_wait(monkeypatch):
    # Loaded as found (`lookup_pending`'s wait is tested on its own).
    monkeypatch.setenv("ATOM_PD_STORE_RESUME_WAIT_S", "0")


@pytest.fixture
def pull_on(monkeypatch):
    monkeypatch.setenv("ATOM_PD_EVACUATE_PULL", "1")


def _decoding(sched, stream=True, made=(7, 8)):
    """A request received from P (first token 42) that decoded ``made``."""
    from test_pd_store_local_load import _remote_receive

    from atom.kv_transfer.disaggregation.types import KVConnectorOutput
    from atom.model_engine.sequence import PD_STREAM, SequenceStatus

    seq = _remote_receive()
    if stream:
        seq.kv_transfer_params[PD_STREAM] = True
    sched.add(seq)
    sched.schedule()
    sched._update_from_kv_xfer_finished(KVConnectorOutput(finished_recving={seq.id}))
    sched.schedule()
    assert seq.status == SequenceStatus.RUNNING
    for token in made:
        seq.append_token(token)
    return seq


# -- the evacuated decode: its KV stays, served until pulled ------------------


def test_an_evacuated_stream_keeps_its_kv_and_hands_it_off(monkeypatch, pull_on):
    from atom.kv_transfer.disaggregation.types import KVConnectorOutput

    sched, conn = _decode(monkeypatch, store=False)
    assert conn.serves_evacuated
    seq = _decoding(sched)
    table = list(seq.block_table)
    (stopped,) = sched.stop_running(EVACUATED)
    assert stopped is seq
    handoff = seq.kv_transfer_params_output
    # The prompt (32) and every made token but the last have KV: 34 tokens,
    # 9 blocks of 4; the last made token is the next decode's first token.
    assert handoff["pd_evacuated"] and handoff["do_remote_prefill"]
    assert handoff["remote_block_ids"] == table[:9]
    assert handoff["first_token_id"] == 8 and handoff["num_output_tokens"] == 3
    assert handoff["transfer_id"] == seq.id and handoff["draft_token_ids"] == []
    assert handoff["remote_handshake_port"] == conn.base_handshake_port
    assert handoff["remote_host"] == conn.host_ip
    assert handoff["remote_slot_index"] == seq.state_slot
    assert (handoff["tp_size"], handoff["remote_pp_size"]) == (1, 1)
    # Its blocks stay pinned until every rank reports the source sent.
    assert seq.id in sched.deferred_free_blocks
    assert sched.pd_evacuated_pinned() == 1 and conn.has_idle_work()
    meta = conn.build_connector_meta()
    assert meta.evacuated_sources == {
        seq.id: {
            "block_ids": table[:9],
            "swa_block_ids": handoff["remote_swa_block_ids"],
            "slot_index": seq.state_slot,
        }
    }
    assert meta.has_work() and not conn.has_idle_work()
    free = sched.block_manager.kv.num_free
    sched._update_from_kv_xfer_finished(KVConnectorOutput(finished_sending={seq.id}))
    assert seq.id not in sched.deferred_free_blocks
    assert sched.block_manager.kv.num_free > free
    assert sched.pd_evacuated_pinned() == 0


@pytest.mark.parametrize("case", ["non-stream", "off", "other reason", "no token"])
def test_what_is_not_kept(monkeypatch, case):
    if case != "off":
        monkeypatch.setenv("ATOM_PD_EVACUATE_PULL", "1")
    sched, _ = _decode(monkeypatch, store=False)
    seq = _decoding(
        sched, stream=case != "non-stream", made=() if case == "no token" else (7,)
    )
    if case == "no token":  # nothing made here: not even the first token
        del seq.token_ids[-1:]
        del seq.output_tokens[-1:]
        seq.num_tokens -= 1
    sched.stop_running("aborted" if case == "other reason" else EVACUATED)
    assert seq.id not in sched.deferred_free_blocks
    assert sched.pd_evacuated_pinned() == 0
    assert not (seq.kv_transfer_params_output or {}).get("pd_evacuated")


def test_the_utility_command_counts_what_is_pinned():
    import queue

    from atom.model_engine.engine_utility import (
        PD_EVACUATED_PINNED_CMD,
        EngineUtilityHandler,
    )

    out = queue.Queue()
    handler = EngineUtilityHandler(
        None, out, scheduler=SimpleNamespace(pd_evacuated_pinned=lambda: 3)
    )
    assert PD_EVACUATED_PINNED_CMD == "pd_evacuated_pinned"
    reply = handler._handle_pd_evacuated_pinned({})
    assert reply == {"cmd": "pd_evacuated_pinned", "result": {"pinned": 3}}
    assert out.get_nowait() == ("UTILITY_RESPONSE", reply)


def _source(monkeypatch):
    monkeypatch.setenv("ATOM_PD_EVACUATE_PULL", "1")
    mc, conn = _consumer(monkeypatch)
    assert conn._serves_evacuated and conn._send_executor is not None
    return mc, conn


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_the_source_serves_until_pulled(monkeypatch):
    mc, conn = _source(monkeypatch)
    clock = Clock()
    monkeypatch.setattr(mc.time, "monotonic", clock)
    entry = {"block_ids": [3, 4], "swa_block_ids": [], "slot_index": 2}
    conn.start_load_kv(
        SimpleNamespace(
            request_id_to_transfer_id={},
            reqs_to_recv={},
            evacuated_sources={11: entry},
        )
    )
    assert conn._completed_prefills[11] == entry
    assert conn._claim_evacuated_pull(12) is None  # not an evacuated source
    assert conn._claim_evacuated_pull(11) is True

    def served(request_data):  # a transfer that wrote and reported
        conn._mark_done_sending(11)
        conn._drop_completed_prefill(11)

    monkeypatch.setattr(conn, "_execute_transfer", served)
    conn._execute_evacuated_transfer({"transfer_id": 11})
    assert conn.done_sending == {11} and not conn._evacuated_deadlines
    clock.now += 10_000
    conn._expire_evacuated_sources()
    assert conn.done_sending == {11}


def test_a_failed_pull_releases_after_the_hold_and_refuses_later(monkeypatch):
    mc, conn = _source(monkeypatch)
    clock = Clock()
    monkeypatch.setattr(mc.time, "monotonic", clock)
    monkeypatch.setenv("ATOM_PD_FAILED_WRITE_HOLD_S", "5")
    conn._serve_evacuated({11: {"block_ids": [3], "slot_index": -1}})
    assert conn._claim_evacuated_pull(11)
    monkeypatch.setattr(conn, "_execute_transfer", lambda request_data: None)
    conn._execute_evacuated_transfer({"transfer_id": 11})
    clock.now += 4
    conn._expire_evacuated_sources()
    assert conn.done_sending == set()
    clock.now += 1
    conn._expire_evacuated_sources()
    assert conn.done_sending == {11} and 11 not in conn._completed_prefills
    # A late pull is refused: the asking decode recomputes.
    assert conn._claim_unpulled(11) is False


def test_an_unpulled_source_is_given_up_but_not_while_its_pull_runs(monkeypatch):
    mc, conn = _source(monkeypatch)
    clock = Clock()
    monkeypatch.setattr(mc.time, "monotonic", clock)
    monkeypatch.setenv("ATOM_PD_EVACUATED_SOURCE_S", "60")
    conn._serve_evacuated({11: {"block_ids": [3]}, 12: {"block_ids": [4]}})
    assert conn._claim_evacuated_pull(12)  # its transfer runs
    clock.now += 61
    conn._expire_evacuated_sources()
    assert conn.done_sending == {11}
    assert 12 in conn._evacuated_deadlines


# -- the decode that carries the stream on: a pull, then decode -----------------


def _carried_on(made=(42, 7, 8), handoff_blocks=9):
    from atom.model_engine.sequence import (
        PD_RESUME,
        PD_STREAM,
        Sequence,
        resume_outputs,
    )
    from atom.sampling_params import SamplingParams

    seq = Sequence(
        list(range(100, 132)),
        BLOCK,
        SamplingParams(max_tokens=64),
        kv_transfer_params={
            PD_RESUME: True,
            PD_STREAM: True,
            "store_layout": dict(LAYOUT),
            "do_remote_prefill": True,
            "pd_evacuated": True,
            "transfer_id": 77,
            "remote_block_ids": list(range(handoff_blocks)),
            "block_size": BLOCK,
            "dcp_size": 1,
            "remote_host": "10.0.0.5",
            "remote_port": 6301,
            "remote_handshake_port": 6301,
            "tp_size": 1,
            "remote_pp_size": 1,
            "first_token_id": made[-1],
            "draft_token_ids": [],
        },
    )
    resume_outputs(seq, made[:-1])
    return seq


def test_it_pulls_the_kv_and_decodes_on_without_a_prefill(monkeypatch):
    import queue

    import numpy as np

    from atom.kv_transfer.disaggregation.types import KVConnectorOutput
    from atom.model_engine.scheduler import ScheduledBatchOutput
    from atom.model_engine.sequence import SequenceStatus

    sched, conn = _decode(monkeypatch)
    conn._store_resume_lookup = lookup = _Lookup(held=3)
    seq = _carried_on()
    sched.add(seq)
    batch, _ = sched.schedule()
    recv = batch.connector_meta_output.reqs_to_recv[seq.id]
    # A receive from the evacuated decode: its blocks, no landing, no Store.
    assert recv.evacuated_source and not recv.store_resume
    assert (recv.remote_host, recv.remote_handshake_port) == ("10.0.0.5", 6301)
    assert len(recv.local_block_ids) == len(recv.remote_block_ids) == 9
    assert lookup.asked == []
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS

    sched._update_from_kv_xfer_finished(KVConnectorOutput(finished_recving={seq.id}))
    batch, seqs = sched.schedule()
    # Its first decode: the last made token, no prefill.
    assert seq.status == SequenceStatus.RUNNING and seq.id in seqs
    assert list(seq.output_tokens) == [42, 7, 8] and seq.num_tokens == 35
    assert batch.total_tokens_num_prefill == 0
    out = queue.Queue()
    sched.postprocess(
        list(sched.running),
        ScheduledBatchOutput(
            req_ids=[seq.id],
            token_ids=[(9,)],
            num_rejected=np.asarray([0]),
            num_bonus=np.asarray([0]),
            draft_token_ids=None,
            is_deferred_out=False,
        ),
        stream_output_queue=out,
    )
    # The client has 8 already: only the new token streams.
    ((_, request_output),) = out.get_nowait()
    assert request_output.output_tokens == [9]


@pytest.mark.parametrize("refused", [True, False])
def test_a_failed_pull_resumes_from_the_store(monkeypatch, refused):
    from atom.kv_transfer.disaggregation.types import (
        ConnectorCompletion,
        KVConnectorOutput,
    )
    from atom.model_engine.sequence import SequenceStatus

    sched, conn = _decode(monkeypatch)
    conn._store_resume_lookup = lookup = _Lookup(held=3)
    seq = _carried_on()
    sched.add(seq)
    sched.schedule()
    completions = (
        {ConnectorCompletion("pd_recv_refused", seq.id, True)} if refused else set()
    )
    sched._update_from_kv_xfer_finished(
        KVConnectorOutput(failed_recving={seq.id}, connector_completions=completions)
    )
    # Not aborted: re-queued with every made token an output (the client has
    # them all), and loaded from the Store.
    assert seq.status == SequenceStatus.WAITING and not seq.block_table
    assert list(seq.output_tokens) == [42, 7, 8]
    batch, _ = sched.schedule()
    recv = batch.connector_meta_output.reqs_to_recv[seq.id]
    assert recv.store_resume and recv.store_plan["local"] == [[0, 1, 2]] * 2
    assert lookup.asked == [("ns", 2, 16 * 4, 4)]


# -- the frontends ---------------------------------------------------------------


def test_the_resumed_leg_pulls_only_a_handoff_of_exactly_its_tokens():
    from test_pd_evacuated_resume import _request

    from atom.entrypoints.openai.api_server import resume_engine_params
    from atom.model_engine.sequence import PD_RESUME_OUTPUT_IDS

    handoff = {
        "pd_evacuated": True,
        "transfer_id": 77,
        "remote_host": "10.0.0.5",
        "remote_block_ids": [1, 2],
        "first_token_id": 6,
        "num_output_tokens": 2,
    }
    params = resume_engine_params(
        _request(atom_resume={"output_token_ids": [5, 6], "handoff": handoff}), 1
    )
    assert params["do_remote_prefill"] and params["transfer_id"] == 77
    assert params["first_token_id"] == 6 and params[PD_RESUME_OUTPUT_IDS] == [5, 6]
    assert params["store_layout"]  # P's, for the fallback
    for bad in ({**handoff, "num_output_tokens": 3}, {**handoff, "first_token_id": 5}):
        params = resume_engine_params(
            _request(atom_resume={"output_token_ids": [5, 6], "handoff": bad}), 1
        )
        assert not params.get("do_remote_prefill")


def test_the_frontend_leaves_the_first_token_to_the_receive():
    from test_admission_host_overhead import _processor

    from atom.model_engine.sequence import PD_RESUME, PD_RESUME_OUTPUT_IDS
    from atom.sampling_params import SamplingParams

    params = {
        PD_RESUME: True,
        PD_RESUME_OUTPUT_IDS: [5, 6],
        "do_remote_prefill": True,
        "first_token_id": 6,
    }
    seq = _processor().preprocess(
        list(range(41)), SamplingParams(), kv_transfer_params=params
    )
    assert list(seq.output_tokens) == [5]


def test_an_evacuated_stream_ends_with_its_handoff():
    import asyncio
    import json

    from test_pd_evacuated_resume import _chat_stream, _drive

    from atom.entrypoints.openai.reasoning import NO_REASONING
    from atom.entrypoints.openai.streaming_dispatch import StreamOutputCollector

    collector = StreamOutputCollector("r")
    stream = _chat_stream(collector, reasoning=NO_REASONING, tools=None, parser=None)
    handoff = {"pd_evacuated": True, "transfer_id": 3}
    chunks = [
        {"token_ids": [21], "text": "x", "finished": False},
        {
            "token_ids": [],
            "text": "",
            "finished": True,
            "finish_reason": EVACUATED,
            "kv_transfer_params": handoff,
        },
    ]
    frames = asyncio.run(_drive(stream, collector, chunks))
    assert json.loads(frames[-1][len("data: ") :]) == {
        "atom_evacuated": {"output_token_ids": [21], "handoff": handoff}
    }


# -- a resume whose source's saves are still in flight waits for them ----------


def test_a_short_store_resume_waits_for_the_sources_saves(monkeypatch):
    from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc
    from atom.model_engine.sequence import PD_RESUME, SequenceStatus

    monkeypatch.setenv("ATOM_PD_STORE_RESUME_WAIT_S", "15")
    sched, conn = _decode(monkeypatch)
    clock = Clock()
    monkeypatch.setattr(mc.time, "monotonic", clock)
    conn._store_resume_lookup = lookup = _Lookup(held=2)
    seq = _carried_on()
    params = seq.kv_transfer_params
    params["do_remote_prefill"] = False  # a Store resume, as after a refusal
    sched.add(seq)
    # 2 of 4 chunks: passed over, not recomputed.
    batch, _ = sched.schedule()
    assert seq.status == SequenceStatus.WAITING and not seq.block_table
    assert params[PD_RESUME] and conn._store_resume_waits[seq.id] == 1000.0
    # P's saves land: the next lookup (after its 2 s reuse) finds every one.
    lookup.held = 4
    clock.now += 3
    batch, _ = sched.schedule()
    recv = batch.connector_meta_output.reqs_to_recv[seq.id]
    assert recv.store_resume and recv.store_plan["local"] == [[0, 1, 2, 3]] * 2
    assert seq.id not in conn._store_resume_waits


def test_a_store_resume_waits_no_longer_than_its_limit(monkeypatch):
    from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc
    from atom.model_engine.sequence import SequenceStatus

    monkeypatch.setenv("ATOM_PD_STORE_RESUME_WAIT_S", "15")
    sched, conn = _decode(monkeypatch)
    clock = Clock()
    monkeypatch.setattr(mc.time, "monotonic", clock)
    conn._store_resume_lookup = _Lookup(held=2)
    seq = _carried_on()
    seq.kv_transfer_params["do_remote_prefill"] = False
    sched.add(seq)
    sched.schedule()
    assert seq.status == SequenceStatus.WAITING
    assert conn.lookup_would_defer(seq)
    clock.now += 15
    batch, _ = sched.schedule()
    # Waited out: it loads the 2 chunks there are and prefills the rest.
    recv = batch.connector_meta_output.reqs_to_recv[seq.id]
    assert recv.store_plan["local"] == [[0, 1]] * 2


def test_a_preempted_requests_resume_does_not_wait(monkeypatch):
    monkeypatch.setenv("ATOM_PD_STORE_RESUME_WAIT_S", "15")
    _, conn = _decode(monkeypatch)
    conn._store_resume_lookup = _Lookup(held=1)
    seq = _carried_on()
    params = seq.kv_transfer_params
    del params["pd_resume"]
    params["do_remote_prefill"] = False
    params["store_resume"] = dict(LAYOUT)
    assert not conn.lookup_pending(seq)


# -- a pull that will not come is released at once -----------------------------


def test_the_abort_chunks_tokens_count_as_made():
    import asyncio
    import json

    from test_pd_evacuated_resume import _chat_stream, _drive

    from atom.entrypoints.openai.reasoning import NO_REASONING
    from atom.entrypoints.openai.streaming_dispatch import StreamOutputCollector

    collector = StreamOutputCollector("r")
    stream = _chat_stream(collector, reasoning=NO_REASONING, tools=None, parser=None)
    handoff = {"pd_evacuated": True, "transfer_id": 3, "num_output_tokens": 2}
    # The last step's token merged into the abort chunk (the reader lagged):
    # no text of it reached the client, but it was made.
    collector.put_nowait({"token_ids": [21], "text": "x", "finished": False})
    collector.put_nowait(
        {
            "token_ids": [22],
            "text": "",
            "finished": True,
            "finish_reason": EVACUATED,
            "kv_transfer_params": handoff,
        }
    )
    frames = asyncio.run(_drive(stream, collector, []))
    assert json.loads(frames[-1][len("data: ") :]) == {
        "atom_evacuated": {"output_token_ids": [21, 22], "handoff": handoff}
    }


def _handoff(**kw):
    return {
        "pd_evacuated": True,
        "transfer_id": 77,
        "remote_host": "10.0.0.5",
        "remote_handshake_port": 6304,
        "tp_size": 2,
        "remote_dp_rank": 0,
        "remote_dp_size": 1,
        "first_token_id": 6,
        "num_output_tokens": 2,
        **kw,
    }


def test_a_declined_pull_is_released_on_every_source_rank():
    import threading

    import msgpack
    from test_pd_evacuated_resume import _request

    from atom.entrypoints.openai.api_server import release_declined_pull

    sent, done = [], threading.Event()

    def send(addrs, payload):
        sent.append((addrs, msgpack.loads(payload)))
        done.set()

    req = _request(atom_resume={"output_token_ids": [6], "handoff": _handoff()})
    release_declined_pull(req, send=send)
    assert done.wait(5)
    assert sent == [
        (
            ["tcp://10.0.0.5:6304", "tcp://10.0.0.5:6305"],
            {"transfer_id": 77, "consumer_tp_size": 1},
        )
    ]
    # Nothing to release without an evacuated handoff.
    release_declined_pull(_request(), send=lambda *a: sent.append(a))
    assert len(sent) == 1


@pytest.mark.parametrize("case", ["pull", "mismatch", "refused"])
def test_resume_params_release_what_they_do_not_pull(monkeypatch, case):
    from test_pd_evacuated_resume import _request

    from atom.entrypoints.openai import api_server as api

    released = []
    monkeypatch.setattr(api, "release_declined_pull", released.append)
    made = [6] if case == "mismatch" else [5, 6]
    kw = {"stream": False} if case == "refused" else {}
    req = _request(atom_resume={"output_token_ids": made, "handoff": _handoff()}, **kw)
    if case == "refused":
        with pytest.raises(ValueError):
            api.resume_engine_params(req, 1)
    else:
        api.resume_engine_params(req, 1)
    assert released == ([] if case == "pull" else [req])


def test_an_unsent_evacuated_pull_is_released_when_its_request_ends(monkeypatch):
    sched, conn = _decode(monkeypatch)
    seq = _carried_on()
    seq.kv_transfer_params["remote_dp_size"] = 1
    sched.add(seq)
    assert sched.abort_request(seq.id)  # aborted while waiting: never sent
    assert conn._pending_source_releases == [
        {
            "transfer_id": 77,
            "host": "10.0.0.5",
            "handshake_port": 6301,
            "dp_rank": 0,
            "dp_size": 1,
            "tp_size": 1,
            "pp_size": 1,
        }
    ]


def test_a_release_ends_an_evacuated_source(monkeypatch):
    _, conn = _source(monkeypatch)
    conn._serve_evacuated({11: {"block_ids": [3]}})
    conn._record_release(11, 1)
    assert conn.done_sending == {11}
    assert not conn._evacuated_deadlines and 11 not in conn._completed_prefills
    assert conn._claim_unpulled(11) is False  # a late pull is refused


# -- evacuated before its prompt KV was asked for: pulled from P instead -------


def test_a_waiting_receive_is_ended_as_unreceived(monkeypatch):
    from test_pd_store_local_load import _remote_receive

    from atom.model_engine.request import PARALLEL_SWITCH_UNRECEIVED
    from atom.model_engine.sequence import SequenceStatus

    sched, _ = _decode(monkeypatch, store=False)
    ended = []
    monkeypatch.setattr(
        sched, "_finish_rejected_waiting", lambda seq, why: ended.append((seq, why))
    )
    seq = _remote_receive()
    sched.add(seq)
    assert seq.status == SequenceStatus.WAITING
    unreceived = SERVER_ABORT_REASON + PARALLEL_SWITCH_UNRECEIVED
    assert sched.abort_waiting(EVACUATED, unreceived) == 1
    assert ended == [(seq, unreceived)]
    # Without the alternative reason: the plain one.
    seq = _remote_receive()
    sched.add(seq)
    ended.clear()
    assert sched.abort_waiting(EVACUATED) == 1
    assert ended == [(seq, EVACUATED)]
    assert PARALLEL_SWITCH_EVACUATED not in PARALLEL_SWITCH_UNRECEIVED


def test_a_handed_over_stream_waits_ahead_of_new_requests(monkeypatch):
    # The next decode pulls an evacuated stream's KV: queued behind the new
    # requests it had, it held the evacuated decode (and its switch) 7 s.
    from test_pd_store_local_load import _remote_receive

    sched, _ = _decode(monkeypatch, store=False)
    new = [_remote_receive() for _ in range(3)]
    for seq in new:
        sched.add(seq)
    handed = []
    for _ in range(2):
        seq = _remote_receive()
        seq.kv_transfer_params["pd_evacuated"] = True
        handed.append(seq)
    sched.add(handed[0])
    sched.extend([_remote_receive(), handed[1]])
    order = list(sched.waiting)
    assert order[:2] == handed  # in their own arrival order
    assert order[2:5] == new
