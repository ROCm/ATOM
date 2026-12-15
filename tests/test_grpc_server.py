# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""AtomEngine's Generate on CPU: ATOM's API server module over a fake engine."""

import array
import asyncio
import contextlib
import itertools
import json
import socket
import struct
import sys
import threading
import time
from argparse import Namespace
from collections import deque
from dataclasses import replace
from types import SimpleNamespace

import grpc
import pytest

from atom.entrypoints.grpc import atom_grpc_pb2 as pb
from atom.entrypoints.grpc import atom_grpc_pb2_grpc as pb_grpc
from atom.entrypoints.grpc import frames
from atom.entrypoints.grpc import server as grpc_server
from atom.entrypoints.grpc import session as grpc_session
from atom.entrypoints.grpc.server import AtomEngineServicer
from atom.entrypoints.openai import api_server
from atom.entrypoints.openai.protocol import DEFAULT_MAX_TOKENS
from atom.entrypoints.openai.reasoning_dialects import DIALECTS, FALLBACK_DIALECT
from atom.entrypoints.openai.streaming_dispatch import StreamBatchDispatcher
from atom.entrypoints.openai.tool_parser.registry import PARSERS_BY_NAME
from atom.model_engine import prefix_hash
from atom.model_engine.engine_core_mgr import CoreManager
from atom.model_engine.prefill_pull import RankPull
from atom.model_engine.prefix_block_hashes import PrefixBlockHashes
from atom.model_engine.request import RequestOutput
from atom.model_engine.zmq_protocol import engine_v1_pb2 as v1
from atom.sampling_params import RequiredChannel


class FakeEngine:
    """Registers each preprocessed seq as ATOM's io_processor does; on submit, runs
    `steps`, each a list of (token ids, finish reason or None), one flush apiece.
    `step` runs one more on the seqs still running."""

    def __init__(self, steps=()):
        self.steps, self.ids = list(steps), itertools.count(1)
        self.config = SimpleNamespace(
            max_model_len=1 << 20, tensor_parallel_size=1, pipeline_parallel_size=1
        )
        self.io_processor = SimpleNamespace(
            requests={},
            preprocess=self.preprocess,
            preprocess_fanout=self.preprocess_fanout,
        )
        self.aborted, self.made = [], []
        self.core_mgr = SimpleNamespace(
            add_request=self.add_request,
            abort_request=self.abort_request,
            max_pool_tokens=None,
        )
        self.running = {}  # submitted seqs no step has ended
        self.grammars = []  # the SamplingParams each structured request prepared
        self.preprocessed, self.submitted = [], []
        self.release = threading.Event()
        self.release.set()
        self.flush = api_server.flush_stream_batch  # CoreManager's per-step flush

    def preprocess(self, prompt, params, *, stream_callback, seq_id=None, **kwargs):
        """One seq; the Session's under the id it assigns."""
        return self._make(prompt, params, [stream_callback], kwargs, seq_id)[0]

    def preprocess_fanout(self, prompt, params, *, stream_callbacks, **kwargs):
        return self._make(prompt, params, stream_callbacks, kwargs)

    def _make(self, prompt, params, callbacks, kwargs, seq_id=None):
        self.preprocessed.append((prompt, params, kwargs))
        self.release.wait(10)
        seqs = []
        for callback in callbacks:
            seq = SimpleNamespace(
                id=seq_id or next(self.ids),
                num_prompt_tokens=len(prompt),
                max_tokens=params.max_tokens,
                callback=callback,
                arrive_time=time.time(),
                json_schema=params.json_schema,  # structured: submitted off the loop
            )
            self.io_processor.requests[seq.id] = seq
            self.made.append(seq.id)
            seqs.append(seq)
        return seqs

    def add_request(self, seqs):
        self.submitted += seqs
        self.running.update((seq.id, seq) for seq in seqs)
        for tokens, reason in self.steps:
            self._step(seqs, tokens, reason)

    def step(self, tokens, reason=None):
        self._step(list(self.running.values()), tokens, reason)

    def _step(self, seqs, tokens, reason):
        for seq in seqs:
            seq.callback(RequestOutput(seq.id, tokens, reason is not None, reason))
            if reason is not None:
                self.running.pop(seq.id, None)
        self.flush()

    def prepare_structured_request(self, params, kv_transfer, multimodal):
        self.grammars.append(params)

    def abort_request(self, seq_id):
        """As the engine aborts a running seq: a terminal output at its next step."""
        self.aborted.append(seq_id)
        if (seq := self.running.pop(seq_id, None)) is not None:
            seq.callback(RequestOutput(seq_id, [], True, "aborted"))
            self.flush()


class Aborted(Exception):
    """As grpc.aio's ServicerContext.abort ends a call."""


class Context:
    def __init__(self, metadata=()):
        self.written, self.status, self.metadata = [], None, metadata

    def invocation_metadata(self):
        return self.metadata

    async def write(self, response):
        self.written.append(response)

    async def abort(self, code, details):
        self.status = (code, details)
        raise Aborted(details)


@pytest.fixture
def serve(monkeypatch):
    monkeypatch.setattr(api_server, "_request_logger", None)
    monkeypatch.setattr(api_server, "custom_message_encoder", None)
    monkeypatch.setattr(
        api_server, "_stream_batch_dispatcher", StreamBatchDispatcher(None)
    )

    def serve(engine):
        monkeypatch.setattr(api_server, "engine", engine)
        servicer = AtomEngineServicer(api_server, "/models/m")
        # CoreManager's flush as start_grpc_server chains it: HTTP's, then the Session's.
        flush = api_server.chain_flush(
            api_server.flush_stream_batch, servicer.steps.flush
        )
        engine.flush = flush
        return servicer

    yield serve
    # The HTTP path's own per-request state: nothing a call made is left behind.
    assert api_server._seq_id_to_request_id == {}
    assert api_server._request_start_times == {}


def _generate(servicer, **fields):
    fields.setdefault("prompt_token_ids", [1, 2, 3])
    request, context = pb.GenerateRequest(request_id="r", **fields), Context()
    asyncio.run(asyncio.wait_for(servicer.Generate(request, context), 10))
    return context.written


def _error(written):
    assert [r.WhichOneof("response") for r in written] == ["error"]
    return written[0].error


async def _until(condition):
    for _ in range(500):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition never held")


def test_generate_streams_each_step_a_client_keeps_up_with(serve):
    engine = FakeEngine()  # the steps run below, one read apiece
    servicer = serve(engine)
    stop = v1.TokenIds(ids=[9, 9])

    async def stream():
        request = pb.GenerateRequest(
            request_id="r", prompt_token_ids=[1, 2, 3], stream=True
        )
        request.stop_token_sequences.append(stop)
        context = Context()
        call = asyncio.create_task(servicer.Generate(request, context))
        await _until(lambda: engine.running)
        engine.step([5])
        await _until(lambda: context.written)
        engine.step([6, 7], "eos")
        await asyncio.wait_for(call, 10)
        return context.written

    written = asyncio.run(stream())
    assert [list(r.chunk.token_ids) for r in written[:2]] == [[5], [6, 7]]
    assert [r.chunk.completion_tokens for r in written[:2]] == [1, 3]
    complete = written[2].complete
    assert (complete.finish_reason, complete.completion_tokens) == ("eos", 3)
    prompt, params, kwargs = engine.preprocessed[0]
    # As /v1/completions admits ids: its default max_tokens, stops given as ids.
    assert prompt == [1, 2, 3] and params.max_tokens == DEFAULT_MAX_TOKENS
    assert params.max_tokens_is_default and params.stop_strings is None
    assert kwargs["stop_token_sequences"] == [[9, 9]]
    assert engine.io_processor.requests == {} and engine.aborted == []


def test_the_chunks_a_client_leaves_unread_merge_into_one(serve):
    engine = FakeEngine([([5], None), ([6, 7], None), ([8], "eos")])  # before a read
    written = _generate(serve(engine), stream=True)
    assert [list(r.chunk.token_ids) for r in written[:-1]] == [[5, 6, 7, 8]]
    assert written[-1].complete.completion_tokens == 4


def test_generate_answers_once_when_not_streaming(serve):
    engine = FakeEngine([([5], None), ([6], "max_tokens")])
    (written,) = _generate(serve(engine), sampling=pb.Sampling(max_tokens=2))
    assert list(written.complete.output_ids) == [5, 6]
    assert not engine.preprocessed[0][1].max_tokens_is_default


def test_token_times_are_taken_as_the_engine_delivers_them(serve, monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(api_server, "time", SimpleNamespace(time=lambda: clock.now))
    engine = FakeEngine()

    def add_request(seqs):  # the steps end at 1 s and 2 s; the call reads them at 10 s
        engine.running.update((seq.id, seq) for seq in seqs)
        for now, tokens, reason in ((1.0, [5], None), (2.0, [6, 7], "eos")):
            clock.now = now
            engine.step(tokens, reason)
        clock.now = 10.0

    engine.core_mgr.add_request = add_request
    complete = _generate(serve(engine))[-1].complete
    assert (complete.ttft_s, complete.tpot_s, complete.latency_s) == (1, 0.5, 10)


def test_a_streamed_complete_is_untimed_as_an_http_streams_usage(serve):
    complete = _generate(serve(FakeEngine([([5], "eos")])), stream=True)[-1].complete
    assert (complete.ttft_s, complete.tpot_s, complete.latency_s) == (0, 0, 0)


def test_a_complete_without_output_ids_has_no_token_timing(serve, monkeypatch):
    clock = itertools.count()  # the start 0, the step's delivery 1, the end 2
    monkeypatch.setattr(api_server, "time", SimpleNamespace(time=lambda: next(clock)))
    complete = _generate(serve(FakeEngine([([], "eos")])))[-1].complete
    assert (complete.ttft_s, complete.tpot_s, complete.latency_s) == (0, 0, 2)


@pytest.mark.parametrize(
    "sampling, message",
    [
        (pb.Sampling(n=2, temperature=1.0), "a streamed n above 1"),
        (pb.Sampling(max_tokens=0), "max_tokens must be at least 1"),
    ],
)
def test_generate_refuses_what_it_cannot_serve_with_a_400(serve, sampling, message):
    engine = FakeEngine()
    error = _error(_generate(serve(engine), sampling=sampling, stream=True))
    assert error.http_status == 400 and message in error.message
    assert engine.preprocessed == []


def test_session_affinity_ids_reach_preprocess(serve):
    engine = FakeEngine([([5], "eos")])
    _generate(serve(engine), dp_session_id="s", dp_parent_session_id="p")
    _generate(serve(engine))
    (_, _, given), (_, _, absent) = engine.preprocessed
    assert (given["dp_session_id"], given["dp_parent_session_id"]) == ("s", "p")
    assert (absent["dp_session_id"], absent["dp_parent_session_id"]) == (None, None)


def test_n_above_1_answers_one_complete_per_sibling(serve):
    engine = FakeEngine([([5], None), ([6], "eos")])
    sampling = pb.Sampling(n=2, temperature=1.0)
    written = _generate(serve(engine), sampling=sampling)
    assert [r.complete.index for r in written] == [0, 1]
    assert [list(r.complete.output_ids) for r in written] == [[5, 6], [5, 6]]
    assert engine.preprocessed[0][1].n == 2 and len(engine.submitted) == 2
    assert engine.io_processor.requests == {} and engine.aborted == []


@pytest.mark.parametrize("stream", [False, True])
def test_greedy_n_above_1_is_served_as_1_as_on_http(serve, stream):
    engine = FakeEngine([([5], "eos")])
    sampling = pb.Sampling(n=3, temperature=0.0)
    written = _generate(serve(engine), sampling=sampling, stream=stream)
    assert [r.WhichOneof("response") for r in written][-1] == "complete"
    assert engine.preprocessed[0][1].n == 1


def test_n_above_1_with_kv_transfer_params_is_a_400(serve):
    engine = FakeEngine()
    kv = json.dumps({"do_remote_decode": True})
    sampling = pb.Sampling(n=2, temperature=1.0)
    written = _generate(serve(engine), sampling=sampling, kv_transfer_params_json=kv)
    error = _error(written)
    assert error.http_status == 400 and "kv_transfer_params" in error.message
    assert engine.preprocessed == []


EARLY_KV = {"do_remote_decode": True, "do_remote_prefill": False, "early_handoff": True}
EARLY_ENDPOINT = {"remote_host": "10.0.0.1", "remote_handshake_port": 6301}


class FakeEarlyAnswers:
    """`_early_answers()`: P's notices that it scheduled an early request. It runs an
    expected callback at once, as a P that schedules the request on arrival would;
    while `held`, it keeps them for `fire`."""

    def __init__(self):
        self.held = False
        self.waiting: dict = {}
        self.forgotten: list = []

    def expect(self, transfer_id, callback):
        if self.held:
            self.waiting[transfer_id] = callback
        else:
            callback()

    def forget(self, transfer_id):
        self.waiting.pop(transfer_id, None)
        self.forgotten.append(transfer_id)

    def fire(self):
        waiting, self.waiting = self.waiting, {}
        for callback in waiting.values():
            callback()


@pytest.fixture
def early(serve, monkeypatch):
    """A prefill server that offers early handoff, its engine dispatching every
    request to DP rank 2 and scheduling it at once (`engine.early_answers`);
    (servicer, engine)."""
    monkeypatch.setattr(api_server, "_early_handoff_endpoint", lambda: EARLY_ENDPOINT)
    answers = FakeEarlyAnswers()
    monkeypatch.setattr(api_server, "_early_answers", lambda: answers)
    engine = FakeEngine()
    engine.early_answers = answers
    add_request = engine.core_mgr.add_request

    engine.early_rank = 2  # None: an admission that does not report its rank

    def dispatch(seqs):
        for seq in seqs:
            seq.pd_routed_dp_rank = engine.early_rank  # as CoreManager reports it
        add_request(seqs)

    engine.core_mgr.add_request = dispatch
    return serve(engine), engine


def _early_generate(servicer, engine, end, **fields):
    """A Generate asking for an early handoff; `end` runs once its handoff is written.
    What the call wrote, and the exception it ended with, if any."""
    fields.setdefault("prompt_token_ids", [1, 2, 3])
    kv = json.dumps(EARLY_KV)
    request = pb.GenerateRequest(request_id="r", kv_transfer_params_json=kv, **fields)
    context = Context()

    async def run():
        call = asyncio.create_task(servicer.Generate(request, context))
        await _until(lambda: context.written)
        ended = end(call)
        if ended is not None:
            await ended
        with contextlib.suppress(asyncio.CancelledError, Aborted):
            await asyncio.wait_for(call, 10)

    asyncio.run(run())
    return context.written


def _handoff(chunk) -> dict:
    """The handoff an early prefill's chunk carries; no ids come with it."""
    assert list(chunk.token_ids) == []
    return json.loads(chunk.kv_transfer_params_json)


def test_an_early_handoff_prefill_answers_its_handoff_then_its_end(early):
    servicer, engine = early
    written = _early_generate(servicer, engine, lambda call: engine.step([9], "length"))
    assert [r.WhichOneof("response") for r in written] == ["chunk", "complete"]
    handoff = _handoff(written[0].chunk)
    transfer_id = handoff.pop("transfer_id")
    assert transfer_id.startswith("early-")
    assert handoff == {
        **EARLY_ENDPOINT,
        "do_remote_prefill": True,
        "do_remote_decode": False,
        "chunked_transfer": True,
        "dp_rank": 2,
    }
    # The engine ran it as the chunked transfer the handoff names.
    _, _, kwargs = engine.preprocessed[0]
    sent = kwargs["kv_transfer_params"]
    assert (sent["chunked_transfer"], sent["transfer_id"]) == (True, transfer_id)
    assert sent["pd_early_handoff"] is True and "early_handoff" not in sent
    complete = written[1].complete
    assert (complete.finish_reason, complete.prompt_tokens) == ("length", 3)
    assert not complete.HasField("kv_transfer_params_json")
    assert engine.io_processor.requests == {} and engine.aborted == []


def test_an_early_prefill_that_hands_nothing_off_ends_with_a_502(early):
    servicer, engine = early
    written = _early_generate(
        servicer, engine, lambda call: engine.step([], "unschedulable_too_long")
    )
    assert [r.WhichOneof("response") for r in written] == ["chunk", "error"]
    assert written[1].error.http_status == 502
    assert "unschedulable_too_long" in written[1].error.message
    assert engine.io_processor.requests == {}


def test_a_router_that_leaves_after_the_handoff_aborts_the_prefill(early):
    servicer, engine = early
    written = _early_generate(servicer, engine, lambda call: call.cancel() and None)
    assert [r.WhichOneof("response") for r in written] == ["chunk"]
    assert engine.aborted == engine.made and engine.io_processor.requests == {}


def test_a_prefill_that_offers_no_early_handoff_answers_once(serve, monkeypatch):
    monkeypatch.setattr(api_server, "_early_handoff_endpoint", lambda: None)
    engine = FakeEngine(steps=[([9], "length")])
    kv = json.dumps(EARLY_KV)
    written = _generate(serve(engine), kv_transfer_params_json=kv)
    assert [r.WhichOneof("response") for r in written] == ["complete"]


def test_server_info_carries_the_early_handoff_offer(serve, monkeypatch):
    offered = {"tp_size": 1, "early_handoff": {"version": 1}}
    monkeypatch.setattr(api_server, "kv_transfer_info_body", lambda: dict(offered))
    monkeypatch.setattr(api_server, "server_info_body", dict)
    engine = FakeEngine()
    engine.core_mgr.kv_event_sources = {}
    info = asyncio.run(serve(engine).GetServerInfo(pb.GetServerInfoRequest(), None))
    assert json.loads(info.kv_transfer_info_json) == offered


def _session_handoff(message) -> dict:
    """The handoff of the one entry in a StreamBatch, which carries no ids."""
    batch = _envelope(message).stream
    assert (list(batch.seq_ids), list(batch.token_counts)) == ([1], [0])
    assert list(batch.finished) == [False]
    return frames._get_value(batch.kv_transfer_params_outputs[0])


async def _delivered():
    """Lets what was posted to this loop run: a step's delivery, a schedule notice."""
    for _ in range(5):
        await asyncio.sleep(0)


def test_a_session_early_prefill_answers_its_handoff_once_p_schedules_it(early):
    servicer, engine = early
    engine.early_answers.held = True
    session = servicer.sessions.open()
    request = replace(_submit(), kv_transfer_params=dict(EARLY_KV))

    async def run():
        await _submitting(servicer, session, request)
        await _delivered()
        # Still queued on P: nothing is answered, so nothing is reserved on D.
        assert session.outbox.empty()
        engine.early_answers.fire()
        await _delivered()
        handoff = _session_handoff(session.outbox.get_nowait())
        engine.step([9], "length")
        await _delivered()
        return handoff

    handoff = asyncio.run(run())
    assert handoff["transfer_id"].startswith("early-")
    assert (handoff["dp_rank"], handoff["chunked_transfer"]) == (2, True)
    bodies = []
    while not session.outbox.empty():
        bodies.append(_envelope(session.outbox.get_nowait()))
    assert [b.WhichOneof("body") for b in bodies] == ["stream", "completions"]
    # Answered: the listener is told to forget it, as HTTP's wait does.
    assert engine.early_answers.forgotten == [handoff["transfer_id"]]


def test_a_session_early_prefill_that_ends_before_its_notice_hands_off_first(early):
    # It handed its KV off, so it was scheduled; the notice is still on the way.
    servicer, engine = early
    engine.early_answers.held = True
    session = servicer.sessions.open()
    request = replace(_submit(), kv_transfer_params=dict(EARLY_KV))

    async def run():
        await _submitting(servicer, session, request)
        engine.step([9], "length")
        await _delivered()
        engine.early_answers.fire()  # late: its request has ended
        await _delivered()

    asyncio.run(run())
    bodies = []
    while not session.outbox.empty():
        bodies.append(_envelope(session.outbox.get_nowait()))
    assert [b.WhichOneof("body") for b in bodies] == ["stream", "completions"]
    batch = bodies[0].stream
    handoffs = [frames._get_value(v) for v in batch.kv_transfer_params_outputs.values()]
    assert [h["dp_rank"] for h in handoffs] == [2]
    assert engine.io_processor.requests == {}


def test_a_session_early_prefill_never_scheduled_is_rejected_without_a_handoff(early):
    servicer, engine = early
    engine.early_answers.held = True
    session = servicer.sessions.open()
    request = replace(_submit(), kv_transfer_params=dict(EARLY_KV))

    async def run():
        await _submitting(servicer, session, request)
        engine.step([], "unschedulable_too_long")
        await _delivered()

    asyncio.run(run())
    bodies = []
    while not session.outbox.empty():
        bodies.append(_envelope(session.outbox.get_nowait()))
    assert [b.WhichOneof("body") for b in bodies] == ["rejected"]
    assert len(engine.early_answers.forgotten) == 1 and not engine.early_answers.waiting


def _bodies(session) -> list:
    bodies = []
    while not session.outbox.empty():
        bodies.append(_envelope(session.outbox.get_nowait()))
    return bodies


def test_a_session_early_prefill_whose_rank_is_unknown_is_rejected_saying_so(early):
    servicer, engine = early
    engine.early_rank = None
    session = servicer.sessions.open()
    request = replace(_submit(), kv_transfer_params=dict(EARLY_KV))

    async def run():
        await _submitting(servicer, session, request)
        await _delivered()
        assert len(engine.aborted) == 1
        if engine.running:
            engine.step([], "aborted")  # the engine ends what was aborted
            await _delivered()

    asyncio.run(run())
    bodies = _bodies(session)
    # No handoff, as no decode could find this source: its end alone, as a failure.
    assert [b.WhichOneof("body") for b in bodies] == ["rejected"]
    (refused,) = bodies[0].rejected.items
    assert refused.reason == grpc_server.EARLY_RANK_UNKNOWN
    assert len(engine.early_answers.forgotten) == 1 and not engine.early_answers.waiting
    assert engine.io_processor.requests == {}


def test_a_session_early_prefill_the_engine_refuses_leaves_no_expectation(early):
    servicer, engine = early
    engine.early_answers.held = True

    def refuse(seqs):
        raise RuntimeError("the engine is not taking requests")

    engine.core_mgr.add_request = refuse
    session = servicer.sessions.open()
    request = replace(_submit(), kv_transfer_params=dict(EARLY_KV))
    submission = session.enter(request, 0.0)
    submission.state = grpc_session.State.PREPARING

    async def run():
        await servicer._admit(session, submission)
        await _delivered()
        engine.early_answers.fire()  # nothing is left to fire
        await _delivered()

    asyncio.run(run())
    bodies = _bodies(session)
    assert [b.WhichOneof("body") for b in bodies] == ["rejected"]
    assert "the engine is not taking requests" in bodies[0].rejected.items[0].reason
    assert len(engine.early_answers.forgotten) == 1 and not engine.early_answers.waiting


@pytest.mark.parametrize("leave", ["abort", "close"])
def test_a_session_early_prefill_left_before_its_notice_gets_no_handoff(early, leave):
    servicer, engine = early
    engine.early_answers.held = True
    session = servicer.sessions.open()
    request = replace(_submit(), kv_transfer_params=dict(EARLY_KV))

    async def run():
        await _submitting(servicer, session, request)
        if leave == "abort":
            session.abort([request.seq_id])
        else:
            session.close()
        assert len(engine.aborted) == 1
        engine.step([], "aborted")
        await _delivered()
        engine.early_answers.fire()  # late: its request has ended
        await _delivered()

    asyncio.run(run())
    bodies = _bodies(session)
    # An aborted one ends as a failed early prefill; a closed Session sends nothing.
    assert [b.WhichOneof("body") for b in bodies] == (
        ["rejected"] if leave == "abort" else []
    )
    assert all(not b.stream.kv_transfer_params_outputs for b in bodies)
    assert len(engine.early_answers.forgotten) == 1 and not engine.early_answers.waiting
    assert engine.io_processor.requests == {}


def test_a_notice_that_comes_while_the_engine_takes_the_request_is_answered_after(
    early, monkeypatch
):
    # P scheduled it before the submit returned: the handoff waits for the rank.
    servicer, _ = early
    submit = api_server._submit_engine_requests
    noticed = []

    async def slow_submit(seqs):
        await _delivered()  # the notice runs here, before the engine has the request
        noticed.append(session.outbox.empty())
        await submit(seqs)

    monkeypatch.setattr(api_server, "_submit_engine_requests", slow_submit)
    session = servicer.sessions.open()
    request = replace(_submit(), kv_transfer_params=dict(EARLY_KV))

    async def run():
        await _submitting(servicer, session, request)
        await _delivered()

    asyncio.run(run())
    assert noticed == [True]  # nothing was answered before the rank was known
    bodies = _bodies(session)
    assert [b.WhichOneof("body") for b in bodies] == ["stream"]
    (handoff,) = bodies[0].stream.kv_transfer_params_outputs.values()
    assert frames._get_value(handoff)["dp_rank"] == 2


def test_a_session_early_prefill_answers_its_handoff_at_dispatch(early):
    # P schedules it on arrival: the notice is there by the time it is dispatched.
    servicer, engine = early
    session = servicer.sessions.open()
    request = replace(_submit(), kv_transfer_params=dict(EARLY_KV))

    async def run():
        await _submitting(servicer, session, request)
        await _delivered()
        handoff = _session_handoff(session.outbox.get_nowait())
        engine.step([9], "length")
        for _ in range(5):  # the step's delivery, run on this loop
            await asyncio.sleep(0)
        return handoff

    handoff = asyncio.run(run())
    assert handoff["transfer_id"].startswith("early-")
    assert (handoff["dp_rank"], handoff["chunked_transfer"]) == (2, True)
    bodies = []
    while not session.outbox.empty():
        bodies.append(_envelope(session.outbox.get_nowait()))
    assert [b.WhichOneof("body") for b in bodies] == ["stream", "completions"]
    (done,) = bodies[-1].completions.items
    assert done.leave_reason == "length"


@pytest.mark.parametrize(
    "reason", ["unschedulable_too_long", "aborted", "kv_transfer_error"]
)
def test_a_session_early_prefill_that_hands_nothing_off_is_rejected(early, reason):
    # Its decode was sent at the handoff: an ordinary Completions item would leave
    # the router waiting on a decode whose KV will not come.
    servicer, engine = early
    session = servicer.sessions.open()
    request = replace(_submit(), kv_transfer_params=dict(EARLY_KV))

    async def run():
        await _submitting(servicer, session, request)
        await _delivered()
        _session_handoff(session.outbox.get_nowait())
        engine.step([], reason)
        for _ in range(5):  # the step's delivery, run on this loop
            await asyncio.sleep(0)

    asyncio.run(run())
    bodies = []
    while not session.outbox.empty():
        bodies.append(_envelope(session.outbox.get_nowait()))
    assert [b.WhichOneof("body") for b in bodies] == ["rejected"]
    (refused,) = bodies[0].rejected.items
    assert (refused.seq_id, refused.code) == (1, v1.RejectedRequest.INTERNAL)
    assert reason in refused.reason
    assert engine.io_processor.requests == {}


def test_a_streamed_generate_takes_no_early_handoff(early):
    servicer, engine = early
    engine.steps = [([9], "length")]
    kv = json.dumps(EARLY_KV)
    written = _generate(servicer, kv_transfer_params_json=kv, stream=True)
    assert [r.WhichOneof("response") for r in written] == ["chunk", "complete"]
    assert not written[0].chunk.HasField("kv_transfer_params_json")
    _, _, kwargs = engine.preprocessed[0]
    assert "early_handoff" not in kwargs["kv_transfer_params"]


@pytest.mark.parametrize(
    "frontend, router, offered",
    [("1", "1", 128), ("1", "0", 0), ("1", None, 0), ("0", "1", 0)],
)
def test_server_info_offers_the_hash_block_size_a_router_hashes_by(
    serve, monkeypatch, frontend, router, offered
):
    monkeypatch.setenv("ATOM_FRONTEND_PREFIX_HASH", frontend)
    if router is None:  # the default: a router is asked for no chain
        monkeypatch.delenv("ATOM_GRPC_ROUTER_PREFIX_HASH", raising=False)
    else:
        monkeypatch.setenv("ATOM_GRPC_ROUTER_PREFIX_HASH", router)
    monkeypatch.setattr(api_server, "kv_transfer_info_body", dict)
    monkeypatch.setattr(api_server, "server_info_body", lambda: {"dp_size": 8})
    engine = FakeEngine()
    engine.core_mgr.kv_event_sources = {}
    engine.io_processor.prefix_hash_block_size = 128
    info = asyncio.run(serve(engine).GetServerInfo(pb.GetServerInfoRequest(), None))
    assert json.loads(info.server_info_json) == {
        "dp_size": 8,
        "prefix_hash_block_size": offered,
        "packed_int_lists": True,
        "session_counts": dict.fromkeys(grpc_session.COUNTS, 0),
        "prefill_pull": False,
    }


def test_server_info_offers_no_hash_block_size_without_a_prefix_cache(
    serve, monkeypatch
):
    monkeypatch.setattr(api_server, "kv_transfer_info_body", dict)
    monkeypatch.setattr(api_server, "server_info_body", dict)
    engine = FakeEngine()  # its io_processor has no prefix_hash_block_size
    engine.core_mgr.kv_event_sources = {}
    info = asyncio.run(serve(engine).GetServerInfo(pb.GetServerInfoRequest(), None))
    assert json.loads(info.server_info_json) == {
        "prefix_hash_block_size": 0,
        "packed_int_lists": True,
        "session_counts": dict.fromkeys(grpc_session.COUNTS, 0),
        "prefill_pull": False,
    }


def test_server_info_offers_no_packed_int_lists_when_they_are_off(serve, monkeypatch):
    monkeypatch.setenv("ATOM_GRPC_PACKED_INT_LISTS", "0")
    monkeypatch.setattr(api_server, "kv_transfer_info_body", dict)
    monkeypatch.setattr(api_server, "server_info_body", dict)
    engine = FakeEngine()
    engine.core_mgr.kv_event_sources = {}
    info = asyncio.run(serve(engine).GetServerInfo(pb.GetServerInfoRequest(), None))
    assert json.loads(info.server_info_json)["packed_int_lists"] is False


def _ended(servicer, request, until, act, ending=asyncio.CancelledError):
    """Runs `request`'s Generate, `act`s once `until` holds, and expects the call
    to end with `ending`; its context."""

    async def run():
        context = Context()
        call = asyncio.create_task(servicer.Generate(request, context))
        await _until(until)
        await act(call)
        with pytest.raises(ending):
            await asyncio.wait_for(call, 10)
        return context

    return asyncio.run(run())


@pytest.mark.parametrize("stream", [False, True])
def test_a_request_the_server_ended_is_a_503_with_nothing_left_to_abort(serve, stream):
    # A weight cache daemon's stop: the engine ended the request itself.
    why = "other weights are loaded"
    engine = FakeEngine([([5], None), ([], "server_abort: " + why)])
    error = _generate(serve(engine), stream=stream)[-1].error
    assert error.http_status == 503 and error.message.endswith(why)
    assert engine.io_processor.requests == {} and engine.aborted == []


@pytest.mark.parametrize("stream", [False, True])
def test_abort_ends_the_call_and_every_sibling(serve, stream):
    engine = FakeEngine([([5], None)])  # the seqs run on after their first step
    servicer = serve(engine)
    n = 1 if stream else 2
    sampling = pb.Sampling(n=n, temperature=1.0)
    request = pb.GenerateRequest(
        request_id="r", prompt_token_ids=[1], sampling=sampling, stream=stream
    )

    async def abort(call):
        await servicer.Abort(pb.AbortRequest(request_id="r"), None)

    running = lambda: len(engine.running) == n
    context = _ended(servicer, request, running, abort, ending=Aborted)
    assert context.status == (grpc.StatusCode.CANCELLED, grpc_server.ABORTED)
    assert sorted(engine.aborted) == list(range(1, n + 1))
    assert engine.io_processor.requests == {} and servicer.live == {}
    assert servicer.aborted == set()


def test_an_empty_request_id_is_a_400(serve):
    engine = FakeEngine()
    request, context = pb.GenerateRequest(prompt_token_ids=[1]), Context()
    asyncio.run(asyncio.wait_for(serve(engine).Generate(request, context), 10))
    error = _error(context.written)
    assert error.http_status == 400
    assert error.message == grpc_server.REQUEST_ID_REQUIRED
    assert engine.preprocessed == []


def test_a_request_id_already_running_is_a_409(serve):
    engine = FakeEngine([([5], None)])  # the first call's seq runs on
    servicer = serve(engine)
    request = pb.GenerateRequest(request_id="r", prompt_token_ids=[1], stream=True)

    async def again_then_abort(call):
        context = Context()
        await asyncio.wait_for(servicer.Generate(request, context), 10)
        error = _error(context.written)
        assert error.http_status == 409 and "'r' is already running" in error.message
        assert len(engine.preprocessed) == 1  # the first call's
        await servicer.Abort(pb.AbortRequest(request_id="r"), None)

    _ended(servicer, request, lambda: engine.running, again_then_abort, Aborted)
    assert servicer.live == {} and engine.io_processor.requests == {}


def test_a_partly_dispatched_fan_out_aborts_every_sibling(serve):
    engine = FakeEngine()

    def dispatch_one_then_fail(seqs):  # as CoreManager when a later rank's send fails
        engine.running[seqs[0].id] = seqs[0]
        raise RuntimeError("the second rank's send failed")

    engine.core_mgr.add_request = dispatch_one_then_fail
    sampling = pb.Sampling(n=2, temperature=1.0)
    error = _error(_generate(serve(engine), sampling=sampling))
    assert error.http_status == 500
    assert engine.running == {} and engine.io_processor.requests == {}


def test_a_refused_rank_hint_leaves_no_callback_in_core_manager(serve):
    # CoreManager's own callback registry, over two DP ranks: rank 2 is refused.
    engine, mgr = FakeEngine(), CoreManager.__new__(CoreManager)
    mgr.label, mgr.pp_size, mgr.local_engine_count = "mgr", 1, 2
    mgr._seq_id_to_callback, mgr._seq_load, mgr._backlog = {}, {}, None
    mgr._lb_lock = threading.Lock()
    mgr.broadcast_utility_command = lambda *args, **kwargs: None
    engine.core_mgr = mgr
    make = engine.preprocess

    def preprocess(prompt, params, *, stream_callback, **kwargs):
        seq = make(prompt, params, stream_callback=stream_callback, **kwargs)
        seq.stream_callback = stream_callback  # as a Sequence carries them
        seq.data_parallel_rank = kwargs["data_parallel_rank"]
        return seq

    engine.io_processor.preprocess = preprocess
    error = _error(_generate(serve(engine), data_parallel_rank=2))
    assert error.http_status == 400 and "data_parallel_rank=2" in error.message
    assert mgr._seq_id_to_callback == {} and engine.io_processor.requests == {}


def test_a_prompt_only_in_kv_transfer_params_is_admitted(serve):
    engine = FakeEngine([([5], "eos")])
    kv = json.dumps({"prompt_token_ids": [4, 5], "do_remote_prefill": False})
    written = _generate(serve(engine), prompt_token_ids=[], kv_transfer_params_json=kv)
    assert written[-1].HasField("complete")
    prompt, _, kwargs = engine.preprocessed[0]
    assert prompt == [4, 5]
    assert kwargs["kv_transfer_params"] == {"do_remote_prefill": False}


def test_a_request_without_a_prompt_is_a_400(serve):
    error = _error(_generate(serve(FakeEngine()), prompt_token_ids=[]))
    assert (error.http_status, error.message) == (400, "prompt_token_ids is required")


@pytest.mark.parametrize("stream", [False, True])
def test_a_structured_output_error_ends_the_call_with_a_500(serve, stream):
    engine = FakeEngine()
    servicer = serve(engine)

    async def run():
        request = pb.GenerateRequest(
            request_id="r", prompt_token_ids=[1], stream=stream
        )
        context = Context()
        call = asyncio.create_task(servicer.Generate(request, context))
        await _until(lambda: engine.running)
        engine.step([5])
        await _until(lambda: context.written or not stream)
        engine.step([6], "structured_output_error")
        await asyncio.wait_for(call, 10)
        return context.written

    kinds = ["chunk", "error"] if stream else ["error"]
    written = asyncio.run(run())
    assert [r.WhichOneof("response") for r in written] == kinds
    assert written[-1].error.http_status == 500
    assert engine.io_processor.requests == {} and engine.aborted == []


@pytest.mark.parametrize("stream", [False, True])
def test_a_call_cancelled_during_preprocess_leaves_no_seq(serve, stream):
    engine = FakeEngine()
    engine.release.clear()
    servicer = serve(engine)
    request = pb.GenerateRequest(request_id="r", prompt_token_ids=[1, 2], stream=stream)

    async def cancel(call):
        call.cancel()

    _ended(servicer, request, lambda: engine.preprocessed, cancel)
    engine.release.set()

    async def dropped():
        await _until(lambda: engine.made and not engine.io_processor.requests)

    asyncio.run(dropped())
    assert engine.submitted == [] and servicer.live == {}


def test_a_call_cancelled_mid_stream_aborts_its_seq(serve):
    engine = FakeEngine([([5], None)])
    servicer = serve(engine)
    context = Context()
    request = pb.GenerateRequest(request_id="r", prompt_token_ids=[1], stream=True)

    async def run():
        call = asyncio.create_task(servicer.Generate(request, context))
        await _until(lambda: context.written)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call

    asyncio.run(run())
    assert engine.aborted == [1] and engine.io_processor.requests == {}
    assert servicer.live == {}


def test_request_log_records_the_request_and_each_answer(serve, monkeypatch):
    lines = []
    monkeypatch.setattr(
        api_server, "_request_logger", SimpleNamespace(info=lines.append)
    )
    _generate(serve(FakeEngine([([5], None), ([6], "eos")])), stream=True)
    entries = [json.loads(line) for line in lines]
    assert [e["type"] for e in entries] == ["request", "stream_chunk", "response"]
    assert {e["request_id"] for e in entries} == {"r"}
    assert entries[0]["data"]["prompt_token_ids"] == [1, 2, 3]
    assert entries[-1]["data"]["complete"]["finish_reason"] == "eos"


def test_abort_during_preprocess_keeps_the_request_out_of_the_engine(serve):
    engine = FakeEngine([([5], "eos")])
    engine.release.clear()
    servicer = serve(engine)
    request = pb.GenerateRequest(request_id="r", prompt_token_ids=[1], stream=True)

    async def abort(call):
        await servicer.Abort(pb.AbortRequest(request_id="r"), None)
        engine.release.set()

    preprocessing = lambda: engine.preprocessed
    context = _ended(servicer, request, preprocessing, abort, ending=Aborted)
    assert context.written == [] and context.status[0] == grpc.StatusCode.CANCELLED

    async def dropped():
        await _until(lambda: engine.made and not engine.io_processor.requests)

    asyncio.run(dropped())
    assert engine.submitted == [] and servicer.live == {}


SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}}
RESPONSE_FORMAT = json.dumps(
    {"type": "json_schema", "json_schema": {"name": "s", "schema": SCHEMA}}
)


@pytest.fixture
def chat(serve, monkeypatch):
    """`serve` with the chat route's startup state: no reasoning switch, no tool
    parser, the fallback dialect."""
    for name, value in {
        "reasoning_dialect": FALLBACK_DIALECT,
        "reasoning_toggle": None,
        "model_starts_in_reasoning": False,
        "required_tool_channel": None,
        "tool_call_parser_cls": None,
        "synthetic_token_text": None,
        "tokenizer": SimpleNamespace(),
    }.items():
        monkeypatch.setattr(api_server, name, value)
    return serve


def test_generate_admits_a_chat_with_the_fields_the_chat_route_derives(chat):
    engine = FakeEngine([([5], "eos")])
    structured = pb.StructuredOutput(response_format_json=RESPONSE_FORMAT)
    written = _generate(chat(engine), structured_output=structured)
    assert written[-1].complete.finish_reason == "eos"
    params = engine.preprocessed[0][1]
    assert json.loads(params.json_schema) == SCHEMA
    assert params.structured_reasoning_end == ""
    assert len(engine.grammars) == 1  # each rank's grammar prepared
    assert engine.submitted and engine.io_processor.requests == {}


def test_a_prompt_opening_reasoning_suspends_the_grammar_until_its_end(chat):
    engine = FakeEngine([([5], "eos")])
    structured = pb.StructuredOutput(
        response_format_json=RESPONSE_FORMAT, prompt_opens_reasoning=True
    )
    _generate(chat(engine), structured_output=structured)
    params = engine.preprocessed[0][1]
    assert params.structured_reasoning_end == FALLBACK_DIALECT.think_end_marker


def test_a_generate_cancelled_twice_aborts_once_its_structured_seq_is_enqueued(
    chat, monkeypatch
):
    engine, entered, admit, events = (
        FakeEngine(),
        threading.Event(),
        threading.Event(),
        [],
    )

    def add_request(seqs):  # the structured submission, on its thread
        entered.set()
        admit.wait(10)
        events.append("enqueued")

    monkeypatch.setattr(engine.core_mgr, "add_request", add_request)
    monkeypatch.setattr(
        engine.core_mgr, "abort_request", lambda seq_id: events.append("aborted")
    )
    servicer = chat(engine)
    structured = pb.StructuredOutput(response_format_json=RESPONSE_FORMAT)
    request = pb.GenerateRequest(
        request_id="r", prompt_token_ids=[1, 2], structured_output=structured
    )

    async def cancel_twice(call):
        call.cancel()
        await asyncio.sleep(0.05)
        call.cancel()  # as asyncio.run's teardown cancels it again
        threading.Timer(0.3, admit.set).start()

    _ended(servicer, request, entered.is_set, cancel_twice)
    assert events[0] == "enqueued" and "aborted" in events, events


def test_message_declared_tools_reach_the_tool_call_grammar(chat, monkeypatch):
    seen = {}

    async def tool_call_grammar(engine, config, params, channel, **kwargs):
        seen.update(kwargs)

    monkeypatch.setattr(api_server, "tool_call_parser_cls", object)
    monkeypatch.setattr(api_server, "configure_tool_call_grammar", tool_call_grammar)
    top = {"type": "function", "function": {"name": "top", "parameters": {}}}
    declared = {"type": "function", "function": {"name": "own", "parameters": {}}}
    structured = pb.StructuredOutput(
        tools_json=json.dumps([top]), message_tools_json=json.dumps([None, [declared]])
    )
    _generate(chat(FakeEngine([([5], "eos")])), structured_output=structured)
    names = [tool["function"]["name"] for tool in seen["tools"]]
    assert sorted(names) == ["own", "top"]


@pytest.mark.parametrize(
    "fields, message",
    [
        ({"sampling": pb.Sampling(ignore_eos=True)}, "ignore_eos"),
        ({"stop_token_sequences": [v1.TokenIds(ids=[7])]}, "custom stop strings"),
    ],
)
def test_generate_refuses_what_the_chat_route_refuses_with_a_400(chat, fields, message):
    engine = FakeEngine()
    structured = pb.StructuredOutput(response_format_json=RESPONSE_FORMAT)
    error = _error(_generate(chat(engine), structured_output=structured, **fields))
    assert error.http_status == 400 and message in error.message
    assert engine.grammars == [] and engine.preprocessed == []


def test_stops_leave_tool_calls_unconstrained_as_on_the_chat_route(chat, monkeypatch):
    seen = {}

    async def tool_call_grammar(engine, config, params, channel, **kwargs):
        seen.update(kwargs)

    monkeypatch.setattr(api_server, "tool_call_parser_cls", object)
    monkeypatch.setattr(api_server, "configure_tool_call_grammar", tool_call_grammar)
    top = {"type": "function", "function": {"name": "top", "parameters": {}}}
    structured = pb.StructuredOutput(tools_json=json.dumps([top]))
    stops = [v1.TokenIds(ids=[7])]
    _generate(
        chat(FakeEngine([([5], "eos")])),
        structured_output=structured,
        stop_token_sequences=stops,
    )
    assert seen["custom_stops"] is True


@pytest.mark.parametrize(
    "kv, message",
    [
        ({"do_remote_prefill": True, "cache_seed": "9"}, "cache_seed"),
        ({"mrope_position_delta": (1 << 20) + 1}, "mrope_position_delta"),
    ],
)
def test_generate_refuses_handoff_metadata_http_refuses(chat, kv, message):
    engine = FakeEngine()
    structured = pb.StructuredOutput(response_format_json=RESPONSE_FORMAT)
    for fields in ({}, {"structured_output": structured}):
        written = _generate(
            chat(engine), kv_transfer_params_json=json.dumps(kv), **fields
        )
        error = _error(written)
        assert error.http_status == 400 and message in error.message
    assert engine.preprocessed == [] and engine.grammars == []


def test_chat_template_kwargs_must_be_an_object(chat):
    structured = pb.StructuredOutput(chat_template_kwargs_json="[]")
    error = _error(_generate(chat(FakeEngine()), structured_output=structured))
    assert (error.http_status, error.message) == (
        400,
        "chat_template_kwargs must be an object",
    )


def test_grpc_port_refuses_a_tokenizer_with_named_chat_templates(monkeypatch, capsys):
    templates = {"default": "{{ messages }}", "tool_use": "{{ tools }}"}

    def frontend(args):
        monkeypatch.setattr(
            api_server, "tokenizer", SimpleNamespace(chat_template=templates)
        )

    def no_engine(*args, **kwargs):
        raise AssertionError("the engine started")

    monkeypatch.setattr(api_server, "_setup_frontend", frontend)
    monkeypatch.setattr(api_server.EngineArgs, "from_cli_args", no_engine)
    monkeypatch.setattr(sys, "argv", ["atom", "--model", "m", "--grpc-port", "1"])
    with pytest.raises(SystemExit):
        api_server.main()
    error = capsys.readouterr().err
    assert "(default, tool_use); pick one with --chat-template" in error


def _listen(serve, monkeypatch, engine, options=None):
    """`engine` behind a listening gRPC server: its stop and a channel to it, opened
    with `options`."""
    serve(engine)  # api_server's engine; start_grpc_server makes its own servicer
    engine.core_mgr._flush_stream_batch_fn = api_server.flush_stream_batch  # main's
    engine.flush = lambda: engine.core_mgr._flush_stream_batch_fn()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    monkeypatch.setattr(grpc_server.Sequence, "counter", grpc_server.Sequence.counter)
    args = Namespace(host="127.0.0.1", grpc_port=port, model="m")
    stop = grpc_server.start_grpc_server(api_server, args)
    return stop, grpc.insecure_channel(f"127.0.0.1:{port}", options=options)


def test_a_generate_past_4_mib_is_admitted(serve, monkeypatch):
    stop, channel = _listen(serve, monkeypatch, FakeEngine([([5], "eos")]))
    prompt = [1 << 28] * 900_000  # 5 bytes apiece: 4.5 MB
    request = pb.GenerateRequest(request_id="r", prompt_token_ids=prompt)
    assert request.ByteSize() > 4 << 20
    try:
        answer = list(pb_grpc.AtomEngineStub(channel).Generate(request, timeout=30))
        assert [r.WhichOneof("response") for r in answer] == ["complete"]
        assert answer[0].complete.prompt_tokens == len(prompt)
    finally:
        channel.close()
        stop()


def test_shutdown_ends_running_calls_before_it_returns(serve, monkeypatch):
    engine = FakeEngine([([5], None)])  # the seq runs on after its first step
    stop, channel = _listen(serve, monkeypatch, engine)
    request = pb.GenerateRequest(request_id="r", prompt_token_ids=[1], stream=True)
    stub = pb_grpc.AtomEngineStub(channel)
    streaming = stub.Generate(request, timeout=10)
    assert list(next(streaming).chunk.token_ids) == [5]
    engine.release.clear()
    second = pb.GenerateRequest(request_id="r2", prompt_token_ids=[1], stream=True)
    preprocessing = stub.Generate(second, timeout=10)
    for _ in range(500):
        if len(engine.preprocessed) == 2:
            break
        time.sleep(0.01)
    threading.Timer(0.3, engine.release.set).start()
    stop()
    # Before the engine closes: one seq aborted, the other dropped once made.
    assert engine.made == [1, 2] and engine.aborted == [1]
    assert engine.io_processor.requests == {} and engine.submitted[1:] == []
    for call in (streaming, preprocessing):
        with pytest.raises(grpc.RpcError):
            list(call)
    channel.close()


def test_an_aborted_seq_s_last_output_after_shutdown_is_dropped(serve, monkeypatch):
    engine = FakeEngine([([5], None)])  # the seq runs on after its first step
    later = []

    def abort_request(seq_id):  # as the engine: the terminal output comes a step later
        engine.aborted.append(seq_id)
        later.append(engine.running.pop(seq_id))

    engine.core_mgr.abort_request = abort_request
    stop, channel = _listen(serve, monkeypatch, engine)
    request = pb.GenerateRequest(request_id="r", prompt_token_ids=[1], stream=True)
    streaming = pb_grpc.AtomEngineStub(channel).Generate(request, timeout=10)
    assert list(next(streaming).chunk.token_ids) == [5]
    stop()  # its calls end and its loop closes; the engine runs on
    channel.close()
    (seq,) = later
    seq.callback(RequestOutput(seq.id, [], True, "aborted"))
    engine.flush()  # the output thread's flush to a closed loop: dropped, not raised


def test_abort_ends_a_streaming_call_over_the_wire_with_cancelled(serve, monkeypatch):
    engine = FakeEngine([([5], None)])  # the seq runs on after its first step
    stop, channel = _listen(serve, monkeypatch, engine)
    stub = pb_grpc.AtomEngineStub(channel)
    request = pb.GenerateRequest(request_id="r", prompt_token_ids=[1], stream=True)
    try:
        streaming = stub.Generate(request, timeout=30)
        assert list(next(streaming).chunk.token_ids) == [5]
        started = time.monotonic()
        stub.Abort(pb.AbortRequest(request_id="r"), timeout=10)
        with pytest.raises(grpc.RpcError) as ended:
            list(streaming)
        assert ended.value.code() == grpc.StatusCode.CANCELLED  # not its deadline
        assert time.monotonic() - started < 10
    finally:
        channel.close()
        stop()
    assert engine.aborted == [1] and engine.io_processor.requests == {}


# A client that pings every second, also with no call open.
PINGS = [
    ("grpc.keepalive_time_ms", 1000),
    ("grpc.keepalive_permit_without_calls", 1),
    ("grpc.http2.max_pings_without_data", 0),
]


def test_a_quiet_call_outlives_a_client_s_keepalive_pings(serve, monkeypatch):
    # atomesh's client pings every 30 s, also while its calls carry no data (a
    # Session's requests waiting on a long prefill). gRPC core's server defaults
    # answer the third such ping with GOAWAY too_many_pings, ending every call on
    # the connection. Scaled down here: an interval of 0.5 s, a ping a second, five
    # of them on a quiet call, with the server's strikes still counting.
    monkeypatch.setattr(grpc_server, "MIN_PING_INTERVAL_MS", 500)
    engine = FakeEngine([([5], None)])  # the seq runs on after its first step
    stop, channel = _listen(serve, monkeypatch, engine, options=PINGS)
    stub = pb_grpc.AtomEngineStub(channel)
    request = pb.GenerateRequest(request_id="r", prompt_token_ids=[1], stream=True)
    try:
        streaming = stub.Generate(request, timeout=30)
        assert list(next(streaming).chunk.token_ids) == [5]
        time.sleep(5.5)
        engine.step([6], "eos")
        rest = list(streaming)
        assert rest[-1].complete.finish_reason == "eos"
    finally:
        channel.close()
        stop()
    assert engine.io_processor.requests == {}


def test_a_connection_without_a_call_outlives_a_client_s_keepalive_pings(
    serve, monkeypatch
):
    # Between requests atomesh's connection has no call open, and still pings.
    monkeypatch.setattr(grpc_server, "MIN_PING_INTERVAL_MS", 500)
    engine = FakeEngine()
    engine.core_mgr.is_healthy = lambda: True
    stop, channel = _listen(serve, monkeypatch, engine, options=PINGS)
    stub = pb_grpc.AtomEngineStub(channel)
    dropped = []
    watch = dropped.append
    try:
        assert stub.HealthCheck(pb.HealthCheckRequest(), timeout=10).healthy
        channel.subscribe(watch)
        time.sleep(5.5)
        idle = (
            grpc.ChannelConnectivity.IDLE,
            grpc.ChannelConnectivity.TRANSIENT_FAILURE,
        )
        assert not [state for state in dropped if state in idle]
    finally:
        channel.unsubscribe(watch)
        channel.close()
        stop()


def test_model_info_leaves_an_absent_chat_template_unset(serve, monkeypatch):
    engine = FakeEngine()
    engine.config.end_token_ids = [2]
    servicer = serve(engine)
    monkeypatch.setattr(api_server, "tokenizer", SimpleNamespace(chat_template=None))
    info = asyncio.run(servicer.GetModelInfo(pb.GetModelInfoRequest(), None))
    assert not info.HasField("chat_template") and list(info.eos_token_ids) == [2]


def test_model_info_names_atoms_own_tool_call_format_and_reasoning_end(
    serve, monkeypatch
):
    engine = FakeEngine()
    engine.config.end_token_ids = [2]
    monkeypatch.setattr(api_server, "tokenizer", SimpleNamespace(chat_template=None))
    monkeypatch.setattr(api_server, "tool_call_parser_cls", PARSERS_BY_NAME["qwen"])
    monkeypatch.setattr(api_server, "reasoning_dialect", DIALECTS[1])  # MiniMax-M3's
    info = asyncio.run(serve(engine).GetModelInfo(pb.GetModelInfoRequest(), None))
    assert info.tool_call_format == "qwen"
    assert info.reasoning_end_marker == DIALECTS[1].think_end_marker
    monkeypatch.setattr(api_server, "tool_call_parser_cls", None)
    monkeypatch.setattr(api_server, "reasoning_dialect", None)
    info = asyncio.run(serve(engine).GetModelInfo(pb.GetModelInfoRequest(), None))
    assert not info.HasField("tool_call_format")
    assert not info.HasField("reasoning_end_marker")


@pytest.mark.parametrize(
    "encoder, usage_on_finish", [(None, False), ("encoding_dsv41", True)]
)
def test_model_info_places_streamed_usage_as_the_encoder_does(
    serve, monkeypatch, encoder, usage_on_finish
):
    engine = FakeEngine()
    engine.config.end_token_ids = [2]
    monkeypatch.setattr(api_server, "tokenizer", SimpleNamespace(chat_template=None))
    encoder = encoder and SimpleNamespace(name=encoder)
    monkeypatch.setattr(api_server, "custom_message_encoder", encoder)
    info = asyncio.run(serve(engine).GetModelInfo(pb.GetModelInfoRequest(), None))
    assert info.usage_on_finish is usage_on_finish


def test_model_info_says_how_a_reply_starts_in_reasoning(serve, monkeypatch):
    engine = FakeEngine()
    engine.config.end_token_ids = [2]
    monkeypatch.setattr(api_server, "tokenizer", SimpleNamespace(chat_template=None))
    info = asyncio.run(serve(engine).GetModelInfo(pb.GetModelInfoRequest(), None))
    assert not info.HasField("implicit_reasoning_opener")
    assert info.reasoning_toggle_json == ""
    # DeepSeek-R1's template closes a <think> it never opens.
    monkeypatch.setattr(api_server, "model_starts_in_reasoning", True)
    monkeypatch.setattr(api_server, "reasoning_dialect", FALLBACK_DIALECT)
    monkeypatch.setattr(api_server, "reasoning_toggle", ("thinking", False, True))
    info = asyncio.run(serve(engine).GetModelInfo(pb.GetModelInfoRequest(), None))
    assert info.implicit_reasoning_opener == FALLBACK_DIALECT.prompt_open_marker
    assert json.loads(info.reasoning_toggle_json) == ["thinking", False, True]


def test_server_info_carries_the_kv_event_sources_body(serve, monkeypatch):
    engine = FakeEngine()
    sources = {"0": {"endpoint": "tcp://*:5557", "topic": "kv", "block_size": 16}}
    engine.core_mgr.kv_event_sources = sources
    monkeypatch.setattr(api_server, "kv_transfer_info_body", dict)
    monkeypatch.setattr(api_server, "server_info_body", dict)
    servicer = serve(engine)
    info = asyncio.run(servicer.GetServerInfo(pb.GetServerInfoRequest(), None))
    assert json.loads(info.kv_event_sources_json) == sources


def _envelope(message) -> v1.Envelope:
    return v1.Envelope.FromString(message[0])


def _submit(prompt=(1, 2), ignore_eos=False, **fields):
    """A SubmitRequest of seq_id 1: Generate's sampling fields, and structured ones."""
    sampling = {k: v for k, v in fields.items() if k in frames.SAMPLING_FIELDS}
    structured = {k: v for k, v in fields.items() if k in frames.STRUCTURED_FIELDS}
    assert len(sampling) + len(structured) == len(fields), fields
    return frames.SubmitRequest(
        seq_id=1,
        prompt_token_ids=list(prompt),
        sampling=sampling,
        ignore_eos=ignore_eos,
        structured={**frames.unstructured(), **structured},
    )


def _submitting(servicer, session, request, received=0.0):
    """`servicer._submit` of `request` entered into `session`, its admission begun."""
    submission = session.enter(request, received)
    submission.state = grpc_session.State.PREPARING
    return servicer._submit(session, submission)


def _chained(tokens, size=2, fingerprint=None) -> frames.SubmitRequest:
    """A SubmitRequest of `tokens` with the chain a router hashed by `size`."""
    ids = array.array("i", tokens)
    hashes = array.array(
        "Q", prefix_hash.chained_block_hashes(ids, size, 0, len(ids) // size, -1)
    )
    if fingerprint is None:
        fingerprint = prefix_hash._xxh64(memoryview(ids))
    chain = frames.PromptChain(
        PrefixBlockHashes(size, -1, len(ids), hashes.tobytes()), fingerprint
    )
    return replace(_submit(), prompt_token_ids=ids, prompt_hash_chain=chain)


@pytest.fixture
def router_hashes(monkeypatch):
    """A server that reads its Session clients' hash chains: ones it trusts, which
    is not the default."""
    monkeypatch.setenv("ATOM_GRPC_ROUTER_PREFIX_HASH", "1")


def _preprocessed_prompt(serve, request):
    """What `preprocess` is given as the prompt of `request`, submitted to a Session."""
    engine = FakeEngine([([5], "eos")])
    servicer = serve(engine)
    session = servicer.sessions.open()

    async def submitted():
        await _submitting(servicer, session, request, 0.0)
        for _ in range(5):  # the step's delivery, run on this loop
            await asyncio.sleep(0)

    asyncio.run(submitted())
    ((prompt, _, _),) = engine.preprocessed
    assert engine.io_processor.requests == {} and engine.aborted == []
    return prompt


def test_a_session_request_reaches_the_engine_under_its_routers_id(serve):
    """The routing events of its rank (kv_events) name it by the id it came with."""
    engine = FakeEngine([([5], "eos")])
    servicer = serve(engine)
    session = servicer.sessions.open()
    add, seen = engine.core_mgr.add_request, []

    def add_request(seqs):  # what each seq carries as the engine takes it
        seen.extend(getattr(seq, "routed_request_id", None) for seq in seqs)
        add(seqs)

    engine.core_mgr.add_request = add_request

    async def submitted():
        await _submitting(servicer, session, replace(_submit(), request_id="req-7"))
        for _ in range(5):
            await asyncio.sleep(0)

    asyncio.run(submitted())
    assert seen == ["req-7"]


def test_the_routers_hash_chain_reaches_preprocess_with_its_prompt(
    serve, router_hashes
):
    request = _chained([7, 8, 9, 10, 11])
    prompt = _preprocessed_prompt(serve, request)
    assert isinstance(prompt, grpc_server.PrefixEncoding)
    assert prompt.token_ids is request.prompt_token_ids
    assert prompt.block_hashes is request.prompt_hash_chain.block_hashes


def test_a_hash_chain_of_other_ids_is_dropped_not_shipped(serve, router_hashes, caplog):
    request = _chained([7, 8, 9, 10, 11], fingerprint=1)
    with caplog.at_level("WARNING", logger="atom"):
        prompt = _preprocessed_prompt(serve, request)
    assert prompt is request.prompt_token_ids
    assert "prompt_hash_chain is not of its prompt" in caplog.text


def test_a_hash_chain_is_dropped_when_the_prompt_is_not_the_one_sent(
    serve, router_hashes
):
    # The ids come from kv_transfer_params, not from the buffer the chain was hashed of.
    kv = {"do_remote_prefill": True, "prompt_token_ids": [1, 2, 3]}
    request = replace(
        _chained([7, 8, 9, 10, 11]), prompt_token_ids=None, kv_transfer_params=kv
    )
    assert _preprocessed_prompt(serve, request) == [1, 2, 3]


def _shipping(engine, size=2):
    """`engine`, its preprocess shipping each seq's chain by `size` as LLMEngine's does:
    the PrefixEncoding's block hashes where they fit, else ones hashed there."""
    make = engine.io_processor.preprocess

    def preprocess(prompt, *args, **kwargs):
        seq = make(prompt, *args, **kwargs)
        sent = prompt if isinstance(prompt, grpc_server.PrefixEncoding) else None
        seq.token_ids = array.array("i", sent.token_ids if sent else prompt)
        seq.num_prompt_tokens, seq.cache_seed = len(seq.token_ids), -1
        hashes = None if sent is None else sent.block_hashes
        prefix_hash.ship_prompt_hash_chain(seq, size, block_hashes=hashes)
        return seq

    engine.io_processor.preprocess = preprocess
    return engine


def _counted(serve, *requests, size=2) -> dict:
    """The servicer's Session counts once it has run `requests`, the engine shipping
    chains by `size`."""
    servicer = serve(_shipping(FakeEngine([([5], "eos")]), size))
    session = servicer.sessions.open()

    async def submitted():
        for seq_id, request in enumerate(requests):
            await _submitting(servicer, session, replace(request, seq_id=seq_id), 0.0)
        for _ in range(5):  # the step's delivery, run on this loop
            await asyncio.sleep(0)

    asyncio.run(submitted())
    return {name: n for name, n in servicer.sessions.counts.items() if n}


def test_the_session_counts_the_chains_it_ships_and_those_hashed_here(
    serve, router_hashes
):
    ids = [7, 8, 9, 10, 11]
    fits = _chained(ids)
    # A prompt that fills no block: the chain its router sends has no hashes.
    short = _chained([7])
    assert short.prompt_hash_chain.block_hashes.num_blocks == 0
    assert _counted(serve, fits, fits, short, _submit()) == {
        "requests": 4,
        "prompt_chains_shipped": 3,
    }
    # Not of its prompt, hashed by another block size than the engine ships by, or
    # sent for ids the request does not run: each is hashed here, and counted so.
    other_ids = _chained(ids, fingerprint=1)
    other_size = _chained(ids, size=1)
    kv = {"do_remote_prefill": True, "prompt_token_ids": [1, 2, 3]}
    replaced = replace(_chained(ids), prompt_token_ids=None, kv_transfer_params=kv)
    assert _counted(serve, other_ids, other_size, replaced, fits) == {
        "requests": 4,
        "prompt_chains_shipped": 1,
        "prompt_chains_hashed_here": 3,
    }


def _forged(tokens, size=2) -> frames.SubmitRequest:
    """`_chained(tokens)` whose second link is another prompt's hash, under the
    fingerprint of `tokens`: the server's check of that fingerprint passes it."""
    request = _chained(tokens, size)
    sent = request.prompt_hash_chain.block_hashes
    hashes = sent.as_array()
    other = _chained([1] * len(tokens), size).prompt_hash_chain.block_hashes
    hashes[1] = other.as_array()[1]
    forged = PrefixBlockHashes(size, sent.seed, sent.num_tokens, hashes.tobytes())
    chain = request.prompt_hash_chain._replace(block_hashes=forged)
    return replace(request, prompt_hash_chain=chain)


@pytest.mark.parametrize("make", [_chained, _forged])
def test_a_clients_hash_chain_is_not_read_by_default(serve, monkeypatch, make):
    # No check made of a chain tells every forged link (the server checks the
    # fingerprint, the engine three links), so one is read only from clients the
    # server is told to trust: by default the ids alone reach preprocess, which
    # hashes them, and the request counts as hashed here.
    monkeypatch.delenv("ATOM_GRPC_ROUTER_PREFIX_HASH", raising=False)
    request = make([7, 8, 9, 10, 11, 12, 13, 14])
    assert _preprocessed_prompt(serve, request) is request.prompt_token_ids
    assert _counted(serve, request) == {
        "requests": 1,
        "prompt_chains_hashed_here": 1,
    }


def test_a_trusting_server_ships_a_forged_link_as_it_was_sent(serve, router_hashes):
    # What ATOM_GRPC_ROUTER_PREFIX_HASH=1 takes on its client's word.
    request = _forged([7, 8, 9, 10, 11, 12, 13, 14])
    prompt = _preprocessed_prompt(serve, request)
    assert prompt.block_hashes is request.prompt_hash_chain.block_hashes
    assert _counted(serve, request) == {"requests": 1, "prompt_chains_shipped": 1}


def test_a_chain_is_shipped_only_as_the_one_its_client_sent():
    sent = _chained([7, 8, 9, 10, 11]).prompt_hash_chain
    hashes = sent.block_hashes

    def shipped(**changed):
        chain = {
            "hash_block_size": hashes.block_size,
            "cache_seed": hashes.seed,
            "num_prompt_tokens": hashes.num_tokens,
            "fingerprint": sent.fingerprint,
            "hashes": hashes.as_array(),
        }
        chain = prefix_hash.ShippedChain(**{**chain, **changed})
        return grpc_session._ships(sent, SimpleNamespace(prompt_hash_chain=chain))

    assert shipped()
    assert not shipped(hash_block_size=4)
    assert not shipped(cache_seed=3)
    assert not shipped(num_prompt_tokens=6)
    assert not shipped(fingerprint=1)
    # A frontend that ships no chain, and a seq made without one.
    assert not grpc_session._ships(sent, SimpleNamespace(prompt_hash_chain=None))
    assert not grpc_session._ships(sent, SimpleNamespace())


def test_server_info_carries_the_session_counts(serve, monkeypatch, router_hashes):
    monkeypatch.setattr(api_server, "kv_transfer_info_body", dict)
    monkeypatch.setattr(api_server, "server_info_body", dict)
    engine = _shipping(FakeEngine([([5], "eos")]))
    engine.core_mgr.kv_event_sources = {}
    servicer = serve(engine)
    session = servicer.sessions.open()

    async def served():
        await _submitting(servicer, session, _chained([7, 8, 9, 10, 11]), 0.0)
        for _ in range(5):  # the step's delivery, run on this loop
            await asyncio.sleep(0)
        return await servicer.GetServerInfo(pb.GetServerInfoRequest(), None)

    counts = json.loads(asyncio.run(served()).server_info_json)["session_counts"]
    assert set(counts) == set(grpc_session.COUNTS)
    assert (counts["requests"], counts["prompt_chains_shipped"]) == (1, 1)


def _completed_kv(serve, sent, returned, counts=None):
    """The kv_transfer_params_output in the Completions item of a Session request sent
    with kv_transfer_params `sent`, whose engine finishes it with `returned`; `counts`
    takes the servicer's Session counts that are not 0."""
    engine = FakeEngine()

    def add_request(seqs):
        output = RequestOutput(seqs[0].id, [5], True, "eos", returned)
        seqs[0].callback(output)
        engine.flush()

    engine.core_mgr.add_request = add_request
    servicer = serve(engine)
    session = servicer.sessions.open()
    request = replace(_submit(), kv_transfer_params=sent)

    async def submitted():
        await _submitting(servicer, session, request, 0.0)
        for _ in range(5):  # the step's delivery, run on this loop
            await asyncio.sleep(0)

    asyncio.run(submitted())
    if counts is not None:
        counts.update((k, n) for k, n in servicer.sessions.counts.items() if n)
    messages = []
    while not session.outbox.empty():
        messages.append(_envelope(session.outbox.get_nowait()))
    (done,) = messages[-1].completions.items
    assert done.leave_reason == "eos"
    if not done.HasField("kv_transfer_params_output"):
        return None
    return frames._get_value(done.kv_transfer_params_output)


BLOCK_TABLE = {"remote_block_ids": [3, 4, 5], "remote_engine_id": "e", "tp_size": 8}


def test_a_prefill_requests_kv_output_goes_in_its_completion(serve):
    sent = {"do_remote_decode": True, "do_remote_prefill": False}
    assert _completed_kv(serve, sent, dict(BLOCK_TABLE)) == BLOCK_TABLE
    assert _completed_kv(serve, None, dict(BLOCK_TABLE)) == BLOCK_TABLE


def test_a_decode_requests_own_block_table_stays_at_its_instance(serve, monkeypatch):
    sent = {"do_remote_prefill": True, "remote_block_ids": [1, 2]}
    assert _completed_kv(serve, dict(sent), dict(BLOCK_TABLE)) is None
    assert _completed_kv(serve, dict(sent), None) is None
    monkeypatch.setenv("ATOM_GRPC_DECODE_KV_OUTPUT", "1")
    assert _completed_kv(serve, dict(sent), dict(BLOCK_TABLE)) == BLOCK_TABLE


def test_the_session_counts_the_kv_outputs_it_returns_and_those_it_withholds(serve):
    prefill, decode = {"do_remote_decode": True}, {"do_remote_prefill": True}
    counts = {}
    _completed_kv(serve, prefill, dict(BLOCK_TABLE), counts)
    assert counts == {"requests": 1, "kv_outputs": 1}
    counts = {}
    _completed_kv(serve, decode, dict(BLOCK_TABLE), counts)
    assert counts == {"requests": 1, "decode_kv_outputs_withheld": 1}
    counts = {}
    _completed_kv(serve, decode, None, counts)  # it returned none to withhold
    assert counts == {"requests": 1}


def test_session_token_times_are_taken_as_the_engine_delivers_them(serve, monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(grpc_server, "time", SimpleNamespace(time=lambda: clock.now))
    engine = FakeEngine()

    def add_request(seqs):  # the steps end at 1 s and 2 s; the loop reads them at 10 s
        for now, tokens, reason in ((1.0, [5], None), (2.0, [6, 7], "eos")):
            clock.now = now
            seqs[0].callback(
                RequestOutput(seqs[0].id, tokens, reason is not None, reason)
            )
            engine.flush()
        clock.now = 10.0

    engine.core_mgr.add_request = add_request
    servicer = serve(engine)
    session = servicer.sessions.open()

    async def submitted():
        await _submitting(servicer, session, _submit(), 0.0)
        for _ in range(5):  # the steps' deliveries, run on this loop
            await asyncio.sleep(0)

    asyncio.run(submitted())
    messages = [_envelope(session.outbox.get_nowait()) for _ in range(3)]
    (done,) = messages[-1].completions.items
    assert (done.first_token_time, done.leave_time) == (1.0, 2.0)


def test_a_session_request_arrives_when_read_not_when_admitted(serve, monkeypatch):
    clock = SimpleNamespace(now=1.0)
    monkeypatch.setattr(grpc_server, "time", SimpleNamespace(time=lambda: clock.now))
    monkeypatch.setattr(grpc_session, "ADMISSIONS", 1)  # B waits for A
    engine = FakeEngine([([5], "eos")])
    engine.release.clear()  # A holds the cap in preprocess
    preprocess = engine.io_processor.preprocess

    def preprocessed(*args, **kwargs):  # the engine's clock: 5 s, once released
        seq = preprocess(*args, **kwargs)
        seq.arrive_time = clock.now
        return seq

    engine.io_processor.preprocess = preprocessed
    servicer = serve(engine)
    ended = asyncio.Event()

    async def client():
        yield pb.Frames(frames=_submit_batch((3, "a", [1]), (4, "b", [2])))
        await ended.wait()

    async def admitted_late():
        call = servicer.Session(client(), Context())
        await anext(call)  # Ready
        await _until(lambda: engine.preprocessed)
        clock.now = 5.0
        engine.release.set()
        done = []
        while len(done) < 2:
            body = _envelope((await asyncio.wait_for(anext(call), 5)).frames)
            done += body.completions.items
        ended.set()
        await call.aclose()
        return done

    done = asyncio.run(admitted_late())
    assert sorted((c.seq_id, c.arrive_time, c.leave_time) for c in done) == [
        (3, 1.0, 5.0),
        (4, 1.0, 5.0),
    ]


def test_the_session_serves_greedy_n_above_1_as_one_and_refuses_sampled(serve):
    engine = FakeEngine()
    servicer = serve(engine)
    session = servicer.sessions.open()
    with pytest.raises(ValueError, match="n above 1"):
        asyncio.run(_submitting(servicer, session, _submit(n=2, temperature=1.0), 0.0))
    assert engine.preprocessed == []
    # Greedy siblings would all be the same reply: one is served, as Generate does.
    asyncio.run(_submitting(servicer, session, _submit(n=2, temperature=0.0), 0.0))
    assert len(engine.preprocessed) == 1


@pytest.mark.parametrize(
    "structured",
    [{"json_schema": '{"type": "object"}'}, {"structured_tool_format": "dsml"}],
)
@pytest.mark.parametrize(
    "custom", [{"stops": [[7]]}, {"ignore_eos": True}], ids=["stops", "ignore_eos"]
)
def test_a_structured_session_request_with_custom_stops_is_refused(
    serve, structured, custom
):
    """As Generate and PrepareStructuredOutput refuse them, with the chat route's 400."""
    engine = FakeEngine()
    servicer = serve(engine)
    session = servicer.sessions.open()
    request = _submit(ignore_eos=custom.get("ignore_eos", False), **structured)
    request.stop_token_sequences = custom.get("stops", [])
    with pytest.raises(ValueError, match="ignore_eos or custom stop strings") as error:
        asyncio.run(_submitting(servicer, session, request, 0.0))
    assert grpc_server._rejected(1, error.value).code == v1.RejectedRequest.INVALID
    assert engine.preprocessed == [] and engine.grammars == []


def test_the_session_holds_a_required_call_only_to_the_server_s_channel(
    serve, monkeypatch
):
    own = RequiredChannel((5,), (6, 7), 1, (2,))
    monkeypatch.setattr(api_server, "required_tool_channel", own)
    engine = FakeEngine()
    servicer = serve(engine)
    session = servicer.sessions.open()
    forged = RequiredChannel((1,), (3,), 1, (-1,))
    with pytest.raises(ValueError, match="required_channel"):
        asyncio.run(
            _submitting(servicer, session, _submit(required_channel=forged), 0.0)
        )
    assert engine.preprocessed == []
    asyncio.run(_submitting(servicer, session, _submit(required_channel=own), 0.0))
    assert len(engine.preprocessed) == 1


def _running(engine, session, request):
    """`request` as a Submission the engine runs, its seq made as preprocess makes it."""
    submission = session.enter(request, 0.0)
    submission.state = grpc_session.State.PREPARING
    seq = SimpleNamespace(id=submission.engine_id, num_prompt_tokens=2, arrive_time=0)
    submission.seq = engine.io_processor.requests[seq.id] = seq
    session.started(submission)
    return submission


def test_a_session_grammar_failure_is_rejected_as_internal(serve):
    engine = FakeEngine()
    session = serve(engine).sessions.open()
    submission = _running(engine, session, _submit())
    output = RequestOutput(submission.engine_id, [], True, "structured_output_error")
    session.put((output, 0.0))
    session.flush()
    rejected = _envelope(session.outbox.get_nowait()).rejected.items
    assert [(r.seq_id, r.code) for r in rejected] == [(1, v1.RejectedRequest.INTERNAL)]
    assert session.outbox.empty() and engine.io_processor.requests == {}


def test_a_session_request_the_server_ended_is_rejected_as_overloaded(serve):
    # A weight cache daemon's stop: no Completions item a client reads as `stop`.
    engine = FakeEngine()
    session = serve(engine).sessions.open()
    submission = _running(engine, session, _submit())
    why = "other weights are loaded"
    output = RequestOutput(submission.engine_id, [], True, "server_abort: " + why)
    session.put((output, 0.0))
    session.flush()
    (rejected,) = _envelope(session.outbox.get_nowait()).rejected.items
    assert (rejected.seq_id, rejected.code) == (1, v1.RejectedRequest.OVERLOADED)
    assert rejected.reason.endswith(why) and session.outbox.empty()
    assert engine.io_processor.requests == {} and engine.aborted == []


def test_a_session_completion_counts_the_cached_tokens_the_engine_reports(serve):
    engine = FakeEngine()
    session = serve(engine).sessions.open()
    submission = _running(engine, session, _submit())
    for tokens, finished, cached in (([5], False, 1), ([6], True, 0)):
        reason = "eos" if finished else None
        output = RequestOutput(
            submission.engine_id, tokens, finished, reason, num_cached_tokens=cached
        )
        session.put((output, 0.0))
        session.flush()
    bodies = [_envelope(session.outbox.get_nowait()) for _ in range(3)]
    assert [b.WhichOneof("body") for b in bodies] == ["stream", "stream", "completions"]
    (done,) = bodies[-1].completions.items
    # The engine's count, as Generate's stream reports it, not the whole prompt.
    assert (done.num_prompt_tokens, done.num_cached_tokens) == (2, 1)


@pytest.mark.parametrize(
    "given",
    [
        {},
        {"temperature": 0.5, "top_k": 3, "top_p": 0.9, "max_tokens": 7},
        {"n": 3, "temperature": 0.0},  # greedy siblings collapse to one
    ],
)
def test_the_session_admits_sampling_as_generate_does(serve, given):
    engine = FakeEngine()
    servicer = serve(engine)
    request = pb.GenerateRequest(request_id="r", sampling=pb.Sampling(**given))
    generate, _, _ = servicer._generate_admission(request)
    asyncio.run(_submitting(servicer, servicer.sessions.open(), _submit(**given)))
    ((_, session_params, _),) = engine.preprocessed
    assert session_params == generate


def test_the_session_refuses_sampling_with_generate_s_message(serve):
    servicer = serve(FakeEngine())
    request = pb.GenerateRequest(request_id="r", sampling=pb.Sampling(top_p=2.0))
    with pytest.raises(ValueError) as generate:
        servicer._generate_admission(request)
    session = servicer.sessions.open()
    with pytest.raises(ValueError) as refused:
        asyncio.run(_submitting(servicer, session, _submit(top_p=2.0)))
    assert str(refused.value) == str(generate.value)


def test_a_session_ended_during_preprocess_leaves_no_seq(serve):
    engine = FakeEngine()
    engine.release.clear()
    servicer = serve(engine)
    session = servicer.sessions.open()

    async def end_while_preprocessing():
        submit = asyncio.create_task(_submitting(servicer, session, _submit(), 0.0))
        await _until(lambda: engine.preprocessed)
        submit.cancel()
        with pytest.raises(asyncio.CancelledError):
            await submit
        engine.release.set()
        await _until(lambda: engine.made and not engine.io_processor.requests)

    asyncio.run(end_while_preprocessing())
    assert engine.submitted == [] and session.live == {}


def test_a_session_ended_during_preprocess_keeps_its_window_until_the_seq_drops(serve):
    engine = FakeEngine()
    engine.release.clear()
    servicer = serve(engine)
    session = servicer.sessions.open()
    window = session.window

    async def end_while_preprocessing():
        submit = asyncio.create_task(_submitting(servicer, session, _submit(), 0.0))
        await _until(lambda: engine.preprocessed)
        submit.cancel()  # as the Session RPC ends: its reader cancelled, then close
        with pytest.raises(asyncio.CancelledError):
            await submit
        session.close()
        held = window not in servicer.sessions.free
        engine.release.set()
        await _until(lambda: engine.made and not engine.io_processor.requests)
        return held

    assert asyncio.run(end_while_preprocessing())
    assert window in servicer.sessions.free and session.window is None


def test_a_submission_cancelled_once_it_reached_the_engine_holds_its_window(
    serve, monkeypatch
):
    engine, entered, admit = FakeEngine(), threading.Event(), threading.Event()
    servicer = serve(engine)
    sessions = servicer.sessions
    session = sessions.open()
    window = session.window
    sessions.free.clear()  # every other window held: a next Session needs this one

    def add_request(seqs):  # the structured admission, on its thread
        entered.set()
        admit.wait(10)
        engine.running.update((seq.id, seq) for seq in seqs)

    monkeypatch.setattr(engine.core_mgr, "add_request", add_request)
    # The engine ends an aborted seq at its next step, not at once.
    monkeypatch.setattr(engine.core_mgr, "abort_request", engine.aborted.append)

    async def cancel_then_resubmit():
        request = _submit(json_schema='{"type": "object"}')
        submit = asyncio.create_task(_submitting(servicer, session, request, 0.0))
        await asyncio.to_thread(entered.wait, 10)
        submit.cancel()  # as the Session RPC ends: its reader cancelled, then close
        session.close()
        admit.set()
        with pytest.raises(asyncio.CancelledError):
            await submit
        reopened = sessions.open()  # before the abort's end: no window
        (seq,) = engine.running.values()
        seq.callback(RequestOutput(seq.id, [], True, "aborted"))
        engine.flush()
        await _until(lambda: window in sessions.free)
        return reopened

    assert asyncio.run(cancel_then_resubmit()) is None
    assert engine.aborted and engine.io_processor.requests == {}
    assert sessions.open().window == window


def test_engine_ids_are_not_reused_by_a_client_seq_id_or_a_windows_next_session(
    serve,
):
    # CoreManager's finished-seq message may still name a completed request's id
    # after the client reads its Completions and sends its seq_id again.
    engine = FakeEngine([([5], "eos")])
    servicer = serve(engine)
    sessions = servicer.sessions
    sessions.free = deque([sessions.free[0]])  # one window, for both Sessions

    async def submit_seq_id_1_twice(session):
        for _ in range(2):
            await _submitting(servicer, session, _submit(), 0.0)
            await _until(lambda: not session.live)
        session.close()

    asyncio.run(submit_seq_id_1_twice(sessions.open()))
    asyncio.run(submit_seq_id_1_twice(sessions.open()))
    engine_ids = [seq.id for seq in engine.submitted]
    assert len(set(engine_ids)) == 4


def test_a_client_that_stops_reading_fails_its_session_past_the_outbox_bound(
    serve, monkeypatch
):
    monkeypatch.setattr(grpc_session, "OUTBOX", 2)
    engine = FakeEngine([([5], None)])  # the request runs on, a message per step
    servicer = serve(engine)
    open_session, opened = servicer.sessions.open, []

    def record_open():
        opened.append(open_session())
        return opened[-1]

    monkeypatch.setattr(servicer.sessions, "open", record_open)

    class Context:
        def invocation_metadata(self):
            return ()

        async def abort(self, code, details):
            self.code, self.details = code, details
            raise grpc.RpcError()

    async def client():
        await asyncio.Event().wait()  # sends nothing more, ends never
        yield

    async def stop_reading():
        context = Context()
        call = servicer.Session(client(), context)
        assert _envelope(list((await anext(call)).frames)).WhichOneof("body") == "ready"
        session = opened[0]
        await _submitting(servicer, session, _submit(), 0.0)
        await _until(lambda: session.outbox.qsize() == 1)
        seq = engine.running[next(iter(session.by_engine))]
        for _ in range(2):  # the engine's next steps, which the client does not read
            seq.callback(RequestOutput(seq.id, [6], False))
            engine.flush()
        await _until(lambda: session.failed is not None)
        with pytest.raises(grpc.RpcError):
            await anext(call)  # its messages dropped: the failure is all that is left
        return context

    context = asyncio.run(stop_reading())
    assert context.code == grpc.StatusCode.RESOURCE_EXHAUSTED
    assert "left 2 Session messages unread" in context.details
    assert engine.running == {} and engine.aborted  # its request aborted


def test_a_failed_session_admits_no_submission_still_in_preprocess(serve, monkeypatch):
    monkeypatch.setattr(grpc_session, "OUTBOX", 0)  # its next message fails it
    engine = FakeEngine([([5], None)])
    engine.release.clear()
    servicer = serve(engine)
    open_session, opened = servicer.sessions.open, []
    monkeypatch.setattr(
        servicer.sessions, "open", lambda: opened.append(open_session()) or opened[-1]
    )

    async def client():
        yield pb.Frames(frames=_submit_batch((3, "a", [1, 2])))
        await asyncio.Event().wait()

    async def fail_during_preprocess():
        call = servicer.Session(client(), Context())
        await anext(call)  # Ready
        await _until(lambda: engine.preprocessed)
        opened[0].send([b"a step the client does not read"])
        engine.release.set()
        await _until(lambda: engine.made and not engine.io_processor.requests)
        await call.aclose()
        return opened[0]

    session = asyncio.run(fail_during_preprocess())
    assert session.failed is not None and session.live == {}
    assert engine.submitted == []


def test_a_session_failed_in_structured_admission_aborts_once_its_seq_is_enqueued(
    serve, monkeypatch
):
    monkeypatch.setattr(grpc_session, "OUTBOX", 0)  # its next message fails it
    engine, entered, admit, events = (
        FakeEngine(),
        threading.Event(),
        threading.Event(),
        [],
    )
    servicer = serve(engine)
    open_session, opened = servicer.sessions.open, []
    monkeypatch.setattr(
        servicer.sessions, "open", lambda: opened.append(open_session()) or opened[-1]
    )

    def add_request(seqs):  # the structured admission, on its thread
        entered.set()
        admit.wait(10)
        events.append("enqueued")

    monkeypatch.setattr(engine.core_mgr, "add_request", add_request)
    monkeypatch.setattr(
        engine.core_mgr, "abort_request", lambda seq_id: events.append("aborted")
    )

    class Context:
        def invocation_metadata(self):
            return ()

        async def abort(self, code, details):
            raise grpc.RpcError()

    async def client():
        batch = _submit_batch((3, "a", [1, 2]))
        envelope = v1.Envelope.FromString(batch[0])
        envelope.submit.requests[0].sampling.json_schema = '{"type": "object"}'
        yield pb.Frames(frames=[envelope.SerializeToString(), *batch[1:]])
        await asyncio.Event().wait()

    async def fail_during_admission():
        call = servicer.Session(client(), Context())
        await anext(call)  # Ready
        await asyncio.to_thread(entered.wait, 10)
        opened[0].send([b"a step the client does not read"])  # cancels the reader
        await asyncio.sleep(0.05)  # which settles its submission
        with pytest.raises(grpc.RpcError):
            await anext(call)  # the call ends
        admit.set()
        with pytest.raises(asyncio.CancelledError):
            await opened[0].reader  # its submission settled, then aborted

    asyncio.run(fail_during_admission())
    # Still in admission when close() ran: aborted once it was enqueued, not before.
    assert events == ["enqueued", "aborted"]


def test_an_abort_is_applied_while_a_submission_is_in_admission(serve, monkeypatch):
    engine, entered, admit = (
        FakeEngine([([5], None)]),
        threading.Event(),
        threading.Event(),
    )
    servicer = serve(engine)
    open_session, opened = servicer.sessions.open, []
    monkeypatch.setattr(
        servicer.sessions, "open", lambda: opened.append(open_session()) or opened[-1]
    )
    add_request = engine.add_request

    def admit_structured(seqs):  # B's structured admission waits, on its thread
        if seqs[0].json_schema is not None:
            entered.set()
            admit.wait(10)
        add_request(seqs)

    monkeypatch.setattr(engine.core_mgr, "add_request", admit_structured)
    sent = asyncio.Event()

    async def client():
        yield pb.Frames(frames=_submit_batch((3, "a", [1])))
        await _until(lambda: engine.running)  # A runs
        batch = _submit_batch((4, "b", [2]))
        envelope = v1.Envelope.FromString(batch[0])
        envelope.submit.requests[0].sampling.json_schema = '{"type": "object"}'
        yield pb.Frames(frames=[envelope.SerializeToString(), *batch[1:]])
        await asyncio.to_thread(entered.wait, 10)
        abort = v1.Envelope(protocol_version=frames.PROTOCOL_VERSION)
        abort.abort.seq_ids.extend([3, 4])
        yield pb.Frames(frames=[abort.SerializeToString()])
        await sent.wait()

    async def abort_both_while_b_is_in_admission():
        call = servicer.Session(client(), Context())
        await anext(call)  # Ready
        await _until(lambda: engine.aborted)
        aborted_in_admission = list(engine.aborted), not admit.is_set()
        admit.set()
        await _until(lambda: len(engine.aborted) == 2)
        sent.set()
        await call.aclose()
        return aborted_in_admission

    aborted_in_admission = asyncio.run(abort_both_while_b_is_in_admission())
    a, b = engine.made  # A's engine id, then B's
    assert aborted_in_admission == ([a], True)
    # B's abort waited for its admission: it reached the engine, then was aborted.
    assert engine.made == [a, b] and engine.aborted == [a, b]
    assert [seq.id for seq in engine.submitted] == [a, b] and engine.running == {}


def test_a_finished_request_s_seq_id_is_reusable_while_its_admission_settles(
    serve, monkeypatch
):
    engine, settle = FakeEngine([([5], "eos")]), threading.Event()
    servicer = serve(engine)
    open_session, opened = servicer.sessions.open, []
    monkeypatch.setattr(
        servicer.sessions, "open", lambda: opened.append(open_session()) or opened[-1]
    )
    add_request = engine.add_request

    def finish_then_settle(seqs):  # A ends before its structured admission returns
        add_request(seqs)
        if seqs[0].json_schema is not None:
            settle.wait(10)

    monkeypatch.setattr(engine.core_mgr, "add_request", finish_then_settle)
    sent = asyncio.Event()

    async def client():
        batch = _submit_batch((4, "a", [1]))
        envelope = v1.Envelope.FromString(batch[0])
        envelope.submit.requests[0].sampling.json_schema = '{"type": "object"}'
        yield pb.Frames(frames=[envelope.SerializeToString(), *batch[1:]])
        await _until(lambda: opened and engine.made and not opened[0].live)
        yield pb.Frames(frames=_submit_batch((4, "b", [2])))  # A's seq_id again
        await sent.wait()

    async def reuse_while_a_settles():
        call = servicer.Session(client(), Context())
        await anext(call)  # Ready
        await _until(lambda: len(engine.made) == 2)
        reused_before_a_settled = not settle.is_set()
        settle.set()
        sent.set()
        await call.aclose()
        return reused_before_a_settled

    assert asyncio.run(reuse_while_a_settles())
    assert [seq.id for seq in engine.submitted] == engine.made


def test_a_finished_request_whose_send_then_fails_leaves_its_reused_seq_id_alone(
    serve, monkeypatch
):
    engine, settle = FakeEngine(), threading.Event()
    servicer = serve(engine)
    open_session, opened = servicer.sessions.open, []
    monkeypatch.setattr(
        servicer.sessions, "open", lambda: opened.append(open_session()) or opened[-1]
    )

    def finish_then_fail(seqs):  # A ends, then its structured send fails
        if seqs[0].json_schema is None:
            return engine.add_request(seqs)  # B runs
        engine.submitted += seqs
        seqs[0].callback(RequestOutput(seqs[0].id, [5], True, "eos"))
        engine.flush()
        settle.wait(10)
        raise RuntimeError("the send failed after A ended")

    monkeypatch.setattr(engine.core_mgr, "add_request", finish_then_fail)
    sent = asyncio.Event()

    async def client():
        batch = _submit_batch((4, "a", [1]))
        envelope = v1.Envelope.FromString(batch[0])
        envelope.submit.requests[0].sampling.json_schema = '{"type": "object"}'
        yield pb.Frames(frames=[envelope.SerializeToString(), *batch[1:]])
        await _until(lambda: opened and engine.submitted and not opened[0].live)
        yield pb.Frames(frames=_submit_batch((4, "b", [2])))  # A's seq_id again
        await sent.wait()
        abort = v1.Envelope(protocol_version=frames.PROTOCOL_VERSION)
        abort.abort.seq_ids.append(4)  # B ends, and with it the call
        yield pb.Frames(frames=[abort.SerializeToString()])

    async def fail_a_after_b_reused_its_seq_id():
        call = servicer.Session(client(), Context())
        await anext(call)  # Ready
        bodies = []

        async def read():
            async for message in call:
                bodies.append(v1.Envelope.FromString(message.frames[0]))

        reading = asyncio.create_task(read())
        await _until(lambda: len(engine.running) == 1)  # B runs
        settle.set()
        await asyncio.sleep(0.2)  # A's failed send settles
        b_held = [s.seq.id for s in opened[0].live.values()]
        sent.set()
        await asyncio.wait_for(reading, 10)
        return bodies, b_held

    bodies, b_held = asyncio.run(fail_a_after_b_reused_its_seq_id())
    assert b_held == [engine.made[1]]  # B is still the Session's request 4
    rejected = [b for b in bodies if b.WhichOneof("body") == "rejected"]
    assert rejected == [], rejected  # A ended with its Completion, nothing after


def test_a_duplicate_of_a_running_seq_id_is_refused_without_delaying_its_abort(
    serve, monkeypatch
):
    monkeypatch.setattr(grpc_session, "ADMISSIONS", 1)
    engine = FakeEngine([([5], None)])
    servicer = serve(engine)
    sent = asyncio.Event()

    async def client():
        yield pb.Frames(frames=_submit_batch((3, "a", [1])))
        await _until(lambda: engine.running)  # A runs
        engine.release.clear()  # B holds the cap in preprocess
        yield pb.Frames(frames=_submit_batch((4, "b", [2])))
        await _until(lambda: len(engine.preprocessed) == 2)
        yield pb.Frames(frames=_submit_batch((3, "a again", [3])))  # A's, in flight
        abort = v1.Envelope(protocol_version=frames.PROTOCOL_VERSION)
        abort.abort.seq_ids.append(3)
        yield pb.Frames(frames=[abort.SerializeToString()])
        await sent.wait()

    async def abort_a_after_its_duplicate():
        call = servicer.Session(client(), Context())
        await anext(call)  # Ready
        await _until(lambda: engine.aborted)
        aborted_while_b_preprocessed = not engine.release.is_set()
        engine.release.set()
        sent.set()
        await call.aclose()
        return aborted_while_b_preprocessed

    assert asyncio.run(abort_a_after_its_duplicate())
    assert len(engine.preprocessed) == 2  # the duplicate never reached preprocess


def test_an_abort_is_applied_while_admissions_are_at_their_cap(serve, monkeypatch):
    monkeypatch.setattr(grpc_session, "ADMISSIONS", 2)
    engine = FakeEngine([([5], None)])
    servicer = serve(engine)
    sent = asyncio.Event()

    async def client():
        yield pb.Frames(frames=_submit_batch((3, "a", [1])))
        await _until(lambda: engine.running)  # A runs
        engine.release.clear()  # B and C hold the cap in preprocess; D waits past it
        yield pb.Frames(
            frames=_submit_batch((4, "b", [2]), (5, "c", [3]), (6, "d", [4]))
        )
        abort = v1.Envelope(protocol_version=frames.PROTOCOL_VERSION)
        abort.abort.seq_ids.append(3)
        yield pb.Frames(frames=[abort.SerializeToString()])
        await sent.wait()

    async def abort_a_while_the_cap_is_held():
        call = servicer.Session(client(), Context())
        await anext(call)  # Ready
        await _until(lambda: engine.aborted)
        aborted_at_cap = list(engine.aborted), len(engine.preprocessed)
        engine.release.set()
        await _until(lambda: len(engine.submitted) == 4)
        sent.set()
        await call.aclose()
        return aborted_at_cap

    aborted_at_cap = asyncio.run(abort_a_while_the_cap_is_held())
    a = engine.made[0]
    # A's Abort was read and applied with B and C still in preprocess and D not begun.
    assert aborted_at_cap == ([a], 3)
    # D was admitted once a slot freed, after B and C.
    assert [list(prompt) for prompt, *_ in engine.preprocessed] == [[1], [2], [3], [4]]


def test_an_abort_ends_a_submission_waiting_for_admission_before_it_runs(
    serve, monkeypatch
):
    monkeypatch.setattr(grpc_session, "ADMISSIONS", 1)
    engine = FakeEngine()
    engine.release.clear()  # A holds the cap in preprocess; B waits for it
    servicer = serve(engine)
    ended = asyncio.Event()
    # B's prompt is only in its kv_transfer_params, as a P/D decode leg's may be.
    batch = _submit_batch((3, "a", [1]), (4, "b", []))
    envelope = v1.Envelope.FromString(batch[0])
    kv = envelope.submit.requests[1].kv_transfer_params.map_value.entries.add()
    kv.key.string_value = "prompt_token_ids"
    kv.value.list_value.items.add(int_value=2)
    kv.value.list_value.items.add(int_value=2)
    batch[0] = envelope.SerializeToString()

    async def client():
        yield pb.Frames(frames=batch)
        await _until(lambda: engine.preprocessed)
        abort = v1.Envelope(protocol_version=frames.PROTOCOL_VERSION)
        abort.abort.seq_ids.append(4)
        yield pb.Frames(frames=[abort.SerializeToString()])
        yield pb.Frames(frames=_submit_batch((4, "b2", [7])))  # B's seq_id again
        await ended.wait()

    async def abort_b_while_it_waits():
        call = servicer.Session(client(), Context())
        await anext(call)  # Ready
        message = await asyncio.wait_for(anext(call), 5)  # while A holds the cap
        engine.release.set()
        await _until(lambda: len(engine.submitted) == 2)
        ended.set()
        await call.aclose()
        return _envelope(message.frames)

    (done,) = asyncio.run(abort_b_while_it_waits()).completions.items
    assert (done.seq_id, done.leave_reason, done.external_request_id) == (
        4,
        "aborted",
        "b",
    )
    assert done.num_prompt_tokens == 2
    # B never reached preprocess or the engine, and its seq_id was free again at once.
    assert [list(prompt) for prompt, *_ in engine.preprocessed] == [[1], [7]]


def test_admissions_cancelled_before_they_began_free_the_window(serve):
    engine = FakeEngine([([5], "eos")])
    servicer = serve(engine)
    sessions = servicer.sessions
    window = sessions.free[0]

    async def client():  # its side ends right after the batch
        yield pb.Frames(frames=_submit_batch((3, "a", [1]), (4, "b", [2])))

    async def end_at_once():
        call = servicer.Session(client(), Context())
        async for _ in call:  # Ready, then the call ends
            pass

    asyncio.run(end_at_once())
    assert engine.preprocessed == []  # both admissions were cancelled before they ran
    assert window in sessions.free


def test_an_aborted_waiting_submission_leaves_the_queue_at_once(serve, monkeypatch):
    monkeypatch.setattr(grpc_session, "ADMISSIONS", 0)  # every submission waits
    monkeypatch.setattr(grpc_session, "WAIT_LIMIT", 1)
    session = serve(FakeEngine()).sessions.open()
    for _ in range(3):  # a client that submits and aborts while no slot frees
        assert session.submit(_submit(), 0.0) is None
        session.abort([1])
    assert not session.waiting  # no aborted prompt is held
    assert session.submit(_submit(), 0.0) is None
    busy = session.submit(replace(_submit(), seq_id=2), 0.0)
    assert busy.code == v1.RejectedRequest.OVERLOADED  # WAIT_LIMIT still holds


def test_an_unstarted_submission_admission_would_refuse_counts_no_prompt(
    serve, monkeypatch
):
    monkeypatch.setattr(grpc_session, "ADMISSIONS", 0)  # every submission waits
    session = serve(FakeEngine()).sessions.open()
    two_prompts = replace(
        _submit(prompt=(1,)), kv_transfer_params={"prompt_token_ids": [2]}
    )
    assert session.submit(two_prompts, 0.0) is None
    session.abort([two_prompts.seq_id])
    (done,) = _envelope(session.outbox.get_nowait()).completions.items
    assert (done.seq_id, done.num_prompt_tokens) == (1, 0)
    assert session.live == {} and session.by_engine == {} and not session.waiting


def test_the_end_of_the_client_s_side_aborts_without_waiting_for_an_admission(serve):
    engine = FakeEngine([([5], None)])
    servicer = serve(engine)

    async def client():
        yield pb.Frames(frames=_submit_batch((3, "a", [1])))
        await _until(lambda: engine.running)  # A runs
        engine.release.clear()  # B holds its admission in preprocess
        yield pb.Frames(frames=_submit_batch((4, "b", [2])))
        await _until(lambda: len(engine.preprocessed) == 2)  # then the side ends

    async def end_while_b_is_admitted():
        call = servicer.Session(client(), Context())
        reading = asyncio.create_task(_drain(call))
        try:
            await _until(lambda: engine.aborted)
            return not engine.release.is_set()
        finally:
            engine.release.set()
            await asyncio.wait_for(reading, 10)

    assert asyncio.run(end_while_b_is_admitted())  # A aborted while B preprocessed
    assert engine.aborted == [engine.made[0]] and len(engine.submitted) == 1


def test_the_end_of_the_client_s_side_aborts_before_a_structured_admission_settles(
    serve, monkeypatch
):
    engine, entered, admit = (
        FakeEngine([([5], None)]),
        threading.Event(),
        threading.Event(),
    )
    add_request, abort_request, events = (
        engine.core_mgr.add_request,
        engine.core_mgr.abort_request,
        [],
    )

    def add(seqs):  # B's structured submission blocks on its thread
        if seqs[0].json_schema is None:
            return add_request(seqs)
        entered.set()
        admit.wait(10)
        events.append(("enqueued", seqs[0].id))

    def abort(seq_id):
        events.append(("aborted", seq_id))
        abort_request(seq_id)

    monkeypatch.setattr(engine.core_mgr, "add_request", add)
    monkeypatch.setattr(engine.core_mgr, "abort_request", abort)
    servicer = serve(engine)
    batch = _submit_batch((4, "b", [2]))
    structured = v1.Envelope.FromString(batch[0])
    structured.submit.requests[0].sampling.json_schema = '{"type": "object"}'

    async def client():
        yield pb.Frames(frames=_submit_batch((3, "a", [1])))
        await _until(lambda: engine.running)  # A runs
        yield pb.Frames(frames=[structured.SerializeToString(), *batch[1:]])
        await _until(entered.is_set)  # then the side ends

    async def end_while_b_is_submitted():
        call = servicer.Session(client(), Context())
        reading = asyncio.create_task(_drain(call))
        try:
            await _until(lambda: engine.made and ("aborted", engine.made[0]) in events)
        finally:
            admit.set()
            await asyncio.wait_for(reading, 10)

    asyncio.run(end_while_b_is_submitted())
    a, b = engine.made
    # A aborted while B's submission was still blocked; B once it was enqueued.
    assert events.index(("aborted", a)) < events.index(("enqueued", b))
    assert events[-1] == ("aborted", b)


async def _drain(call):
    async for _ in call:
        pass


def test_a_submission_past_the_waiting_bound_is_rejected_overloaded(serve, monkeypatch):
    monkeypatch.setattr(grpc_session, "ADMISSIONS", 1)
    monkeypatch.setattr(grpc_session, "WAIT_LIMIT", 1)
    engine = FakeEngine()
    engine.release.clear()  # A holds the cap in preprocess; B waits; C is one too many
    servicer = serve(engine)
    ended = asyncio.Event()

    async def client():
        yield pb.Frames(
            frames=_submit_batch((3, "a", [1]), (4, "b", [2]), (5, "c", [3]))
        )
        await ended.wait()

    async def overflow():
        call = servicer.Session(client(), Context())
        await anext(call)  # Ready
        message = await asyncio.wait_for(anext(call), 5)
        rejected = [
            (r.seq_id, r.code) for r in _envelope(message.frames).rejected.items
        ]
        preprocessed = len(engine.preprocessed)
        engine.release.set()
        await _until(lambda: len(engine.preprocessed) == 2)
        ended.set()
        await call.aclose()
        return rejected, preprocessed

    rejected, preprocessed = asyncio.run(overflow())
    assert rejected == [(5, v1.RejectedRequest.OVERLOADED)]
    # B waited for A's admission, then was admitted; C never was.
    assert preprocessed == 1
    assert [list(prompt) for prompt, *_ in engine.preprocessed] == [[1], [2]]


def test_a_submission_preprocessed_after_its_session_closed_never_runs(
    serve, monkeypatch
):
    engine = FakeEngine()
    engine.release.clear()
    servicer = serve(engine)
    open_session, opened = servicer.sessions.open, []
    monkeypatch.setattr(
        servicer.sessions, "open", lambda: opened.append(open_session()) or opened[-1]
    )
    ended = asyncio.Event()

    async def client():
        yield pb.Frames(frames=_submit_batch((3, "a", [1])))
        await ended.wait()

    async def close_while_it_preprocesses():
        call = servicer.Session(client(), Context())
        await anext(call)  # Ready
        await _until(lambda: engine.preprocessed)
        session = opened[0]
        session.close()  # the call ended; its reader has not cancelled the admission
        engine.release.set()
        await _until(lambda: not session.admissions)
        ended.set()
        await call.aclose()
        return session

    session = asyncio.run(close_while_it_preprocesses())
    # Nothing would abort it: close() ran before it was added.
    assert engine.submitted == [] and engine.io_processor.requests == {}
    assert session.live == {} and session.window is None


def test_a_session_submission_that_fails_after_a_send_aborts_its_seq(serve):
    engine = FakeEngine()
    servicer = serve(engine)
    session = servicer.sessions.open()

    def decode_then_fail(seqs):  # as RapidServe's: decode has it, prefill's send fails
        engine.running.update((seq.id, seq) for seq in seqs)
        raise RuntimeError("the prefill send failed")

    engine.core_mgr.add_request = decode_then_fail
    with pytest.raises(RuntimeError, match="prefill send"):
        asyncio.run(_submitting(servicer, session, _submit(), 0.0))
    assert engine.running == {} and engine.aborted
    assert session.live == {} and engine.io_processor.requests == {}


def test_a_session_admits_a_prompt_only_in_kv_transfer_params(serve):
    engine = FakeEngine()
    servicer = serve(engine)
    kv = {"prompt_token_ids": [4, 5], "do_remote_prefill": False}
    submit = replace(_submit(prompt=()), kv_transfer_params=kv)
    asyncio.run(_submitting(servicer, servicer.sessions.open(), submit, 0.0))
    prompt, _, kwargs = engine.preprocessed[0]
    assert prompt == [4, 5]
    assert kwargs["kv_transfer_params"] == {"do_remote_prefill": False}


def test_a_session_request_without_a_prompt_is_refused(serve):
    engine = FakeEngine()
    servicer = serve(engine)
    with pytest.raises(ValueError, match="prompt_token_ids is required"):
        asyncio.run(
            _submitting(servicer, servicer.sessions.open(), _submit(prompt=()), 0.0)
        )
    assert engine.preprocessed == []


def test_the_session_refuses_handoff_metadata_http_refuses(serve):
    engine = FakeEngine()
    servicer = serve(engine)
    submit = replace(_submit(), kv_transfer_params={"cache_seed": "9"})
    with pytest.raises(ValueError, match="cache_seed"):
        asyncio.run(_submitting(servicer, servicer.sessions.open(), submit, 0.0))
    assert engine.preprocessed == []


def _submit_batch(*requests) -> list[bytes]:
    """A SubmitBatch of (seq_id, external id, prompt) requests, no sampling field set."""
    envelope = v1.Envelope(protocol_version=frames.PROTOCOL_VERSION)
    envelope.submit.SetInParent()
    data = []
    for seq_id, external, prompt in requests:
        data.append(struct.pack(f"<{len(prompt)}i", *prompt))
        envelope.submit.requests.add(
            seq_id=seq_id,
            external_request_id=external,
            prompt_token_ids=v1.BufferRef(frame=len(data), nbytes=len(data[-1])),
        )
    return [envelope.SerializeToString(), *data]


def test_a_session_serves_a_submit_batch_over_the_wire(serve, monkeypatch):
    engine = FakeEngine([([5], None), ([6], "eos")])
    stop, channel = _listen(serve, monkeypatch, engine)
    read = threading.Event()

    def client():
        yield pb.Frames(frames=_submit_batch((3, "a", [1, 2]), (9, "b", [4])))
        read.wait(10)  # the client's side ends once it has read its answers

    try:
        answers = pb_grpc.AtomEngineStub(channel).Session(client(), timeout=10)
        messages = [_envelope(list(next(answers).frames)) for _ in range(7)]
        read.set()
        assert list(answers) == []
    finally:
        channel.close()
        stop()
    assert messages[0].WhichOneof("body") == "ready"
    for seq_id, external in ((3, "a"), (9, "b")):
        mine = [
            (m.WhichOneof("body"), m)
            for m in messages
            if seq_id in m.stream.seq_ids
            or seq_id in [c.seq_id for c in m.completions.items]
        ]
        assert [body for body, _ in mine] == ["stream", "stream", "completions"]
        assert [list(m.stream.tokens) for _, m in mine[:2]] == [[5], [6]]
        (done,) = mine[2][1].completions.items  # its ids went in the StreamBatches
        assert (done.leave_reason, done.external_request_id) == ("eos", external)
        assert done.completion_token_ids.nbytes == 0
    # Omitted sampling fields read as /v1/completions fills them.
    for prompt, params, _ in engine.preprocessed:
        assert params.max_tokens == DEFAULT_MAX_TOKENS and params.max_tokens_is_default
    assert [list(p) for p, _, _ in engine.preprocessed] == [[1, 2], [4]]
    assert engine.io_processor.requests == {} and engine.aborted == []


HANDOFF = {"do_remote_decode": True, "remote_block_ids": [3, 4, 5]}


def _over_the_wire(
    serve, monkeypatch, engine, batch, metadata=(), counts=None
) -> list[list]:
    """`batch` sent on a Session call with `metadata`: the call's messages, read
    until its first Completions. `counts` takes GetServerInfo's `session_counts`,
    asked once the call has ended."""
    monkeypatch.setattr(api_server, "kv_transfer_info_body", dict)
    monkeypatch.setattr(api_server, "server_info_body", dict)
    engine.core_mgr.kv_event_sources = {}
    stop, channel = _listen(serve, monkeypatch, engine)
    read = threading.Event()

    def client():
        yield pb.Frames(frames=batch)
        read.wait(10)

    try:
        stub = pb_grpc.AtomEngineStub(channel)
        answers = stub.Session(client(), metadata=metadata, timeout=10)
        messages = [list(next(answers).frames)]
        while _envelope(messages[-1]).WhichOneof("body") != "completions":
            messages.append(list(next(answers).frames))
        read.set()
        assert list(answers) == []
        if counts is not None:
            info = stub.GetServerInfo(pb.GetServerInfoRequest(), timeout=10)
            counts.update(json.loads(info.server_info_json)["session_counts"])
    finally:
        channel.close()
        stop()
    return messages


@pytest.mark.parametrize(
    "allowed, metadata, packed",
    [
        ("1", [(frames.PACKED_INTS_METADATA, "1")], True),
        ("1", [], False),  # a client that has not said it reads them
        ("0", [(frames.PACKED_INTS_METADATA, "1")], False),
    ],
)
def test_a_session_packs_block_ids_for_a_client_that_reads_them(
    serve, monkeypatch, allowed, metadata, packed
):
    monkeypatch.setenv("ATOM_GRPC_PACKED_INT_LISTS", allowed)
    engine = FakeEngine()

    def add_request(seqs):  # a P instance's last output names its KV blocks
        (seq,) = seqs
        seq.callback(RequestOutput(seq.id, [5], True, "eos", HANDOFF))
        engine.flush()

    engine.core_mgr.add_request = add_request
    batch, counts = _submit_batch((3, "a", [1, 2])), {}
    message = _over_the_wire(serve, monkeypatch, engine, batch, metadata, counts)[-1]
    (done,) = _envelope(message).completions.items
    entries = done.kv_transfer_params_output.map_value.entries
    sent = {e.key.string_value: e.value for e in entries}
    kind = "int_list_value" if packed else "list_value"
    assert sent["remote_block_ids"].WhichOneof("kind") == kind
    assert frames._get_value(done.kv_transfer_params_output, message) == HANDOFF
    assert (counts["kv_outputs"], counts["kv_outputs_packed"]) == (1, int(packed))


def test_a_session_reads_packed_block_ids_into_kv_transfer_params(serve, monkeypatch):
    engine = FakeEngine([([5], "eos")])
    batch = _submit_batch((3, "a", [1, 2]))
    envelope = v1.Envelope.FromString(batch[0])
    kv = envelope.submit.requests[0].kv_transfer_params.map_value.entries.add()
    kv.key.string_value = "remote_block_ids"
    kv.value.int_list_value.CopyFrom(v1.BufferRef(frame=2, nbytes=16))
    batch = [envelope.SerializeToString(), batch[1], struct.pack("<2q", 7, 1 << 40)]
    counts = {}
    _over_the_wire(serve, monkeypatch, engine, batch, counts=counts)
    ((_, _, kwargs),) = engine.preprocessed
    assert kwargs["kv_transfer_params"] == {"remote_block_ids": [7, 1 << 40]}
    assert engine.io_processor.requests == {} and engine.aborted == []
    assert (counts["requests"], counts["kv_params_packed"]) == (1, 1)


def test_a_decode_request_with_packed_block_ids_returns_no_block_table(
    serve, monkeypatch
):
    # A decode instance behind a router that packs: the prefill's block ids arrive
    # packed, and its own block table stays here, packed or not.
    engine = FakeEngine()

    def add_request(seqs):
        (seq,) = seqs
        seq.callback(RequestOutput(seq.id, [5], True, "eos", dict(BLOCK_TABLE)))
        engine.flush()

    engine.core_mgr.add_request = add_request
    batch = _submit_batch((3, "a", [1, 2]))
    envelope = v1.Envelope.FromString(batch[0])
    entries = envelope.submit.requests[0].kv_transfer_params.map_value.entries
    flag = entries.add()
    flag.key.string_value = "do_remote_prefill"
    flag.value.bool_value = True
    ids = entries.add()
    ids.key.string_value = "remote_block_ids"
    ids.value.int_list_value.CopyFrom(v1.BufferRef(frame=2, nbytes=16))
    batch = [envelope.SerializeToString(), batch[1], struct.pack("<2q", 7, 1 << 40)]
    metadata = [(frames.PACKED_INTS_METADATA, "1")]
    message = _over_the_wire(serve, monkeypatch, engine, batch, metadata)[-1]
    ((_, _, kwargs),) = engine.preprocessed
    sent = {"do_remote_prefill": True, "remote_block_ids": [7, 1 << 40]}
    assert kwargs["kv_transfer_params"] == sent
    (done,) = _envelope(message).completions.items
    assert done.leave_reason == "eos"
    assert not done.HasField("kv_transfer_params_output")
    assert message[1:] == [b""]  # its (delivered) token ids' frame: none of block ids


def test_shutdown_during_structured_admission_aborts_once_its_seq_is_enqueued(
    serve, monkeypatch
):
    engine, entered, admit, events = (
        FakeEngine(),
        threading.Event(),
        threading.Event(),
        [],
    )
    stop, channel = _listen(serve, monkeypatch, engine)

    def add_request(seqs):  # the structured admission, on its thread
        entered.set()
        admit.wait(10)
        events.append("enqueued")

    monkeypatch.setattr(engine.core_mgr, "add_request", add_request)
    monkeypatch.setattr(
        engine.core_mgr, "abort_request", lambda seq_id: events.append("aborted")
    )
    batch = _submit_batch((3, "a", [1, 2]))
    envelope = v1.Envelope.FromString(batch[0])
    envelope.submit.requests[0].sampling.json_schema = '{"type": "object"}'

    def client():
        yield pb.Frames(frames=[envelope.SerializeToString(), *batch[1:]])
        admit.wait(10)

    answers = pb_grpc.AtomEngineStub(channel).Session(client(), timeout=10)
    next(answers)  # Ready
    assert entered.wait(10)
    # The shutdown cancels the reader, then asyncio.run cancels it again.
    threading.Timer(0.3, admit.set).start()
    stop()
    channel.close()
    # Still in admission when close() ran: aborted once it was enqueued, not before.
    assert events == ["enqueued", "aborted"]


def test_a_step_ending_as_the_listener_starts_reaches_its_call(monkeypatch):
    core_mgr = SimpleNamespace(_flush_stream_batch_fn=lambda: None)  # HTTP's
    engine = SimpleNamespace(core_mgr=core_mgr)
    api = SimpleNamespace(engine=engine, chain_flush=api_server.chain_flush)
    delivered = []

    async def listen(address, servicer, listening):
        try:  # a call's last output, buffered and flushed on this thread
            queue = asyncio.Queue()
            servicer.steps.callback(queue.put_nowait)(
                RequestOutput(1, [5], True, "eos")
            )
            core_mgr._flush_stream_batch_fn()
            delivered.append(await asyncio.wait_for(queue.get(), 1))
        finally:
            listening.set_result((asyncio.get_running_loop(), None))

    monkeypatch.setattr(grpc_server, "_serve", listen)
    monkeypatch.setattr(grpc_server.Sequence, "counter", grpc_server.Sequence.counter)
    args = Namespace(host="127.0.0.1", grpc_port=1, model="m")
    grpc_server.start_grpc_server(api, args)
    assert [output.finish_reason for output in delivered] == ["eos"]


def test_a_step_flushed_after_the_server_stopped_is_dropped():
    steps = grpc_server.StepOutputs()

    async def buffer():
        steps.callback(asyncio.Queue().put_nowait)(RequestOutput(1, [5], True, "eos"))

    asyncio.run(buffer())  # its loop is closed once this returns
    steps.flush()


def _prepare(servicer, structured, **fields):
    request = pb.PrepareStructuredOutputRequest(structured_output=structured, **fields)
    return asyncio.run(servicer.PrepareStructuredOutput(request, None))


def test_prepare_answers_a_response_schema_as_the_chat_route_derives_it(chat):
    engine = FakeEngine()
    structured = pb.StructuredOutput(response_format_json=RESPONSE_FORMAT)
    answer = _prepare(chat(engine), structured).sampling
    assert json.loads(answer.json_schema) == SCHEMA
    assert answer.structured_reasoning_end == ""
    assert len(engine.grammars) == 1  # each rank's grammar prepared


def test_prepare_holds_the_grammar_until_the_reasoning_a_prompt_opens_ends(chat):
    structured = pb.StructuredOutput(
        response_format_json=RESPONSE_FORMAT, prompt_opens_reasoning=True
    )
    answer = _prepare(chat(FakeEngine()), structured).sampling
    assert answer.structured_reasoning_end == FALLBACK_DIALECT.think_end_marker


@pytest.mark.parametrize(
    "fields, message",
    [
        ({"sampling": v1.SamplingParams(ignore_eos=True)}, "ignore_eos"),
        ({"stop_token_sequences": [v1.TokenIds(ids=[7])]}, "custom stop strings"),
        ({"kv_transfer_params_json": '{"cache_seed": "9"}'}, "cache_seed"),
        (
            {"structured_output": pb.StructuredOutput(chat_template_kwargs_json="[]")},
            "chat_template_kwargs must be an object",
        ),
    ],
)
def test_prepare_refuses_what_the_chat_route_refuses_with_a_400(chat, fields, message):
    engine = FakeEngine()
    structured = fields.pop(
        "structured_output", pb.StructuredOutput(response_format_json=RESPONSE_FORMAT)
    )
    error = _prepare(chat(engine), structured, **fields).error
    assert error.http_status == 400 and message in error.message
    assert engine.grammars == []


# ------------------------------------------------------------ prefill pull --

PULL = [(frames.PREFILL_PULL_METADATA, "1")]


@pytest.fixture
def pulling(serve, monkeypatch):
    """A servicer whose ranks report what they can take (ATOM_PREFILL_PULL), and the
    list a test sets those figures in, as CoreManager.prefill_pull returns them."""
    monkeypatch.setenv("ATOM_PREFILL_PULL", "1")
    engine, ranks = FakeEngine(), [RankPull(0, 1000, 4, 50), RankPull(1, 300, 2, 700)]
    engine.core_mgr.prefill_pull = lambda: list(ranks)
    return serve(engine), ranks


def _pulls(session) -> list:
    """The PrefillPull messages waiting in `session`'s outbox, taken from it: each
    as (read_count, [(rank, want_tokens, want_requests, backlog_tokens), ...])."""
    pulls = []
    while not session.outbox.empty():
        pull = _envelope(session.outbox.get_nowait()).prefill_pull
        ranks = [
            (r.data_parallel_rank, r.want_tokens, r.want_requests, r.backlog_tokens)
            for r in pull.ranks
        ]
        pulls.append((pull.read_count, ranks))
    return pulls


def _ranked(rank, prompt=(1, 2, 3, 4, 5), seq_id=1, **kv):
    """A SubmitRequest its router sends to `rank`, with `kv` as kv_transfer_params."""
    return replace(
        _submit(prompt),
        seq_id=seq_id,
        data_parallel_rank=rank,
        kv_transfer_params=kv or None,
    )


def test_a_pulling_session_is_sent_the_ranks_figures_when_they_change(pulling):
    servicer, ranks = pulling

    async def run():
        sessions, session = servicer.sessions, servicer.sessions.open()
        sessions.join(session)
        first = _pulls(session)  # behind its Ready, which the call yields first
        sessions.pull()  # nothing changed: nothing is sent
        unchanged = _pulls(session)
        ranks[1] = RankPull(1, 0, 2, 9000)
        sessions.pull()
        changed = _pulls(session)
        sessions.pull(beat=True)  # the beat repeats what it holds
        beat = _pulls(session)
        session.close()
        ranks[0] = RankPull(0, 1, 1, 1)
        sessions.pull()  # a closed Session is sent nothing
        return first, unchanged, changed, beat, _pulls(session), sessions.pulling

    first, unchanged, changed, beat, closed, left = asyncio.run(run())
    assert first == [(0, [(0, 1000, 4, 50), (1, 300, 2, 700)])]
    assert unchanged == []
    assert changed == beat == [(0, [(0, 1000, 4, 50), (1, 0, 2, 9000)])]
    assert closed == [] and left == []


def test_a_request_read_for_a_rank_comes_off_its_room_until_the_engine_has_it(
    pulling,
):
    servicer, _ = pulling
    sessions, session = servicer.sessions, servicer.sessions.open()
    sent = session.enter(_ranked(1), 0.0)
    assert sessions.figures() == [(0, 1000, 4, 50), (1, 295, 1, 705)]
    # One whose router expects 3 of its 5 tokens reused charges the other 2.
    reusing = session.enter(_ranked(1, seq_id=2, est_cached_tokens=3), 0.0)
    assert sessions.figures() == [(0, 1000, 4, 50), (1, 293, 0, 707)]
    # More than the rank asked for: no room is left, and none is owed.
    over = session.enter(_ranked(1, [7] * 400, seq_id=3), 0.0)
    assert sessions.figures() == [(0, 1000, 4, 50), (1, 0, 0, 1107)]
    # CoreManager counts a request from its send: the Session stops counting it
    # once the engine has it, or once it ended without reaching it.
    for submission in (sent, reusing):
        submission.state = grpc_session.State.PREPARING
        session.started(submission)
    refusal = frames.Rejection(3, "refused", frames.INVALID)
    session.refuse(over, refusal)
    assert sessions.figures() == [(0, 1000, 4, 50), (1, 300, 2, 700)]
    assert sessions.transit == {1: [0, 0]}
    # A request its router chose no rank for is in no rank's way yet.
    session.enter(_ranked(None, seq_id=4), 0.0)
    assert sessions.transit == {1: [0, 0]}


def test_pulling_sessions_share_each_ranks_room(pulling):
    servicer, ranks = pulling
    ranks[:] = [RankPull(0, 1001, 3, 50)]

    async def run():
        sessions = servicer.sessions
        one, two = sessions.open(), sessions.open()
        other = sessions.open()  # one whose client does not pull takes no share
        sessions.join(one)
        _pulls(one)
        sessions.join(two)
        shared = _pulls(one), _pulls(two)
        ranks[0] = RankPull(0, 1001, 3, 60)
        sessions.pull()
        again = _pulls(one), _pulls(two)
        # What one Session holds in transit comes off the room both share.
        one.enter(_ranked(0, [7] * 201), 0.0)
        sessions.pull()
        return shared, again, (_pulls(one), _pulls(two)), _pulls(other)

    shared, again, transit, other = asyncio.run(run())
    for (a,), (b,) in (shared, again):
        (_, [first]), (_, [second]) = a, b
        assert first[1] + second[1] == 1001 and abs(first[1] - second[1]) == 1
        assert first[2] + second[2] == 3 and abs(first[2] - second[2]) == 1
    # The remainder of an uneven split goes to each Session in turn.
    assert shared[0][0][1][0][1] != again[0][0][1][0][1]
    (one,), (two,) = transit
    assert [(t, q, b) for _, [(_, t, q, b)] in (one, two)] == [(400, 1, 261)] * 2
    assert other == []


def test_a_session_without_pull_keeps_no_transit(serve):
    servicer = serve(FakeEngine())  # ATOM_PREFILL_PULL unset
    sessions, session = servicer.sessions, servicer.sessions.open()
    assert session.enter(_ranked(1), 0.0).transit is None
    assert sessions.transit == {} and sessions.figures() == []


@pytest.mark.parametrize(
    "enabled, metadata, pulls",
    [
        ("1", PULL, True),
        ("1", [], False),  # a client that has not said it reads PrefillPull
        ("0", PULL, False),  # ranks that report nothing
    ],
)
def test_prefill_pull_goes_only_to_a_client_that_reads_it(
    serve, monkeypatch, enabled, metadata, pulls
):
    monkeypatch.setenv("ATOM_PREFILL_PULL", enabled)
    engine = FakeEngine()

    def add_request(seqs):  # the rank reports once it has the request, then runs it
        notify = getattr(engine.core_mgr, "_pull_notify_fn", None)
        if notify is not None:
            notify()
        (seq,) = seqs
        seq.callback(RequestOutput(seq.id, [5], True, "eos"))
        engine.flush()

    engine.core_mgr.add_request = add_request
    engine.core_mgr.prefill_pull = lambda: [RankPull(0, 1000, 4, 50)]
    batch = _submit_batch((3, "a", [1, 2]))
    messages = _over_the_wire(serve, monkeypatch, engine, batch, metadata)
    bodies = [_envelope(message) for message in messages]
    assert bodies[0].WhichOneof("body") == "ready"
    sent = [body.prefill_pull for body in bodies if body.HasField("prefill_pull")]
    if not pulls:
        assert sent == []
        return
    # The figures behind its Ready, then again once the rank reported: by then the
    # Session has read the request.
    assert [pull.read_count for pull in sent] == [0, 1]
    (rank,) = sent[0].ranks
    assert (rank.data_parallel_rank, rank.want_tokens) == (0, 1000)
    assert (rank.want_requests, rank.backlog_tokens) == (4, 50)


@pytest.mark.parametrize("enabled", ["1", "0"])
def test_server_info_says_whether_its_sessions_send_prefill_pull(
    serve, monkeypatch, enabled
):
    monkeypatch.setenv("ATOM_PREFILL_PULL", enabled)
    monkeypatch.setattr(api_server, "kv_transfer_info_body", dict)
    monkeypatch.setattr(api_server, "server_info_body", dict)
    engine = FakeEngine()
    engine.core_mgr.kv_event_sources = {}
    engine.core_mgr.prefill_pull = lambda: [RankPull(1, 300, 2, 700)]
    servicer = serve(engine)
    servicer.sessions.open().enter(_ranked(1), 0.0)
    answer = asyncio.run(servicer.GetServerInfo(pb.GetServerInfoRequest(), None))
    info = json.loads(answer.server_info_json)
    assert info["prefill_pull"] is (enabled == "1")
    if enabled == "0":
        assert "prefill_pull_ranks" not in info
        return
    assert info["prefill_pull_sessions"] == 0
    assert info["prefill_pull_ranks"] == [
        {"rank": 1, "want_tokens": 295, "want_requests": 1, "backlog_tokens": 705}
    ]
