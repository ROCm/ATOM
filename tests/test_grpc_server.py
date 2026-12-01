# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""AtomEngine's Generate on CPU: ATOM's API server module over a fake engine."""

import asyncio
import itertools
import json
import socket
import sys
import threading
import time
from argparse import Namespace
from types import SimpleNamespace

import grpc
import pytest

from atom.entrypoints.grpc import atom_grpc_pb2 as pb
from atom.entrypoints.grpc import atom_grpc_pb2_grpc as pb_grpc
from atom.entrypoints.grpc import server as grpc_server
from atom.entrypoints.grpc.server import AtomEngineServicer
from atom.entrypoints.openai import api_server
from atom.entrypoints.openai.protocol import DEFAULT_MAX_TOKENS
from atom.entrypoints.openai.reasoning_dialects import DIALECTS, FALLBACK_DIALECT
from atom.entrypoints.openai.streaming_dispatch import StreamBatchDispatcher
from atom.entrypoints.openai.tool_parser.registry import PARSERS_BY_NAME
from atom.model_engine.engine_core_mgr import CoreManager
from atom.model_engine.request import RequestOutput
from atom.model_engine.zmq_protocol import engine_v1_pb2 as v1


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

    def preprocess(self, prompt, params, *, stream_callback, **kwargs):
        return self._make(prompt, params, [stream_callback], kwargs)[0]

    def preprocess_fanout(self, prompt, params, *, stream_callbacks, **kwargs):
        return self._make(prompt, params, stream_callbacks, kwargs)

    def _make(self, prompt, params, callbacks, kwargs):
        self.preprocessed.append((prompt, params, kwargs))
        self.release.wait(10)
        seqs = []
        for callback in callbacks:
            seq = SimpleNamespace(
                id=next(self.ids),
                num_prompt_tokens=len(prompt),
                max_tokens=params.max_tokens,
                callback=callback,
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
            self.step(tokens, reason)

    def step(self, tokens, reason=None):
        for seq in list(self.running.values()):
            seq.callback(RequestOutput(seq.id, tokens, reason is not None, reason))
            if reason is not None:
                del self.running[seq.id]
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
    def __init__(self):
        self.written, self.status = [], None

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
        return AtomEngineServicer(api_server, "/models/m")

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


@pytest.mark.parametrize("stream", [False, True])
def test_early_handoff_is_a_400(serve, stream):
    engine = FakeEngine()
    kv = json.dumps({"do_remote_decode": True, "early_handoff": True})
    error = _error(_generate(serve(engine), kv_transfer_params_json=kv, stream=stream))
    assert error.http_status == 400 and error.message == grpc_server.EARLY_HANDOFF
    assert engine.preprocessed == []


def test_server_info_offers_no_early_handoff(serve, monkeypatch):
    offered = {"tp_size": 1, "early_handoff": {"version": 1}}
    monkeypatch.setattr(api_server, "kv_transfer_info_body", lambda: dict(offered))
    monkeypatch.setattr(api_server, "server_info_body", dict)
    engine = FakeEngine()
    engine.core_mgr.kv_event_sources = {}
    info = asyncio.run(serve(engine).GetServerInfo(pb.GetServerInfoRequest(), None))
    assert json.loads(info.kv_transfer_info_json) == {"tp_size": 1}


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


def _listen(serve, engine):
    """`engine` behind a listening gRPC server: its stop and a channel to it."""
    serve(engine)  # api_server's engine; start_grpc_server makes its own servicer
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    args = Namespace(host="127.0.0.1", grpc_port=port, model="m")
    stop = grpc_server.start_grpc_server(api_server, args)
    return stop, grpc.insecure_channel(f"127.0.0.1:{port}")


def test_a_generate_past_4_mib_is_admitted(serve):
    stop, channel = _listen(serve, FakeEngine([([5], "eos")]))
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


def test_shutdown_ends_running_calls_before_it_returns(serve):
    engine = FakeEngine([([5], None)])  # the seq runs on after its first step
    stop, channel = _listen(serve, engine)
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


def test_an_aborted_seq_s_last_output_after_shutdown_is_dropped(serve):
    engine = FakeEngine([([5], None)])  # the seq runs on after its first step
    later = []

    def abort_request(seq_id):  # as the engine: the terminal output comes a step later
        engine.aborted.append(seq_id)
        later.append(engine.running.pop(seq_id))

    engine.core_mgr.abort_request = abort_request
    stop, channel = _listen(serve, engine)
    request = pb.GenerateRequest(request_id="r", prompt_token_ids=[1], stream=True)
    streaming = pb_grpc.AtomEngineStub(channel).Generate(request, timeout=10)
    assert list(next(streaming).chunk.token_ids) == [5]
    stop()  # its calls end and its loop closes; the engine runs on
    channel.close()
    (seq,) = later
    seq.callback(RequestOutput(seq.id, [], True, "aborted"))
    engine.flush()  # the output thread's flush to a closed loop: dropped, not raised


def test_abort_ends_a_streaming_call_over_the_wire_with_cancelled(serve):
    engine = FakeEngine([([5], None)])  # the seq runs on after its first step
    stop, channel = _listen(serve, engine)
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
