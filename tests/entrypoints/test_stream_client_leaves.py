# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A client that leaves while a frame is being sent to it: the request ends in the
engine at once, not when a garbage collection finds the suspended generator."""

import asyncio
import gc
import itertools
from functools import partial
from types import SimpleNamespace

import pytest
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import ClientDisconnect

from atom import SamplingParams
from atom.entrypoints.openai import api_server
from atom.entrypoints.openai.streaming_dispatch import StreamBatchDispatcher


@pytest.fixture(autouse=True)
def no_gc():
    gc.collect()
    gc.disable()
    yield
    gc.enable()


def _response(source):
    """As the endpoints answer the streamed request "r"."""
    return api_server._ClientStreamingResponse(
        api_server._client_stream(source, "r"),
        partial(api_server._end_unread_stream, "r"),
        media_type="text/event-stream",
    )


def _stream(events, frames=3):
    """As the endpoints' generators: `aborted` unless the last frame went out."""

    async def source():
        aborted = True
        try:
            for i in range(frames):
                yield f'data: {{"i": {i}}}\n\n'
            aborted = False
        finally:
            events.append("aborted" if aborted else "ended")

    return _response(source())


def _scope(spec_version):
    return {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": [],
        "query_string": b"",
        "asgi": {"version": "3.0", "spec_version": spec_version},
    }


async def _leave_during_send(app, events, spec_version):
    """Serve; the client leaves while the first frame waits in `send`."""
    sending, left = asyncio.Event(), asyncio.Event()

    async def receive():
        await sending.wait()
        left.set()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] != "http.response.body":
            return
        sending.set()
        if spec_version == "2.4":  # the server reports it on the send
            raise OSError("client left")
        await left.wait()
        await asyncio.sleep(0.05)

    try:
        await asyncio.wait_for(app(_scope(spec_version), receive, send), 5)
    except ClientDisconnect:
        assert spec_version == "2.4"
    return list(events)


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
def test_a_client_leaving_during_a_send_aborts_the_request(spec_version):
    events = []
    response = _stream(events)
    assert asyncio.run(_leave_during_send(response, events, spec_version)) == [
        "aborted"
    ]


def test_the_same_behind_the_http_middleware():
    events = []

    async def endpoint(scope, receive, send):
        await _stream(events)(scope, receive, send)

    async def dispatch(request, call_next):
        return await call_next(request)

    app = BaseHTTPMiddleware(endpoint, dispatch=dispatch)
    assert asyncio.run(_leave_during_send(app, events, "2.3")) == ["aborted"]


def test_a_stream_read_to_its_end_is_not_aborted():
    events, sent = [], []

    async def run():
        async def receive():
            await asyncio.Event().wait()

        async def send(message):
            sent.append(message.get("body", b""))

        await _stream(events)(_scope("2.3"), receive, send)

    asyncio.run(run())
    assert events == ["ended"]
    assert b"".join(sent).count(b"data: ") == 3


async def _leave_before_the_first_read(app, spec_version):
    async def receive():
        return {"type": "http.disconnect"}

    async def send(message):
        if spec_version == "2.4":
            raise OSError("client left")
        await asyncio.sleep(0.05)

    try:
        await app(_scope(spec_version), receive, send)
    except ClientDisconnect:
        assert spec_version == "2.4"


@pytest.fixture
def engine(monkeypatch):
    """An engine that takes every request and never answers."""
    ids, aborted, requests = itertools.count(1), [], {}

    def fanout(prompt, params, *, stream_callbacks, **kwargs):
        seqs = [
            SimpleNamespace(id=next(ids), num_prompt_tokens=len(prompt), max_tokens=4)
            for _ in stream_callbacks
        ]
        requests.update((seq.id, seq) for seq in seqs)
        return seqs

    engine = SimpleNamespace(
        aborted=aborted,
        config=SimpleNamespace(max_model_len=1 << 20),
        core_mgr=SimpleNamespace(
            add_request=lambda seqs: None, abort_request=aborted.append
        ),
        io_processor=SimpleNamespace(
            requests=requests,
            preprocess=lambda prompt, params, **kwargs: fanout(
                prompt, params, stream_callbacks=[None], **kwargs
            )[0],
            preprocess_fanout=fanout,
        ),
    )
    monkeypatch.setattr(api_server, "engine", engine)
    monkeypatch.setattr(
        api_server, "_stream_batch_dispatcher", StreamBatchDispatcher(None)
    )
    monkeypatch.setattr(api_server, "custom_message_encoder", None)
    for name in ("_seq_id_to_request_id", "_stream_loops", "_request_start_times"):
        monkeypatch.setattr(api_server, name, {})
    return engine


async def _set_up(n):
    """The streamed requests "r", with `n` choices, and "other", as a route does."""
    name = "setup_streaming_request" + ("_fanout" if n > 1 else "")
    params = SamplingParams(n=n, temperature=1.0)
    await getattr(api_server, name)([1, 2], params, "r")
    await api_server.setup_streaming_request([1, 2], SamplingParams(), "other")


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
def test_a_client_gone_before_the_first_read_ends_the_request(engine, spec_version, n):
    """It left while the prompt was being tokenized: the stream is never read,
    so its generator has no `finally` to run."""
    events = []

    async def run():
        await _set_up(n)
        await _leave_before_the_first_read(_stream(events), spec_version)

    asyncio.run(run())
    assert events == []  # it never ran
    assert engine.aborted == [1, 2][:n]
    assert api_server._seq_id_to_request_id == {n + 1: "other"}
    assert list(engine.io_processor.requests) == [n + 1]
    assert list(api_server._stream_loops) == ["other"]
    assert list(api_server._request_start_times) == ["other"]


def test_a_stream_that_ran_is_not_ended_twice(engine, monkeypatch):
    """Its own `finally` cleaned up: the response adds no abort and no second
    look for its choices."""
    ended = []
    cleanup_request = api_server.cleanup_request

    def record(request_id):
        ended.append(request_id)
        cleanup_request(request_id)

    monkeypatch.setattr(api_server, "cleanup_request", record)

    async def source():
        try:
            yield "data: {}\n\n"
        finally:
            for seq_id in (1, 2):
                api_server.cleanup_stream(seq_id)
            api_server.cleanup_request("r")

    async def run():
        async def receive():
            await asyncio.Event().wait()

        async def send(message):
            pass

        await _set_up(2)
        await _response(source())(_scope("2.3"), receive, send)

    asyncio.run(run())
    assert ended == ["r"]
    assert engine.aborted == []
    assert list(api_server._stream_loops) == ["other"]


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
@pytest.mark.parametrize("is_read", [False, True])
def test_a_router_leaving_an_early_handoff_aborts_the_prefill(
    engine, spec_version, is_read
):
    """P's two-line answer: the router leaves while line 1 is being sent, or
    before it is read."""

    async def run():
        seq = SimpleNamespace(id=11)
        engine.io_processor.requests[seq.id] = seq
        early = api_server._EarlyPrefill(seq, asyncio.Queue(), lambda: 0)
        await asyncio.sleep(0)  # the drain waits for the prefill's end
        response = api_server._nonstream_response({"x": 1}, {"_early_prefill": early})
        if is_read:
            await _leave_during_send(response, [], spec_version)
        else:
            await _leave_before_the_first_read(response, spec_version)
        assert engine.aborted == [11]
        await asyncio.sleep(0)
        assert engine.io_processor.requests == {}

    asyncio.run(run())
