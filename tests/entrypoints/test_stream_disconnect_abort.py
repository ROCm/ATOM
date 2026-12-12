# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A stream whose client leaves while it waits in ``send`` is aborted at once.

The app's two ``@app.middleware("http")`` layers are ``BaseHTTPMiddleware``,
which passes each chunk through a zero-buffer memory stream: the response task
waits in ``send`` until the layer above takes the chunk. Starlette cancels that
task on disconnect and does not close the body, so the stream generator stays
at its ``yield``. Its ``finally`` aborts the request, but only once asyncio's
finalizer closes it, and the generator sits in reference cycles: with full
collections deferred that may be never, and the engine decodes until
``max_tokens`` for a client that has gone.
"""

from __future__ import annotations

import asyncio
import gc
import json
import pathlib
import re
from types import SimpleNamespace

import pytest

from atom.entrypoints.openai import api_server

SEQ_ID = 7

ROUTES = {
    "chat": (
        "/v1/chat/completions",
        {"model": "m", "messages": [{"role": "user", "content": "hi"}]},
    ),
    "completions": ("/v1/completions", {"model": "m", "prompt": "hi"}),
    "messages": (
        "/v1/messages",
        {
            "model": "m",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}],
        },
    ),
    "responses": ("/v1/responses", {"model": "m", "input": "hi"}),
}


@pytest.fixture
def no_collector():
    """The collector off, as a deployment that defers full collections runs."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


@pytest.fixture
def engine(monkeypatch):
    """An engine that decodes forever and records the seqs it is told to abort."""
    state = SimpleNamespace(
        aborted=[],
        frames=0,
        config=SimpleNamespace(generation_config=SimpleNamespace(), max_model_len=64),
        io_processor=SimpleNamespace(requests={}, encode_prompt=lambda _t: [1, 2]),
    )
    state.core_mgr = SimpleNamespace(abort_request=state.aborted.append)

    class EndlessCollector:
        """Output queued faster than the client reads it: no wait for any."""

        async def get(self):
            state.frames += 1
            return {"text": "x", "token_ids": [1]}

    async def setup(*_args, **_kwargs):
        state.io_processor.requests[SEQ_ID] = object()
        return SEQ_ID, EndlessCollector(), 2

    for name, value in {
        "engine": state,
        "model_name": "m",
        "_request_logger": None,
        "_get_engine_config": lambda: None,
        "default_chat_template_kwargs": {},
        "reasoning_toggle": None,
        "custom_message_encoder": None,
        "tool_call_parser_cls": None,
        "tokenizer": SimpleNamespace(
            encode=lambda *_a, **_kw: [1, 2], decode=lambda *_a, **_kw: ""
        ),
        "apply_chat_template": lambda *_a, **_kw: "prompt",
        "setup_streaming_request": setup,
    }.items():
        monkeypatch.setattr(api_server, name, value)
    return state


async def _until_backed_up(engine, still: int = 20) -> None:
    """Wait until the stream stops asking the engine for output."""
    last, quiet = -1, 0
    for _ in range(1000):
        await asyncio.sleep(0)
        if engine.frames != last:
            last, quiet = engine.frames, 0
        elif (quiet := quiet + 1) == still:
            return
    raise AssertionError("the stream never backed up")


async def _disconnect_mid_send(
    engine, path: str, body: dict, stall_at: int = 2
) -> tuple[list[int], list[bytes]]:
    """POST a stream, stop reading it, then hang up: -> (statuses, frames).

    The client stops reading at frame ``stall_at``, as a socket whose buffer
    is full does: a stream's frames behind it back up through each middleware's
    zero-buffer stream until the response task waits in ``send``. Then the
    client disconnects, and the request has to be aborted by the time the
    cancelled response returns.
    """
    stalled = asyncio.Event()
    hung_up = asyncio.Event()
    request = [
        {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}
    ]
    statuses, frames = [], []

    async def receive():
        if request:
            return request.pop()
        await hung_up.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.start":
            statuses.append(message["status"])
        elif message.get("body") and not hung_up.is_set():
            frames.append(message["body"])
            if len(frames) == stall_at:
                stalled.set()
                await hung_up.wait()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 8000),
        "state": {},
    }
    response = asyncio.create_task(api_server.app(scope, receive, send))
    await asyncio.wait(
        (response, asyncio.create_task(stalled.wait())),
        timeout=10,
        return_when=asyncio.FIRST_COMPLETED,
    )
    assert stalled.is_set(), f"no stream: {statuses} {frames}"
    # Backed up: the response task waits in `send`, not in the generator, so
    # the stream stops asking the engine for output.
    await _until_backed_up(engine)
    hung_up.set()
    await response
    return statuses, frames


@pytest.mark.parametrize("route", list(ROUTES))
def test_a_stream_cancelled_mid_send_aborts_before_the_cancel_returns(
    engine, no_collector, route
):
    path, body = ROUTES[route]

    async def scenario():
        await _disconnect_mid_send(engine, path, {**body, "stream": True})
        # Checked before anything else runs on the loop: asyncio's finalizer
        # (and `asyncio.run`'s shutdown) would close the generator later.
        return list(engine.aborted), dict(engine.io_processor.requests)

    aborted, live = asyncio.run(scenario())
    assert aborted == [SEQ_ID]
    assert live == {}


EARLY_ROUTES = {route: ROUTES[route] for route in ("chat", "completions")}


@pytest.fixture
def early_prefill(engine, monkeypatch):
    """A P/D prefill answered early: line 1 of its NDJSON answer at once, line
    2 when the prefill ends, which here it never does."""

    async def generate_async(*_args, **_kwargs):
        engine.io_processor.requests[SEQ_ID] = object()
        yield {
            "text": "",
            "token_ids": [],
            "logprobs": None,
            "finish_reason": "length",
            "num_tokens_input": 2,
            "num_tokens_output": 0,
            "ttft": 0.0,
            "tpot": 0.0,
            "latency": 0.0,
            "num_cached_tokens": 0,
            "kv_transfer_output_meta_info": {"transfer_id": "early-1", "dp_rank": 0},
            "_early_prefill": api_server._EarlyPrefill(
                SimpleNamespace(id=SEQ_ID), asyncio.Queue()
            ),
        }

    monkeypatch.setattr(api_server, "generate_async", generate_async)


@pytest.mark.parametrize("route", list(EARLY_ROUTES))
def test_an_early_answer_the_router_leaves_aborts_its_prefill_through_the_app(
    engine, early_prefill, no_collector, route
):
    """The router leaves while line 1 is on its way. Through the app's
    middleware the line is taken at once and the cancel lands in the answer's
    wait for the prefill, whose `except` aborts it."""
    path, body = EARLY_ROUTES[route]

    async def scenario():
        statuses, frames = await _disconnect_mid_send(engine, path, body, stall_at=1)
        return statuses, frames, list(engine.aborted)

    statuses, frames, aborted = asyncio.run(scenario())
    assert statuses == [200]
    line_1 = json.loads(frames[0])
    assert line_1["kv_transfer_params"]["transfer_id"] == "early-1"
    assert aborted == [SEQ_ID]


def test_an_early_answer_cancelled_in_its_own_send_aborts_its_prefill(
    engine, no_collector
):
    """The answer's own `send` waits, as uvicorn's does under flow control,
    and the router leaves: the answer stays at line 1's `yield`, and P stops
    the prefill by the time the cancelled answer returns, not when the
    collector finalizes it."""
    hung_up = asyncio.Event()
    lines = []

    async def receive():
        await hung_up.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message.get("body"):
            lines.append(message["body"])
            hung_up.set()
            await asyncio.Event().wait()

    async def scenario():
        engine.io_processor.requests[SEQ_ID] = object()
        early = api_server._EarlyPrefill(SimpleNamespace(id=SEQ_ID), asyncio.Queue())
        answer = api_server._nonstream_response({"id": "x"}, {"_early_prefill": early})
        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}}
        await answer(scope, receive, send)
        return list(engine.aborted)

    assert asyncio.run(scenario()) == [SEQ_ID]
    assert lines == [b'{"id":"x"}\n']


def test_closing_the_client_stream_at_its_yield_closes_what_it_wraps(no_collector):
    """At once, not when the wrapped stream is finalized: a reference cycle
    through it would leave that to the collector."""
    closed = []

    async def stream():
        try:
            yield "data: one\n\n"
            yield "data: two\n\n"
        finally:
            closed.append(True)

    async def scenario():
        out = api_server._client_stream(stream(), "req")
        await out.__anext__()
        await out.aclose()
        return list(closed)

    assert asyncio.run(scenario()) == [True]


def test_every_streaming_response_closes_its_body():
    """A streaming route added with a plain `StreamingResponse` would bring
    the leak back for its requests."""
    src = pathlib.Path(api_server.__file__).read_text(encoding="utf-8")
    responses = re.findall(r"(?<!class )\b(\w*StreamingResponse)\(", src)
    assert responses and set(responses) == {"_ClosingStreamingResponse"}
