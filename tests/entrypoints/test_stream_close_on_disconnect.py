# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A streaming client that hangs up ends its engine request as the response
ends, not when the garbage collector gets to the stream.

Every streaming endpoint aborts its engine sequence in its body generator's
``finally`` (`cleanup_stream(aborted=True)`). Starlette stops iterating the
body on a hang-up but does not close it: where the hang-up's cancellation lands
while the response is in ``send`` (or handing a frame through
``BaseHTTPMiddleware``, which the API server stacks twice), the body is left
suspended at a ``yield``, and the abort waits for the garbage collector, or
for the sequence to end by itself.

Driven at the ASGI level, CPU only: a client that hangs up while the response
is sending its third frame.
"""

import ast
import asyncio
import gc
from pathlib import Path

import anyio
import pytest
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.routing import Route

from atom.entrypoints.openai import api_server, serving_completion
from atom.entrypoints.openai.stream_response import ClosingStreamingResponse

SCOPE = {
    "type": "http",
    "asgi": {"version": "3.0", "spec_version": "2.3"},  # uvicorn's
    "http_version": "1.1",
    "method": "GET",
    "scheme": "http",
    "path": "/stream",
    "raw_path": b"/stream",
    "root_path": "",
    "query_string": b"",
    "headers": [],
    "server": ("testserver", 80),
    "client": ("testclient", 1),
}


class Body:
    """A stream body: frames until closed; records whether its ``finally``
    ran and how (`cleanup_stream`'s ``aborted``)."""

    def __init__(self):
        self.closed = None  # None: open; else the `aborted` its finally saw

    async def frames(self):
        aborted = True
        try:
            while True:
                await asyncio.sleep(0)
                yield "data: {}\n\n"
        finally:
            self.closed = aborted


async def _drive(app, hang_up_after: int = 3) -> list:
    """Run ``app`` (an ASGI app or response) for a client that hangs up while
    the response sends frame ``hang_up_after``: the hang-up's cancellation
    lands in ``send``, outside the body generator."""
    hung_up = asyncio.Event()
    requested = [False]
    bodies = []

    async def receive():
        if not requested[0]:
            requested[0] = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await hung_up.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body" and message.get("body"):
            bodies.append(message["body"])
            if len(bodies) >= hang_up_after:
                hung_up.set()
                await asyncio.sleep(0.05)

    await asyncio.wait_for(app(dict(SCOPE), receive, send), 10)
    return bodies


def test_a_hang_up_in_send_closes_the_body():
    """The body's ``finally`` (the abort) has run when the response returns.
    Starlette's own ``StreamingResponse`` leaves the body suspended here as of
    1.10; that is not asserted, so a Starlette that starts closing it does not
    fail this file."""
    body = Body()

    async def run():
        response = ClosingStreamingResponse(
            body.frames(), media_type="text/event-stream"
        )
        await _drive(response)
        return body.closed

    assert asyncio.run(run()) is True


async def _never(*_):
    await asyncio.sleep(3600)


def test_a_response_cancelled_in_send_closes_the_body():
    """Not a hang-up: the response's own task is cancelled while it is in
    ``send``, so ``super().__call__`` raises instead of returning. The body is
    closed all the same (the ``finally`` of ``__call__``)."""
    body = Body()

    async def run():
        in_send = asyncio.Event()

        async def send(message):
            if message["type"] == "http.response.body" and message.get("body"):
                in_send.set()
                await _never()

        response = ClosingStreamingResponse(
            body.frames(), media_type="text/event-stream"
        )
        task = asyncio.ensure_future(response(dict(SCOPE), _never, send))
        await asyncio.wait_for(in_send.wait(), 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return body.closed

    assert asyncio.run(run()) is True


def test_a_cancelled_scope_does_not_cut_a_cleanup_that_awaits():
    """The response ends inside a cancelled anyio scope, which cancels every
    await under it again. The body's ``finally`` awaits (as an abort may), and
    still runs to its end: closing is shielded."""
    cleaned = []

    async def frames():
        try:
            while True:
                await asyncio.sleep(0)
                yield "data: {}\n\n"
        finally:
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            cleaned.append(True)

    async def run():
        in_send = asyncio.Event()

        async def send(message):
            if message["type"] == "http.response.body" and message.get("body"):
                in_send.set()
                await _never()

        response = ClosingStreamingResponse(frames(), media_type="text/event-stream")
        async with anyio.create_task_group() as tg:

            async def cancel_once_in_send():
                await in_send.wait()
                tg.cancel_scope.cancel()

            tg.start_soon(cancel_once_in_send)
            await response(dict(SCOPE), _never, send)
        # Read before the loop shuts down: `asyncio.run` finalizes a body
        # left open on its way out, which would hide a response that did not.
        return list(cleaned)

    assert asyncio.run(run()) == [True]


def test_every_streaming_response_of_the_api_server_closes_its_body():
    """A route that went back to Starlette's ``StreamingResponse`` would leave
    its body open on a hang-up, and no test above would notice: they build
    their own responses. All five streaming responses the API server returns
    are ``ClosingStreamingResponse``."""
    tree = ast.parse(Path(api_server.__file__).read_text(encoding="utf-8"))
    called = [
        getattr(node.func, "id", None) or getattr(node.func, "attr", "")
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
    ]
    streaming = [name for name in called if name.endswith("StreamingResponse")]
    assert len(streaming) == 5, f"the endpoint count changed ({len(streaming)})"
    assert set(streaming) == {"ClosingStreamingResponse"}


async def _passthrough(request, call_next):
    return await call_next(request)


def test_the_body_is_closed_through_two_http_middlewares():
    """The API server's stack: two ``@app.middleware("http")`` around the
    route, each a BaseHTTPMiddleware that hands the body on through a memory
    stream."""
    body = Body()

    async def route(request):
        return ClosingStreamingResponse(body.frames(), media_type="text/event-stream")

    app = Starlette(
        routes=[Route("/stream", route)],
        middleware=[Middleware(BaseHTTPMiddleware, dispatch=_passthrough)] * 2,
    )

    async def run():
        # No collection while this waits: one would finalize a body the
        # response left open, and the wait below would then see it closed.
        collecting = gc.isenabled()
        gc.disable()
        try:
            await _drive(app)
            # BaseHTTPMiddleware ends the route's task in its own task group,
            # just after the response it returned
            for _ in range(100):
                if body.closed is not None:
                    break
                await asyncio.sleep(0.01)
            return body.closed
        finally:
            if collecting:
                gc.enable()

    assert asyncio.run(run()) is True


def test_client_stream_closes_the_stream_it_wraps():
    """`_client_stream` is the body of the four streaming responses a client
    reads (the fifth is P's two-line answer to the P/D router); closed, it
    closes the endpoint's generator, whose ``finally`` is the abort."""
    body = Body()

    async def run():
        outer = api_server._client_stream(body.frames(), "req-1")
        assert (await outer.__anext__()).startswith("data:")
        assert body.closed is None
        await outer.aclose()
        return body.closed

    assert asyncio.run(run()) is True


class Collector:
    """`StreamOutputCollector.get()`: one token a step, never finished."""

    async def get(self):
        await asyncio.sleep(0)
        return {"text": "x", "token_ids": [7], "finished": False}


def test_a_completion_stream_the_client_left_aborts_its_seq_as_the_response_ends():
    """/v1/completions end to end through the response: the seq is aborted
    (`cleanup_stream(seq_id, aborted=True)`) before the response returns."""
    streams = []  # each `cleanup_stream` call: (seq_id, aborted)
    cleaned = []

    def cleanup_stream(seq_id, aborted=False):
        streams.append((seq_id, aborted))

    gen = serving_completion.stream_completion_response(
        "req-1",
        "model",
        Collector(),
        42,
        3,
        cleanup_stream,
        cleaned.append,
    )
    response = ClosingStreamingResponse(
        api_server._client_stream(gen, "req-1"), media_type="text/event-stream"
    )

    async def run():
        await _drive(response)
        # Read before the loop shuts down: `asyncio.run` finalizes a body left
        # open on its way out, and its abort would then look like the response's.
        return list(streams), list(cleaned)

    assert asyncio.run(run()) == ([(42, True)], ["req-1"])


def test_a_finished_stream_closes_as_a_no_op():
    """A body sent to its end is already closed: closing it again runs its
    ``finally`` no second time."""
    finally_runs = []

    async def frames():
        try:
            yield "data: [DONE]\n\n"
        finally:
            finally_runs.append(1)

    async def run():
        sent = []

        async def receive():
            await asyncio.sleep(3600)

        async def send(message):
            sent.append(message)

        await ClosingStreamingResponse(frames())(dict(SCOPE), receive, send)
        return sent

    sent = asyncio.run(run())
    assert finally_runs == [1]
    assert sent[-1] == {"type": "http.response.body", "body": b"", "more_body": False}
