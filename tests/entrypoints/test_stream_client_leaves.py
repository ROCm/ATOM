# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A client that leaves while a frame is being sent to it: the request ends in the
engine at once, not when a garbage collection finds the suspended generator."""

import asyncio
import gc

import pytest
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import ClientDisconnect

from atom.entrypoints.openai import api_server


@pytest.fixture(autouse=True)
def no_gc():
    gc.collect()
    gc.disable()
    yield
    gc.enable()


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

    return api_server._ClientStreamingResponse(
        api_server._client_stream(source(), "r"), media_type="text/event-stream"
    )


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
