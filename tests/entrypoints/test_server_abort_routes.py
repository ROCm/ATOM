# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A request the server ended itself (a weight cache daemon's `stop` or
`load`), as each API's route answers it: 503 and why, and a stream an error
event in that API's form."""

import pytest

from atom.entrypoints.openai import api_server
from atom.entrypoints.openai.protocol import raise_for_server_abort
from atom.entrypoints.openai.streaming_dispatch import StreamOutputCollector
from atom.model_engine.request import SERVER_ABORT_REASON
from tests.entrypoints.test_pd_messages_responses import _post, server  # noqa: F401

WHY = "the server is loading other model weights, send the request again"
MESSAGES = [{"role": "user", "content": "hi"}]
# Each route's body, and what its stream ends with instead of a finish.
ROUTES = {
    "/v1/chat/completions": ({"messages": MESSAGES}, '"code":"server_abort"'),
    "/v1/completions": ({"prompt": "hi"}, '"code":"server_abort"'),
    "/v1/messages": ({"messages": MESSAGES, "max_tokens": 16}, "event: error"),
    "/v1/responses": ({"input": "hi"}, "event: response.failed"),
}


@pytest.fixture
def cleaned(server, monkeypatch):  # noqa: F811
    """The engine ends every request as a stop does. Returns what the streams
    then abort in it: [(seq id, aborted)]."""

    async def generate(prompt, _sampling, _request_id, **kwargs):
        raise_for_server_abort(SERVER_ABORT_REASON + WHY)
        yield {}

    async def setup(prompt, _sampling, _request_id, **kwargs):
        collector = StreamOutputCollector("r")
        ended = {"token_ids": [], "text": "", "finished": True}
        collector.put_nowait({**ended, "finish_reason": SERVER_ABORT_REASON + WHY})
        return 1, collector, len(prompt)

    cleaned = []
    monkeypatch.setattr(api_server, "generate_async", generate)
    monkeypatch.setattr(api_server, "setup_streaming_request", setup)
    monkeypatch.setattr(
        api_server,
        "cleanup_stream",
        lambda seq_id, aborted=False: cleaned.append((seq_id, aborted)),
    )
    return cleaned


@pytest.mark.parametrize("path", ROUTES)
def test_a_request_the_server_ended_is_answered_503_and_why(cleaned, path):
    reply = _post(path, {"model": "m", **ROUTES[path][0]})
    assert reply.status_code == 503 and WHY in reply.text
    assert "x-atom-pd-kv-lost" not in reply.headers  # its own doing


@pytest.mark.parametrize("path", ROUTES)
def test_a_stream_the_server_ended_gets_an_error_in_its_apis_form(cleaned, path):
    body, error = ROUTES[path]
    reply = _post(path, {"model": "m", "stream": True, **body})
    assert reply.status_code == 200
    assert error in reply.text and WHY in reply.text
    assert "kv_lost" not in reply.text
    # The engine ended it: the stream has nothing to abort there.
    assert cleaned == [(1, False)]
