# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A request the server ended itself (a weight cache daemon's `stop` or
`load`, KV that did not reach a P/D decode), as each API's route answers it:
503 and why, and a stream an error event in that API's form."""

from types import SimpleNamespace

import pytest

from atom.entrypoints.openai import api_server
from atom.entrypoints.openai.protocol import raise_for_server_abort
from atom.entrypoints.openai.streaming_dispatch import StreamOutputCollector
from atom.model_engine.engine_core_mgr import CoreManager
from atom.model_engine.request import KV_LOST, NO_KV_RECEIVER, SERVER_ABORT_REASON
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
# The APIs atomesh serves on a P/D pair: it reads there that the KV was lost.
PD_ROUTES = ("/v1/chat/completions", "/v1/completions")


@pytest.fixture(params=[WHY, KV_LOST + WHY, NO_KV_RECEIVER])
def why(request):
    return request.param


@pytest.fixture
def cleaned(server, monkeypatch, why):  # noqa: F811
    """The engine ends every request as a stop does. Returns what the streams
    then abort in it: [(seq id, aborted)]."""

    async def generate(prompt, _sampling, _request_id, **kwargs):
        raise_for_server_abort(SERVER_ABORT_REASON + why)
        yield {}

    async def setup(prompt, _sampling, _request_id, **kwargs):
        collector = StreamOutputCollector("r")
        ended = {"token_ids": [], "text": "", "finished": True}
        collector.put_nowait({**ended, "finish_reason": SERVER_ABORT_REASON + why})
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
def test_a_request_the_server_ended_is_answered_503_and_why(cleaned, path, why):
    reply = _post(path, {"model": "m", **ROUTES[path][0]})
    assert reply.status_code == 503
    assert f"Request aborted: {why.removeprefix(KV_LOST)}" in reply.text
    if path in PD_ROUTES:
        assert ("x-atom-pd-kv-lost" in reply.headers) == why.startswith(KV_LOST)


@pytest.mark.parametrize("path", ROUTES)
def test_a_stream_the_server_ended_gets_an_error_in_its_apis_form(cleaned, path, why):
    body, error = ROUTES[path]
    reply = _post(path, {"model": "m", "stream": True, **body})
    assert reply.status_code == 200
    assert error in reply.text
    assert f"Request aborted: {why.removeprefix(KV_LOST)}" in reply.text
    if path in PD_ROUTES:
        assert ('"kv_lost":true' in reply.text) == why.startswith(KV_LOST)
    # The engine ended it: the stream has nothing to abort there.
    assert cleaned == [(1, False)]


def test_only_a_request_without_its_kv_is_logged(why, caplog):
    manager = CoreManager.__new__(CoreManager)
    manager.label, manager._seq_id_to_callback = "test", {1: print}
    seq = SimpleNamespace(id=1, leave_reason=SERVER_ABORT_REASON + why)
    assert manager._deliver_terminal_output(seq)
    assert ("returned without running" in caplog.text) == (why != WHY)
