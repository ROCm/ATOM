# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A request the server ended itself (a weight cache daemon's `stop` or
`load`): the client is answered an error, not a completion cut short."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from atom.entrypoints.openai.protocol import (
    STREAM_DONE_MESSAGE,
    ServerAborted,
    raise_for_server_abort,
    server_aborted_frames,
)
from atom.entrypoints.openai.serving_chat import (
    stream_chat_response,
    stream_chat_response_fanout,
)
from atom.entrypoints.openai.serving_completion import (
    stream_completion_response,
    stream_completion_response_fanout,
)
from atom.entrypoints.openai.streaming_dispatch import StreamOutputCollector
from atom.model_engine.request import (
    SERVER_ABORT_REASON,
    RequestOutput,
    server_abort,
)
from atom.sampling_params import SamplingParams

WHY = "the server is loading other model weights, send the request again"
ENDED = {
    "token_ids": [],
    "text": "",
    "finished": True,
    "finish_reason": SERVER_ABORT_REASON + WHY,
}


def test_a_finish_reason_says_whether_the_server_ended_the_request():
    assert server_abort(SERVER_ABORT_REASON + WHY) == WHY
    # A client that went away, and the ordinary ends, are not that.
    for other in (None, "", "aborted", "stop", "max_tokens"):
        assert server_abort(other) is None
        raise_for_server_abort(other)
    with pytest.raises(ServerAborted) as raised:
        raise_for_server_abort(SERVER_ABORT_REASON + WHY)
    assert raised.value.status_code == 503 and WHY in str(raised.value)


async def _rest(stream) -> list:
    """What the stream still sends. One that waits for a sibling the engine
    never answers for does not end: a failure here, not a hang."""

    async def read():
        return [frame async for frame in stream]

    return await asyncio.wait_for(read(), 5)


def test_a_stream_the_server_ended_gets_an_error_and_not_a_stop():
    cleaned = []

    async def frames():
        collector = StreamOutputCollector("r")
        stream = stream_completion_response(
            "id",
            "m",
            collector,
            7,
            3,
            lambda seq_id, aborted=False: cleaned.append((seq_id, aborted)),
            lambda request_id: None,
        )
        collector.put_nowait({"token_ids": [1], "text": "a", "finished": False})
        first = await stream.__anext__()
        collector.put_nowait(dict(ENDED))
        return first, await _rest(stream)

    first, rest = asyncio.run(frames())
    assert json.loads(first[len("data: ") :])["choices"][0]["text"] == "a"
    # No finish chunk: what the client got is not passed off as complete.
    (end,) = rest
    assert end.endswith(STREAM_DONE_MESSAGE) and "finish_reason" not in end
    error = json.loads(end.split("\n\n")[0][len("data: ") :])["error"]
    assert error["code"] == "server_abort" and WHY in error["message"]
    assert end == server_aborted_frames(ServerAborted(WHY))
    # The engine ended it: the stream has nothing to abort there.
    assert cleaned == [(7, False)]


@pytest.mark.parametrize("siblings", [False, True])
@pytest.mark.parametrize(
    "one, fanout",
    [
        (stream_completion_response, stream_completion_response_fanout),
        (stream_chat_response, stream_chat_response_fanout),
    ],
)
def test_a_stream_the_server_ended_gets_the_error_on_either_api(one, fanout, siblings):
    cleaned = []

    async def frames():
        collector = StreamOutputCollector("r")
        common = {
            "request_id": "id",
            "model": "m",
            "num_prompt_tokens": 3,
            "cleanup_stream": lambda seq_id, aborted=False: cleaned.append(
                (seq_id, aborted)
            ),
            "cleanup_request": lambda request_id: None,
        }
        if siblings:
            collector.put_nowait((0, dict(ENDED)))
            stream = fanout(shared_collector=collector, seq_ids=[7, 8], **common)
        else:
            collector.put_nowait(dict(ENDED))
            stream = one(stream_collector=collector, seq_id=7, **common)
        return await _rest(stream)

    (end,) = asyncio.run(frames())
    assert end == server_aborted_frames(ServerAborted(WHY))
    # A sibling may not have reached the engine when it stopped: it would run,
    # for nobody, once the weights are in use again.
    assert sorted(cleaned) == ([(7, True), (8, True)] if siblings else [(7, False)])


@pytest.fixture
def stopped(monkeypatch):
    """`api_server` over an engine that ends what it is given as a weight
    cache daemon's stop does: (the module, the seq ids it was told to abort)."""
    from atom.entrypoints.openai import api_server as api

    seqs = [SimpleNamespace(id=i, num_prompt_tokens=3, max_tokens=1) for i in (11, 12)]
    callbacks, aborted = [], []

    def preprocess(_prompt, _sampling, stream_callback=None, **kw):
        callbacks[:] = [stream_callback]
        return seqs[0]

    def preprocess_fanout(_prompt, _sampling, stream_callbacks=None, **kw):
        callbacks[:] = stream_callbacks
        return seqs

    def add_request(submitted):  # one sibling ends; the other is on its way
        reason = SERVER_ABORT_REASON + WHY
        callbacks[0](RequestOutput(submitted[0].id, [], True, reason))

    engine = SimpleNamespace(
        io_processor=SimpleNamespace(
            preprocess=preprocess,
            preprocess_fanout=preprocess_fanout,
            requests={seq.id: seq for seq in seqs},
        ),
        core_mgr=SimpleNamespace(add_request=add_request, abort_request=aborted.append),
    )
    monkeypatch.setattr(api, "engine", engine)
    monkeypatch.setattr(api, "_validate_sequence_context_length", lambda *_a: None)
    return api, aborted


def test_a_request_the_server_ended_raises_and_answers_no_completion(stopped):
    api, aborted = stopped
    sampling = SamplingParams(max_tokens=1)

    async def text():
        return [out async for out in api.generate_async([1, 2, 3], sampling, "r")]

    async def image():
        generate = api.generate_async_multimodal([1, 2, 3], {}, sampling, "r")
        return [out async for out in generate]

    for answers in (text, image):
        with pytest.raises(ServerAborted) as raised:
            asyncio.run(answers())
        assert raised.value.status_code == 503 and WHY in str(raised.value)
    # The engine ended it: nothing to abort there, and it is forgotten.
    assert aborted == [] and 11 not in api.engine.io_processor.requests


def test_the_other_choices_of_a_request_the_server_ended_are_aborted(stopped):
    api, aborted = stopped
    sampling = SamplingParams(max_tokens=1, n=2, temperature=0.5)

    async def answers():  # the other choice never ends: not waited for
        generate = api.generate_async_fanout([1, 2, 3], sampling, "r")
        return await asyncio.wait_for(generate, 5)

    with pytest.raises(ServerAborted):
        asyncio.run(answers())
    assert aborted == [11, 12] and api.engine.io_processor.requests == {}


def test_an_evacuated_chat_stream_ends_with_the_tokens_it_made():
    from atom.entrypoints.openai.protocol import PARALLEL_SWITCH_EVACUATED

    async def frames():
        collector = StreamOutputCollector("r")
        stream = stream_chat_response(
            "id",
            "m",
            collector,
            7,
            3,
            lambda seq_id, aborted=False: None,
            lambda request_id: None,
        )
        collector.put_nowait({"token_ids": [11, 12], "text": "ab", "finished": False})
        out = [await stream.__anext__(), await stream.__anext__()]
        collector.put_nowait(
            {
                "token_ids": [13],
                "text": "",
                "finished": True,
                "finish_reason": SERVER_ABORT_REASON + PARALLEL_SWITCH_EVACUATED,
            }
        )
        return out, await _rest(stream)

    first, rest = asyncio.run(frames())
    assert (
        json.loads(first[1][len("data: ") :])["choices"][0]["delta"]["content"] == "ab"
    )
    # The router carries the stream on elsewhere: no [DONE], no error.
    (end,) = rest
    assert STREAM_DONE_MESSAGE not in end
    # 13 came with the abort: made, though its text never reached the client
    # (the next decode sends it), so the router counts it.
    assert json.loads(end[len("data: ") :]) == {
        "atom_evacuated": {"output_token_ids": [11, 12, 13]}
    }


def test_an_unreceived_evacuation_asks_the_router_to_pull_from_p():
    from atom.entrypoints.openai.protocol import PARALLEL_SWITCH_UNRECEIVED

    async def frames():
        collector = StreamOutputCollector("r")
        stream = stream_chat_response(
            "id",
            "m",
            collector,
            7,
            3,
            lambda seq_id, aborted=False: None,
            lambda request_id: None,
        )
        collector.put_nowait(
            {
                "token_ids": [],
                "text": "",
                "finished": True,
                "finish_reason": SERVER_ABORT_REASON + PARALLEL_SWITCH_UNRECEIVED,
            }
        )
        return await _rest(stream)

    frames_out = asyncio.run(frames())
    end = frames_out[-1]
    assert STREAM_DONE_MESSAGE not in end
    assert json.loads(end[len("data: ") :]) == {
        "atom_evacuated": {"output_token_ids": [], "pull": True}
    }
