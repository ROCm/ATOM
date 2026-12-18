"""Token-byte preservation and SSE probability attachment."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from atom.entrypoints.openai import api_server
from atom.entrypoints.openai.logprobs import (
    LogprobCollector,
    LogprobsProcessor,
    TokenBytes,
    claim_logprobs,
)
from atom.entrypoints.openai.sse import iter_sse_data
from atom.entrypoints.openai.streaming_dispatch import StreamOutputCollector
from tests.logprob_helpers import token_logprob

from .test_api_compatibility import post
from .test_api_compatibility import server as _server_fixture

server = _server_fixture


def codec():
    vocab = {
        0: "hello",
        1: "Ġworld",
        2: "ä",
        3: "¸",
        4: "Ń",
        5: "</think>",
        6: "40",
        7: "<eos>",
    }
    return TokenBytes(
        SimpleNamespace(
            backend_tokenizer=SimpleNamespace(
                decoder=SimpleNamespace(__getstate__=lambda: b'{"type":"ByteLevel"}')
            ),
            all_special_ids=[7],
            added_tokens_decoder={},
            get_vocab=lambda: {v: k for k, v in vocab.items()},
            convert_ids_to_tokens=lambda i: vocab[i],
        )
    )


def rec(rank=1):
    return token_logprob(-0.25, rank, ((0, -0.25), (1, -1.5)))


def test_bytes_across_chinese_tokens_and_special_eos():
    tracker = LogprobsProcessor(codec(), 1)
    text = tracker.feed([2, 3, 4, 7], [rec()] * 4, finished=True)
    rows = tracker.take(text)
    assert len(rows) == 3
    assert bytes(b for row in rows for b in row["bytes"]) == "中".encode()
    assert rows[0]["bytes"] == [0xE4]
    assert all(len(row["top_logprobs"]) == 1 for row in rows)


def test_reasoning_delimiter_and_rank_sentinel():
    tracker = LogprobsProcessor(codec(), 0)
    text = tracker.feed([0, 5, 6], [rec(), rec(), rec(21)], finished=True)
    assert tracker.take(text[:5])[0]["logprob"] == -0.25
    rows = tracker.take(text[-2:])
    assert len(rows) == 1 and rows[0]["logprob"] == -9999.0
    assert rows[0]["top_logprobs"] == []


def test_truncated_utf8_keeps_original_token_bytes():
    tracker = LogprobsProcessor(codec())
    text = tracker.feed([2], [rec()], finished=True)
    rows = tracker.take(text)
    assert rows[0]["bytes"] == [0xE4]
    assert rows[0]["logprob"] == -0.25


def test_coalescing_keeps_probabilities_and_choice_identity():
    async def run():
        source = StreamOutputCollector()
        source.put_nowait((1, {"token_ids": [0], "logprobs": [rec()], "text": "hello"}))
        source.put_nowait(
            (
                1,
                {
                    "token_ids": [1],
                    "logprobs": [rec()],
                    "text": " world",
                    "finished": True,
                },
            )
        )
        wrapper = LogprobCollector(source, codec(), 2, n=2)
        index, chunk = await wrapper.get()
        assert index == 1 and len(chunk["logprobs"]) == 2
        assert wrapper.trackers[0].store.records == []

        async def frames():
            from atom.entrypoints.openai.serving_chat import create_chat_chunk

            yield create_chat_chunk(
                "req",
                "model",
                delta={"content": chunk["text"]},
                index=1,
                with_logprobs=True,
                logprob_values=claim_logprobs([{"content": chunk["text"]}])[0],
            )
            yield "data: [DONE]\n\n"

        result = [x async for x in frames()]
        value = json.loads(next(iter_sse_data(result[0])))
        rows = value["choices"][0]["logprobs"]["content"]
        assert len(rows) == 2
        assert bytes(b for row in rows for b in row["bytes"]) == b"hello world"
        assert result[-1] == "data: [DONE]\n\n"

    asyncio.run(run())


def test_missing_probability_does_not_succeed_silently():
    tracker = LogprobsProcessor(codec())
    with pytest.raises(RuntimeError, match="Missing"):
        tracker.feed([0], None)


def test_stream_tracker_preserves_partial_tokens_and_closes_store():
    tracker = LogprobsProcessor(codec())
    for _ in range(100):
        text = tracker.feed([0], [rec()])
        assert len(tracker.take(text[:4])) == 1
        assert tracker.take(text[4:]) == []
    tracker.close()
    assert tracker.store.records == []


def test_non_bytelevel_tokenizer_is_explicitly_rejected():
    with pytest.raises(ValueError, match="ByteLevel"):
        TokenBytes(SimpleNamespace())


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("top_k", [0, 1, 2])
@pytest.mark.parametrize("with_tools", [False, True])
def test_chat_route_transports_actual_records(
    server, monkeypatch, stream, top_k, with_tools
):
    monkeypatch.setattr(api_server, "TokenBytes", lambda tokenizer: codec())
    server.chunks = [
        {
            "text": "hello",
            "token_ids": [0],
            "logprobs": [rec()],
            "finished": True,
            "finish_reason": "eos",
        }
    ]

    async def generate(prompt, params, *args, **kwargs):
        assert params.logprobs and params.top_logprobs == top_k
        yield {
            "text": "hello",
            "token_ids": [0],
            "logprobs": [rec()],
            "finish_reason": "eos",
            "num_tokens_input": 2,
            "num_tokens_output": 1,
        }

    monkeypatch.setattr(api_server, "generate_async", generate)
    response = post(
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none",
            "logprobs": True,
            "top_logprobs": top_k,
            "stream": stream,
            **(
                {
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "weather",
                                "parameters": {"type": "object"},
                            },
                        }
                    ],
                    "tool_choice": "none",
                }
                if with_tools
                else {}
            ),
        },
    )
    assert response.status_code == 200, response.text
    if stream:
        chunks = [
            json.loads(data)
            for data in iter_sse_data(response.text)
            if data != "[DONE]"
        ]
        rows = [
            r
            for chunk in chunks
            for choice in chunk.get("choices", [])
            for r in (choice.get("logprobs") or {}).get("content", [])
        ]
    else:
        rows = response.json()["choices"][0]["logprobs"]["content"]
    assert len(rows) == 1 and rows[0]["logprob"] == -0.25
    assert len(rows[0]["top_logprobs"]) == top_k


@pytest.mark.parametrize("stream", [False, True])
def test_top_logprobs_dependency_is_rejected_before_work(server, stream):
    response = post(
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": "hi"}],
            "top_logprobs": 1,
            "stream": stream,
        },
    )
    assert response.status_code == 400
    assert "logprobs=true" in response.json()["error"]["message"]
    assert not server.generations and not server.templates


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_rapidserve_logprobs_rejected_before_generation(server, stream, enabled):
    api_server.engine.config.enable_rapidserve = True
    response = post(
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": "hi"}],
            "logprobs": enabled,
            "stream": stream,
        },
    )
    if enabled:
        assert response.status_code == 400
        assert "RapidServe" in response.json()["error"]["message"]
        assert not server.generations and not server.templates
    else:
        assert response.status_code == 200, response.text
        assert server.generations


def test_service_codec_is_lazy_reused_and_replaced_with_tokenizer(server, monkeypatch):
    created = []
    monkeypatch.setattr(
        api_server.tokenizer,
        "convert_ids_to_tokens",
        codec().tokenizer.convert_ids_to_tokens,
        raising=False,
    )

    def make_codec(tokenizer):
        result = codec()
        result.tokenizer = tokenizer
        created.append(result)
        return result

    monkeypatch.setattr(api_server, "TokenBytes", make_codec)
    monkeypatch.setattr(api_server.app.state, "logprob_codec", None, raising=False)

    async def generate(prompt, params, *args, **kwargs):
        yield {
            "text": "hello",
            "token_ids": [0],
            "logprobs": [rec()],
            "finish_reason": "eos",
            "num_tokens_input": 2,
            "num_tokens_output": 1,
        }

    monkeypatch.setattr(api_server, "generate_async", generate)
    request = {
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "none",
    }
    assert post("/v1/chat/completions", request).status_code == 200
    assert created == []
    request["logprobs"] = True
    for _ in range(2):
        response = post("/v1/chat/completions", request)
        assert response.status_code == 200, response.text
    assert len(created) == 1
    assert api_server.app.state.logprob_codec is created[0]
    # Simulate a stale codec after replacing the service tokenizer.
    created[0].tokenizer = object()
    assert post("/v1/chat/completions", request).status_code == 200
    assert len(created) == 2
    assert api_server.app.state.logprob_codec is created[1]


@pytest.mark.parametrize(
    "tokens, stop, answer, kept",
    [
        ([0, 1, 5, 0, 1, 6], "o w", "hell", [b"hello"]),
        ([0, 1, 5, 6, 6, 0], "xyzab", "4040hello", [b"40", b"40", b"hello"]),
    ],
    ids=["cut", "held-token"],
)
def test_a_stop_cut_keeps_the_answers_logprobs(tokens, stop, answer, kept):
    """The answer text held for a stop keeps its token records until it is
    sent or cut: the content's rows are those of the text the client gets."""
    from atom.entrypoints.openai.reasoning import ReasoningChannel
    from atom.entrypoints.openai.serving_chat import stream_chat_response

    chunks = iter(
        {"token_ids": [token], "logprobs": [rec()], "finished": i == len(tokens) - 1}
        for i, token in enumerate(tokens)
    )
    source = SimpleNamespace(get=lambda: asyncio.sleep(0, next(chunks)))  # one a step

    async def run():
        gen = stream_chat_response(
            "req",
            "model",
            LogprobCollector(source, codec(), 0),
            0,
            1,
            lambda *a, **k: None,
            lambda *a: None,
            reasoning=ReasoningChannel(starts_open=True, stops=(stop,)),
        )
        return [frame async for frame in gen]

    content, rows, reasons = "", [], []
    for frame in asyncio.run(run()):
        for data in iter_sse_data(frame):
            if data.startswith("{"):
                for choice in json.loads(data)["choices"]:
                    content += choice["delta"].get("content") or ""
                    rows += ((choice.get("logprobs") or {}).get("content")) or []
                    reasons.append(choice["finish_reason"])
    assert content == answer and reasons[-1] == "stop"
    assert [bytes(row["bytes"]) for row in rows] == kept
