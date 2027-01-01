# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3 tool calls held to their schemas on /v1/messages and /v1/responses,
as on /v1/chat/completions (ATOM_TOOL_CALL_GRAMMAR).

No GPU: the engine is the stub of test_pd_messages_responses, and the grammar
step only records what it was asked to hold.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest

from atom.entrypoints.openai import api_server
from atom.entrypoints.openai.serving_anthropic import anthropic_to_openai_tool_choice
from atom.entrypoints.openai.tool_parser.kimi_k3_tool_parser import KimiK3Parser
from atom.structured_output.validation import (
    TOOL_CALL_GRAMMAR_SCHEMA,
    validate_execution_options,
)

from . import test_pd_messages_responses as pd

WRITE_SCHEMA = {
    "type": "object",
    "properties": {"path": {"type": "string"}},
    "required": ["path"],
}
OPENAI_WRITE = {
    "type": "function",
    "function": {"name": "write", "description": "", "parameters": WRITE_SCHEMA},
}

ANTHROPIC_WRITE = {"name": "write", "input_schema": WRITE_SCHEMA}
RESPONSES_WRITE = {"type": "function", "name": "write", "parameters": WRITE_SCHEMA}


@pytest.fixture
def grammar(monkeypatch):
    """The stub engine with K3's parser on the route; record each tool-call
    grammar request, and hold the request to it as the real step does."""
    pd.stub_engine(monkeypatch)
    seen = []

    async def configure(engine, config, params, channel, **kwargs):
        seen.append(kwargs)
        params.json_schema = TOOL_CALL_GRAMMAR_SCHEMA
        return True

    monkeypatch.setattr(api_server, "tool_call_parser_cls", KimiK3Parser)
    monkeypatch.setattr(api_server, "configure_tool_call_grammar", configure)
    monkeypatch.setattr(api_server, "_get_engine_config", lambda: None)
    return seen


# A K3 call cut where its arguments open: what a grammar decode error leaves.
CUT_CALL = '<|open|>tools<|sep|><|open|>call tool="write" index="1"<|sep|>'


def _finishing_with(monkeypatch, reason, text=""):
    async def generate(prompt, _sampling, _request_id, **_kw):
        yield {
            "text": text,
            "finish_reason": reason,
            "num_cached_tokens": 0,
            "num_tokens_input": len(prompt),
            "num_tokens_output": 1,
        }

    class Collector:
        async def get(self):
            return {
                "text": text,
                "token_ids": [],
                "finished": True,
                "finish_reason": reason,
            }

    async def setup(prompt, *_a, **_kw):
        return 1, Collector(), len(prompt)

    monkeypatch.setattr(api_server, "generate_async", generate)
    monkeypatch.setattr(api_server, "setup_streaming_request", setup)


@pytest.mark.parametrize(
    "choice, expected",
    [
        (None, "auto"),
        ({"type": "auto"}, "auto"),
        ({"type": "any"}, "required"),
        ({"type": "none"}, "none"),
        (
            {"type": "tool", "name": "write"},
            {"type": "function", "function": {"name": "write"}},
        ),
    ],
)
def test_anthropic_tool_choice_in_chat_spelling(choice, expected):
    assert anthropic_to_openai_tool_choice(choice) == expected


class TestMessages:
    @pytest.mark.parametrize(
        "choice", [{"type": "tool", "name": "other"}, {"type": "tool"}]
    )
    def test_a_tool_choice_naming_no_declared_tool_is_a_400(self, grammar, choice):
        response = pd._messages(tools=[ANTHROPIC_WRITE], tool_choice=choice)
        assert response.status_code == 400
        body = json.loads(response.body)
        assert body["error"]["type"] == "invalid_request_error"
        assert "tool_choice" in body["error"]["message"]
        assert grammar == []

    @pytest.mark.parametrize("stream", [False, True])
    def test_tool_calls_are_held_to_their_schemas(self, grammar, stream):
        pd._messages(
            tools=[ANTHROPIC_WRITE], tool_choice={"type": "any"}, stream=stream
        )
        assert len(grammar) == 1
        assert grammar[0]["parser_cls"] is KimiK3Parser
        assert grammar[0]["tools"] == [OPENAI_WRITE]
        assert grammar[0]["tool_choice"] == "required"

    @pytest.mark.parametrize("stream", [False, True])
    def test_a_grammar_decode_error_is_an_error(self, grammar, monkeypatch, stream):
        _finishing_with(monkeypatch, "structured_output_error")
        response = pd._messages(tools=[ANTHROPIC_WRITE], stream=stream)
        if not stream:
            assert response.status_code == 500
            assert (
                "Structured decoding failed"
                in json.loads(response.body)["error"]["message"]
            )
            return

        async def frames():
            return [f async for f in response.body_iterator]

        text = "".join(
            f if isinstance(f, str) else f.decode() for f in asyncio.run(frames())
        )
        # An error frame, then the terminator every failed stream ends on.
        assert "Structured decoding failed" in text
        assert text.index("event: error") < text.index("event: message_stop")


class TestResponses:
    @pytest.mark.parametrize("stream", [False, True])
    def test_tool_calls_are_held_to_their_schemas(self, grammar, stream):
        response = pd._responses(
            {
                "model": "m",
                "input": "hi",
                "tools": [RESPONSES_WRITE],
                "tool_choice": "required",
                "stream": stream,
            }
        )
        assert response.status_code == 200
        assert len(grammar) == 1
        assert grammar[0]["parser_cls"] is KimiK3Parser
        assert [t["function"]["name"] for t in grammar[0]["tools"]] == ["write"]
        assert grammar[0]["tool_choice"] == "required"

    def test_a_response_format_is_not_also_held_as_tool_calls(self, grammar):
        pd._responses(
            {
                "model": "m",
                "input": "hi",
                "tools": [RESPONSES_WRITE],
                "text": {"format": {"type": "json_object"}},
            }
        )
        assert grammar == []

    @pytest.mark.parametrize("stream", [False, True])
    def test_a_grammar_decode_error_is_an_error(self, grammar, monkeypatch, stream):
        _finishing_with(monkeypatch, "structured_output_error", CUT_CALL)
        response = pd._responses(
            {"model": "m", "input": "hi", "tools": [RESPONSES_WRITE], "stream": stream}
        )
        if not stream:
            assert response.status_code == 500
            assert "Structured decoding failed" in response.json()["error"]["message"]
            return
        # The failure, and no frame for the call the error cut.
        assert "response.failed" in response.text
        assert "Structured decoding failed" in response.text
        assert "function_call" not in response.text


@pytest.mark.parametrize("route", ["chat", "messages", "responses"])
def test_stop_strings_leave_the_tool_calls_held(route, grammar, monkeypatch):
    # Stop strings are read on the answer, before the tool calls; the engine
    # no longer carries them, so the grammar's execution check admits them.
    # They used to turn the tool-call grammar off.
    checked = []

    async def configure(engine, config, params, channel, **kwargs):
        validate_execution_options(SimpleNamespace(), params)
        checked.append((params.stop_strings, channel.stops))
        return True

    monkeypatch.setattr(api_server, "configure_tool_call_grammar", configure)
    # The stub tokenizer has no special tokens: no stop stays on the engine.
    monkeypatch.setattr(api_server, "_special_ids", lambda _tokenizer: frozenset())
    if route == "messages":
        pd._messages(tools=[ANTHROPIC_WRITE], stop_sequences=["END"])
    elif route == "responses":
        pd._responses(
            {"model": "m", "input": "hi", "tools": [RESPONSES_WRITE], "stop": ["END"]}
        )
    else:
        pd._post(
            "/v1/chat/completions",
            {
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [OPENAI_WRITE],
                "stop": ["END"],
            },
        )
    assert checked == [(None, ("END",))]
