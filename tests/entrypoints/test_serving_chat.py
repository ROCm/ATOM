# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for chat completion serving logic (chunk creation, response building)."""

import ast
import asyncio
import inspect
import json
import pathlib
import time
import tracemalloc

import pytest

from atom.entrypoints.openai import api_server, serving_chat
from atom.entrypoints.openai.protocol import (
    openai_stop_reason,
    openai_stop_reason_with_calls,
)
from atom.entrypoints.openai.reasoning import NO_REASONING, ReasoningChannel
from atom.entrypoints.openai.serving_anthropic import (
    anthropic_to_openai_tools,
    completes_a_tool_call,
)
from atom.entrypoints.openai.serving_chat import (
    _build_chat_choice,
    build_chat_response,
    build_chat_response_multi,
    create_chat_chunk,
    normalize_chat_tools,
    stream_chat_response,
    stream_chat_response_fanout,
    validate_tool_list,
)
from atom.entrypoints.openai.streaming_dispatch import StreamOutputCollector
from atom.entrypoints.openai.tool_parser import ToolCallStreamParser, parse_tool_calls
from atom.entrypoints.openai.tool_parser.glm_tool_parser import GlmParser
from atom.entrypoints.openai.tool_parser.kimi_k3_tool_parser import KimiK3Parser
from atom.entrypoints.openai.tool_parser.kimi_tool_parser import KimiParser
from atom.entrypoints.openai.tool_parser.qwen3_tool_parser import QwenXmlParser
from atom.entrypoints.openai.tool_parser.registry import forbids_tool_calls
from atom.entrypoints.openai.tool_parser.tool_parser import usable_tool_name

# ============================================================================
# normalize_chat_tools Tests
# ============================================================================


class TestNormalizeChatTools:
    def test_converts_anthropic_tool_schema(self):
        tools = [
            {
                "name": "search",
                "description": "Search documents",
                "input_schema": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                },
            }
        ]

        assert normalize_chat_tools(tools) == [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "Search documents",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                    },
                },
            }
        ]

    def test_preserves_openai_tool_schema(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "parameters": {"type": "object"},
                },
            }
        ]

        assert normalize_chat_tools(tools) == tools

    def test_leaves_malformed_tool_for_validator(self):
        tools = [{"name": "search", "input_schema": "not-an-object"}]

        assert normalize_chat_tools(tools) == tools


# ============================================================================
# create_chat_chunk Tests
# ============================================================================


class TestCreateChatChunk:
    """Tests for SSE chunk creation."""

    def test_content_chunk(self):
        chunk_str = create_chat_chunk("req-1", "test-model", delta={"content": "Hello"})
        assert chunk_str.startswith("data: ")
        assert chunk_str.endswith("\n\n")
        data = json.loads(chunk_str[6:])
        assert data["id"] == "req-1"
        assert data["object"] == "chat.completion.chunk"
        assert data["choices"][0]["delta"]["content"] == "Hello"
        assert data["choices"][0]["finish_reason"] is None

    def test_reasoning_content_chunk(self):
        chunk_str = create_chat_chunk(
            "req-1", "model", delta={"reasoning_content": "thinking..."}
        )
        data = json.loads(chunk_str[6:])
        assert data["choices"][0]["delta"]["reasoning_content"] == "thinking..."

    def test_role_chunk(self):
        chunk_str = create_chat_chunk("req-1", "model", delta={"role": "assistant"})
        data = json.loads(chunk_str[6:])
        assert data["choices"][0]["delta"]["role"] == "assistant"

    def test_empty_delta(self):
        chunk_str = create_chat_chunk("req-1", "model")
        data = json.loads(chunk_str[6:])
        assert data["choices"][0]["delta"] == {}

    def test_role_chunk_includes_empty_content(self):
        chunk_str = create_chat_chunk(
            "req-1", "model", delta={"role": "assistant", "content": ""}
        )
        data = json.loads(chunk_str[6:])
        assert data["choices"][0]["delta"]["role"] == "assistant"
        assert data["choices"][0]["delta"]["content"] == ""

    def test_finish_reason(self):
        chunk_str = create_chat_chunk("req-1", "model", finish_reason="stop")
        data = json.loads(chunk_str[6:])
        assert data["choices"][0]["finish_reason"] == "stop"

    def test_usage_chunk(self):
        usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        chunk_str = create_chat_chunk("req-1", "model", usage=usage)
        data = json.loads(chunk_str[6:])
        assert data["usage"]["total_tokens"] == 15


# ============================================================================
# build_chat_response Tests
# ============================================================================


class TestBuildChatResponse:
    """Tests for non-streaming chat response building."""

    def _make_output(self, **overrides):
        defaults = {
            "text": "Hello!",
            "finish_reason": "stop",
            "num_tokens_input": 10,
            "num_tokens_output": 5,
            "ttft": 0.1,
            "tpot": 0.02,
            "latency": 0.5,
        }
        defaults.update(overrides)
        return defaults

    def test_basic_response(self):
        output = self._make_output(text="Hello!")
        resp = build_chat_response("req-1", "model", "Hello!", output)
        assert resp.id == "req-1"
        assert resp.model == "model"
        assert resp.choices[0]["message"]["content"] == "Hello!"
        assert resp.choices[0]["message"]["role"] == "assistant"
        assert resp.usage["total_tokens"] == 15

    def test_reasoning_separation(self):
        raw_text = "<think>I should say hello</think>Hello!"
        output = self._make_output(text=raw_text)
        resp = build_chat_response("req-1", "model", raw_text, output)
        assert resp.choices[0]["message"]["content"] == "Hello!"
        assert resp.choices[0]["message"]["reasoning_content"] == "I should say hello"

    def test_no_reasoning(self):
        output = self._make_output(text="No thinking here")
        resp = build_chat_response("req-1", "model", "No thinking here", output)
        assert resp.choices[0]["message"]["content"] == "No thinking here"
        assert "reasoning_content" not in resp.choices[0]["message"]

    def test_tool_call_parsed(self):
        raw = (
            "Hi"
            "<|tool_calls_section_begin|>"
            "<|tool_call_begin|>functions.exec:0"
            '<|tool_call_argument_begin|>{"cmd": "ls"}'
            "<|tool_call_end|>"
            "<|tool_calls_section_end|>"
        )
        output = self._make_output(text=raw)
        # The format is the one resolved at startup, so it has to be passed.
        # Leaving it off used to reach a cascade over the *output*, which is
        # how an answer quoting these tokens got its text deleted.
        resp = build_chat_response(
            "req-1",
            "model",
            raw,
            output,
            tools=[
                {
                    "type": "function",
                    "function": {"name": "exec", "parameters": {}},
                }
            ],
            tool_parser_cls=KimiParser,
        )
        assert resp.choices[0]["message"]["content"] == "Hi"
        assert "tool_calls" in resp.choices[0]["message"]
        tc = resp.choices[0]["message"]["tool_calls"][0]
        assert tc["function"]["name"] == "exec"
        assert '"cmd"' in tc["function"]["arguments"]
        assert resp.choices[0]["finish_reason"] == "tool_calls"

    def test_timing_in_usage(self):
        output = self._make_output(ttft=0.15, tpot=0.03, latency=0.8)
        resp = build_chat_response("req-1", "model", "text", output)
        assert resp.usage["ttft_s"] == 0.15
        assert resp.usage["tpot_s"] == 0.03
        assert resp.usage["latency_s"] == 0.8


# ============================================================================
# build_chat_response_multi Tests (SamplingParams.n > 1 fan-out)
# ============================================================================


class TestBuildChatResponseMulti:
    """Tests for multi-choice (n>1) non-streaming chat response."""

    def _make_output(self, **overrides):
        defaults = {
            "text": "Hello!",
            "finish_reason": "stop",
            "num_tokens_input": 10,
            "num_tokens_output": 5,
            "ttft": 0.1,
            "tpot": 0.02,
            "latency": 0.5,
        }
        defaults.update(overrides)
        return defaults

    def test_choice_count_matches_fanout(self):
        outputs = [self._make_output(text=f"answer-{i}") for i in range(4)]
        resp = build_chat_response_multi("req-2", "model", outputs)
        assert len(resp.choices) == 4

    def test_choice_indices_are_zero_to_n_minus_one(self):
        outputs = [self._make_output(text=f"answer-{i}") for i in range(3)]
        resp = build_chat_response_multi("req-2", "model", outputs)
        assert [c["index"] for c in resp.choices] == [0, 1, 2]

    def test_per_choice_content_preserved(self):
        outputs = [
            self._make_output(text="first answer"),
            self._make_output(text="second answer"),
        ]
        resp = build_chat_response_multi("req-2", "model", outputs)
        assert resp.choices[0]["message"]["content"] == "first answer"
        assert resp.choices[1]["message"]["content"] == "second answer"

    def test_completion_tokens_summed_across_siblings(self):
        outputs = [
            self._make_output(num_tokens_output=5),
            self._make_output(num_tokens_output=7),
            self._make_output(num_tokens_output=3),
        ]
        resp = build_chat_response_multi("req-2", "model", outputs)
        assert resp.usage["completion_tokens"] == 15
        # prompt tokens come from the shared prompt and should not be multiplied
        assert resp.usage["prompt_tokens"] == 10
        assert resp.usage["total_tokens"] == 25
        assert resp.usage["num_choices"] == 3

    def test_latency_is_max_across_siblings(self):
        outputs = [
            self._make_output(latency=0.3),
            self._make_output(latency=0.9),
            self._make_output(latency=0.5),
        ]
        resp = build_chat_response_multi("req-2", "model", outputs)
        assert resp.usage["latency_s"] == 0.9

    def test_reasoning_separated_per_choice(self):
        outputs = [
            self._make_output(text="<think>reasoning A</think>answer A"),
            self._make_output(text="plain answer B"),
        ]
        resp = build_chat_response_multi("req-2", "model", outputs)
        assert resp.choices[0]["message"]["content"] == "answer A"
        assert resp.choices[0]["message"]["reasoning_content"] == "reasoning A"
        assert resp.choices[1]["message"]["content"] == "plain answer B"
        assert "reasoning_content" not in resp.choices[1]["message"]


class TestCreateChatChunkWithIndex:
    """Tests for the ``index`` parameter added for fan-out streaming."""

    def test_default_index_is_zero(self):
        chunk_str = create_chat_chunk("req", "model", delta={"content": "hi"})
        data = json.loads(chunk_str[6:])
        assert data["choices"][0]["index"] == 0

    def test_explicit_index_propagated(self):
        chunk_str = create_chat_chunk("req", "model", delta={"content": "hi"}, index=3)
        data = json.loads(chunk_str[6:])
        assert data["choices"][0]["index"] == 3


# ============================================================================
# Streaming Role Chunk Content Regression Tests
# ============================================================================


class TestStreamingRoleChunkContent:
    """End-to-end regression test for the streamed role-announcement chunk.

    The unit test above (test_role_chunk_includes_empty_content) only checks
    that create_chat_chunk() can serialize a delta it's handed directly. It
    does not exercise stream_chat_response / stream_chat_response_fanout, so
    a regression that drops content="" inside those generators would not be
    caught. This drives both generators directly with a minimal queue
    payload and asserts the first emitted SSE chunk includes content="".
    """

    @pytest.mark.parametrize("stream_interval", [0, 20])
    def test_single_stream_role_chunk_has_empty_content(self, stream_interval):
        async def run():
            collector = StreamOutputCollector("req-1", stream_interval=stream_interval)
            collector.put_nowait({"text": "Hi", "token_ids": [1], "finished": True})
            gen = stream_chat_response(
                request_id="req-1",
                model="model",
                stream_collector=collector,
                seq_id=0,
                num_prompt_tokens=1,
                cleanup_stream=lambda *a, **k: None,
                cleanup_request=lambda *a, **k: None,
            )
            first_chunk = await gen.__anext__()
            await gen.aclose()
            return first_chunk

        first_chunk = asyncio.run(run())
        assert first_chunk.startswith("data: ")
        data = json.loads(first_chunk[6:])
        delta = data["choices"][0]["delta"]
        assert delta["role"] == "assistant"
        assert delta["content"] == ""

    @pytest.mark.parametrize("stream_interval", [0, 20])
    def test_fanout_stream_role_chunks_have_empty_content(self, stream_interval):
        async def run():
            collector = StreamOutputCollector("req-2", stream_interval=stream_interval)
            # Empty text + finished=False means each pending chunk triggers
            # *only* the role-announcement yield (no content/finish chunks
            # in between), so the first two yields are guaranteed to be
            # sibling 0's and sibling 1's role chunks respectively.
            collector.put_nowait((0, {"text": "", "token_ids": [], "finished": False}))
            collector.put_nowait((1, {"text": "", "token_ids": [], "finished": False}))
            gen = stream_chat_response_fanout(
                request_id="req-2",
                model="model",
                shared_collector=collector,
                seq_ids=[0, 1],
                num_prompt_tokens=1,
                cleanup_stream=lambda *a, **k: None,
                cleanup_request=lambda *a, **k: None,
            )
            chunk_0 = await gen.__anext__()
            chunk_1 = await gen.__anext__()
            await gen.aclose()
            return chunk_0, chunk_1

        chunk_0, chunk_1 = asyncio.run(run())
        for raw_chunk, expected_index in ((chunk_0, 0), (chunk_1, 1)):
            assert raw_chunk.startswith("data: ")
            data = json.loads(raw_chunk[6:])
            choice = data["choices"][0]
            assert choice["index"] == expected_index
            delta = choice["delta"]
            assert delta["role"] == "assistant"
            assert delta["content"] == ""


class TestFanoutCleanupSplit:
    """A fan-out has n streams but one request, and teardown reflects that.

    Per-sequence work (dropping the detokenizer state, aborting a seq that is
    still running) has to happen once per sibling; the per-request bookkeeping
    only once. Folding both into a single callback ran the request half n
    times, n-1 of them no-ops, and forced every caller to pass a seq id and a
    request id together when each half needs only one of them.
    """

    def _cleanup_calls(self, seq_ids):
        stream_calls, request_calls = [], []

        async def run():
            collector = StreamOutputCollector("req-3")
            for index in range(len(seq_ids)):
                collector.put_nowait(
                    (index, {"text": "", "token_ids": [], "finished": True})
                )
            gen = stream_chat_response_fanout(
                request_id="req-3",
                model="model",
                shared_collector=collector,
                seq_ids=seq_ids,
                num_prompt_tokens=1,
                cleanup_stream=lambda seq_id, **kwargs: stream_calls.append(seq_id),
                cleanup_request=request_calls.append,
            )
            async for _ in gen:
                pass

        asyncio.run(run())
        return stream_calls, request_calls

    def test_every_sibling_seq_is_torn_down(self):
        seq_ids = [70, 71, 72, 73]

        stream_calls, _ = self._cleanup_calls(seq_ids)

        assert stream_calls == seq_ids

    def test_the_request_is_torn_down_exactly_once(self):
        _, request_calls = self._cleanup_calls([70, 71, 72, 73])

        assert request_calls == ["req-3"]


class TestNoToolsMeansNoToolReadAhead:
    """Match SGLang: a request with no tools does not enter a tool region."""

    def test_an_unclosed_literal_does_not_stall_the_stream(self):
        async def run():
            collector = StreamOutputCollector("req-no-tools")
            collector.put_nowait(
                {
                    "text": "<tool_call> is syntax being discussed",
                    "token_ids": [1],
                    "finished": False,
                }
            )
            gen = stream_chat_response(
                request_id="req-no-tools",
                model="model",
                stream_collector=collector,
                seq_id=1,
                num_prompt_tokens=1,
                cleanup_stream=lambda *args, **kwargs: None,
                cleanup_request=lambda *args, **kwargs: None,
                tools=None,
                tool_parser_cls=GlmParser,
            )
            await gen.__anext__()  # role
            content = await asyncio.wait_for(gen.__anext__(), timeout=0.1)
            await gen.aclose()
            return json.loads(content[6:])["choices"][0]["delta"]["content"]

        assert asyncio.run(run()) == "<tool_call> is syntax being discussed"

    def test_non_streaming_path_matches(self):
        text = "<tool_call> is syntax being discussed"
        choice = _build_chat_choice(
            text,
            "eos",
            tools=None,
            tool_parser_cls=GlmParser,
        )

        assert choice["message"]["content"] == text
        assert "tool_calls" not in choice["message"]

    def test_channel_framing_is_still_consumed_without_tools(self):
        framed = (
            "<|open|>response<|sep|>Hello there."
            "<|close|>response<|sep|><|end_of_msg|>"
        )
        choice = _build_chat_choice(
            framed,
            "eos",
            tools=None,
            tool_parser_cls=KimiK3Parser,
        )

        assert choice["message"]["content"] == "Hello there."


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        },
    }
]
A_CALL = (
    "Sure. <tool_call><function=get_weather><parameter=city>Paris</parameter>"
    "</function></tool_call>"
)


class TestForbiddingToolCallsDoesNotDeleteTheAnswer:
    """`tool_choice="none"` suppresses the *call*, not the model's words.

    It used to be enforced at the twelve places an event is *sent*, across two
    entrypoints, while the parser went on consuming the region -- so the text
    was eaten and nothing took its place. Measured on the answer below: 89 of
    95 characters gone, no event, `finish_reason: stop`.

    The rule lives at the one place the parser is *asked*, as a
    `suppress_calls` flag. What that flag suppresses is *dispatch*, not
    reading. It used to also skip opening the region, on the reading that
    "the request said this cannot be a call, so it is prose" -- and that
    reading turned out to be false in its own terms: the bytes released were
    the model's wire markup, `<invoke name="get_weather">` and payload, on
    every format. The region is now buffered and parsed exactly as it is for
    a permitted call, and only the calls are dropped.

    Not by dropping the parser, which is where the first fix went. Dropping
    it drops everything else a parser does -- and a format whose framing
    wraps *every* answer then leaks that framing the moment a request says
    `none`: Kimi-K3's `Hello there.` arrived as
    `<|open|>response<|sep|>Hello there.<|close|>response<|sep|><|end_of_msg|>`.
    `test_a_format_that_normalises_its_framing_still_does` is that.

    Stated behaviourally and not as a scan of the source -- the scan this
    replaces was mutation-checked and accepted `or tool_choice != "none"`,
    and it hardcoded one module while the same gap sat in three others.
    """

    @staticmethod
    def _stream(tool_choice, chunk=7, text=A_CALL, parser_cls=QwenXmlParser):
        parser = ToolCallStreamParser(
            tools=TOOLS,
            parser_cls=parser_cls,
            suppress_calls=forbids_tool_calls(tool_choice),
        )
        events = []
        for i in range(0, len(text), chunk):
            events += parser.process(text[i : i + chunk])
        events += parser.flush()
        return events

    @pytest.mark.parametrize(
        "tool_choice",
        ["none", {"type": "none"}],
        ids=["openai-string", "anthropic-object"],
    )
    def test_the_answer_is_delivered_and_the_markup_is_not(self, tool_choice):
        """Both protocols' spellings, because both endpoints ask.

        The answer around the call survives. What does not survive is the
        call's own bytes: a client that asked for no tool calls is not asking
        to be shown the wire format.
        """
        events = self._stream(tool_choice)
        content = "".join(d for k, d in events if k == "content")
        assert "Sure." in content, "the answer was eaten again"
        for token in ("<tool_call>", "<function=", "<parameter=", "</function>"):
            assert token not in content, f"raw markup shown to the user: {token}"

    @pytest.mark.parametrize(
        "tool_choice",
        ["none", {"type": "none"}],
        ids=["openai-string", "anthropic-object"],
    )
    def test_and_no_call_is_reported(self, tool_choice):
        events = self._stream(tool_choice)
        assert [k for k, _ in events if k.startswith("tool_call")] == []
        assert not completes_a_tool_call(events)

    @pytest.mark.parametrize(
        "tool_choice", [None, "auto", "required", {"type": "auto"}]
    )
    def test_anything_else_still_calls_the_tool(self, tool_choice):
        """The prohibition is `none` and nothing else -- reading `required`
        or a named tool as one would silently stop every such request from
        ever producing a call."""
        events = self._stream(tool_choice)
        assert completes_a_tool_call(events)

    def test_the_two_paths_agree(self):
        streamed = "".join(d for k, d in self._stream("none") if k == "content")
        non_streaming, calls = parse_tool_calls(
            A_CALL, TOOLS, parser_cls=QwenXmlParser, suppress_calls=True
        )
        assert calls == [] and non_streaming == streamed

    def test_forbidding_calls_withholds_no_more_than_allowing_them(self):
        """Parity, not zero.

        Reading the format costs a region's worth of buffering, and that cost
        is the same whatever the request said about dispatch -- it is the
        latency `_PEEK_WINDOW` and `REGION_END_MARKERS` exist to bound, not
        something `tool_choice` should change. Zero was the old promise, and
        it was bought by not reading the format at all, which is what put the
        raw markup in the answer.
        """
        forbidden = sum(len(d) for k, d in self._held_back("none") if k == "content")
        allowed = sum(len(d) for k, d in self._held_back("auto") if k == "content")
        assert forbidden <= allowed, (
            f"forbidding calls held {forbidden} characters to EOS where "
            f"allowing them held {allowed}"
        )

    @staticmethod
    def _held_back(tool_choice, chunk=7):
        """Only what `flush` produced -- what streaming failed to deliver."""
        parser = ToolCallStreamParser(
            tools=TOOLS,
            parser_cls=QwenXmlParser,
            suppress_calls=forbids_tool_calls(tool_choice),
        )
        for i in range(0, len(A_CALL), chunk):
            parser.process(A_CALL[i : i + chunk])
        return parser.flush()

    def test_a_format_that_normalises_its_framing_still_does(self):
        """Suppressing a call must not also switch off reading the format.

        Kimi-K3 wraps every answer, tool call or not, in channel tokens that
        the reader removes. Answering `tool_choice: "none"` by using no
        parser removed nothing, so the client was handed the wire.
        """
        framed = (
            "<|open|>response<|sep|>Hello there."
            "<|close|>response<|sep|><|end_of_msg|>"
        )
        forbidden = "".join(
            d
            for k, d in self._stream("none", text=framed, parser_cls=KimiK3Parser)
            if k == "content"
        )
        allowed = "".join(
            d
            for k, d in self._stream(None, text=framed, parser_cls=KimiK3Parser)
            if k == "content"
        )
        assert forbidden == allowed == "Hello there."

    def test_every_construction_site_goes_through_the_helper(self):
        """The gap this had was a site nobody listed, so count them rather
        than list them: a parser built straight from the resolved class again
        is one endpoint that stopped honouring the field."""
        roots = [
            pathlib.Path(serving_chat.__file__),
            pathlib.Path(api_server.__file__),
        ]
        built = unguarded = 0
        for path in roots:
            for node in ast.walk(ast.parse(path.read_text())):
                if not isinstance(node, ast.Call):
                    continue
                fn = node.func
                name = getattr(fn, "id", None) or getattr(fn, "attr", None)
                if name not in ("ToolCallStreamParser", "parse_tool_calls"):
                    continue
                built += 1
                parser_arg = next(
                    (k.value for k in node.keywords if k.arg == "parser_cls"), None
                )
                suppress = next(
                    (k.value for k in node.keywords if k.arg == "suppress_calls"), None
                )
                via_helper = (
                    isinstance(suppress, ast.Call)
                    and getattr(suppress.func, "id", None) == "forbids_tool_calls"
                )
                if not (via_helper or _is_none(parser_arg)):
                    unguarded += 1
        assert built >= 4, f"only {built} construction sites found; matcher is stale"
        assert unguarded == 0, f"{unguarded} of {built} sites bypass the helper"


def _is_none(node) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


class TestTheStreamReportsWhyItStopped:
    """`stop` was hardcoded on every streaming path.

    So a response the engine cut off at `max_tokens` reported completion
    while `stream=false` reported `length` for the same generation, and an
    agentic client kept a truncated answer as final. A `stop_<token_id>`
    stop -- a model EOS token other than the primary one, which both
    endpoints report as an ordinary ending -- collapsed
    the same way. All three lines sat next to edits this branch made.
    """

    @pytest.mark.parametrize(
        "engine_reason, expected",
        [
            ("max_tokens", "length"),
            ("length", "length"),
            ("stop", "stop"),
            ("stop_163586", "stop"),
        ],
    )
    def test_the_two_paths_agree_on_the_reason(self, engine_reason, expected):
        assert _build_chat_choice("hi", engine_reason)["finish_reason"] == expected
        assert (openai_stop_reason(engine_reason) or "stop") == expected

    def test_no_reason_at_all_still_ends_the_stream(self):
        """The engine always gives one for a finished generation; if it did
        not, a stream still has to close on something."""
        assert (openai_stop_reason(None) or "stop") == "stop"

    def test_no_streaming_path_hardcodes_stop(self):
        """Counted rather than listed: the gap was a site nobody listed."""
        hardcoded = 0
        for path in (pathlib.Path(serving_chat.__file__),):
            for node in ast.walk(ast.parse(path.read_text())):
                if not isinstance(node, ast.IfExp):
                    continue
                orelse = node.orelse
                if isinstance(orelse, ast.Constant) and orelse.value == "stop":
                    hardcoded += 1
        assert hardcoded == 0, (
            f"{hardcoded} streaming path(s) still report `stop` regardless of "
            "why the engine stopped"
        )


class TestBeingCutShortOutranksHavingMadeACall:
    """`tool_calls` says "act on this"; `length` says "this is not all of it".

    A response the engine cut off mid-call still parses to a call -- every
    format's unclosed-region branch exists to salvage exactly that -- but its
    last argument value is silently truncated. Reporting `tool_calls` told the
    client to run the tool with half its arguments and no sign anything was
    missing. OpenAI reports `length` for a truncated response whatever else is
    in it.
    """

    @pytest.mark.parametrize(
        "engine_reason, has_calls, expected",
        [
            ("max_tokens", True, "length"),
            ("max_tokens", False, "length"),
            ("length", True, "length"),
            ("eos", True, "tool_calls"),
            ("stop_163586", True, "tool_calls"),
            ("eos", False, "stop"),
            (None, True, "tool_calls"),
            (None, False, "stop"),
        ],
    )
    def test_the_rule(self, engine_reason, has_calls, expected):
        assert openai_stop_reason_with_calls(engine_reason, has_calls) == expected

    def test_end_to_end_on_a_call_the_engine_cut_off(self):
        truncated = "<tool_call><function=get_weather><parameter=city>Par"
        choice = _build_chat_choice(
            truncated,
            "max_tokens",
            tools=TOOLS,
            tool_parser_cls=QwenXmlParser,
        )
        assert choice["message"]["tool_calls"], "the salvaged call is the premise"
        assert choice["finish_reason"] == "length"


class TestTheReasonAResponseEnded:
    """`""` is a reason the engine really forwards, and it is not absence.

    `Sequence.leave_reason` starts as the empty string, and a response with no
    recorded reason arrives carrying it. A truthiness test put
    `finish_reason: null` in the body, which the OpenAI schema reserves for a
    choice that is still being generated -- clients wait on it, and some SDKs
    reject the response outright.
    """

    def _choice(self, finish_reason):
        return _build_chat_choice(
            "the answer", finish_reason, 0, None, None, NO_REASONING, None
        )

    def test_an_empty_engine_reason_still_terminates_the_choice(self):
        assert self._choice("")["finish_reason"] == "stop"

    def test_and_a_genuinely_absent_one_is_still_null(self):
        assert self._choice(None)["finish_reason"] is None


class TestBothEndpointsAskOneQuestionAboutAToolName:
    """What a request may declare is what a parser can dispatch.

    There were two grammars. `protocol.TOOL_NAME_RE`
    (`^[A-Za-z_][A-Za-z0-9_-]*$`) guarded the chat entrance and was the
    stricter: it rejected a leading digit that OpenAI's own
    `^[a-zA-Z0-9_-]{1,64}$` allows, every non-ASCII name, and the
    `server.tool` spelling MCP namespaces with -- so declaring an MCP tool was
    a 400 before the model ever ran. `usable_tool_name` guarded the response
    side and allowed all three. And `/v1/messages` asked neither: it converted
    the tools and validated nothing, so the two endpoints disagreed about
    which tools were legal at all.
    """

    #: Names a client may legitimately declare, and the shape of the mistake
    #: each one used to be taken for.
    LEGAL = ("get_weather", "server.tool", "7z_extract", "查天气", "a-b", "_x")
    ILLEGAL = ("", "   ", "two words", ".hidden", "-lead", "a b.c")

    @staticmethod
    def _openai(name):
        return [{"type": "function", "function": {"name": name, "parameters": {}}}]

    @pytest.mark.parametrize("name", LEGAL)
    def test_a_dispatchable_name_is_accepted_by_the_chat_entrance(self, name):
        validate_tool_list(self._openai(name))

    @pytest.mark.parametrize("name", ILLEGAL)
    def test_an_undispatchable_name_is_refused_by_the_chat_entrance(self, name):
        with pytest.raises(ValueError):
            validate_tool_list(self._openai(name))

    @pytest.mark.parametrize("name", LEGAL + ILLEGAL)
    def test_the_entrance_and_the_parsers_agree(self, name):
        """The property, of which the two tables above are the illustration.

        Neither side may be the stricter: a name the entrance refuses is a
        tool the client cannot declare, and a name the parsers refuse is a
        call the model can never be seen to make.
        """
        try:
            validate_tool_list(self._openai(name))
            accepted = True
        except ValueError:
            accepted = False
        assert accepted == usable_tool_name(name), (
            f"the entrance and `usable_tool_name` disagree about {name!r}: "
            f"entrance={accepted}, parsers={usable_tool_name(name)}"
        )

    @pytest.mark.parametrize("name", LEGAL + ILLEGAL)
    def test_the_anthropic_entrance_asks_the_same_question(self, name):
        """`/v1/messages` validates the conversion, so there is one rule and
        not a second written in Anthropic's spelling."""
        converted = anthropic_to_openai_tools([{"name": name, "input_schema": {}}])
        try:
            validate_tool_list(converted)
            accepted = True
        except ValueError:
            accepted = False
        assert accepted == usable_tool_name(
            name
        ), f"/v1/messages and /v1/chat/completions disagree about {name!r}"


def _obj(required=(), typed=True, **properties):
    schema = {"type": "object"} if typed else {}
    schema["properties"] = properties
    if required:
        schema["required"] = list(required)
    return schema


def _ref(name):
    return {"$ref": f"#/$defs/{name}"}


def _needs(defs, value):
    """Parameters whose one argument, ``n``, is required and is ``value``."""
    return {**_obj(["n"], n=value), "$defs": defs}


_STR = {"type": "string"}
_LOOP = _obj(["next"], next=_ref("Loop"))


# Kimi Vendor Verifier `tool_call_json_schema` (`go_validator_cases.jsonl`):
# the parameters walle refuses (`*_reject`), and recursive ones it accepts.
_UNENDING = {
    "recursion_required_self": {
        **_obj(node=_ref("N")),
        "$defs": {"N": _obj(["next"], next=_ref("N"))},
    },
    "recursion_mutual_required": _needs(
        {"A": _obj(["b"], b=_ref("B")), "B": _obj(["a"], a=_ref("A"))}, _ref("A")
    ),
    "recursion_min_items": _needs(
        {
            "L1": _obj(["l2"], l2=_ref("L2")),
            "L2": {"type": "array", "minItems": 1, "items": _ref("L1")},
        },
        _ref("L1"),
    ),
    "recursion_hidden_branch": {
        **_obj(["label", "loop"], label=_STR, loop=_ref("Loop")),
        "$defs": {"Loop": _LOOP},
    },
    "typeless_object_required_cycle": _needs(
        {"N": _obj(["next"], typed=False, next=_ref("N"))}, _ref("N")
    ),
    "typeless_array_min_items_cycle": _needs(
        {"L": {"items": _ref("L"), "minItems": 1}}, _ref("L")
    ),
    "structure_anyof_cycle": _needs(
        {"Loop": _LOOP, "N": {**_obj(x=_STR), "anyOf": [_ref("Loop")]}}, _ref("N")
    ),
    "typeless_structure_anyof_cycle": _needs(
        {
            "Loop": _LOOP,
            "N": {**_obj(typed=False, x=_STR), "anyOf": [_ref("Loop")]},
        },
        _ref("N"),
    ),
    "array_structure_anyof_cycle": _needs(
        {
            "Loop": _LOOP,
            "N": {
                "type": "array",
                "items": _ref("Loop"),
                "minItems": 1,
                "anyOf": [{"type": "array"}],
            },
        },
        _ref("N"),
    ),
    # Not KVV's: the other ways a value must go through the loop.
    "items_past_the_prefix": _needs(
        {
            "L": {
                "type": "array",
                "prefixItems": [_STR],
                "items": _ref("L"),
                "minItems": 2,
            }
        },
        _ref("L"),
    ),
    "escaped_definition_name": _needs(
        {"a/b c~": _obj(["n"], n={"$ref": "#/$defs/a~1b%20c~0"})},
        {"$ref": "#/$defs/a~1b%20c~0"},
    ),
    "items_past_a_short_prefix": _needs(
        {
            "L": {
                "type": "array",
                "prefixItems": [_STR],
                "items": _ref("L"),
                "minItems": 1,
            }
        },
        _ref("L"),
    ),
    "root_self_ref": _obj(["n"], n={"$ref": "#"}),
    # A loop the parameters can do without is still refused where walle
    # walks: an optional property, `items`, an `anyOf` branch.
    "loop_via_items": {
        **_obj(xs={"type": "array", "items": _ref("Loop")}),
        "$defs": {"Loop": _LOOP},
    },
    "loop_via_a_finite_any_of_branch": {
        "anyOf": [_obj(node=_ref("Loop")), {"type": "null"}],
        "$defs": {"Loop": _LOOP},
    },
    # An anyOf none of whose branches ends: walle walks its branches too.
    "loop_inside_an_any_of_without_a_way_out": {
        **_obj(x={"anyOf": [_ref("Loop")]}),
        "$defs": {"Loop": _LOOP},
    },
    # Only a nested $id rebases refs; one at the root does not.
    "root_id": {
        **_obj(node=_ref("N")),
        "$id": "https://example.com/t",
        "$defs": {"N": _obj(["next"], next=_ref("N"))},
    },
    # The fragment is percent-decoded first: `%2F` is the pointer's `/`.
    "percent_encoded_pointer": _needs(
        {"Loop": _obj(["n"], n={"$ref": "#%2F$defs%2FLoop"})},
        {"$ref": "#%2F$defs%2FLoop"},
    ),
    "recursion_additional_properties_key_order": {
        **_needs({"Loop": _LOOP}, _ref("Loop")),
        "additionalProperties": _STR,
    },
}
_ENDING = {
    "recursion_optional_self": {
        **_obj(node=_ref("N")),
        "$defs": {"N": _obj(next=_ref("N"))},
    },
    "recursion_required_array_empty": _obj(
        ["children"], children={"type": "array", "items": {"$ref": "#"}}
    ),
    "recursion_mutual_array_empty": _needs(
        {
            "L1": _obj(["l2"], l2=_ref("L2")),
            "L2": {"type": "array", "items": _ref("L1")},
        },
        _ref("L1"),
    ),
    "typeless_object_optional_cycle": _needs(
        {"N": _obj(typed=False, next=_ref("N"))}, _ref("N")
    ),
    "typeless_array_optional_cycle": _needs({"L": {"items": _ref("L")}}, _ref("L")),
    "typeless_array_finite_items": _needs(
        {"L": {"items": {"enum": ["a"]}, "minItems": 1}}, _ref("L")
    ),
    "structure_anyof_terminating_branch": _needs(
        {
            "Loop": _LOOP,
            "N": {**_obj(x=_STR), "anyOf": [_ref("Loop"), {"required": ["x"]}]},
        },
        _ref("N"),
    ),
    "anyof_and_ref_same_terminating": _needs(
        {"A": _STR, "N": {"anyOf": [_ref("A")], "$ref": "#/$defs/A"}}, _ref("N")
    ),
    # Not KVV's: null ends the loop; and `false` takes nothing, but is no loop.
    "nullable_self": _needs(
        {"N": {**_obj(["next"], next=_ref("N")), "type": ["object", "null"]}},
        _ref("N"),
    ),
    "prefix_items_optional_self": _needs(
        {"L": {"type": "array", "prefixItems": [_ref("L")]}}, _ref("L")
    ),
    "one_of_null_escape": _needs(
        {"N": {"oneOf": [_obj(["next"], next=_ref("N")), {"type": "null"}]}}, _ref("N")
    ),
    # A literal ends the loop: a typeless schema's `1` is not an object.
    "enum_ends_a_typeless_loop": _needs(
        {"N": {"enum": [1], **_obj(["next"], typed=False, next=_ref("N"))}}, _ref("N")
    ),
    "const_ends_a_typeless_loop": _needs(
        {"N": {"const": 1, **_obj(["next"], typed=False, next=_ref("N"))}}, _ref("N")
    ),
    # A ref past 4 KiB reads as unresolved (decoding megabytes took seconds).
    "ref_past_4_kib": _needs(
        {"L" * 5000: _obj(["n"], n=_ref("L" * 5000))}, _ref("L" * 5000)
    ),
    # A typeless schema of both shapes may be either here, one that ends being
    # enough (walle reads it as an object, so refuses the object loops).
    "typeless_object_shape_ends_an_array_loop": _needs(
        {"L": {"properties": {"a": _STR}, "minItems": 1, "items": _ref("L")}},
        _ref("L"),
    ),
    "typeless_items_shape_ends_an_object_loop": _needs(
        {"L": {**_obj(["n"], typed=False, n=_ref("L")), "items": _STR}}, _ref("L")
    ),
    "typeless_required_shape_ends_an_array_loop": _needs(
        {"L": {"required": ["x"], "minItems": 1, "items": _ref("L")}}, _ref("L")
    ),
    "typeless_min_items_shape_ends_an_object_loop": _needs(
        {"L": {**_obj(["n"], typed=False, n=_ref("L")), "minItems": 1}}, _ref("L")
    ),
    "typeless_max_items_shape_ends_an_object_loop": _needs(
        {"L": {**_obj(["n"], typed=False, n=_ref("L")), "maxItems": 1}}, _ref("L")
    ),
    "typeless_prefix_items_shape_ends_an_object_loop": _needs(
        {"L": {**_obj(["n"], typed=False, n=_ref("L")), "prefixItems": [_STR]}},
        _ref("L"),
    ),
    # walle admits these: its termination reads neither `allOf`, `oneOf` nor
    # `prefixItems`, and it does not walk them, `additionalProperties`, a
    # `$ref`'s target or `properties` beside `required: []`.
    "prefix_items_min_self": _needs(
        {"L": {"type": "array", "prefixItems": [_ref("L")], "minItems": 1}}, _ref("L")
    ),
    "one_of_only_the_loop": _needs(
        {"Loop": _LOOP, "N": {"oneOf": [_ref("Loop")]}}, _ref("N")
    ),
    "typeless_prefix_items_cycle": _needs(
        {"L": {"prefixItems": [_ref("L")], "minItems": 1}}, _ref("L")
    ),
    "loop_through_all_of": _needs(
        {"N": {"allOf": [_obj(["next"], next=_ref("N"))]}}, _ref("N")
    ),
    "loop_via_prefix_items": {
        **_obj(xs={"type": "array", "prefixItems": [_ref("Loop")]}),
        "$defs": {"Loop": _LOOP},
    },
    "loop_via_additional_properties": {
        **_obj(),
        "additionalProperties": _ref("Loop"),
        "$defs": {"Loop": _LOOP},
    },
    "loop_via_all_of": {
        "allOf": [_obj(node=_ref("Loop"))],
        "$defs": {"Loop": _LOOP},
    },
    "loop_via_a_finite_one_of_branch": {
        "oneOf": [_obj(node=_ref("Loop")), {"type": "null"}],
        "$defs": {"Loop": _LOOP},
    },
    "loop_via_a_ref_target": {
        **_obj(node=_ref("Wrap")),
        "$defs": {"Wrap": _obj(inner=_ref("Loop")), "Loop": _LOOP},
    },
    "typeless_additional_properties_shape": _needs(
        {"L": {"additionalProperties": _STR, "minItems": 1, "items": _ref("L")}},
        _ref("L"),
    ),
    # Here an anyOf branch that ends is enough; walle walks the other too.
    "a_loop_in_an_any_of_branch_with_a_way_out": _obj(
        x={"anyOf": [_ref("Loop"), {"type": "null"}]}
    )
    | {"$defs": {"Loop": _LOOP}},
    # A scalar type ends a node before its $ref is read, as in walle.
    "nullable_ref_to_a_loop": _needs(
        {"N": {"type": ["object", "null"], "$ref": "#/$defs/Loop"}, "Loop": _LOOP},
        _ref("N"),
    ),
    # walle's walk skips a key named `$defs` or `additionalProperties`, even
    # as a property name.
    "loop_behind_a_property_named_additional_properties": {
        **_obj(additionalProperties=_ref("Loop")),
        "$defs": {"Loop": _LOOP},
    },
    "loop_behind_a_property_named_defs": {
        **_obj(**{"$defs": _ref("Loop")}),
        "$defs": {"Loop": _LOOP},
    },
    # walle checks a schema where a `$ref` names it, not the parameters
    # themselves: this required loop is behind a skipped name.
    "required_loop_behind_a_property_named_defs": {
        **_obj(["$defs"], **{"$defs": _ref("Loop")}),
        "$defs": {"Loop": _LOOP},
    },
    # An $anchor or another document's ref is not resolved: it reads as ending.
    "required_anchor_ref": _needs({}, {"$ref": "#node"}),
    "required_external_ref": _needs({}, {"$ref": "https://example.com/s.json"}),
    "required_empty_list": {
        **_obj(node=_ref("Loop")),
        "required": [],
        "$defs": {"Loop": _LOOP},
    },
    # A nested $id rebases the refs below it, which the check does not read.
    "nested_id": {
        **_obj(["n"], n=_ref("Node")),
        "$defs": {
            "Node": _obj(["e"], e=_ref("E")),
            "E": {
                **_obj(["n"], n=_ref("Node")),
                "$id": "https://example.com/e",
                "$defs": {"Node": _STR},
            },
        },
    },
    "ref_into_a_list": {"allOf": [{}], "properties": {"a": {"$ref": "#/allOf/²"}}},
    # Through an array index the check does not follow a ref: it reads as ending.
    "ref_through_an_index": {
        **_obj(["n"], n={"$ref": "#/$defs/L/anyOf/0"}),
        "$defs": {"Loop": _LOOP, "L": {"anyOf": [_LOOP]}},
    },
    "false_property": {
        **_obj(["a", "b"], a=_ref("A"), b=False),
        "$defs": {"A": _STR},
    },
}


class TestToolParametersWithUnendingRecursion:
    """KVV's walle rejects are a 400 at admission; nothing walle admits is
    refused."""

    @staticmethod
    def _tools(parameters):
        return [
            {"type": "function", "function": {"name": "t", "parameters": parameters}}
        ]

    @pytest.mark.parametrize("name", _UNENDING)
    def test_unending_recursion_is_refused(self, name):
        with pytest.raises(ValueError, match=r"^tools\[0\]\.function\.parameters: "):
            validate_tool_list(self._tools(_UNENDING[name]))

    @pytest.mark.parametrize("name", _ENDING)
    def test_recursion_that_can_end_is_admitted(self, name):
        validate_tool_list(self._tools(_ENDING[name]))

    def test_the_refusal_names_where_the_recursion_never_ends(self):
        with pytest.raises(ValueError, match="'#/properties/node'"):
            validate_tool_list(self._tools(_UNENDING["recursion_required_self"]))

    def test_every_endpoint_that_takes_tools_refuses_them(self):
        parameters = _UNENDING["recursion_hidden_branch"]
        with pytest.raises(ValueError):  # /v1/messages
            validate_tool_list(
                anthropic_to_openai_tools([{"name": "t", "input_schema": parameters}])
            )
        with pytest.raises(ValueError):  # a Kimi-K3 message's dynamic tools
            serving_chat.validate_chat_tools(
                None, [self._tools(parameters)], None, None
            )

    @staticmethod
    def _past_the_budget():
        """The chain ends, one link a round; the loop beside it does not, but
        deciding so takes past the visit budget."""
        defs = {f"D{i}": _obj(["n"], n=_ref(f"D{i + 1}")) for i in range(400)}
        parameters = _obj(["n", "loop"], n=_ref("D0"), loop=_ref("Loop"))
        parameters["$defs"] = {**defs, "D400": _STR, "Loop": _LOOP}
        return parameters

    def test_tools_without_a_loop_leave_the_budget_to_the_rest(self):
        # A tool without a $ref costs nothing; a recursive one that ends walks
        # each of its schemas once.
        wide = _obj(**{f"p{i}": {"type": "string"} for i in range(20000)})
        ending = _ENDING["recursion_optional_self"]
        schemas = [wide, ending, ending, ending, _UNENDING["recursion_hidden_branch"]]
        tools = [
            {"type": "function", "function": {"name": f"t{i}", "parameters": p}}
            for i, p in enumerate(schemas)
        ]
        with pytest.raises(ValueError, match=r"^tools\[4\]"):
            validate_tool_list(tools)

    def test_a_spent_budget_reads_no_further_schema(self):
        class Unread(dict):
            def get(self, *args):
                raise AssertionError("read after the request's budget was spent")

            __getitem__ = __contains__ = get

        tools = self._tools(self._past_the_budget())
        unread = Unread({"$ref": "#"})
        tools.append(
            {"type": "function", "function": {"name": "u", "parameters": unread}}
        )
        validate_tool_list(tools)

    def test_too_large_to_decide_is_admitted_at_a_bounded_cost(self):
        validate_tool_list(self._tools(self._past_the_budget()))

    def test_a_request_s_tools_share_one_budget(self):
        tools = self._tools(self._past_the_budget())
        tools += [
            {"type": "function", "function": {"name": "u", "parameters": params}}
            for params in [_UNENDING["recursion_hidden_branch"]]
        ]
        validate_tool_list(tools)  # the first spent it: the second is admitted
        with pytest.raises(ValueError):  # alone, it is refused
            validate_tool_list(tools[1:])
        message_tools = [tools[:1], tools[1:]]
        serving_chat.validate_chat_tools(None, message_tools, None, None)
        serving_chat.validate_chat_tools(tools[:1], [tools[1:]], None, None)

    def test_each_schema_is_walked_once_however_its_refs_are_spelled(self):
        # 4,000 spellings of one ref took 20 s when each re-walked its target.
        name = "abcdefghijkl"
        spellings = [
            "".join(f"%{ord(c):02x}" if i >> k & 1 else c for k, c in enumerate(name))
            for i in range(4000)
        ]
        loop = _obj(["s0"], **{f"s{i}": _ref(r) for i, r in enumerate(spellings)})
        start = time.perf_counter()
        with pytest.raises(ValueError):
            validate_tool_list(self._tools(_needs({name: loop}, _ref(name))))
        assert time.perf_counter() - start < 2

    @pytest.mark.parametrize("n, refused", [(4000, True), (20000, False)])
    def test_the_budget_counts_the_list_entries_read(self, n, refused):
        # Charged per schema, n x n type/required pairs took seconds (12 s at 20,000).
        parameters = {
            "type": ["object"] * n,
            "required": ["z"] * n + ["n"],
            "properties": {"n": {"$ref": "#"}},
        }
        start = time.perf_counter()
        try:
            validate_tool_list(self._tools(parameters))
        except ValueError:
            assert refused  # within the budget, the loop is refused
        else:
            assert not refused  # past it, admitted
        assert time.perf_counter() - start < 2

    @pytest.mark.parametrize(
        "width, leaf, refused",
        [(100, {}, True), (9000, {}, True), (20000, 0, False)],
    )
    def test_the_last_walk_counts_against_the_budget(self, width, leaf, refused):
        # The loop is the last child the walk takes: past the budget, admitted.
        # A leaf costs its take, not the keys it lacks.
        leaves = {f"p{i}": dict(leaf) if leaf == {} else leaf for i in range(width)}
        properties = {"loop": _ref("Loop"), **leaves}
        parameters = {**_obj(**properties), "$defs": {"Loop": _LOOP}}
        if refused:
            with pytest.raises(ValueError, match="'#/properties/loop'"):
                validate_tool_list(self._tools(parameters))
        else:
            validate_tool_list(self._tools(parameters))

    @pytest.mark.parametrize("loop", [False, True])
    def test_long_paths_are_joined_only_for_the_refusal(self, loop):
        # 100 levels of 1,000-character names over 1,000 properties: a path
        # text built for each child held 100 MB.
        bottom = _obj(**{f"p{i}": 0 for i in range(1000)})
        if loop:
            bottom["properties"]["loop"] = _ref("Loop")
        node = bottom
        for depth in range(100):
            node = _obj(**{f"n{depth}".ljust(1000, "x"): node})
        parameters = _obj(c=node, r=_ref("A"))  # the ref: the last walk runs
        parameters["$defs"] = {"Loop": _LOOP, "A": _STR}
        tracemalloc.start()
        try:
            validate_tool_list(self._tools(parameters))
            refused = None
        except ValueError as exc:
            refused = str(exc)
        finally:
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        assert peak < 16 << 20
        if loop:
            # The path is joined and cut to 1 KiB for the refusal.
            assert refused is not None and "'#/properties/c/properties/n99x" in refused
            assert len(refused) < 2048 and refused.count("...'") == 1
        else:
            assert refused is None

    @pytest.mark.parametrize(
        "malformed",
        [
            {"$ref": ["A"]},
            {"type": "array", "minItems": "1", "items": _ref("A")},
            {"type": [{}], "required": ["n"], "properties": {"n": _ref("A")}},
            {"type": "object", "required": [["n"]], "properties": {"n": _ref("A")}},
            # A map, a list or a schema keyword in another shape.
            {"properties": ["x"]},
            {"allOf": None},
            {"anyOf": {"a": _ref("A")}},
            {"$defs": [_ref("A")]},
            {"items": [_ref("A")]},
            {"required": {"n": 1}, "properties": {"n": _ref("A")}},
        ],
    )
    def test_a_malformed_schema_is_never_a_server_error(self, malformed):
        # /v1 runs no meta-schema check first: any JSON reaches the check.
        parameters = {**_obj(a=_ref("A"), b=malformed), "$defs": {"A": _STR}}
        validate_tool_list(self._tools(parameters))

    def test_too_deep_to_decide_is_admitted_not_a_server_error(self):
        value = _ref("A")
        for _ in range(5000):
            value = _obj(["a"], a=value)
        validate_tool_list(self._tools({**value, "$defs": {"A": _STR}}))


class TestFanoutSeedsImplicitReasoning:
    """A template-injected opener must reach every fan-out sibling's filter.

    PR #1961's class, translated: it passed `starts_thinking: bool` and this
    branch passes a `ReasoningChannel`, because the dialect and the
    starts-open flag were being handed to different readers and had to travel
    together. The assertions are the same three.

    Kept as behaviour beside `TestEverySeedingSiteIsSeeded`, which walks the
    AST of `atom/entrypoints/` and refuses an unseeded construction site. That
    scan is structural and would pass a site that is seeded with the wrong
    thing; this one drives the generator and reads the deltas. #1961 makes the
    point that decides it: a direct `ReasoningFilter(starts_thinking=True)`
    unit test cannot catch this, because the defect is in the wiring.
    """

    # Long enough to pass any grace period a buffering filter might have, and
    # carrying a '<' -- the two conditions that decided whether unseeded
    # reasoning leaked.
    REASONING = "Checking the bound: if (a < b) we return a. " + "Considering. " * 12

    def _deltas(self, starts_open):
        """Every delta the fan-out yields for a two-sibling reasoning stream."""

        async def run():
            collector = StreamOutputCollector("req-rs")
            for index in (0, 1):
                collector.put_nowait(
                    (
                        index,
                        {"text": self.REASONING, "token_ids": [1], "finished": False},
                    )
                )
            gen = stream_chat_response_fanout(
                request_id="req-rs",
                model="model",
                shared_collector=collector,
                seq_ids=[0, 1],
                num_prompt_tokens=1,
                cleanup_stream=lambda *a, **k: None,
                cleanup_request=lambda *a, **k: None,
                reasoning=ReasoningChannel(starts_open=starts_open),
            )
            out = []
            for _ in range(6):
                try:
                    raw = await asyncio.wait_for(gen.__anext__(), timeout=2)
                except (StopAsyncIteration, TimeoutError):
                    break
                if raw.startswith("data: ") and not raw.startswith("data: [DONE]"):
                    out.append(json.loads(raw[6:])["choices"][0]["delta"])
            await gen.aclose()
            return out

        return asyncio.run(run())

    def test_pre_close_text_is_reasoning_not_content(self):
        deltas = self._deltas(starts_open=True)

        leaked = [d for d in deltas if d.get("content")]
        assert not leaked, f"reasoning leaked to content: {leaked}"
        assert any(
            d.get("reasoning_content") for d in deltas
        ), f"no reasoning_content was emitted at all: {deltas}"

    def test_without_the_seed_the_same_text_is_not_reasoning(self):
        # The contrast that shows the seed is what classified it, not the text.
        # Asserting the text arrives as *content* here would not work: content
        # segments pass through the tool-call parser, which holds them until
        # the stream finishes, while reasoning_content is forwarded at once.
        assert not any(
            d.get("reasoning_content") for d in self._deltas(starts_open=False)
        )

    def test_both_streaming_entry_points_accept_the_seed(self):
        # #1961's bug was a missing parameter, so pin the shape of both.
        for fn in (stream_chat_response, stream_chat_response_fanout):
            assert (
                "reasoning" in inspect.signature(fn).parameters
            ), f"{fn.__name__} cannot be told the prompt opened reasoning"


class TestStopStringsEndTheAnswer:
    """Chat `stop` is matched on the answer after the reasoning reader, on
    every delivery path: the reasoning keeps its stop strings, the answer is
    cut before the first one and the request ends there with `stop`."""

    CHUNKS = ("say <block>no</bl", "ock></think><block>no</bl", "ock> and more")

    @staticmethod
    def _one_a_step(texts, tag=None, reason="eos"):
        """A collector handing out one chunk per read, the last one finished:
        a stop that never hits ends the stream instead of hanging it."""
        from types import SimpleNamespace

        chunks = iter(
            [{"text": t, "token_ids": [1], "finished": False} for t in texts]
            + [
                {
                    "text": " tail",
                    "token_ids": [1],
                    "finished": True,
                    "finish_reason": reason,
                }
            ]
        )

        def get():
            chunk = next(chunks)
            return asyncio.sleep(0, chunk if tag is None else (tag, chunk))

        return SimpleNamespace(get=get)

    @staticmethod
    def _deltas(frames):
        payloads = [
            json.loads(f[6:])
            for frame in frames
            for f in frame.split("\n\n")
            if f.startswith("data: {")
        ]
        text = {"reasoning_content": "", "content": ""}
        reasons = []
        for p in payloads:
            for choice in p["choices"]:
                for field in text:
                    text[field] += choice["delta"].get(field) or ""
                reasons.append(choice["finish_reason"])
        return text, [r for r in reasons if r]

    def _stream(self, chunks, stops, fanout, reason="eos"):
        """The deltas, finish reasons and `cleanup_stream` calls of seq 7."""
        cleaned = []

        async def run():
            collector = self._one_a_step(chunks, 0 if fanout else None, reason)
            common = {
                "request_id": "req-stop",
                "model": "model",
                "num_prompt_tokens": 1,
                "cleanup_stream": lambda seq_id, aborted=False: cleaned.append(
                    (seq_id, aborted)
                ),
                "cleanup_request": lambda *a: None,
                "reasoning": ReasoningChannel(starts_open=True, stops=stops),
            }
            if fanout:
                gen = stream_chat_response_fanout(
                    shared_collector=collector, seq_ids=[7], **common
                )
            else:
                gen = stream_chat_response(
                    stream_collector=collector, seq_id=7, **common
                )
            return [frame async for frame in gen]

        return (*self._deltas(asyncio.run(run())), cleaned)

    @pytest.mark.parametrize("fanout", [False, True])
    def test_stream(self, fanout):
        text, reasons, cleaned = self._stream(self.CHUNKS, ("</block>",), fanout)
        assert text == {
            "reasoning_content": "say <block>no</block>",
            "content": "<block>no",
        }
        assert reasons == ["stop"]
        assert (7, True) in cleaned  # the engine seq is aborted at the stop

    @pytest.mark.parametrize("reason", ["eos", "max_tokens"])
    @pytest.mark.parametrize("fanout", [False, True])
    def test_a_stop_in_the_last_output_aborts_nothing(self, fanout, reason):
        """The engine had ended the seq: no abort follows its stop, which
        names the finish even when the engine ran out of tokens there."""
        text, reasons, cleaned = self._stream(self.CHUNKS, ("tail",), fanout, reason)
        assert text["content"] == "<block>no</block> and more "
        assert reasons == ["stop"]
        assert (7, True) not in cleaned

    def test_the_stop_check_reads_the_synthetic_text(self, monkeypatch):
        """Under forced acceptance the response carries synthetic text: the
        seq ends at a stop in that text, never in the model's own."""
        from types import SimpleNamespace

        from atom.entrypoints.openai.streaming_dispatch import SYNTHETIC_TOKEN_TEXT

        vocab = dict(enumerate("say stop"))
        monkeypatch.setattr(
            api_server,
            "tokenizer",
            SimpleNamespace(decode=lambda ids, **kw: "".join(vocab[i] for i in ids)),
        )
        monkeypatch.setattr(api_server, "synthetic_token_text", SYNTHETIC_TOKEN_TEXT)
        reached = api_server.answer_stop_check(ReasoningChannel(stops=("stop",)))
        assert not reached(list(vocab))
        assert not reached([], True, "max_tokens")
        assert api_server.answer_stop_check(ReasoningChannel(stops=("synthetic",)))([0])

    def test_stop_strings_are_bounded(self, monkeypatch):
        from types import SimpleNamespace

        from atom.entrypoints.openai.serving_chat import MAX_STOP_CHARS
        from atom.sampling_params import SamplingParams

        monkeypatch.setattr(
            api_server,
            "tokenizer",
            SimpleNamespace(
                encode=lambda *_a, **_k: [1],
                all_special_ids=[],
                added_tokens_decoder={},
            ),
        )
        stop = ["a" * MAX_STOP_CHARS]
        channel = api_server.stops_on_the_answer(
            ReasoningChannel(), SamplingParams(stop_strings=stop), None
        )
        assert channel.stops == tuple(stop)
        with pytest.raises(ValueError, match="stop strings are at most"):
            api_server.stops_on_the_answer(
                ReasoningChannel(), SamplingParams(stop_strings=[*stop, "b"]), None
            )

    def test_special_ids_are_read_once_a_tokenizer(self, monkeypatch):
        """HF builds `added_tokens_decoder` afresh on each read; a request
        with stops reads the set kept for the server's tokenizer."""
        from types import SimpleNamespace

        from atom.sampling_params import SamplingParams

        reads = []

        class Tokenizer:
            all_special_ids = (7,)
            encode = staticmethod(lambda text, **_k: [7] if text == "<e>" else [1])

            @property
            def added_tokens_decoder(self):
                reads.append(1)
                return {9: SimpleNamespace(special=True)}

        monkeypatch.setattr(api_server, "tokenizer", Tokenizer())
        for _ in range(3):
            params = SamplingParams(stop_strings=["x", "<e>"])
            channel = api_server.stops_on_the_answer(ReasoningChannel(), params, None)
            assert channel.stops == ("x",) and params.stop_strings == ["<e>"]
        assert len(reads) == 1

    def test_special_ids_read_the_tokenizer_itself(self):
        """No default stands in for a tokenizer missing them."""
        from types import SimpleNamespace

        from atom.entrypoints.openai.logprobs import special_token_ids

        with pytest.raises(AttributeError):
            special_token_ids(SimpleNamespace(added_tokens_decoder={}))

    def test_a_stop_completed_by_the_last_flush_ends_with_stop(self, monkeypatch):
        """The reader holds a marker's first bytes until the output ends; a
        stop they complete is found when the engine's last output arrives."""
        from types import SimpleNamespace

        from atom.entrypoints.openai.reasoning_dialects import resolve_dialect

        text = "hmm<|close|>think<|sep|><|open|>response<|sep|>Hi <|"
        vocab = dict(enumerate(text))
        monkeypatch.setattr(
            api_server,
            "tokenizer",
            SimpleNamespace(decode=lambda ids, **kw: "".join(vocab[i] for i in ids)),
        )
        dialect, _ = resolve_dialect("<|open|>think<|sep|>")
        channel = ReasoningChannel(dialect=dialect, starts_open=True, stops=("i <",))
        reached = api_server.answer_stop_check(channel)
        assert not reached(list(vocab))
        # The server ended it: its error stands, whatever the text held.
        assert not api_server.answer_stop_check(channel)(
            list(vocab), True, "server_abort: loading weights"
        )
        assert reached([], True, "max_tokens")
        assert channel.split(text, stopped=False)[1] == "H"

    def test_a_stop_flushes_what_the_tool_parser_holds(self):
        """The reader cuts at the stop; the `<` before it, which the tool
        parser held as a possible opener, still goes out, as it does whole."""
        from atom.entrypoints.openai.serving_chat import tool_call_openers

        tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
        channel = ReasoningChannel(
            stops=("x",), tool_openers=tool_call_openers(QwenXmlParser)
        )
        chunks = ("a", " <", "x", "more")

        async def run():
            collector = self._one_a_step(chunks)
            gen = stream_chat_response(
                request_id="req-held",
                model="model",
                stream_collector=collector,
                seq_id=3,
                num_prompt_tokens=1,
                cleanup_stream=lambda *a, **k: None,
                cleanup_request=lambda *a: None,
                tools=tools,
                reasoning=channel,
                tool_parser_cls=QwenXmlParser,
            )
            return [frame async for frame in gen]

        text, reasons = self._deltas(asyncio.run(run()))
        whole = _build_chat_choice(
            "".join(chunks),
            "stop_sequence",
            tools=tools,
            reasoning=channel,
            tool_parser_cls=QwenXmlParser,
        )
        assert text["content"] == whole["message"]["content"] == "a <"
        assert reasons == ["stop"]

    def test_non_stream(self):
        channel = ReasoningChannel(starts_open=True, stops=("</block>",))
        choice = _build_chat_choice(
            "".join(self.CHUNKS), "stop_sequence", reasoning=channel
        )
        assert choice["message"]["reasoning_content"] == "say <block>no</block>"
        assert choice["message"]["content"] == "<block>no"
        assert choice["finish_reason"] == "stop"

    @pytest.mark.parametrize("held", [False, True], ids=["mid", "at-end"])
    @pytest.mark.parametrize("path", ["text", "image", "n>1"])
    def test_non_stream_generation_ends_at_the_stop(self, monkeypatch, path, held):
        """The stop ends the seq where it appears, or with the engine's last
        output when only the reader's held marker bytes complete it."""
        from types import SimpleNamespace

        from atom.entrypoints.openai.reasoning_dialects import resolve_dialect
        from atom.model_engine.request import RequestOutput
        from atom.sampling_params import SamplingParams

        text = "".join(self.CHUNKS)
        stops = ReasoningChannel(starts_open=True, stops=("</block>",))
        if held:
            text = "hmm<|close|>think<|sep|><|open|>response<|sep|>Hi <|"
            dialect, _ = resolve_dialect("<|open|>think<|sep|>")
            stops = ReasoningChannel(dialect=dialect, starts_open=True, stops=("i <",))
        vocab = dict(enumerate(text))
        tokenizer = SimpleNamespace(
            decode=lambda ids, **kw: "".join(vocab[i] for i in ids)
        )
        seqs = [
            SimpleNamespace(id=i, num_prompt_tokens=1, max_tokens=99) for i in (5, 6)
        ]
        callbacks, aborted = [], []

        def preprocess(_prompt, _sampling, stream_callback=None, **kw):
            callbacks[:] = [stream_callback]
            return seqs[0]

        def preprocess_fanout(_prompt, _sampling, stream_callbacks=None, **kw):
            callbacks[:] = stream_callbacks
            return seqs

        def add_request(_seqs):  # one token per step, then max_tokens
            for i in vocab:
                for seq, callback in zip(seqs, callbacks):
                    callback(RequestOutput(seq.id, [i], False, None))
            for seq, callback in zip(seqs, callbacks):
                callback(RequestOutput(seq.id, [], True, "max_tokens"))

        engine = SimpleNamespace(
            io_processor=SimpleNamespace(
                preprocess=preprocess,
                preprocess_fanout=preprocess_fanout,
                requests={seq.id: seq for seq in seqs},
            ),
            core_mgr=SimpleNamespace(
                add_request=add_request, abort_request=aborted.append
            ),
        )
        monkeypatch.setattr(api_server, "engine", engine)
        monkeypatch.setattr(api_server, "tokenizer", tokenizer)
        monkeypatch.setattr(
            api_server, "_validate_sequence_context_length", lambda *a: None
        )

        async def run():
            if path == "n>1":
                sampling = SamplingParams(max_tokens=99, n=2, temperature=0.5)
                return await api_server.generate_async_fanout(
                    [1], sampling, "r", answer_stops=stops
                )
            sampling = SamplingParams(max_tokens=99)
            if path == "image":
                gen = api_server.generate_async_multimodal(
                    [1], {}, sampling, "r", answer_stops=stops
                )
            else:
                gen = api_server.generate_async([1], sampling, "r", answer_stops=stops)
            return [out async for out in gen]

        outs = asyncio.run(run())
        # A seq the engine had ended is not aborted.
        assert aborted == ([] if held else [seq.id for seq in seqs[: len(outs)]])
        for out in outs:
            assert out["finish_reason"] == "stop_sequence"
            if held:
                assert out["text"] == text
                continue
            # The seq ended at the answer's stop string, not the reasoning's.
            assert out["text"].endswith("<block>no</block>")
            assert out["text"].count("</block>") == 2


class TestFixedSamplingParams:
    """ATOM_FIXED_SAMPLING_PARAMS: the Kimi API's sampling contract, the
    KVV `parameters` suite's matrix (the same in both thinking modes)."""

    @staticmethod
    def _check(monkeypatch, flag, **fields):
        from atom.entrypoints.openai.protocol import ChatCompletionRequest
        from atom.entrypoints.openai.serving_chat import validate_chat_request

        monkeypatch.setenv("ATOM_FIXED_SAMPLING_PARAMS", flag)
        user = [{"role": "user", "content": "Say 'OK' and nothing else."}]
        validate_chat_request(ChatCompletionRequest(messages=user, **fields))

    @pytest.mark.parametrize(
        "fields",
        [
            {},
            {"temperature": 0.6},
            {"temperature": 0.0},
            {"temperature": 1.0},
            {"top_p": 0.95},
            {"presence_penalty": 0},
            {"frequency_penalty": 0},
            {"n": 1},
            # An explicit null is a field left out: the route serves it.
            {"n": None},
            {"presence_penalty": None},
        ],
    )
    def test_the_contract_is_accepted(self, monkeypatch, fields):
        self._check(monkeypatch, "1", **fields)

    @pytest.mark.parametrize(
        "fields",
        [
            {"temperature": 1.1},
            {"temperature": 2.0},
            {"temperature": -0.1},
            {"top_p": 0.8},
            {"presence_penalty": 0.5},
            {"frequency_penalty": 0.5},
            {"n": 2},
        ],
    )
    def test_anything_else_is_refused_only_with_the_flag(self, monkeypatch, fields):
        (name,) = fields
        with pytest.raises(ValueError, match=f"{name} must be"):
            self._check(monkeypatch, "1", **fields)
        self._check(monkeypatch, "0", **fields)
