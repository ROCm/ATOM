# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for reasoning/thinking content separation."""

import tracemalloc
from typing import ClassVar

import pytest

from atom.entrypoints.openai.protocol import ended_by_stop
from atom.entrypoints.openai.reasoning import (
    ReasoningChannel,
    ReasoningFilter,
    prompt_starts_in_reasoning,
)
from atom.entrypoints.openai.reasoning_dialects import resolve_dialect
from atom.entrypoints.openai.serving_chat import _build_chat_choice
from atom.entrypoints.openai.tool_parser import ToolCallStreamParser, parse_tool_calls
from atom.entrypoints.openai.tool_parser.kimi_k3_tool_parser import KimiK3Parser

# ============================================================================
# ReasoningChannel.split() Tests
# ============================================================================


class TestSeparateReasoning:
    """Tests for `ReasoningChannel.split` on the default dialect."""

    def test_with_thinking_block(self):
        text = "<think>Let me think about this.</think>The answer is 42."
        reasoning, content = ReasoningChannel().split(text, stopped=True)
        assert reasoning == "Let me think about this."
        assert content == "The answer is 42."

    def test_without_thinking(self):
        text = "The answer is 42."
        reasoning, content = ReasoningChannel().split(text, stopped=True)
        assert reasoning is None
        assert content == "The answer is 42."

    def test_empty_thinking(self):
        text = "<think></think>Just the answer."
        reasoning, content = ReasoningChannel().split(text, stopped=True)
        assert reasoning is None
        assert content == "Just the answer."

    def test_unclosed_thinking(self):
        """Truncated response where </think> was never generated."""
        text = "<think>I'm still thinking about this and the response got truncated"
        reasoning, content = ReasoningChannel().split(text, stopped=True)
        assert reasoning is not None
        assert "still thinking" in reasoning
        assert content == ""

    def test_multiline_thinking(self):
        text = (
            "<think>Step 1: analyze\nStep 2: compute\nStep 3: answer</think>Result: 42"
        )
        reasoning, content = ReasoningChannel().split(text, stopped=True)
        assert "Step 1" in reasoning
        assert "Step 3" in reasoning
        assert content == "Result: 42"

    def test_tool_calls_preserved(self):
        """Tool calls are NOT stripped by the split (handled by tool_parser)."""
        text = "Hello<|tool_calls_section_begin|>function call here<|tool_calls_section_end|>"
        reasoning, content = ReasoningChannel().split(text, stopped=True)
        assert reasoning is None
        # Tool call tokens remain — tool_parser.parse_tool_calls() handles them
        assert "Hello" in content
        assert "<|tool_calls_section_begin|>" in content

    def test_thinking_with_tool_call(self):
        text = (
            "<think>thinking</think>Answer"
            "<|tool_calls_section_begin|>call<|tool_calls_section_end|>"
        )
        reasoning, content = ReasoningChannel().split(text, stopped=True)
        assert reasoning == "thinking"
        # Content includes tool call tokens (parsed separately by tool_parser)
        assert "Answer" in content

    def test_only_thinking_no_answer(self):
        """Model generated only thinking content then stopped."""
        text = "<think>thinking only</think>"
        reasoning, content = ReasoningChannel().split(text, stopped=True)
        assert reasoning == "thinking only"
        assert content == ""

    def test_whitespace_after_thinking_survives(self):
        """It used to be trimmed here and delivered by the streaming path.

        The newline a model writes before its answer is not a marker this
        dialect declares, and only markers may be removed -- the same rule
        `ToolCallParser.parse` states one stage later, after a trailing
        `.strip()` there cost a code-block answer its final newline.
        """
        text = "<think>thought</think>\n\nThe answer."
        reasoning, content = ReasoningChannel().split(text, stopped=True)
        assert content == "\n\nThe answer."
        assert reasoning == "thought"

    def test_no_think_start_tag(self):
        """MiniMax M2.7 pattern: model doesn't generate <think>, only </think>.

        The chat template injects <think> into the prompt, which is what
        `starts_thinking` carries -- the text itself cannot say so, and this
        used to be inferred from the bare `</think>`. Inferring it is what the
        streaming path cannot do without waiting for an end marker that may
        never come, so the two disagreed; the caller answers it once now.
        """
        text = "The user wants hello world...\n</think>\n\nprint('Hello')"
        reasoning, content = ReasoningChannel(starts_open=True).split(
            text, stopped=True
        )
        assert reasoning == "The user wants hello world...\n"
        assert content == "\n\nprint('Hello')"

    def test_no_think_start_tag_empty_content(self):
        text = "Reasoning only\n</think>"
        reasoning, content = ReasoningChannel(starts_open=True).split(
            text, stopped=True
        )
        assert reasoning == "Reasoning only\n"
        assert content == ""

    def test_an_unopened_end_tag_is_text_when_the_prompt_did_not_open_one(self):
        """The other side of the same switch, and the reason it is a switch.

        Unseeded, nothing opened a reasoning channel, so a stray `</think>`
        is a string the model wrote. Claiming it as a delimiter is a guess,
        and the guess is what made an ordinary answer wait for an end marker
        that was never coming.
        """
        text = "The user wants hello world...\n</think>\n\nprint('Hello')"
        reasoning, content = ReasoningChannel().split(text, stopped=True)
        assert reasoning is None
        assert content == text

    def test_streaming_and_non_streaming_agree_on_a_truncated_trace(self):
        """Same prompt, same output, same split -- whether streamed or not.

        A reasoning model stopped at `max_tokens` emits no end marker. Seeded,
        both paths must call the whole thing reasoning; the streaming path did
        while this one called it content, so a client reading `content` saw
        the trace and a client reading `delta.content` saw nothing.
        """
        raw = "Let me consider whether the user wants a GLM parser. " * 4
        reasoning, content = ReasoningChannel(starts_open=True).split(raw, stopped=True)

        rf = ReasoningFilter(starts_thinking=True)
        segments = rf.process(raw) + rf.flush(stopped=True)
        streamed_reasoning = "".join(s for f, s in segments if f == "reasoning_content")
        streamed_content = "".join(s for f, s in segments if f == "content")

        assert (reasoning or "") == streamed_reasoning
        assert content == streamed_content


# ============================================================================
# ReasoningFilter (Streaming) Tests
# ============================================================================


class TestReasoningFilter:
    """Tests for the ReasoningFilter streaming state machine."""

    def _run_filter(self, tokens):
        """Helper: run tokens through filter and return all segments."""
        rf = ReasoningFilter()
        results = []
        for token in tokens:
            results.extend(rf.process(token))
        results.extend(rf.flush(stopped=True))
        return results

    def test_simple_thinking_and_content(self):
        tokens = ["<think>", "thinking", "</think>", "answer"]
        results = self._run_filter(tokens)
        reasoning = "".join(t for f, t in results if f == "reasoning_content")
        content = "".join(t for f, t in results if f == "content")
        assert "thinking" in reasoning
        assert "answer" in content

    def test_no_thinking(self):
        tokens = ["Hello", " world", "!"]
        results = self._run_filter(tokens)
        content = "".join(t for f, t in results if f == "content")
        assert "Hello" in content
        assert "world" in content
        # No reasoning
        reasoning = [t for f, t in results if f == "reasoning_content"]
        assert len(reasoning) == 0

    def test_think_tag_in_single_token(self):
        tokens = ["<think>all thinking</think>the answer"]
        results = self._run_filter(tokens)
        reasoning = "".join(t for f, t in results if f == "reasoning_content")
        content = "".join(t for f, t in results if f == "content")
        assert "all thinking" in reasoning
        assert "the answer" in content

    def test_multiple_tokens_in_thinking(self):
        tokens = ["<think>", "step", " 1", " step", " 2", "</think>", "done"]
        results = self._run_filter(tokens)
        reasoning = "".join(t for f, t in results if f == "reasoning_content")
        content = "".join(t for f, t in results if f == "content")
        assert "step 1" in reasoning
        assert "step 2" in reasoning
        assert content == "done"

    def test_tool_calls_passed_through(self):
        """ReasoningFilter passes tool call tokens through as content
        (ToolCallStreamParser handles them in serving_chat)."""
        tokens = [
            "<think>",
            "think",
            "</think>",
            "Hi",
            "<|tool_calls_section_begin|>",
            "call",
            "<|tool_calls_section_end|>",
        ]
        results = self._run_filter(tokens)
        content = "".join(t for f, t in results if f == "content")
        assert "Hi" in content
        # Tool call tokens are preserved (handled by ToolCallStreamParser)
        assert "<|tool_calls_section_begin|>" in content

    def test_content_before_think(self):
        """Content before <think> should be emitted as content."""
        tokens = ["prefix", "<think>", "thought", "</think>", "suffix"]
        results = self._run_filter(tokens)
        content = "".join(t for f, t in results if f == "content")
        reasoning = "".join(t for f, t in results if f == "reasoning_content")
        assert "prefix" in content
        assert "suffix" in content
        assert "thought" in reasoning

    def test_flush_remaining_buffer(self):
        """Flush should emit any remaining buffered content."""
        rf = ReasoningFilter()
        # Short text that doesn't trigger immediate emit (buffered for tag detection)
        results = rf.process("Hi")
        results.extend(rf.flush(stopped=True))
        content = "".join(t for f, t in results if f == "content")
        assert "Hi" in content


class TestTheChannelEndsAtWhicheverCloserComesFirst:
    """One rule, where there were three branches and one of them lost data.

    Driven through a `ReasoningChannel` naming the channel dialect, because
    that is now what decides these markers mean anything: a model resolves to
    one dialect at startup and both delivery modes read that one. Asked of the
    module-level helpers instead, this would be asserting the old behaviour --
    every dialect tried in turn on one path and the union of their markers on
    the other, which is the divergence the channel exists to remove.

    A channel format can leave the think channel by *opening* another one, so
    `<|close|>think<|sep|>` and `<|open|>response<|sep|>` both end it. The
    branch for the second returned `reasoning=None` and discarded everything
    ahead of the marker: a single byte between the two was enough to reach
    it, and the chain of thought then appeared in neither field.

    And all three were ungated, so a model that merely *quotes* one of these
    tokens had the text before it deleted -- the inference `parse_tool_calls`
    was changed to stop making, in the half still making it.
    """

    THINK_END = "<|close|>think<|sep|>"
    RESPONSE = "<|open|>response<|sep|>"
    K3 = ReasoningChannel(dialect=resolve_dialect(THINK_END)[0], starts_open=True)
    K3_CLOSED = ReasoningChannel(dialect=K3.dialect, starts_open=False)

    def test_a_byte_between_the_markers_keeps_the_reasoning(self):
        text = f"my reasoning{self.THINK_END}\n{self.RESPONSE}the answer"
        reasoning, content = self.K3.split(text, stopped=True)
        assert reasoning == "my reasoning"
        assert "the answer" in content

    def test_opening_the_response_channel_ends_the_reasoning(self):
        text = f"my reasoning{self.RESPONSE}the answer"
        reasoning, content = self.K3.split(text, stopped=True)
        assert reasoning == "my reasoning"
        assert content == "the answer"

    @pytest.mark.parametrize("marker_attr", ["THINK_END", "RESPONSE"])
    def test_a_quoted_token_does_not_open_a_channel_that_was_closed(self, marker_attr):
        """It stays content. Whether the *token* survives is a separate
        question -- `<|open|>response<|sep|>` is framing this format wraps
        every answer in, so it is removed on both delivery paths, while
        `<|close|>think<|sep|>` is a channel delimiter and only means anything
        once a channel is open."""
        marker = getattr(self, marker_attr)
        text = f"The K3 format uses {marker} to open the answer."
        reasoning, content = self.K3_CLOSED.split(text, stopped=True)
        assert reasoning is None
        assert content == text.replace(self.RESPONSE, "")  # framing, removed
        assert "The K3 format uses" in content and "to open the answer." in content

    @pytest.mark.parametrize("chunk", [1, 3, 999])
    def test_the_streaming_filter_closes_on_the_same_markers(self, chunk):
        """It knew only the explicit close, so a K3 answer that goes straight
        to the response channel -- its own docs call that the common path --
        streamed entirely as `reasoning_content` with an empty `content`."""
        text = f"{self.RESPONSE}Hello world"
        f = self.K3.stream()
        segs = []
        for i in range(0, len(text), chunk):
            segs += f.process(text[i : i + chunk])
        segs += f.flush(stopped=True)
        assert "".join(s for k, s in segs if k == "content") == "Hello world"
        assert "".join(s for k, s in segs if k == "reasoning_content") == ""

    ANSWER_END = "<|close|>response<|sep|>"
    MESSAGE_END = "<|close|>message<|sep|>"
    REPLY = "To find it:\n\n1. **Convert** the coordinates.\n2. Apply the formula."
    CALL = (
        '<|open|>tools<|sep|><|open|>call tool="get_weather"<|sep|>'
        '<|open|>argument key="city"<|sep|>Paris<|close|>argument'
        "<|close|>call<|close|>tools<|sep|>"
    )

    @pytest.mark.parametrize(
        "ending, reply",
        [
            ("", REPLY),
            (MESSAGE_END, REPLY),
            ("\n" + MESSAGE_END, REPLY + "\n"),
            (MESSAGE_END + "\n", REPLY + "\n"),
            ("<|close|>mes", REPLY),
        ],
        ids=["cut-short", "whole", "space-between", "space-after", "cut-mid-marker"],
    )
    def test_a_channel_that_ends_on_the_answer_closer_was_the_reply(
        self, ending, reply
    ):
        """Kimi-K3 sometimes skips its think channel (~1M-token prompts) and
        writes the reply there. Streamed, it went out as reasoning before the
        closer said otherwise, so every path returns it in both fields.
        Whitespace after the closer, and a marker cut off by `max_tokens`, are
        not words after it."""
        text = self.REPLY + self.ANSWER_END + ending
        reasoning = self.REPLY + ending.replace(self.MESSAGE_END, "")
        assert self.K3.split(text, stopped=True) == (reasoning, reply)

    @pytest.mark.parametrize("ending", ["", "\n"], ids=["closer", "closer-space"])
    def test_a_closer_at_a_length_cut_is_not_the_reply(self, ending):
        """Cut off at `max_tokens` right after a quoted closer looks like a
        finished reply; only the finish reason tells them apart."""
        text = f"I will end with {self.ANSWER_END}{ending}"
        reasoning = "I will end with " + ending
        assert self.K3.split(text, stopped=False) == (reasoning, "")
        assert self.K3.split(text, stopped=True) == (reasoning, reasoning)
        f = self.K3.stream()
        segs = f.process(text) + f.flush(stopped=False)
        assert [k for k, _ in segs] == ["reasoning_content"] * len(segs)

    @pytest.mark.parametrize(
        "reason, stopped",
        [
            ("eos", True),
            ("stop", True),
            ("stop_sequence", True),
            ("stop_163586", True),
            ("max_tokens", False),
            ("aborted", False),
            ("structured_output_error", False),
            ("", False),
            (None, False),
        ],
    )
    def test_the_engine_reasons_that_mean_the_model_stopped(self, reason, stopped):
        assert ended_by_stop(reason) is stopped

    @pytest.mark.parametrize(
        "reason, replayed",
        [("eos", True), ("stop_163586", True), ("max_tokens", False)],
    )
    def test_the_chat_response_reads_the_finish_reason(self, reason, replayed):
        """Through the non-streaming chat builder, not the channel by hand."""
        text = f"I will end with {self.ANSWER_END}"
        message = _build_chat_choice(text, reason, reasoning=self.K3)["message"]
        assert message["reasoning_content"] == "I will end with "
        assert message["content"] == ("I will end with " if replayed else "")

    def test_a_long_replay_is_sent_in_pieces(self):
        """One event per piece, so the tool parser and the client never get
        the whole reply as one frame."""
        reply = "w" * 10_000
        f = self.K3.stream()
        segs = f.process(reply + self.ANSWER_END) + f.flush(stopped=True)
        replayed = [t for k, t in segs if k == "content"]
        assert "".join(replayed) == reply
        assert max(len(t) for t in replayed) <= 4096

    def test_an_answer_closer_the_channel_goes_on_past_is_not_the_end(self):
        """Only the channel's last words count: a quoted closer leaves the
        reasoning where it was."""
        text = (
            f"closes with {self.ANSWER_END} so{self.THINK_END}"
            f"{self.RESPONSE}ok{self.ANSWER_END}"
        )
        assert self.K3.split(text, stopped=True) == ("closes with  so", "ok")

    @pytest.mark.parametrize("exit_", ["THINK_END", "RESPONSE"])
    def test_a_closer_then_the_exit_into_the_answer_is_not_the_reply(self, exit_):
        """A draft that ends on the closer, followed by the think exit: the
        model answered in its own channel, so the draft stays reasoning."""
        text = (
            f"draft{self.ANSWER_END}{getattr(self, exit_)}{self.RESPONSE}"
            f"Final answer.{self.ANSWER_END}{self.MESSAGE_END}"
        )
        assert self.K3.split(text, stopped=True) == ("draft", "Final answer.")

    def test_a_channel_the_model_opened_itself_reads_the_same(self):
        text = f"Note. <|open|>think<|sep|>{self.REPLY}{self.ANSWER_END}"
        assert self.K3_CLOSED.split(text, stopped=True) == (
            self.REPLY,
            "Note. " + self.REPLY,
        )

    def test_a_call_after_the_reply_reaches_the_tool_parser(self):
        text = self.REPLY + self.ANSWER_END + self.CALL + self.MESSAGE_END
        reasoning, content = self.K3.split(text, stopped=True)
        answer, calls = parse_tool_calls(content, None, KimiK3Parser)
        assert (reasoning, answer) == (self.REPLY, self.REPLY)
        assert [c.function["name"] for c in calls] == ["get_weather"]

    @pytest.mark.parametrize("before", ["", "Sure. "], ids=["leading", "after-text"])
    def test_with_thinking_off_reasoning_markers_in_an_argument_are_its_text(
        self, before
    ):
        """Once the tools channel opens, no think channel follows it, so a
        think marker inside the call is the argument's own text."""
        value = "<|open|>think<|sep|>payload<|close|>think<|sep|>"
        call = (
            '<|open|>tools<|sep|><|open|>call tool="write_file"<|sep|>'
            f'<|open|>argument key="text"<|sep|>{value}<|close|>argument'
            "<|close|>call<|close|>tools<|sep|>"
        )
        reasoning, content = self.K3_CLOSED.split(before + call, stopped=True)
        assert (reasoning, content) == (None, before + call)
        answer, calls = parse_tool_calls(content, None, KimiK3Parser)
        assert answer == before
        assert [(c.function["name"], c.function["arguments"]) for c in calls] == [
            ("write_file", '{"text": "' + value + '"}')
        ]

    def test_with_thinking_off_a_leading_call_keeps_its_opener(self):
        """Only the think exit at offset 0 means "declined to think"; the
        tools opener there is a channel switch, and the call stays whole."""
        assert self.K3_CLOSED.split(self.CALL, stopped=True) == (None, self.CALL)


class TestTheDialectIsReadFromWhicheverEvidenceExists:
    """A rendered prompt and a template source are both evidence, and only one
    of them is always available.

    Kimi-K3 ships neither a Jinja `chat_template` nor an encoder under the path
    the loader searches, so `chat_template_source` returns `""` for it. Reading
    only the source therefore fell back to the inline-`<think>` dialect and a
    K3 answer came back as `reasoning_content` with `content` empty -- while
    the *tool-call* format resolved correctly, because that one reads the
    rendered probe. One model, two answers to "what does this speak", from two
    different pieces of evidence.
    """

    K3_PROMPT = "<|im_system|>you are helpful<|im_end|><|open|>think<|sep|>"
    QWEN_SOURCE = "{% if enable_thinking %}<think>{% endif %}...</think>"

    def test_the_render_answers_when_the_source_cannot(self):
        dialect, stated = resolve_dialect("", self.K3_PROMPT)
        assert dialect.think_end_marker == "<|close|>think<|sep|>"
        assert stated, "a named dialect must not be reported as a fallback"

    def test_the_source_still_answers_when_there_is_one(self):
        dialect, stated = resolve_dialect(self.QWEN_SOURCE, "...<think>")
        assert dialect.think_end_marker == "</think>" and stated

    def test_neither_falls_back_and_says_so(self):
        dialect, stated = resolve_dialect("", "")
        assert dialect.think_end_marker == "</think>"
        assert not stated, "a fallback must be reported as one"

    ANSWER = (
        "The user wants the capital.<|close|>think<|sep|>"
        "<|open|>response<|sep|>Paris.<|close|>response<|sep|><|end_of_msg|>"
    )

    def _channel(self):
        dialect, _ = resolve_dialect("", self.K3_PROMPT)
        return ReasoningChannel(dialect=dialect, starts_open=True)

    def test_a_k3_answer_is_split_by_the_dialect_it_resolved_to(self):
        """The consequence, end to end: the fallback returned `content: ''`."""
        reasoning, content = self._channel().split(self.ANSWER, stopped=True)
        assert reasoning == "The user wants the capital."
        assert "Paris." in content

    @pytest.mark.parametrize("chunk", [1, 5, 999])
    def test_and_both_delivery_modes_agree_through_the_whole_pipeline(self, chunk):
        """Reasoning *and* the tool parser, because the channel framing is the
        latter's to remove.

        The reasoning split used to strip it as well, which made the two paths
        agree only by way of a third stage and only when a K3 parser had been
        resolved -- and it truncated at `<|end_of_msg|>` rather than removing
        it, deleting anything after that token on one path alone.
        """
        channel = self._channel()
        reasoning, rest = channel.split(self.ANSWER, stopped=True)
        content, _ = parse_tool_calls(rest, None, KimiK3Parser)

        filt, parser = channel.stream(), ToolCallStreamParser(parser_cls=KimiK3Parser)
        streamed_reasoning, streamed_content = [], []
        segments = []
        for i in range(0, len(self.ANSWER), chunk):
            segments += filt.process(self.ANSWER[i : i + chunk])
        segments += filt.flush(stopped=True)
        for field, seg in segments:
            if field == "reasoning_content":
                streamed_reasoning.append(seg)
            else:
                streamed_content += [
                    d for k, d in parser.process(seg) if k == "content"
                ]
        streamed_content += [d for k, d in parser.flush() if k == "content"]

        assert "".join(streamed_reasoning) == reasoning
        assert "".join(streamed_content) == content == "Paris."


class TestTheReasoningStageAgreesWithItselfWithoutHelp:
    """`.split()` and `.stream()` must produce the same bytes on their own.

    Not "the same bytes once the tool parser has had them". The reasoning
    split used to remove Kimi-K3's channel framing itself, which the streaming
    filter has no step for -- so the two agreed only because a *third* stage
    removed it on the streamed path too, and only when a K3 parser had been
    resolved. Asserted here without a tool parser, which is the only way to
    see it: with one, both paths come out identical either way.
    """

    SHAPES: ClassVar[list[str]] = [
        "",
        "reasoning only",
        "reason</think>answer",
        "reason<|close|>think<|sep|>answer",
        "reason<|close|>think<|sep|><|open|>response<|sep|>Paris.",
        (
            "reason<|close|>think<|sep|><|open|>response<|sep|>Paris."
            "<|close|>response<|sep|><|end_of_msg|>"
        ),
        "reason</think>answer<|end_of_msg|>and more",
        "</think>",
        "<|close|>think<|sep|>",
    ]

    @pytest.mark.parametrize("source", ["<think></think>", "<|open|>think<|sep|>"])
    @pytest.mark.parametrize("starts_open", [True, False])
    @pytest.mark.parametrize("chunk", [1, 4, 999])
    def test_the_two_modes_agree_byte_for_byte(self, source, starts_open, chunk):
        dialect, _ = resolve_dialect(source)
        channel = ReasoningChannel(dialect=dialect, starts_open=starts_open)
        for text in self.SHAPES:
            filt = channel.stream()
            segments = []
            for i in range(0, len(text), chunk):
                segments += filt.process(text[i : i + chunk])
            segments += filt.flush(stopped=True)
            streamed = (
                "".join(x for k, x in segments if k == "reasoning_content") or None,
                "".join(x for k, x in segments if k == "content"),
            )
            assert streamed == channel.split(text, stopped=True), (
                f"{dialect.think_end_marker!r} starts_open={starts_open} "
                f"chunk={chunk} text={text!r}: {streamed} != {channel.split(text, stopped=True)}"
            )

    @pytest.mark.parametrize("source", ["<think></think>", "<|open|>think<|sep|>"])
    @pytest.mark.parametrize("starts_open", [True, False])
    def test_and_neither_loses_a_byte_it_did_not_declare(self, source, starts_open):
        """Everything the model wrote comes back, minus this dialect's own
        markers and nothing else."""
        dialect, _ = resolve_dialect(source)
        channel = ReasoningChannel(dialect=dialect, starts_open=starts_open)
        declared = (
            dialect.output_open_marker,
            *dialect.end_markers,
            *dialect.content_framing,
        )
        for text in self.SHAPES:
            reasoning, content = channel.split(text, stopped=True)
            rebuilt = (reasoning or "") + content
            remainder = text
            for marker in declared:
                if marker:
                    remainder = remainder.replace(marker, "", 1)
            assert len(rebuilt) >= len(remainder) - 1, (
                f"{text!r} -> {rebuilt!r}: bytes went missing that no marker "
                "accounts for"
            )


class TestTheDialectsAsRegistered:
    """The properties above are checked on dialects; these check the registry.

    A property test that builds its own dialect proves the mechanism and
    nothing about what any model is actually served with. The channel format's
    answer framing was declared in exactly one place, and blanking it there
    left every mechanism test green while a Kimi-K3 client got
    `<|open|>response<|sep|>` in its content.
    """

    def test_the_channel_dialect_declares_the_framing_it_wraps_answers_in(self):
        dialect, _ = resolve_dialect("<|open|>think<|sep|>")
        framed = "<|open|>response<|sep|>Hi there.<|close|>response<|sep|>"
        assert ReasoningChannel(dialect=dialect).split(framed, stopped=True) == (
            None,
            "Hi there.",
        )

    def test_minimax_m3_resolves_to_its_own_tags(self):
        """`<mm:think>`, not `<think>`.

        MiniMax-M3's template sets `think_begin_token = '<mm:think>'`, and no
        dialect declared either literal -- so it fell through to the inline
        `<think>` entry, matched nothing, and delivered the whole chain of
        thought as `content` with `reasoning_content: null` on both delivery
        paths. On `/v1/messages`, where reasoning is dropped by default, that
        put the trace inside the client's text block.
        """
        source = (
            "{%- set think_begin_token = '<mm:think>' -%}"
            "{%- set think_end_token = '</mm:think>' -%}"
        )
        dialect, stated = resolve_dialect(source)
        assert (dialect.think_end_marker, stated) == ("</mm:think>", True)
        channel = ReasoningChannel(dialect=dialect, starts_open=True)
        assert channel.split("Reasoning.</mm:think>The answer.", stopped=True) == (
            "Reasoning.",
            "The answer.",
        )
        # And the prompt marker, which is what seeds `starts_open` in the
        # first place: the template ends the generation prompt with the
        # opener under `thinking_mode == "enabled"`.
        assert prompt_starts_in_reasoning("]~b]ai\n<mm:think>")
        assert dialect.output_open_marker == "<mm:think>"

    def test_and_it_does_not_steal_the_generic_think_template(self):
        """The two marker sets must not shadow each other."""
        dialect, _ = resolve_dialect("<think></think>")
        assert dialect.think_end_marker == "</think>"

    def test_and_the_inline_think_dialect_declares_none(self):
        dialect, _ = resolve_dialect("<think></think>")
        assert dialect.content_framing == (), (
            "a dialect that wraps nothing must declare nothing, or it deletes "
            "literals out of ordinary answers"
        )


class TestTheRenderedPromptIsNotCopiedToReadItsEnd:
    """`prompt_starts_in_reasoning` looks at the last twenty bytes of the
    largest string the server handles.

    It spelled that `prompt.rstrip()`, which copies the whole rendered prompt
    -- system prompt, tool schemas and the entire history -- once per request,
    on the event loop. Measured 4.8 us at 512 KB against 0.43 us for the
    offset form.

    Asserted in bytes allocated, not seconds: a copy is a fact about the
    allocator, so this says the same thing on any machine and cannot go flaky.
    `begin_of_markup` carries the twin of this test.
    """

    SMALL_KB = 16
    LARGE_KB = 512

    @staticmethod
    def _peak_bytes(prompt: str) -> int:
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            prompt_starts_in_reasoning(prompt)
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    def _prompt(self, kb: int) -> str:
        return ("You are a helpful assistant. " * (kb * 1024 // 29)) + "<think>\n"

    def test_the_answer_is_unchanged(self):
        assert prompt_starts_in_reasoning(self._prompt(64)) is True
        assert prompt_starts_in_reasoning("just an ordinary prompt\n") is False
        assert prompt_starts_in_reasoning("") is False
        assert prompt_starts_in_reasoning("   \n\t ") is False

    def test_trailing_whitespace_is_still_stepped_over(self):
        assert prompt_starts_in_reasoning("<think>") is True
        assert prompt_starts_in_reasoning("<think>  \n\t\n ") is True
        assert prompt_starts_in_reasoning("<think> x ") is False

    def test_it_allocates_no_more_for_a_prompt_32x_larger(self):
        small = self._peak_bytes(self._prompt(self.SMALL_KB))
        large = self._peak_bytes(self._prompt(self.LARGE_KB))
        assert large < small + 4096, (
            f"{self.LARGE_KB} KB allocated {large} bytes against {small} for "
            f"{self.SMALL_KB} KB; the prompt is being copied to read its end"
        )


class TestNonReasoningOutputIsNotWithheld:
    """A stream that never opens a reasoning channel must still reach the client.

    The shapes are PR #1961's, kept verbatim. They came off an observed
    production stall -- 1.5-2.4% of requests on a Claude-Code agent corpus
    returned HTTP 200 and then zero body bytes until the client's 600s read
    timeout, while the engine decoded to `max_tokens` -- and an observed shape
    is worth more than one invented to fit the rule.

    The rule itself is `TestBoundedWithhold` in
    `test_stream_marker_properties.py`, which asks it of every registered
    dialect crossed with every format, against a control with the trigger
    characters neutralised. These are the point cases beside that axis, and
    they pass here for a structural reason rather than a patched one: the
    buffer-and-threshold state machine #1961 fixes (`len(self.buf) > 100 and
    "<" not in self.buf`, which withheld everything for as long as the answer
    contained a `<` anywhere -- and code is full of them) no longer exists.
    `MarkerScanner` releases whatever cannot begin a declared marker, so there
    is no threshold to tune and nowhere for the defect to live.

    Measured against a scanner mutated to withhold anything containing a `<`:
    the first two catch it, the last three are feature guards and correctly do
    not, and `test_token_by_token_code_output_streams` does not either -- it
    asserts only that *something* was emitted, and under partial withholding
    something still is. Said out loud because a test that cannot fail reads
    like one that can. `TestBoundedWithhold` is where the discrimination
    lives: it compares the first content byte's offset against the same text
    with its trigger characters neutralised.
    """

    @staticmethod
    def _emit(chunks):
        f = ReasoningFilter()
        out = []
        for c in chunks:
            out.extend(f.process(c))
        return out

    def test_angle_bracket_in_plain_output_does_not_withhold_forever(self):
        # A '<' that is not a reasoning marker: the classic case is code.
        text = "Here is the fix:\n\nif (a < b) { return a; }\n" + "x" * 200
        emitted = self._emit([text])
        assert emitted, "nothing was emitted: the stream would stall"
        assert "".join(t for f, t in emitted if f == "content").startswith(
            "Here is the fix:"
        )

    def test_html_like_output_does_not_withhold_forever(self):
        emitted = self._emit(["<div class='x'>hello</div>\n" + "y" * 200])
        assert emitted, "nothing was emitted: the stream would stall"

    def test_token_by_token_code_output_streams(self):
        # The real shape: many small chunks, one of which contains '<'.
        chunks = ["Sure. ", "Use ", "a < b ", "to compare. "] + [
            "word " for _ in range(60)
        ]
        assert self._emit(chunks), "nothing was emitted: the stream would stall"

    def test_a_real_think_block_still_separates(self):
        # The fix must not cost the feature it guards.
        out = self._emit(["<think>", "pondering", "</think>", "answer"])
        assert ("reasoning_content", "pondering") in out
        assert ("content", "answer") in out

    def test_partial_end_marker_is_still_held_back(self):
        # A marker split across chunks must not leak as content.
        out = self._emit(["<think>", "abc", "</thi"])
        assert not any("</thi" in t for _, t in out), "leaked a partial marker"

    def test_template_injected_opener_still_reaches_end_marker(self):
        f = ReasoningFilter(starts_thinking=True)
        out = []
        for c in ["reasoning here", "</think>", "final"]:
            out.extend(f.process(c))
        assert ("reasoning_content", "reasoning here") in out
        assert ("content", "final") in out


class TestStopStringsEndTheAnswerNotTheReasoning:
    """A client stop string in the reasoning is the model's own thinking; the
    first one in the answer ends it, cut off with everything after it."""

    K3 = (
        "Reply <block>no</block>, so</block> it is.<|close|>think<|sep|>"
        "<|open|>response<|sep|><block>no</block> trailing"
    )
    THINK = "Reply <block>no</block>, so it is.</think><block>no</block> trailing"

    @pytest.mark.parametrize(
        "source, text",
        [("<|open|>think<|sep|>", K3), ("<think></think>", THINK)],
        ids=["channel", "think"],
    )
    @pytest.mark.parametrize("chunk", [1, 3, 999])
    def test_cut_in_the_answer_only(self, source, text, chunk):
        dialect, _ = resolve_dialect(source)
        channel = ReasoningChannel(
            dialect=dialect, starts_open=True, stops=("</block>",)
        )
        filt = channel.stream()
        segments = []
        for i in range(0, len(text), chunk):
            segments += filt.process(text[i : i + chunk])
        segments += filt.flush(stopped=True)
        reasoning = "".join(x for k, x in segments if k == "reasoning_content")
        content = "".join(x for k, x in segments if k == "content")
        assert "</block>" in reasoning and content == "<block>no"
        assert filt.hit_stop
        assert channel.split(text, stopped=True) == (reasoning, content)

    def test_an_answer_with_no_reasoning_is_cut_too(self):
        channel = ReasoningChannel(stops=("STOP", "END"))
        filt = channel.stream()
        out = filt.process("one ST") + filt.process("OP two END")
        assert out == [("content", "one"), ("content", " ")]
        assert filt.hit_stop and filt.flush(stopped=True) == []
        assert filt.process("more") == []

    @pytest.mark.parametrize("stop", [">", "|", "response", "close"])
    def test_a_stop_inside_the_framing_does_not_cut(self, stop):
        """K3.1 sends `<|open|>`, `response` and `<|sep|>` as separate tokens:
        a stop is read on the answer once its framing is gone."""
        dialect, _ = resolve_dialect("<|open|>think<|sep|>")
        channel = ReasoningChannel(dialect=dialect, starts_open=True, stops=(stop,))
        tokens = ["x", "<|close|>", "think", "<|sep|>", "<|open|>", "response"]
        tokens += ["<|sep|>", "Hello there", "<|close|>", "response", "<|sep|>"]
        filt = channel.stream()
        segments = [e for t in tokens for e in filt.process(t)]
        segments += filt.flush(stopped=True)
        content = "".join(x for k, x in segments if k == "content")
        expected = "Hello there".split(stop)[0]
        assert content == expected
        assert channel.split("".join(tokens), stopped=True)[1] == expected

    @pytest.mark.parametrize("chunk", [1, 999])
    def test_a_reply_replayed_from_the_channel_is_cut(self, chunk):
        """K3 wrote its reply in the think channel and closed it as a reply:
        the channel goes out again as content, which the stop cuts."""
        dialect, _ = resolve_dialect("<|open|>think<|sep|>")
        channel = ReasoningChannel(dialect=dialect, starts_open=True, stops=("X",))
        text = "Answer X more<|close|>response<|sep|>"
        filt = channel.stream()
        out = [
            e
            for i in range(0, len(text), chunk)
            for e in filt.process(text[i : i + chunk])
        ]
        out += filt.flush(stopped=True)
        assert "".join(x for k, x in out if k == "content") == "Answer "
        assert filt.hit_stop
        assert channel.split(text, stopped=True) == ("Answer X more", "Answer ")

    @pytest.mark.parametrize(
        "source, openers, text",
        [
            (
                "<|open|>think<|sep|>",
                ("<|open|>tools<|sep|>", '<|open|>call tool="'),
                (
                    "x<|close|>think<|sep|><|open|>response<|sep|>Sure<|close|>"
                    'response<|sep|><|open|>tools<|sep|><|open|>call tool="f"<|sep|>'
                    '<|open|>argument key="a"<|sep|>x re. <<|close|>argument<|sep|>'
                    "<|close|>call<|sep|>"
                ),
            ),
            (
                "<think></think>",
                ("<tool_call>",),
                (
                    "x</think>Sure<tool_call>\n<function=f>\n<parameter=a>\nx re. <\n"
                    "</parameter>\n</function>\n</tool_call>"
                ),
            ),
        ],
        ids=["k3", "qwen"],
    )
    @pytest.mark.parametrize("chunk", [1, 999])
    @pytest.mark.parametrize("stop", ["<", "re.", "ur"])
    def test_stops_are_not_read_in_a_tool_call(
        self, source, openers, text, chunk, stop
    ):
        """Main matched stops as token ids, which a marker token never equals;
        the answer's text ends where a tool call begins, so a stop in its
        markup or its arguments does not cut it."""
        dialect, _ = resolve_dialect(source)
        channel = ReasoningChannel(
            dialect=dialect, starts_open=True, stops=(stop,), tool_openers=openers
        )
        filt = channel.stream()
        out = [
            e
            for i in range(0, len(text), chunk)
            for e in filt.process(text[i : i + chunk])
        ]
        out += filt.flush(stopped=True)
        streamed = "".join(x for k, x in out if k == "content")
        assert streamed == channel.split(text, stopped=True)[1]
        if stop == "ur":  # before the call, a stop still cuts
            assert streamed == "S" and filt.hit_stop
            return
        assert streamed.startswith("Sure") and "x re. <" in streamed
        assert not filt.hit_stop

    @pytest.mark.parametrize("chunk", [1, 999])
    def test_a_stop_does_not_span_a_reasoning_block(self, chunk):
        """Answer text held as a stop's start goes out before the reasoning
        after it: the two halves of `ab` are not one answer's text."""
        dialect, _ = resolve_dialect("<think></think>")
        channel = ReasoningChannel(dialect=dialect, stops=("ab",))
        text = "a<think>r</think>b"
        filt = channel.stream()
        out = [
            e
            for i in range(0, len(text), chunk)
            for e in filt.process(text[i : i + chunk])
        ]
        out += filt.flush(stopped=True)
        assert "".join(x for k, x in out if k == "content") == "ab"
        assert not filt.hit_stop
        assert channel.split(text, stopped=True) == ("r", "ab")

    def test_an_empty_stop_is_no_stop(self):
        """As the engine drops one (it would match at once)."""
        channel = ReasoningChannel(stops=("",))
        assert channel.split("answer", stopped=True) == (None, "answer")

    def test_the_stop_that_ends_first_cuts_whatever_the_chunking(self):
        channel = ReasoningChannel(stops=("abcdef", "cd"))
        for chunks in (["x abcdef"], ["x abcd", "ef"], list("x abcdef")):
            filt = channel.stream()
            out = [e for c in chunks for e in filt.process(c)]
            out += filt.flush(stopped=True)
            assert "".join(x for _, x in out) == "x ab"

    def test_no_stop_in_the_answer_changes_nothing(self):
        dialect, _ = resolve_dialect("<think></think>")
        plain = ReasoningChannel(dialect=dialect, starts_open=True)
        stopped = ReasoningChannel(dialect=dialect, starts_open=True, stops=("X",))
        text = "think X</think>answer"
        assert stopped.split(text, stopped=True) == plain.split(text, stopped=True)
        filt = stopped.stream()
        filt.read_whole_events(text, stopped=True)
        assert not filt.hit_stop
