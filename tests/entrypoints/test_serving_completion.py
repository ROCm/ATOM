# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""`/v1/completions` reports why generation stopped, in OpenAI's vocabulary.

There was no test file for this endpoint at all, and no `finish_reason`
assertion anywhere for it -- which is how it stayed the one path that never
normalised. The chat path and atomesh's completion twin both do; this one
forwarded the engine's own word on the content chunk and hardcoded `"stop"`
on the terminal one, so `max_tokens` -- the only reason that carries a warning
-- was lost on the wire while `stream=false` still reported it.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from atom.entrypoints.openai.protocol import openai_stop_reason
from atom.entrypoints.openai.serving_completion import (
    build_completion_response,
    build_completion_response_multi,
    create_completion_chunk,
    stream_completion_response,
    stream_completion_response_fanout,
)
from atom.model_engine.request import RequestOutput
from atom.sampling_params import SamplingParams

# Everything `scheduler.py` assigns to `leave_reason`, which is what reaches
# these builders. `stop_<token_id>` is not exotic: `stop_token_ids` is
# `generation_config.eos_token_id` minus the single `tokenizer.eos_token_id`,
# so every model declaring more than one EOS ends there normally -- Qwen3,
# Qwen3.5, gpt-oss.
ENGINE_REASONS = [
    "max_tokens",
    "eos",
    "stop_163586",
    "stop_sequence",
    "aborted",
    "unschedulable: no kv blocks",
]

OPENAI_VOCABULARY = {"stop", "length", "tool_calls"}


def _reason(frame: str) -> str | None:
    """The finish_reason a client reads off one SSE frame."""
    for line in frame.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            return json.loads(line[6:])["choices"][0]["finish_reason"]
    raise AssertionError(f"no data frame in {frame!r}")


def _output(reason: str, text: str = "hi") -> dict:
    return {
        "text": text,
        "finish_reason": reason,
        "num_tokens_input": 1,
        "num_tokens_output": 1,
    }


@pytest.mark.parametrize("engine_reason", ENGINE_REASONS)
class TestTheReasonIsTranslatedBeforeItLeaves:
    """One question, three paths, and they have to answer it the same way."""

    def test_the_non_streaming_response_speaks_openai(self, engine_reason):
        resp = build_completion_response("r", "m", _output(engine_reason))
        got = resp.choices[0]["finish_reason"]
        assert got == openai_stop_reason(engine_reason)
        assert got in OPENAI_VOCABULARY, f"{got!r} is not a reason OpenAI defines"

    def test_and_so_does_every_fan_out_sibling(self, engine_reason):
        resp = build_completion_response_multi(
            "r", "m", [_output(engine_reason), _output("eos")]
        )
        assert [c["finish_reason"] for c in resp.choices] == [
            openai_stop_reason(engine_reason),
            "stop",
        ]

    def test_and_the_streamed_answer_agrees_with_the_whole_one(self, engine_reason):
        """The terminal chunk carries it, as on every other streaming path.

        Hardcoding `"stop"` there while the engine's own word went out on the
        *content* chunk meant a client reading the documented place saw a
        truncated response reported as a clean stop -- and `stream=false`
        reported `max_tokens` for the same generation.
        """
        terminal = _reason(
            create_completion_chunk(
                "r", "m", "", openai_stop_reason(engine_reason) or "stop"
            )
        )
        whole = build_completion_response("r", "m", _output(engine_reason)).choices[0]
        assert terminal == whole["finish_reason"]


class TestTheContentChunkDoesNotCarryIt:
    """A reason on a content chunk is a second place to read one from.

    The engine's raw word went out there while the terminal chunk said
    `"stop"`, so the two disagreed within a single response. atomesh's twin
    puts `None` on content chunks for the same reason.
    """

    def test_a_content_chunk_reports_no_reason(self):
        assert _reason(create_completion_chunk("r", "m", "hi")) is None

    def test_an_unfinished_engine_chunk_reports_no_reason(self):
        assert (
            _reason(create_completion_chunk("r", "m", "hi", finish_reason=None)) is None
        )


class TestNothingButOpenAIsOwnWordsReachTheClient:
    def test_no_engine_spelling_survives(self):
        """The whole point, stated once: the engine's vocabulary and OpenAI's
        overlap only at `stop`, and everything else has to be translated."""
        leaked = [
            r for r in ENGINE_REASONS if openai_stop_reason(r) not in OPENAI_VOCABULARY
        ]
        assert not leaked, f"reported verbatim to the client: {leaked}"

    def test_truncation_is_the_one_reason_that_is_not_stop(self):
        """`length` is the only warning in the vocabulary. Collapsing it to
        `stop` is the loss that matters -- the others are all ways of saying
        the model finished."""
        assert openai_stop_reason("max_tokens") == "length"
        assert {openai_stop_reason(r) for r in ENGINE_REASONS if r != "max_tokens"} == {
            "stop"
        }

    def test_no_reason_at_all_stays_none(self):
        """A chunk mid-generation has no reason, and `None` is how the wire
        says so -- not `"stop"`, which would end the response early."""
        assert openai_stop_reason(None) is None


class _Collector:
    """The engine's chunks, in order, as a stream collector hands them out."""

    def __init__(self, chunks):
        self._chunks = list(chunks)

    async def get(self):
        return self._chunks.pop(0)


def _streamed_usage(stream) -> dict:
    """The last usage a client reads off a whole stream."""

    async def drain():
        return "".join([frame async for frame in stream])

    usage = None
    for line in asyncio.run(drain()).splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            usage = json.loads(line[6:]).get("usage") or usage
    return usage


def _noop(*_args, **_kwargs):
    pass


class TestThePrefixCacheHitIsReported:
    """`usage.prompt_tokens_details.cached_tokens`, as `/v1/chat/completions`
    reports it, on every way a completion leaves."""

    def test_the_non_streaming_response(self):
        output = {**_output("eos"), "num_cached_tokens": 64}
        resp = build_completion_response("r", "m", output)
        assert resp.usage["prompt_tokens_details"] == {"cached_tokens": 64}

    def test_a_miss_reports_zero(self):
        resp = build_completion_response("r", "m", _output("eos"))
        assert resp.usage["prompt_tokens_details"] == {"cached_tokens": 0}

    def test_fan_out_siblings_share_the_prompt_and_its_hit(self):
        output = {**_output("eos"), "num_cached_tokens": 64}
        resp = build_completion_response_multi("r", "m", [output, dict(output)])
        assert resp.usage["prompt_tokens_details"] == {"cached_tokens": 64}

    @pytest.mark.parametrize("usage_on_finish", [False, True])
    def test_the_stream_keeps_the_hit_its_first_chunk_reported(self, usage_on_finish):
        chunks = [
            {"text": "a", "token_ids": [1], "num_cached_tokens": 64},
            {"text": "b", "token_ids": [2], "finished": True, "finish_reason": "eos"},
        ]
        stream = stream_completion_response(
            "r",
            "m",
            _Collector(chunks),
            0,
            100,
            _noop,
            _noop,
            usage_on_finish=usage_on_finish,
        )
        assert _streamed_usage(stream)["prompt_tokens_details"] == {"cached_tokens": 64}

    def test_the_fan_out_stream(self):
        chunks = [
            (0, {"text": "a", "token_ids": [1], "num_cached_tokens": 64}),
            (
                1,
                {
                    "text": "b",
                    "token_ids": [2],
                    "finished": True,
                    "finish_reason": "eos",
                },
            ),
            (
                0,
                {
                    "text": "c",
                    "token_ids": [3],
                    "finished": True,
                    "finish_reason": "eos",
                },
            ),
        ]
        stream = stream_completion_response_fanout(
            "r", "m", _Collector(chunks), [0, 1], 100, _noop, _noop
        )
        assert _streamed_usage(stream)["prompt_tokens_details"] == {"cached_tokens": 64}

    def test_the_non_streaming_fan_out_gets_the_hit_from_the_engine(self, monkeypatch):
        """`generate_async_fanout`, which non-streaming `n > 1` requests take,
        has to hand the builders the hit the engine reported."""
        from atom.entrypoints.openai import api_server

        seqs = [
            SimpleNamespace(id=i, num_prompt_tokens=100, max_tokens=2) for i in (1, 2)
        ]
        callbacks = []

        def preprocess_fanout(_prompt, _sampling, stream_callbacks=None, **_kw):
            callbacks[:] = stream_callbacks
            return seqs

        def add_request(submitted):
            for callback, seq in zip(callbacks, submitted):
                callback(RequestOutput(seq.id, [1], False, num_cached_tokens=64))
                # As in `generate_async`, a later 0 does not erase the hit.
                callback(RequestOutput(seq.id, [2], True, "eos"))

        engine = SimpleNamespace(
            io_processor=SimpleNamespace(
                preprocess_fanout=preprocess_fanout,
                requests={seq.id: seq for seq in seqs},
            ),
            core_mgr=SimpleNamespace(add_request=add_request, abort_request=_noop),
        )
        monkeypatch.setattr(api_server, "engine", engine)
        monkeypatch.setattr(api_server, "_validate_sequence_context_length", _noop)

        sampling = SamplingParams(max_tokens=2, n=2, temperature=0.5)
        outputs = asyncio.run(
            api_server.generate_async_fanout([1, 2, 3], sampling, "r", decode=False)
        )
        assert [out.get("num_cached_tokens") for out in outputs] == [64, 64]
        resp = build_completion_response_multi("r", "m", outputs)
        assert resp.usage["prompt_tokens_details"] == {"cached_tokens": 64}
