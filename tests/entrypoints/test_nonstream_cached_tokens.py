# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The non-streamed engine calls answer the prefix-cache hit the engine reports on a
request's outputs: for one request, for one with media, and for each of n siblings."""

import asyncio
import itertools
from types import SimpleNamespace

import pytest

from atom import SamplingParams
from atom.entrypoints.openai import api_server
from atom.entrypoints.openai.reasoning import ReasoningChannel
from atom.model_engine.request import RequestOutput


class Engine:
    """Registers each preprocessed seq as ATOM's io_processor does. On submit a seq
    gets two outputs, a token and then its end, each with the count `cached` holds
    for it at the seq's place in the submission: (first output's, last output's)."""

    def __init__(self, cached):
        self.cached, self.ids = cached, itertools.count(1)
        self.io_processor = SimpleNamespace(
            requests={}, preprocess=self.preprocess, preprocess_fanout=self.fanout
        )
        self.config = SimpleNamespace(max_model_len=1 << 20)
        self.core_mgr = SimpleNamespace(
            add_request=self.add_request, abort_request=lambda seq_id: None
        )

    def preprocess(self, prompt, params, *, stream_callback, **kwargs):
        return self.fanout(prompt, params, stream_callbacks=[stream_callback])[0]

    def fanout(self, prompt, params, *, stream_callbacks, **kwargs):
        seqs = []
        for callback in stream_callbacks:
            seq = SimpleNamespace(
                id=next(self.ids),
                num_prompt_tokens=len(prompt),
                max_tokens=4,
                callback=callback,
            )
            self.io_processor.requests[seq.id] = seq
            seqs.append(seq)
        return seqs

    def add_request(self, seqs):
        for (first, last), seq in zip(self.cached, seqs, strict=True):
            seq.callback(RequestOutput(seq.id, [5], False, num_cached_tokens=first))
            end = RequestOutput(seq.id, [6], True, "stop", num_cached_tokens=last)
            seq.callback(end)


@pytest.fixture
def serve(monkeypatch):
    """`api_server` over an Engine whose seqs hit what `serve(cached)` is given."""
    decode = SimpleNamespace(decode=lambda ids, **kwargs: "")
    monkeypatch.setattr(api_server, "tokenizer", decode)
    monkeypatch.setattr(api_server, "synthetic_token_text", None)

    def serve(cached):
        engine = Engine(cached)
        monkeypatch.setattr(api_server, "engine", engine)
        return engine

    return serve


def test_a_request_answers_the_latest_count_the_engine_reported(serve):
    sampling = SamplingParams(max_tokens=2)

    async def text():
        return [o async for o in api_server.generate_async([1, 2, 3], sampling, "r")]

    async def media():
        call = api_server.generate_async_multimodal([1, 2, 3], {}, sampling, "r")
        return [o async for o in call]

    # A count said once and not again stays; a later one replaces it.
    for counts, answered in (((7, 0), 7), ((7, 8), 8), ((0, 0), 0)):
        for answers in (text, media):
            engine = serve([counts])
            (output,) = asyncio.run(answers())
            assert output["num_tokens_output"] == 2
            assert output["num_cached_tokens"] == answered, (counts, answers)
            assert engine.io_processor.requests == {}


def test_each_of_n_siblings_answers_its_own_latest_count(serve):
    # A sibling whose count changes, one the engine found nowhere, one said once.
    engine = serve([(7, 8), (0, 0), (9, 0)])
    sampling = SamplingParams(max_tokens=2, n=3, temperature=1.0)
    outputs = asyncio.run(api_server.generate_async_fanout([1, 2, 3], sampling, "r"))
    assert [o["num_cached_tokens"] for o in outputs] == [8, 0, 9]
    assert [o["num_tokens_output"] for o in outputs] == [2, 2, 2]
    assert engine.io_processor.requests == {}


def test_a_sibling_a_stop_string_ends_answers_the_count_of_that_output(
    serve, monkeypatch
):
    # Every token reads as the client's stop string, so each sibling ends on its
    # first output: the one that carries its count.
    engine = serve([(7, 0), (9, 0)])
    reads_x = SimpleNamespace(decode=lambda ids, **kwargs: "x" * len(ids))
    monkeypatch.setattr(api_server, "tokenizer", reads_x)
    sampling = SamplingParams(max_tokens=2, n=2, temperature=1.0)
    stops = ReasoningChannel(stops=("x",))
    outputs = asyncio.run(
        api_server.generate_async_fanout([1, 2, 3], sampling, "r", answer_stops=stops)
    )
    assert [o["finish_reason"] for o in outputs] == ["stop_sequence"] * 2
    assert [o["num_tokens_output"] for o in outputs] == [1, 1]
    assert [o["num_cached_tokens"] for o in outputs] == [7, 9]
    assert engine.io_processor.requests == {}
