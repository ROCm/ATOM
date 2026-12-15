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
from atom.model_engine.request import RequestOutput


class Engine:
    """Registers each preprocessed seq as ATOM's io_processor does. On submit a seq
    gets two outputs: a token with the hit `cached` holds for its place in the
    submission, then its end, which carries no count (the engine says it once)."""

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
        for hit, seq in zip(self.cached, seqs, strict=True):
            seq.callback(RequestOutput(seq.id, [5], False, num_cached_tokens=hit))
            seq.callback(RequestOutput(seq.id, [6], True, "stop"))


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


def test_a_request_answers_the_count_the_engine_reported(serve):
    engine = serve([7])
    sampling = SamplingParams(max_tokens=2)

    async def text():
        return [o async for o in api_server.generate_async([1, 2, 3], sampling, "r")]

    async def media():
        call = api_server.generate_async_multimodal([1, 2, 3], {}, sampling, "r")
        return [o async for o in call]

    for answers in (text, media):
        (output,) = asyncio.run(answers())
        assert (output["num_tokens_output"], output["num_cached_tokens"]) == (2, 7)
    assert engine.io_processor.requests == {}


def test_each_of_n_siblings_answers_its_own_count(serve):
    # One sibling whose prompt the engine found nowhere, between two it did.
    engine = serve([7, 0, 9])
    sampling = SamplingParams(max_tokens=2, n=3, temperature=1.0)
    outputs = asyncio.run(api_server.generate_async_fanout([1, 2, 3], sampling, "r"))
    assert [o["num_cached_tokens"] for o in outputs] == [7, 0, 9]
    assert [o["num_tokens_output"] for o in outputs] == [2, 2, 2]
    assert engine.io_processor.requests == {}
