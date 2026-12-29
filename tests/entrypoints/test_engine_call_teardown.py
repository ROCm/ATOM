# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The HTTP routes' engine calls when their caller goes away early: a cancel while
the request preprocesses, or a submission that fails part way, leaves no seq."""

import asyncio
import itertools
import threading
from types import SimpleNamespace

import pytest
from wait_helpers import WAIT_S, until

from atom import SamplingParams
from atom.entrypoints.openai import api_server
from atom.entrypoints.openai.streaming_dispatch import StreamBatchDispatcher


class Engine:
    """Preprocesses as ATOM's io_processor does, registering each seq, once
    `release` is set; `add_request` is CoreManager's."""

    def __init__(self):
        self.ids, self.made, self.aborted = itertools.count(1), [], []
        self.entered, self.release = threading.Event(), threading.Event()
        self.io_processor = SimpleNamespace(
            requests={}, preprocess=self.preprocess, preprocess_fanout=self.fanout
        )
        self.config = SimpleNamespace(max_model_len=1 << 20)
        self.core_mgr = SimpleNamespace(
            add_request=lambda seqs: None, abort_request=self.aborted.append
        )

    def preprocess(self, prompt, params, **kwargs):
        return self.fanout(prompt, params, stream_callbacks=[None], **kwargs)[0]

    def fanout(self, prompt, params, *, stream_callbacks, **kwargs):
        self.entered.set()
        assert self.release.wait(WAIT_S), "the test never released preprocessing"
        seqs = []
        for _ in stream_callbacks:
            seq = SimpleNamespace(
                id=next(self.ids), num_prompt_tokens=len(prompt), max_tokens=4
            )
            self.io_processor.requests[seq.id] = seq
            self.made.append(seq.id)
            seqs.append(seq)
        return seqs


async def _call(name, params):
    """`name`, one of the routes' engine calls, run to its first answer."""
    call = getattr(api_server, name)([1, 2], params, "r")
    if name == "generate_async":  # an async generator
        async for _ in call:
            return
    else:
        await call


CALLS = [
    ("generate_async", 1),
    ("generate_async_fanout", 2),
    ("setup_streaming_request", 1),
    ("setup_streaming_request_fanout", 2),
]


@pytest.fixture
def engine(monkeypatch):
    engine = Engine()
    monkeypatch.setattr(api_server, "engine", engine)
    monkeypatch.setattr(
        api_server, "_stream_batch_dispatcher", StreamBatchDispatcher(None)
    )
    monkeypatch.setattr(api_server, "custom_message_encoder", None)
    yield engine
    assert api_server._seq_id_to_request_id == {}
    assert api_server._request_start_times == {}


@pytest.mark.parametrize("name, n", CALLS)
def test_a_call_cancelled_while_preprocessing_leaves_no_seq(engine, name, n):
    async def run():
        call = asyncio.create_task(_call(name, SamplingParams(n=n, temperature=1.0)))
        await until(engine.entered.is_set, "preprocessing to start")
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        engine.release.set()  # preprocessing goes on, past the cancel
        await until(lambda: len(engine.made) == n, "preprocessing to make the seqs")
        await until(
            lambda: engine.io_processor.requests == {},
            "the cancelled preprocessing's done callback to drop its seqs",
        )

    asyncio.run(run())


@pytest.mark.parametrize("name, n", CALLS)
def test_a_submission_failing_part_way_aborts_every_seq(engine, name, n):
    engine.release.set()

    def dispatch_then_fail(seqs):  # as CoreManager when a later rank's send fails
        raise RuntimeError("the second rank's send failed")

    engine.core_mgr.add_request = dispatch_then_fail
    with pytest.raises(RuntimeError, match="second rank"):
        asyncio.run(_call(name, SamplingParams(n=n, temperature=1.0)))
    assert engine.aborted == engine.made and len(engine.made) == n
    assert engine.io_processor.requests == {}


MUSE = SimpleNamespace(
    model_type="muse_spark", architectures=["MuseSparkForConditionalGeneration"]
)
OTHER = SimpleNamespace(
    model_type="deepseek_v4", architectures=["DeepseekV4ForCausalLM"]
)


@pytest.mark.parametrize(
    "name", ["setup_streaming_request", "setup_streaming_request_fanout"]
)
@pytest.mark.parametrize(
    "hf_config, coalesces", [(MUSE, True), (OTHER, False), (None, False)]
)
def test_only_muse_spark_streams_coalesce(engine, name, hf_config, coalesces):
    engine.release.set()
    engine.config.hf_config = hf_config
    seqs, collector, _ = asyncio.run(
        getattr(api_server, name)([1, 2], SamplingParams(temperature=1.0), "r")
    )
    fanout = name == "setup_streaming_request_fanout"

    def put(token):
        chunk = {"token_ids": [token], "text": str(token)}
        collector.put_nowait((0, chunk) if fanout else chunk)

    # The first token is published at once; the second only if the stream does
    # not coalesce.
    put(1)
    assert len(collector._pending) == 1
    collector._pending.clear()
    put(2)
    assert bool(collector._pending) is not coalesces

    for seq_id in seqs if fanout else [seqs]:
        api_server.cleanup_stream(seq_id)
    api_server.cleanup_request("r")
