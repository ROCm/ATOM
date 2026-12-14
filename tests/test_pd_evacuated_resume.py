# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A decode leg a parallel switch evacuated from another decode
(`atom_resume`): it starts with that decode's tokens as its outputs, never
pulls from P, and resumes from P's Store objects (or recomputes). On CPU."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter
from test_pd_store_local_load import CHUNK, _decode, _Lookup


@pytest.fixture(scope="module", autouse=True)
def _aiter_stand_ins():
    with stubbed_aiter("aiter.ops", "aiter.ops.communication"):
        yield


@pytest.fixture(autouse=True)
def _no_store_resume_wait(monkeypatch):
    # Loaded as found (`lookup_pending`'s wait is tested on its own).
    monkeypatch.setenv("ATOM_PD_STORE_RESUME_WAIT_S", "0")


LAYOUT = {"namespace": "ns", "world": 2, "chunk_tokens": CHUNK}


def _resumed(made, max_tokens=64, layout=LAYOUT):
    from atom.model_engine.sequence import (
        PD_RESUME,
        Sequence,
        resume_outputs,
    )
    from atom.sampling_params import SamplingParams

    params = {PD_RESUME: True}
    if layout is not None:
        params["store_layout"] = dict(layout)
    seq = Sequence(
        list(range(100, 132)),
        4,
        SamplingParams(max_tokens=max_tokens),
        kv_transfer_params=params,
    )
    resume_outputs(seq, made)
    return seq


def test_the_made_tokens_are_outputs():
    seq = _resumed([7, 8, 9])
    assert seq.num_prompt_tokens == 32 and seq.num_tokens == 35
    assert list(seq.output_tokens) == [7, 8, 9]
    assert seq.num_completion_tokens == 3 and seq.last_token == 9


def test_the_frontend_makes_them_outputs_and_ships_no_list():
    from test_admission_host_overhead import _processor

    from atom.model_engine.sequence import PD_RESUME, PD_RESUME_OUTPUT_IDS
    from atom.sampling_params import SamplingParams

    params = {PD_RESUME: True, PD_RESUME_OUTPUT_IDS: [5, 6], "store_layout": LAYOUT}
    seq = _processor().preprocess(
        list(range(41)), SamplingParams(), kv_transfer_params=params
    )
    assert list(seq.output_tokens) == [5, 6] and seq.num_prompt_tokens == 41
    assert PD_RESUME_OUTPUT_IDS not in seq.kv_transfer_params
    assert seq.kv_transfer_params[PD_RESUME] is True
    assert PD_RESUME_OUTPUT_IDS in params  # the caller's dict is left alone
    with pytest.raises(ValueError, match="n=1"):
        _processor().preprocess_fanout(
            list(range(41)), SamplingParams(n=2), kv_transfer_params=params
        )


def test_it_loads_the_prompt_from_the_store_and_prefills_prompt_tail_and_made(
    monkeypatch,
):
    from atom.kv_transfer.disaggregation.types import KVConnectorOutput
    from atom.model_engine.sequence import SequenceStatus

    sched, conn = _decode(monkeypatch)
    conn._store_resume_lookup = lookup = _Lookup(held=3)
    seq = _resumed([7, 8, 9], max_tokens=4)
    sched.add(seq)
    batch, _ = sched.schedule()
    meta = batch.connector_meta_output
    # Never a pull from P: the only receive is the Store load.
    recv = meta.reqs_to_recv[seq.id]
    assert recv.store_resume and recv.store_plan["local"] == [[0, 1, 2]] * 2
    assert not recv.remote_host and not meta.sources_to_release
    # Every prompt chunk is a candidate (the made tokens come after them).
    assert lookup.asked == [("ns", 2, 16 * 4, 4)]
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS

    sched._update_from_kv_xfer_finished(KVConnectorOutput(finished_recving={seq.id}))
    batch, seqs = sched.schedule()
    assert seq.id in seqs and seq.status == SequenceStatus.RUNNING
    assert seq.num_cached_tokens == 3 * CHUNK
    # The prompt's tail and the three made tokens.
    assert batch.num_scheduled_tokens[list(seqs).index(seq.id)] == 35 - 3 * CHUNK


def test_a_store_miss_recomputes_prompt_and_made(monkeypatch):
    from atom.model_engine.sequence import SequenceStatus

    sched, conn = _decode(monkeypatch)
    conn._store_resume_lookup = _Lookup(held=0)
    seq = _resumed([7, 8, 9])
    sched.add(seq)
    batch, seqs = sched.schedule()
    assert seq.id not in batch.connector_meta_output.reqs_to_recv
    assert seq.status == SequenceStatus.RUNNING and seq.num_cached_tokens == 0
    assert batch.num_scheduled_tokens[list(seqs).index(seq.id)] == 35


@pytest.mark.parametrize("store, layout", [(False, LAYOUT), (True, None)])
def test_without_a_store_or_a_layout_it_recomputes(monkeypatch, store, layout):
    from atom.model_engine.sequence import SequenceStatus

    sched, conn = _decode(monkeypatch, store=store)
    if store:
        conn._store_resume_lookup = lookup = _Lookup(held=3)
    seq = _resumed([7], layout=layout)
    sched.add(seq)
    batch, seqs = sched.schedule()
    assert not batch.connector_meta_output.reqs_to_recv
    assert seq.status == SequenceStatus.RUNNING
    assert batch.num_scheduled_tokens[list(seqs).index(seq.id)] == 33
    if store:
        assert lookup.asked == []


def test_the_made_tokens_count_toward_max_tokens(monkeypatch):
    import numpy as np

    from atom.model_engine.scheduler import ScheduledBatchOutput
    from atom.model_engine.sequence import SequenceStatus

    sched, _ = _decode(monkeypatch, store=False)
    seq = _resumed([7, 8, 9], max_tokens=4)
    sched.add(seq)
    sched.schedule()
    assert seq.status == SequenceStatus.RUNNING
    import queue

    out = queue.Queue()
    finished = sched.postprocess(
        list(sched.running),
        ScheduledBatchOutput(
            req_ids=[seq.id],
            token_ids=[(42,)],
            num_rejected=np.asarray([0]),
            num_bonus=np.asarray([0]),
            draft_token_ids=None,
            is_deferred_out=False,
        ),
        stream_output_queue=out,
    )
    # The prefill's sampled token is the fourth output: the request ends, and
    # the stream gets only the new token.
    assert seq in finished and seq.leave_reason == "max_tokens"
    assert list(seq.output_tokens) == [7, 8, 9, 42]
    ((_, request_output),) = out.get_nowait()
    assert request_output.output_tokens == [42] and request_output.finished


# -- the frontend: a stream resumed after k tokens continues the old one -------


def _chat_stream(collector, *, reasoning, tools, parser):
    from atom.entrypoints.openai.serving_chat import stream_chat_response

    return stream_chat_response(
        "id",
        "m",
        collector,
        7,
        5,
        lambda seq_id, aborted=False: None,
        lambda request_id: None,
        tools=tools,
        reasoning=reasoning,
        tool_parser_cls=parser,
        usage_on_finish=True,
        include_usage=True,
    )


async def _drive(stream, collector, chunks):
    """Each chunk is read before the next is put (one engine step each); every
    frame the stream yields, until it ends."""
    frames, pending = [], None
    for chunk in chunks:
        collector.put_nowait(chunk)
        while True:
            pending = pending or asyncio.ensure_future(stream.__anext__())
            for _ in range(10):  # let it run up to its next wait
                await asyncio.sleep(0)
            if not pending.done():
                break
            try:
                frames.append(pending.result())
            except StopAsyncIteration:
                return frames
            pending = None
    while True:
        pending = pending or asyncio.ensure_future(stream.__anext__())
        try:
            frames.append(await pending)
        except StopAsyncIteration:
            return frames
        pending = None


def _seen(frames):
    """What a client reads from ``frames``: the role chunks, reasoning, content,
    each tool call's name and arguments, usage, the finish reason."""
    seen = {"roles": 0, "reasoning": "", "content": "", "calls": {}}
    for frame in frames:
        for line in frame.split("\n\n"):
            if not line.startswith("data: {"):
                continue
            body = json.loads(line[len("data: ") :])
            if body.get("usage"):
                seen["usage"] = body["usage"]
            for choice in body.get("choices", ()):
                delta = choice.get("delta", {})
                seen["roles"] += "role" in delta
                seen["reasoning"] += delta.get("reasoning_content") or ""
                seen["content"] += delta.get("content") or ""
                for call in delta.get("tool_calls") or ():
                    entry = seen["calls"].setdefault(call["index"], ["", ""])
                    fn = call.get("function") or {}
                    entry[0] += fn.get("name") or ""
                    entry[1] += fn.get("arguments") or ""
                if choice.get("finish_reason"):
                    seen["finish"] = choice["finish_reason"]
    return seen


def _pieces(text, size=3):
    return [text[i : i + size] for i in range(0, len(text), size)]


THINK = "<think>Let me see: 17 * 23 is 391.</think>"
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


def _output(kind):
    from atom.entrypoints.openai.tool_parser.minimax_tool_parser import MiniMaxParser

    if kind == "content":
        return THINK + "The answer is 391, as computed above."
    call = MiniMaxParser.render_call("get_weather", {"city": "Paris"})
    return THINK + "Checking." + call


@pytest.mark.parametrize("kind", ["content", "tool"])
def test_a_resumed_stream_continues_the_evacuated_one(kind):
    from atom.entrypoints.openai.protocol import PARALLEL_SWITCH_EVACUATED
    from atom.entrypoints.openai.reasoning import ReasoningChannel
    from atom.entrypoints.openai.reasoning_dialects import resolve_dialect
    from atom.entrypoints.openai.streaming_dispatch import StreamOutputCollector
    from atom.entrypoints.openai.tool_parser.minimax_tool_parser import MiniMaxParser
    from atom.model_engine.request import SERVER_ABORT_REASON

    dialect, _ = resolve_dialect("<think></think>")
    reasoning = ReasoningChannel(dialect)
    tools = TOOLS if kind == "tool" else None
    pieces = _pieces(_output(kind))
    # One token per piece; the last ends the request.
    chunks = [
        {"token_ids": [i], "text": t, "finished": False} for i, t in enumerate(pieces)
    ]
    chunks[-1] = {**chunks[-1], "finished": True, "finish_reason": "eos"}

    def run(made, rest, *, resumed=()):
        collector = StreamOutputCollector("r")
        if resumed:
            collector.resumed_tokens = len(resumed)
            collector.resumed_text = "".join(pieces[i] for i in resumed)
        stream = _chat_stream(
            collector, reasoning=reasoning, tools=tools, parser=MiniMaxParser
        )
        return asyncio.run(_drive(stream, collector, made + rest))

    whole = _seen(run(chunks, []))
    assert whole["roles"] == 1 and "391" in whole["reasoning"]
    # Every cut: mid-<think>, mid-answer, mid-tool-call.
    for k in range(1, len(chunks) - 1):
        evacuate = {
            "token_ids": [],
            "text": "",
            "finished": True,
            "finish_reason": SERVER_ABORT_REASON + PARALLEL_SWITCH_EVACUATED,
        }
        old_frames = run(chunks[:k], [evacuate])
        made = json.loads(old_frames[-1][len("data: ") :])["atom_evacuated"]
        assert made == {"output_token_ids": list(range(k))}
        new_frames = run(chunks[k:], [], resumed=range(k))
        old, new = _seen(old_frames), _seen(new_frames)
        assert new["roles"] == 0, k
        assert old["reasoning"] + new["reasoning"] == whole["reasoning"], k
        assert old["content"] + new["content"] == whole["content"], k
        calls = {}
        for part in (old["calls"], new["calls"]):
            for index, (name, args) in part.items():
                entry = calls.setdefault(index, ["", ""])
                entry[0] += name
                entry[1] += args
        assert calls == whole["calls"], k
        assert new["finish"] == whole["finish"], k
        # Usage counts the made tokens as output.
        assert new["usage"]["completion_tokens"] == len(chunks), k
        assert new["usage"] == whole["usage"], k


def _request(**kw):
    from atom.entrypoints.openai.protocol import ChatCompletionRequest

    body = {
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        "kv_transfer_params": {
            "do_remote_prefill": True,
            "remote_host": "10.0.0.9",
            "transfer_id": "t",
            "store_layout": LAYOUT,
        },
        "atom_resume": {"output_token_ids": [5, 6]},
        **kw,
    }
    return ChatCompletionRequest(**body)


def test_a_resumed_leg_carries_no_p_d_receive():
    from atom.entrypoints.openai.api_server import resume_engine_params
    from atom.model_engine.sequence import (
        PD_RESUME,
        PD_RESUME_OUTPUT_IDS,
        PD_RESUME_TEXT_TOKENS,
    )

    assert resume_engine_params(_request(), 1) == {
        PD_RESUME: True,
        PD_RESUME_OUTPUT_IDS: [5, 6],
        "store_layout": LAYOUT,
    }
    with_text = _request(atom_resume={"output_token_ids": [5, 6], "text_tokens": 1})
    assert resume_engine_params(with_text, 1)[PD_RESUME_TEXT_TOKENS] == 1
    # A non-stream leg (the router's 503 resend) resumes with nothing made.
    fresh = _request(stream=False, atom_resume={"output_token_ids": []})
    assert resume_engine_params(fresh, 1)[PD_RESUME_OUTPUT_IDS] == []
    for bad, n, match in (
        (_request(stream=False), 1, "only a stream"),
        (_request(), 2, "n=1"),
        (_request(logprobs=True), 1, "logprobs"),
        (_request(atom_resume={"output_token_ids": [-1]}), 1, "token ids"),
        (
            _request(kv_transfer_params={"do_remote_prefill": True, "cache_seed": 3}),
            1,
            "image",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            resume_engine_params(bad, n)


@pytest.fixture
def byte_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    texts = ("你好，世界！ 日本語 한국어", "café naïve <think>x</think> 👩🏽‍💻")
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        texts,
        trainers.BpeTrainer(
            vocab_size=300,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    return (
        PreTrainedTokenizerFast(
            tokenizer_object=backend, clean_up_tokenization_spaces=False
        ),
        texts,
    )


def test_the_stream_decoder_is_primed_with_the_made_tokens(monkeypatch, byte_tokenizer):
    from atom.entrypoints.openai import api_server as api
    from atom.entrypoints.openai.streaming_dispatch import (
        IncrementalStreamDetokenizer,
        StreamBatchDispatcher,
    )
    from atom.model_engine.request import RequestOutput
    from atom.model_engine.sequence import PD_RESUME_OUTPUT_IDS, PD_RESUME_TEXT_TOKENS
    from atom.sampling_params import SamplingParams

    tokenizer, texts = byte_tokenizer
    seq = SimpleNamespace(id=11, num_prompt_tokens=3, prompt_token_ids=[1, 2, 3])
    callbacks = []

    def preprocess(*_a, stream_callback=None, **_kw):
        callbacks[:] = [stream_callback]
        return seq

    engine = SimpleNamespace(
        io_processor=SimpleNamespace(preprocess=preprocess, requests={11: seq}),
        core_mgr=SimpleNamespace(add_request=lambda seqs: None),
    )
    monkeypatch.setattr(api, "engine", engine)
    # the request's maps are this test's: none of it outlives it
    monkeypatch.setattr(api, "_seq_id_to_request_id", {})
    monkeypatch.setattr(api, "_validate_sequence_context_length", lambda *_a: None)
    monkeypatch.setattr(
        api, "_stream_batch_dispatcher", StreamBatchDispatcher(tokenizer)
    )

    async def resumed_text(made, text_tokens, rest):
        params = {PD_RESUME_OUTPUT_IDS: list(made)}
        if text_tokens is not None:
            params[PD_RESUME_TEXT_TOKENS] = text_tokens
        _, collector, _ = await api.setup_streaming_request(
            [1, 2, 3], SamplingParams(), "r", kv_transfer_params=params
        )
        assert collector.resumed_tokens == len(made)
        out = [collector.resumed_unsent_text]  # sent with the first delta
        for i, token in enumerate(rest):
            last = i == len(rest) - 1
            callbacks[0](RequestOutput(11, [token], last, "eos" if last else None))
            api.flush_stream_batch()
            out.append((await collector.get())["text"])
        api.cleanup_request("r")
        return out

    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        for step in (1, 2, 3):  # the old decode's tokens per engine step
            for k in range(1, len(ids)):
                # What the old decode's stream sent, cut after k tokens, and
                # how many tokens' text that was (its evacuation frame).
                old = IncrementalStreamDetokenizer(tokenizer)
                made = ids[:k]
                sent = "".join(
                    old.update(made[i : i + step], False) for i in range(0, k, step)
                )
                new = asyncio.run(resumed_text(made, old.read_offset, ids[k:]))
                assert sent + "".join(new) == tokenizer.decode(ids), (text, step, k)
                if step == 1:
                    # An older router: no boundary, one token at a time.
                    new = asyncio.run(resumed_text(made, None, ids[k:]))
                    assert sent + "".join(new) == tokenizer.decode(ids), (text, k)


def test_an_evacuation_reports_which_tokens_text_was_sent():
    from atom.entrypoints.openai.protocol import PARALLEL_SWITCH_EVACUATED
    from atom.entrypoints.openai.reasoning import NO_REASONING
    from atom.entrypoints.openai.streaming_dispatch import StreamOutputCollector
    from atom.model_engine.request import SERVER_ABORT_REASON

    collector = StreamOutputCollector("r")
    # Primed with 3 tokens of an earlier decode; its decoder has the text of 4.
    collector.resumed_tokens = 3
    collector.detokenizer = SimpleNamespace(read_offset=4)
    stream = _chat_stream(collector, reasoning=NO_REASONING, tools=None, parser=None)
    chunks = [
        {"token_ids": [21, 22], "text": "xy", "finished": False},
        {
            "token_ids": [],
            "text": "",
            "finished": True,
            "finish_reason": SERVER_ABORT_REASON + PARALLEL_SWITCH_EVACUATED,
        },
    ]
    frames = asyncio.run(_drive(stream, collector, chunks))
    # Only this decode's tokens; the boundary counts the whole stream's.
    assert json.loads(frames[-1][len("data: ") :]) == {
        "atom_evacuated": {"output_token_ids": [21, 22], "text_tokens": 4}
    }
    assert not any('"role"' in f for f in frames)
