# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""TokenBridge, the Python half of the Rust frontend: admission as the
OpenAI server's, a request's sequences through CoreManager, its outputs back
to Rust once per step, and abort."""

import array
import json
import threading
import types

import pytest

from atom.entrypoints.atomesh import token_bridge
from atom.entrypoints.atomesh.token_bridge import TokenBridge
from atom.entrypoints.openai.protocol import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
)
from atom.model_engine.prefix_block_hashes import PrefixBlockHashes
from atom.model_engine.request import RequestOutput


class _Seq:
    _next = 100

    def __init__(self, tokens, sampling, callback):
        _Seq._next += 1
        self.id = _Seq._next
        self.num_prompt_tokens = len(tokens)
        self.max_tokens = sampling.max_tokens
        self.callback = callback


class _Engine:
    """`preprocess_fanout` and CoreManager as TokenBridge reaches them."""

    def __init__(self, fail_add=False, refuse=None):
        self.added, self.aborted, self.fail_add = [], [], fail_add
        # A seq CoreManager refuses (a DP rank out of range, a grammar): it
        # refuses the whole call, before anything is sent.
        self.refuse = refuse
        self.io_processor = types.SimpleNamespace(
            requests={},
            preprocess_fanout=self._fanout,
            _external_to_internal={},
            _internal_to_external={},
        )
        self.core_mgr = types.SimpleNamespace(
            add_request=self._add,
            abort_request=self.aborted.append,
            is_healthy=lambda: True,
            max_pool_tokens=None,
            _flush_stream_batch_fn=None,
        )

    def _fanout(self, prompt, sampling, stream_callbacks, **kwargs):
        self.prompt, self.kwargs = prompt, kwargs
        tokens = getattr(prompt, "token_ids", prompt)
        seqs = [_Seq(tokens, sampling, cb) for cb in stream_callbacks]
        io, external = self.io_processor, kwargs.get("parent_request_id")
        for seq in seqs:
            io.requests[seq.id] = seq
            if len(seqs) == 1 and external is not None:  # as preprocess_fanout
                io._external_to_internal[external] = seq.id
                io._internal_to_external[seq.id] = external
        return seqs

    def _add(self, seqs):
        if self.fail_add:
            raise RuntimeError("engine gone")
        if self.refuse is not None and any(map(self.refuse, seqs)):
            raise ValueError("Invalid data_parallel_rank")
        self.added.append(seqs)


class _Sink:
    def __init__(self, broken=False):
        self.pushes, self.failed, self.broken = [], [], broken

    def push(self, outputs):
        if self.broken:
            raise TypeError("cannot convert")
        self.pushes.append(outputs)

    def fail(self, keys, message):
        self.failed.append((keys, message))


def _bridge(engine=None, *, max_model_len=None, output_limit=None, channel=None):
    """A TokenBridge without a tokenizer: its admission and plumbing only."""
    bridge = TokenBridge.__new__(TokenBridge)
    bridge.engine = engine or _Engine()
    bridge.sink = _Sink()
    bridge._required_channel = channel
    bridge._max_model_len = max_model_len
    bridge._output_limit = output_limit
    bridge._lock = threading.Lock()
    bridge._engine_lock = threading.Lock()
    bridge._seq_ids = {}
    bridge._token_bytes = None
    bridge._local = threading.local()
    bridge._format = types.SimpleNamespace(hold_output=lambda *args: None)
    bridge.engine.core_mgr._flush_stream_batch_fn = bridge._flush
    return bridge


# ── admission ─────────────────────────────────────────────────────────────


def test_sampling_defaults_are_the_openai_servers():
    sp = _bridge()._sampling_params({})
    assert (sp.temperature, sp.top_k, sp.top_p) == (
        DEFAULT_TEMPERATURE,
        DEFAULT_TOP_K,
        DEFAULT_TOP_P,
    )
    assert sp.max_tokens == DEFAULT_MAX_TOKENS and sp.max_tokens_is_default
    assert sp.n == 1 and sp.required_channel is None and not sp.ignore_eos


def test_the_deployment_cap_shrinks_a_default_and_refuses_an_explicit_ask():
    bridge = _bridge(output_limit=100)
    assert bridge._sampling_params({}).max_tokens == 100
    assert bridge._sampling_params({"max_tokens": 50}).max_tokens == 50
    with pytest.raises(ValueError, match="max_tokens must be <= 100"):
        bridge._sampling_params({"max_tokens": 101})


def test_greedy_sampling_collapses_n_and_the_channel_follows_the_flag():
    bridge = _bridge(channel="CHANNEL")
    assert bridge._sampling_params({"n": 3, "temperature": 0}).n == 1
    assert bridge._sampling_params({"n": 3, "temperature": 0.7}).n == 3
    assert bridge._sampling_params({}).required_channel is None
    held = bridge._sampling_params({"tool_choice_required": True})
    assert held.required_channel == "CHANNEL"


def test_logprobs_are_refused_where_the_openai_server_refuses_them():
    bridge = _bridge()
    sp = bridge._sampling_params({"logprobs": True, "top_logprobs": 2})
    assert sp.logprobs and sp.top_logprobs == 2
    with pytest.raises(ValueError, match="top_logprobs must be"):
        bridge._sampling_params({"logprobs": True, "top_logprobs": 21})
    with pytest.raises(ValueError, match="P/D transfer"):
        pd = json.dumps({"do_remote_decode": True})
        bridge.submit(7, [1], {"logprobs": True, "kv_transfer_params": pd})
    # A chat's are written from each token's bytes: its tokenizer must have them.
    bridge._format = types.SimpleNamespace(tokenizer=object())
    with pytest.raises(ValueError, match="ByteLevel"):
        bridge.submit(8, [1], {"logprobs": True, "chat_logprobs": True})
    assert bridge.engine.added == []
    bridge.submit(9, [1], {"logprobs": True})  # /generate's need no bytes
    assert bridge.engine.added[0][0].callback


def test_context_fit_shrinks_a_default_and_refuses_an_overflow():
    bridge = _bridge(max_model_len=100)
    seq = types.SimpleNamespace(num_prompt_tokens=60, max_tokens=8192)
    bridge._fit_context(seq, bridge._sampling_params({}))
    assert seq.max_tokens == 40

    full = types.SimpleNamespace(num_prompt_tokens=100, max_tokens=8192)
    with pytest.raises(ValueError, match="no context space"):
        bridge._fit_context(full, bridge._sampling_params({}))

    asked = types.SimpleNamespace(num_prompt_tokens=60, max_tokens=50)
    with pytest.raises(ValueError, match="maximum context length"):
        bridge._fit_context(asked, bridge._sampling_params({"max_tokens": 50}))


def test_a_prompt_larger_than_the_kv_pool_is_refused():
    bridge = _bridge()
    bridge.engine.core_mgr.max_pool_tokens = 10
    seq = types.SimpleNamespace(num_prompt_tokens=11, max_tokens=1)
    with pytest.raises(ValueError):
        bridge._fit_context(seq, bridge._sampling_params({"max_tokens": 1}))


def test_messages_take_the_templates_switch_and_the_models_sampling():
    config = types.SimpleNamespace(
        generation_config=types.SimpleNamespace(temperature=0.6, top_p=None)
    )
    chat_format = types.SimpleNamespace(
        reasoning_toggle=("enable_thinking", False, True),
        takes_mid_system=False,
        model_starts_in_reasoning=True,
    )
    assert json.loads(token_bridge.messages_defaults(config, chat_format)) == {
        "reasoning_toggle": ["enable_thinking", False, True],
        "takes_mid_system": False,
        "starts_in_reasoning": True,
        "temperature": 0.6,
    }


@pytest.mark.parametrize("adds_bos", [True, False])
def test_fim_markers_open_with_the_bos_the_servers_ids_start_with(adds_bos):
    markers = ("<｜fim▁begin｜>", "<｜fim▁hole｜>", "<｜fim▁end｜>")
    vocab = {"<bos>": 0, **{m: i + 1 for i, m in enumerate(markers)}}

    class Tokenizer:
        bos_token = "<bos>"

        def get_vocab(self):
            return vocab

        def encode(self, text, add_special_tokens=True):
            ids = [0] if adds_bos and add_special_tokens else []
            return ids + ([vocab[text]] if text in vocab else [])

    begin, hole, end = token_bridge.fim_markers(Tokenizer())
    assert (begin, hole, end) == ("<bos>" + markers[0], *markers[1:])
    assert token_bridge.fim_markers(types.SimpleNamespace(get_vocab=dict)) is None


# ── submit, outputs, abort ────────────────────────────────────────────────


def _output(seq, tokens, finished=False, reason=None, cached=0, logprobs=None):
    return RequestOutput(
        request_id=seq.id,
        output_tokens=tokens,
        finished=finished,
        finish_reason=reason,
        num_cached_tokens=cached,
        logprobs=logprobs,
    )


def test_submit_hands_the_siblings_to_core_manager_with_the_routing_fields():
    bridge = _bridge()
    params = {"n": 2, "temperature": 0.5, "request_id": "r1", "data_parallel_rank": 1}
    assert bridge.submit(7, [1, 2, 3], params) == 2
    (seqs,) = bridge.engine.added
    assert bridge._seq_ids[7] == [s.id for s in seqs]
    assert bridge.engine.kwargs["parent_request_id"] == "r1"
    assert bridge.engine.kwargs["data_parallel_rank"] == 1


def test_rusts_packed_token_ids_reach_preprocess_as_a_sequences_array():
    """Rust passes the prompt as its native-endian 32-bit ints in one bytes
    (`py_bridge.rs`); preprocessing gets the `array("i")` a Sequence keeps."""
    bridge = _bridge()
    ids = [1, 151645, 2**31 - 1]
    assert bridge.submit(7, array.array("i", ids).tobytes(), {}) == 1
    prompt = bridge.engine.prompt
    assert isinstance(prompt, array.array) and prompt.typecode == "i"
    assert list(prompt) == ids


def test_rusts_prompt_hash_chain_reaches_preprocess_with_the_prompt():
    """Rust hashes the prompt's chain off the GIL (`prompt_block_hashes`);
    preprocessing gets it as a tokenizer-cached prompt's, to ship as is."""
    bridge = _bridge()
    bridge.prompt_hash_block_size = 16
    ids = array.array("i", range(40))
    hashes = bytes(range(16))
    (siblings,) = bridge.submit_batch([(7, ids.tobytes(), {}, hashes)])
    assert siblings == 1
    prompt = bridge.engine.prompt
    assert list(prompt.token_ids) == list(ids)
    assert prompt.block_hashes == PrefixBlockHashes(16, -1, 40, hashes)


def test_a_batch_reaches_core_manager_in_one_add_and_a_refusal_fails_alone():
    bridge = _bridge(max_model_len=4)
    results = bridge.submit_batch(
        [(7, [1, 2], {}, None), (8, [1, 2, 3, 4], {}, None), (9, [3], {}, None)]
    )
    assert results[0] == 1 and results[2] == 1
    assert isinstance(results[1], ValueError)
    (seqs,) = bridge.engine.added
    assert [bridge._seq_ids[7], bridge._seq_ids[9]] == [[s.id] for s in seqs]
    assert 8 not in bridge._seq_ids


def test_a_request_core_manager_refuses_in_a_batch_fails_alone():
    """A refusal refuses the whole `add_request` before anything is sent: the
    requests go again one by one."""
    bridge = _bridge(_Engine(refuse=lambda seq: seq.num_prompt_tokens == 3))
    results = bridge.submit_batch(
        [(7, [1, 2], {}, None), (8, [1, 2, 3], {}, None), (9, [4], {}, None)]
    )
    assert results[0] == 1 and results[2] == 1
    assert isinstance(results[1], ValueError)
    assert [[s.num_prompt_tokens for s in seqs] for seqs in bridge.engine.added] == [
        [2],
        [1],
    ]
    assert sorted(bridge._seq_ids) == [7, 9]
    assert len(bridge.engine.io_processor.requests) == 2


def test_a_batch_core_manager_cannot_take_fails_every_request():
    """A failure other than a refusal may come after some ranks were sent
    their requests: every request fails, and every one is aborted, so none
    that reached an engine keeps generating for a client told it failed."""
    bridge = _bridge(_Engine(fail_add=True))
    results = bridge.submit_batch([(7, [1, 2], {}, None), (8, [3], {}, None)])
    assert all(isinstance(r, RuntimeError) for r in results)
    assert bridge._seq_ids == {} and bridge.engine.io_processor.requests == {}
    assert len(bridge.engine.aborted) == 2


def test_a_refused_request_is_aborted_too_and_the_rest_are_not():
    bridge = _bridge(_Engine(refuse=lambda seq: seq.num_prompt_tokens == 3))
    bridge.submit_batch([(7, [1, 2], {}, None), (8, [1, 2, 3], {}, None)])
    (refused,) = bridge.engine.aborted
    assert refused not in [seq.id for seqs in bridge.engine.added for seq in seqs]
    assert sorted(bridge._seq_ids) == [7]


@pytest.mark.parametrize("affinity", ["1", "0"])
def test_session_ids_reach_preprocess_only_with_session_affinity(monkeypatch, affinity):
    """The router reads the session headers (`x-session-id`, ...); as on the
    OpenAI server, CoreManager gets them only with ATOM_DP_SESSION_AFFINITY."""
    monkeypatch.setenv("ATOM_DP_SESSION_AFFINITY", affinity)
    bridge = _bridge()
    bridge.submit(7, [1, 2], {"dp_session_id": "s1", "dp_parent_session_id": "p0"})
    expected = ("s1", "p0") if affinity == "1" else (None, None)
    kwargs = bridge.engine.kwargs
    assert (kwargs["dp_session_id"], kwargs["dp_parent_session_id"]) == expected


def test_a_steps_outputs_reach_rust_in_one_push_and_a_finish_cleans_up():
    bridge = _bridge()
    bridge.submit(7, [1, 2, 3], {"n": 2, "temperature": 0.5})
    a, b = bridge.engine.added[0]
    a.callback(_output(a, [11], logprobs=[(-0.5, 1)]))
    b.callback(_output(b, [21], finished=True, reason="eos", cached=3))
    assert bridge.sink.pushes == []  # buffered until the step's flush
    bridge.engine.core_mgr._flush_stream_batch_fn()
    assert bridge.sink.pushes == [
        [
            (7, 0, [11], False, None, 0, None, [(-0.5, 1)]),
            (7, 1, [21], True, "eos", 3, None, None),
        ]
    ]
    assert bridge._seq_ids[7] == [a.id]
    assert b.id not in bridge.engine.io_processor.requests

    a.callback(_output(a, [], finished=True, reason="max_tokens"))
    bridge._flush()
    assert 7 not in bridge._seq_ids
    assert bridge.engine.io_processor.requests == {}
    bridge._flush()  # nothing pending: no empty push
    assert len(bridge.sink.pushes) == 2


def test_a_finished_or_aborted_request_leaves_no_request_id_behind():
    """`preprocess_fanout` maps a single sequence to its request id; only the
    offline `postprocess` pops those maps, so the bridge does."""
    bridge = _bridge()
    io = bridge.engine.io_processor
    bridge.submit(7, [1, 2], {"request_id": "r7"})
    bridge.submit(8, [1, 2], {"request_id": "r8"})
    (done,), _ = bridge.engine.added
    done.callback(_output(done, [5], finished=True, reason="eos"))
    bridge.abort([8])
    assert io.requests == {}
    assert io._external_to_internal == {} and io._internal_to_external == {}


def test_abort_stops_every_sibling_once_and_forgets_the_key():
    bridge = _bridge()
    bridge.submit(7, [1, 2], {"n": 2, "temperature": 0.5})
    ids = [s.id for s in bridge.engine.added[0]]
    bridge.abort([7])
    assert bridge.engine.aborted == ids
    assert 7 not in bridge._seq_ids and bridge.engine.io_processor.requests == {}
    bridge.abort([7, 8])  # finished or unknown: nothing to stop
    assert bridge.engine.aborted == ids


def test_a_submit_core_manager_refuses_leaves_nothing_behind():
    bridge = _bridge(_Engine(fail_add=True))
    with pytest.raises(RuntimeError, match="engine gone"):
        bridge.submit(7, [1, 2], {})
    assert bridge._seq_ids == {} and bridge.engine.io_processor.requests == {}


def test_a_submit_admission_refuses_never_reaches_core_manager():
    bridge = _bridge(max_model_len=4)
    with pytest.raises(ValueError):
        bridge.submit(7, [1, 2, 3, 4], {})
    assert bridge.engine.added == [] and bridge._seq_ids == {}
    assert bridge.engine.io_processor.requests == {}


# ── P/D ───────────────────────────────────────────────────────────────────


def test_a_pd_leg_reaches_the_engine_and_a_prefill_hands_its_kv_back():
    bridge = _bridge()
    sent = {"do_remote_decode": True, "transfer_id": "x"}
    bridge.submit(7, [1, 2], {"kv_transfer_params": json.dumps(sent)})
    assert bridge.engine.kwargs["kv_transfer_params"] == sent
    (seq,) = bridge.engine.added[0]
    handoff = {"remote_host": "10.0.0.1", "dp_rank": 1}
    for finished in (False, True):
        out = _output(seq, [9], finished=finished, reason="max_tokens")
        out.kv_transfer_params_output = handoff
        seq.callback(out)
    bridge._flush()
    (step,) = bridge.sink.pushes
    assert [o[6] for o in step] == [None, json.dumps(handoff)]


def test_a_chunked_receive_this_decode_cannot_take_never_reaches_the_engine():
    """As `_validate_chunked_receive`: refused (400) before it is enqueued,
    so the router cancels the prefill waiting on it."""
    bridge = _bridge()
    bridge.engine.config = types.SimpleNamespace(
        tensor_parallel_size=2, pipeline_parallel_size=1
    )
    sent = {"chunked_transfer": True, "do_remote_prefill": True, "remote_tp_size": 4}
    with pytest.raises(ValueError, match="D TP a multiple of positive P TP"):
        bridge.submit(7, [1, 2], {"kv_transfer_params": json.dumps(sent)})
    assert bridge.engine.added == [] and bridge._seq_ids == {}


def test_a_pd_leg_with_siblings_is_refused_before_preprocessing():
    """Each sampled sibling would hold a transfer of its own while the
    response names one handoff; greedy sampling's n collapses to 1 first."""
    bridge = _bridge()
    leg = json.dumps({"do_remote_decode": True})
    with pytest.raises(ValueError, match="n > 1 on a P/D leg"):
        bridge.submit(
            7, [1, 2], {"kv_transfer_params": leg, "n": 2, "temperature": 0.5}
        )
    assert bridge.engine.io_processor.requests == {} and bridge.engine.added == []
    greedy = {"kv_transfer_params": leg, "n": 2, "temperature": 0}
    assert bridge.submit(8, [1, 2], greedy) == 1


def test_early_handoff_is_neither_offered_nor_served():
    """The OpenAI server's NDJSON prefill answer is not written here: a
    prefill's /kv_transfer_info does not offer it, and a leg asking for it
    is refused before it is enqueued (as gRPC's `EARLY_HANDOFF`)."""
    bridge = _bridge()
    bridge.engine.config = types.SimpleNamespace(
        kv_transfer_config={"kv_connector": "mooncake", "kv_role": "kv_producer"},
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        parallel_config=types.SimpleNamespace(data_parallel_size=1),
    )
    assert "early_handoff" not in json.loads(bridge.kv_transfer_info())
    sent = {"do_remote_decode": True, "early_handoff": True}
    with pytest.raises(ValueError, match="early_handoff"):
        bridge.submit(7, [1, 2], {"kv_transfer_params": json.dumps(sent)})
    assert bridge.engine.added == [] and bridge._seq_ids == {}


# ── the prompt ────────────────────────────────────────────────────────────


def test_the_prompt_reaches_preprocessing_as_the_ids_rust_rendered():
    """Rust renders every chat: Python takes its ids, and has nothing to
    render with."""
    bridge = _bridge()
    bridge.submit(7, [1, 2, 3], {})
    assert bridge.engine.prompt == [1, 2, 3]
    assert not hasattr(bridge, "render_chat")


def test_a_chat_body_or_a_json_schema_goes_to_the_output_hold():
    bridge = _bridge()
    held = []
    bridge._format = types.SimpleNamespace(
        hold_output=lambda engine, sp, chat, schema, ids, kv, off: held.append(
            (chat, schema, ids, off)
        )
    )
    bridge.submit(7, [1, 2], {"chat": '{"messages": []}'})
    bridge.submit(8, [3], {"json_schema": '{"type": "object"}'})
    bridge.submit(9, [4], {})
    bridge.submit(10, [5], {"chat": "{}", "thinking_switched_off": True})
    assert held == [
        ({"messages": []}, None, [1, 2], False),
        (None, '{"type": "object"}', [3], False),
        ({}, None, [5], True),
    ]


class _StructuredEngine(_Engine):
    """CoreManager's binding split, every sequence held to a schema."""

    def __init__(self):
        super().__init__()
        self.calls = []
        self.core_mgr.bind_structured = self._bind
        self.core_mgr.add_bound_request = self._add_bound

    def _fanout(self, prompt, sampling, stream_callbacks, **kwargs):
        seqs = super()._fanout(prompt, sampling, stream_callbacks, **kwargs)
        for seq in seqs:
            seq.json_schema = '{"type": "object"}'
        return seqs

    def _bind(self, seqs):
        self.calls.append(("bind", self.bridge._engine_lock.locked()))
        return list(seqs)

    def _add_bound(self, seqs, structured):
        self.calls.append(("add", self.bridge._engine_lock.locked(), len(structured)))
        self.added.append(seqs)


def test_a_structured_request_is_bound_outside_the_engine_lock():
    """Binding a grammar is a worker RPC: other submits and aborts, which
    take the engine lock, do not wait on it; the route and send do."""
    engine = _StructuredEngine()
    engine.bridge = bridge = _bridge(engine)
    bridge.submit(7, [1, 2], {})
    assert engine.calls == [("bind", False), ("add", True, 1)]
    # Nothing structured: one add_request, as before.
    plain = _bridge()
    plain.submit(8, [3], {})
    assert len(plain.engine.added) == 1


# ── a lost step ───────────────────────────────────────────────────────────


def test_a_step_rust_could_not_take_ends_its_requests_with_an_error():
    bridge = _bridge()
    bridge.sink = _Sink(broken=True)
    bridge.submit(7, [1, 2], {"n": 2, "temperature": 0.5})
    bridge.submit(8, [3], {})
    a, b = bridge.engine.added[0]
    (c,) = bridge.engine.added[1]
    a.callback(_output(a, [11], finished=True, reason="eos"))
    c.callback(_output(c, [31]))
    bridge._flush()
    ((keys, message),) = bridge.sink.failed
    assert keys == [7, 8] and "lost an engine step" in message
    # What is still running is stopped; the finished sibling already left.
    assert sorted(bridge.engine.aborted) == sorted([b.id, c.id])
    assert bridge._seq_ids == {}


# ── output held to a grammar, as the OpenAI server holds it ─────────────

_TOOLS = [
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


def _hold(monkeypatch, parser_cls=None, *, k3=True, grammar_on=True, available=True):
    """`ChatFormat.hold_output` on a prompt that opens its think channel, K3's
    or `<think>`; what it holds the output to, and what the workers were asked
    to prepare."""
    from atom.entrypoints.openai import kimi_k3_tokens
    from atom.entrypoints.openai.reasoning_dialects import DIALECTS, FALLBACK_DIALECT
    from atom.structured_output import validation

    monkeypatch.setenv("ATOM_TOOL_CALL_GRAMMAR", "1" if grammar_on else "0")
    monkeypatch.setattr(token_bridge.structured_output, "available", lambda: available)
    monkeypatch.setattr(
        validation, "validate_execution_options", lambda *args, **kwargs: None
    )
    chat_format = token_bridge.ChatFormat.__new__(token_bridge.ChatFormat)
    chat_format.tool_parser_cls = parser_cls
    chat_format.checks_tool_call_grammar = token_bridge.ChatFormat.holds_tool_calls(
        parser_cls
    )
    think = kimi_k3_tokens.THINK_START if k3 else FALLBACK_DIALECT.prompt_open_marker
    chat_format.tokenizer = types.SimpleNamespace(decode=lambda ids: "prompt" + think)
    chat_format.dialect = next(d for d in DIALECTS if d.prompt_open_marker == think)
    chat_format.model_starts_in_reasoning = False
    prepared = []
    engine = types.SimpleNamespace(
        prepare_structured_request=lambda sp, *rest: prepared.append(sp)
    )

    def hold(chat=None, json_schema=None):
        sampling = token_bridge.SamplingParams()
        if chat is not None:
            chat = {"messages": [{"role": "user", "content": "hi"}], **chat}
        chat_format.hold_output(engine, sampling, chat, json_schema, [1, 2], None)
        return sampling, prepared

    return hold


def test_a_k3_chat_with_tools_has_its_calls_held_to_their_schemas(monkeypatch):
    from atom.entrypoints.openai.tool_parser.kimi_k3_tool_parser import KimiK3Parser
    from atom.structured_output.validation import TOOL_CALL_GRAMMAR_SCHEMA

    hold = _hold(monkeypatch, KimiK3Parser)
    sampling, prepared = hold({"tools": _TOOLS})
    assert sampling.json_schema == TOOL_CALL_GRAMMAR_SCHEMA
    assert json.loads(sampling.structured_tool_format)["kind"] == "lark"
    assert prepared == [sampling]
    # tool_choice "none" or no tools: nothing to hold.
    for chat in ({"tools": _TOOLS, "tool_choice": "none"}, {}):
        assert hold(chat)[0].json_schema is None
    # The server's default, ATOM_TOOL_CALL_GRAMMAR off, holds nothing either.
    hold = _hold(monkeypatch, KimiK3Parser, grammar_on=False)
    assert hold({"tools": _TOOLS})[0].json_schema is None


def test_a_template_beginning_in_reasoning_does_not_where_the_render_switched_it_off():
    """As `reasoning_channel`: the template's implicit start counts unless
    the merged kwargs carried its off-switch."""
    from atom.entrypoints.openai.reasoning_dialects import FALLBACK_DIALECT

    chat_format = token_bridge.ChatFormat.__new__(token_bridge.ChatFormat)
    chat_format.tokenizer = types.SimpleNamespace(decode=lambda ids: "prompt")
    chat_format.dialect = FALLBACK_DIALECT
    chat_format.model_starts_in_reasoning = True
    assert chat_format.channel([1, 2]).starts_open
    assert not chat_format.channel([1, 2], thinking_switched_off=True).starts_open


def test_a_response_format_holds_the_answer_after_the_reasoning(monkeypatch):
    hold = _hold(monkeypatch, k3=False)
    sampling, prepared = hold({"response_format": {"type": "json_object"}})
    assert json.loads(sampling.json_schema) == {"type": "object"}
    # The prompt opened the think channel: the grammar waits for its end.
    assert sampling.structured_reasoning_end == "</think>"
    assert prepared == [sampling]
    # K3's framed channels are refused, as the OpenAI server refuses them.
    with pytest.raises(ValueError, match="framed reasoning"):
        _hold(monkeypatch)({"response_format": {"type": "json_object"}})
    # A /generate's schema, on a raw prompt, holds from the first token.
    sampling, _ = hold(json_schema='{"type": "array"}')
    assert json.loads(sampling.json_schema) == {"type": "array"}
    assert sampling.structured_reasoning_end == ""
    with pytest.raises(ValueError):
        hold(json_schema="not json")


def test_a_response_format_without_the_backend_is_refused(monkeypatch):
    hold = _hold(monkeypatch, available=False)
    with pytest.raises(ValueError, match="llguidance"):
        hold({"response_format": {"type": "json_object"}})
    # A text format asks for nothing.
    assert hold({"response_format": {"type": "text"}})[0].json_schema is None


# ── the engine's routes and series ─────────────────────────────────────────


def test_engine_routes_answer_as_the_openai_server():
    bridge = _bridge()
    bridge.engine.get_cache_statistics = lambda: {"hit": 0.5}

    def gone():
        raise RuntimeError("engine gone")

    bridge.engine.get_mtp_statistics = gone
    assert bridge.engine_route("/debug/cache_stats") == (200, '{"hit": 0.5}')
    assert bridge.engine_route("/debug/mtp_stats") == (
        500,
        '{"detail": "Failed to get MTP statistics: engine gone"}',
    )


def test_a_requests_series_are_its_first_token_and_its_streamed_intervals(
    monkeypatch,
):
    """Time to first token once a request, from its arrival at the router;
    inter-token latency only streamed, after the first output."""
    ttft, itl = [], []
    monkeypatch.setattr(
        token_bridge,
        "_request_metrics",
        types.SimpleNamespace(
            observe_time_to_first_token=lambda t, s: ttft.append((t, s))
        ),
    )
    monkeypatch.setattr(
        token_bridge,
        "_stream_metrics",
        types.SimpleNamespace(observe_inter_token_latency=lambda t, n: itl.append(n)),
    )
    bridge = _bridge()
    bridge.submit(7, [1, 2], {"stream": True, "seconds_since_arrival": 5.0})
    ((seq,),) = bridge.engine.added
    for tokens in ([], [11], [12, 13]):
        seq.callback(_output(seq, tokens))
    assert [s for _, s in ttft] == [True] and ttft[0][0] >= 5.0
    assert itl == [2]

    bridge.submit(8, [1, 2], {"n": 2, "temperature": 0.5})
    a, b = bridge.engine.added[1]
    a.callback(_output(a, [11]))
    b.callback(_output(b, [21], finished=True))
    assert [s for _, s in ttft] == [True, False] and itl == [2]


def test_metrics_render_the_openai_servers_series_with_a_fresh_snapshot():
    bridge = _bridge()
    errors = token_bridge._metrics_exporter.read()[1]

    def gone():
        raise RuntimeError("engine gone")

    bridge.engine.get_metrics_statistics = gone
    text = bridge.metrics().decode()
    assert "atom:time_to_first_token_seconds" in text
    assert token_bridge._metrics_exporter.read()[1] == errors + 1
    bridge.engine.get_metrics_statistics = lambda: {"enabled": True}
    assert "atom:metrics_snapshot_available 1.0" in bridge.metrics().decode()
