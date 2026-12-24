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
from atom.model_engine.request import SERVER_ABORT_REASON, RequestOutput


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
    bridge._local = threading.local()
    bridge._format = types.SimpleNamespace(
        refuse_unheld_tool_calls=lambda chat, token_ids: None
    )
    bridge.engine.core_mgr._flush_stream_batch_fn = bridge._flush
    return bridge


def _submit(bridge, key, token_ids, params):
    """One request through `submit_batch`, raising what refuses it."""
    (result,) = bridge.submit_batch([(key, token_ids, params, None)])
    if isinstance(result, Exception):
        raise result
    return result


# ── what Rust reads off the bridge ────────────────────────────────────────


def test_rust_reads_a_prompts_opener_among_every_dialects_markers():
    """The markers `prompt_starts_in_reasoning` reads are the ones Rust reads a
    prompt's opener among, rendered or sent as ids (a decode's); and the parser
    the launcher names the router reads the reply with is its dialect's."""
    from atom.entrypoints.atomesh import server
    from atom.entrypoints.openai.reasoning import prompt_starts_in_reasoning
    from atom.entrypoints.openai.reasoning_dialects import DIALECTS

    markers = _bridge().reasoning_open_markers
    assert markers == tuple(d.prompt_open_marker for d in DIALECTS)
    assert markers == ("<|open|>think<|sep|>", "<mm:think>", "<think>")
    for marker in markers:
        assert prompt_starts_in_reasoning(f"]~b]ai\n{marker}\n")
    assert {d.think_end_marker: server._mesh_reasoning_parser(d) for d in DIALECTS} == {
        "<|close|>think<|sep|>": "kimi_k3",
        # `reasoning::marker_parser_name`, the name a gRPC worker's closer gets.
        "</mm:think>": "atom_markers:</mm:think>",
        "</think>": "qwen3",
    }


@pytest.mark.parametrize("switch, block_size", [("1", 16), ("0", 0)])
def test_rust_hashes_prompts_only_with_the_frontend_hash_switch(
    monkeypatch, switch, block_size
):
    """`__init__` names Rust the block size it hashes each prompt's chain in
    (`prompt_hash_block_size`, which `BridgeDispatcher` reads at launch): the
    IO processor's with ATOM_FRONTEND_PREFIX_HASH, and 0, no chain, without
    it, where preprocessing hashes the prompt itself."""
    monkeypatch.setenv("ATOM_FRONTEND_PREFIX_HASH", switch)
    chat_format = types.SimpleNamespace(
        checks_tool_call_grammar=False, tool_parser_cls=None, encoder=None
    )
    monkeypatch.setattr(token_bridge, "ChatFormat", lambda *args: chat_format)
    monkeypatch.setattr(token_bridge, "deployment_metadata", lambda *args: {})
    engine = _Engine()
    engine.io_processor.prefix_hash_block_size = 16
    bridge = TokenBridge(engine, _Sink(), tokenizer=None, model="m")
    assert bridge.prompt_hash_block_size == block_size
    # The chain Rust then submits is keyed by that size.
    ids = array.array("i", range(40))
    hashes = bytes(range(16)) if block_size else None
    assert bridge.submit_batch([(7, ids.tobytes(), {}, hashes)]) == [1]
    if block_size:
        assert engine.prompt.block_hashes == PrefixBlockHashes(16, -1, 40, hashes)
    else:
        assert engine.prompt == ids


def test_the_router_reads_the_kv_event_sources_core_manager_reports():
    """`/kv_event_sources`, as the OpenAI server answers it: the router's
    `--kv-events` follows each DP rank at the source it names."""
    bridge = _bridge()
    sources = {"0": {"endpoint": "tcp://*:5557", "topic": "kv", "block_size": 16}}
    bridge.engine.core_mgr.kv_event_sources = sources
    assert json.loads(bridge.kv_event_sources()) == sources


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


def test_a_streamed_request_is_refused_only_with_the_siblings_sampling_leaves():
    """The streamed render writes one choice, so a streamed request left more
    than one sequence is refused; but on the `n` greedy sampling has
    collapsed, as the OpenAI server collapses it, not on the `n` sent. A
    decode leg depends on it: its prefill, sent unstreamed, has run the
    request with `n` collapsed, and waits for the decode to pull its KV."""
    bridge = _bridge()
    leg = json.dumps({"do_remote_prefill": True})
    greedy = {"stream": True, "n": 2, "temperature": 0}
    assert _submit(bridge, 7, [1, 2], greedy) == 1
    assert _submit(bridge, 8, [1, 2], greedy | {"kv_transfer_params": leg}) == 1
    sampled = {"stream": True, "n": 2, "temperature": 0.5}
    with pytest.raises(ValueError, match="streaming with n > 1"):
        _submit(bridge, 9, [1, 2], sampled)
    assert 9 not in bridge._seq_ids and len(bridge.engine.added) == 2
    assert _submit(bridge, 10, [1, 2], sampled | {"stream": False}) == 2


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


# ── submit, outputs, abort ────────────────────────────────────────────────


def _output(seq, tokens, finished=False, reason=None, cached=0):
    return RequestOutput(
        request_id=seq.id,
        output_tokens=tokens,
        finished=finished,
        finish_reason=reason,
        num_cached_tokens=cached,
    )


def test_submit_hands_the_siblings_to_core_manager_with_the_routing_fields():
    bridge = _bridge()
    params = {"n": 2, "temperature": 0.5, "request_id": "r1", "data_parallel_rank": 1}
    assert _submit(bridge, 7, [1, 2, 3], params) == 2
    (seqs,) = bridge.engine.added
    assert bridge._seq_ids[7] == [s.id for s in seqs]
    assert bridge.engine.kwargs["parent_request_id"] == "r1"
    assert bridge.engine.kwargs["data_parallel_rank"] == 1


def test_rusts_packed_token_ids_reach_preprocess_as_a_sequences_array():
    """Rust passes the prompt as its native-endian 32-bit ints in one bytes
    (`py_bridge.rs`); preprocessing gets the `array("i")` a Sequence keeps."""
    bridge = _bridge()
    ids = [1, 151645, 2**31 - 1]
    assert _submit(bridge, 7, array.array("i", ids).tobytes(), {}) == 1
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


def test_a_failure_of_the_servers_is_logged_and_a_refusal_is_not(monkeypatch):
    """A `ValueError` is the request's fault: its client's answer, and no
    line in the server's log. Anything else is the server's, and is logged
    with its traceback wherever it is raised: admitting a request, the
    batch's `add_request`, or a request's own after a refusal."""
    logged = []
    monkeypatch.setattr(
        token_bridge.logger, "exception", lambda *args: logged.append(args[0])
    )
    batch = [(7, [1, 2], {}, None), (8, [1, 2, 3], {}, None)]

    # Refused by admission (no context space), and by CoreManager.
    results = _bridge(max_model_len=3).submit_batch(batch)
    assert results[0] == 1 and isinstance(results[1], ValueError)
    refusing = _Engine(refuse=lambda seq: seq.num_prompt_tokens == 3)
    results = _bridge(refusing).submit_batch(batch)
    assert results[0] == 1 and isinstance(results[1], ValueError)
    assert logged == []

    # Preprocessing breaks on one request.
    engine = _Engine()
    fanout = engine.io_processor.preprocess_fanout

    def breaking(prompt, *args, **kwargs):
        if len(getattr(prompt, "token_ids", prompt)) == 3:
            raise RuntimeError("preprocessing broke")
        return fanout(prompt, *args, **kwargs)

    engine.io_processor.preprocess_fanout = breaking
    results = _bridge(engine).submit_batch(batch)
    assert results[0] == 1 and isinstance(results[1], RuntimeError)
    assert len(logged) == 1 and "was not admitted" in logged.pop()

    # CoreManager fails the batch.
    results = _bridge(_Engine(fail_add=True)).submit_batch(batch)
    assert all(isinstance(r, RuntimeError) for r in results)
    assert len(logged) == 1 and "add_request failed; its" in logged.pop()

    # CoreManager refuses the batch, then fails one of its requests alone.
    engine = _Engine(refuse=lambda seq: seq.num_prompt_tokens == 3)
    add = engine.core_mgr.add_request

    def failing(seqs):
        if [seq.num_prompt_tokens for seq in seqs] == [2]:
            raise RuntimeError("engine gone")
        add(seqs)

    engine.core_mgr.add_request = failing
    results = _bridge(engine).submit_batch(batch)
    assert isinstance(results[0], RuntimeError)
    assert isinstance(results[1], ValueError)
    assert len(logged) == 1 and "add_request failed for" in logged.pop()


@pytest.mark.parametrize("affinity", ["1", "0"])
def test_session_ids_reach_preprocess_only_with_session_affinity(monkeypatch, affinity):
    """The router reads the session headers (`x-session-id`, ...); as on the
    OpenAI server, CoreManager gets them only with ATOM_DP_SESSION_AFFINITY."""
    monkeypatch.setenv("ATOM_DP_SESSION_AFFINITY", affinity)
    bridge = _bridge()
    _submit(bridge, 7, [1, 2], {"dp_session_id": "s1", "dp_parent_session_id": "p0"})
    expected = ("s1", "p0") if affinity == "1" else (None, None)
    kwargs = bridge.engine.kwargs
    assert (kwargs["dp_session_id"], kwargs["dp_parent_session_id"]) == expected


def test_a_steps_outputs_reach_rust_in_one_push_and_a_finish_cleans_up():
    bridge = _bridge()
    _submit(bridge, 7, [1, 2, 3], {"n": 2, "temperature": 0.5})
    a, b = bridge.engine.added[0]
    a.callback(_output(a, [11]))
    b.callback(_output(b, [21], finished=True, reason="eos", cached=3))
    assert bridge.sink.pushes == []  # buffered until the step's flush
    bridge.engine.core_mgr._flush_stream_batch_fn()
    assert bridge.sink.pushes == [
        [(7, 0, [11], False, None, 0, None), (7, 1, [21], True, "eos", 3, None)]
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
    _submit(bridge, 7, [1, 2], {"request_id": "r7"})
    _submit(bridge, 8, [1, 2], {"request_id": "r8"})
    (done,), _ = bridge.engine.added
    done.callback(_output(done, [5], finished=True, reason="eos"))
    bridge.abort([8])
    assert io.requests == {}
    assert io._external_to_internal == {} and io._internal_to_external == {}


def test_abort_stops_every_sibling_once_and_forgets_the_key():
    bridge = _bridge()
    _submit(bridge, 7, [1, 2], {"n": 2, "temperature": 0.5})
    ids = [s.id for s in bridge.engine.added[0]]
    bridge.abort([7])
    assert bridge.engine.aborted == ids
    assert 7 not in bridge._seq_ids and bridge.engine.io_processor.requests == {}
    bridge.abort([7, 8])  # finished or unknown: nothing to stop
    assert bridge.engine.aborted == ids


def test_a_submit_core_manager_refuses_leaves_nothing_behind():
    bridge = _bridge(_Engine(fail_add=True))
    with pytest.raises(RuntimeError, match="engine gone"):
        _submit(bridge, 7, [1, 2], {})
    assert bridge._seq_ids == {} and bridge.engine.io_processor.requests == {}


def test_a_submit_admission_refuses_never_reaches_core_manager():
    bridge = _bridge(max_model_len=4)
    with pytest.raises(ValueError):
        _submit(bridge, 7, [1, 2, 3, 4], {})
    assert bridge.engine.added == [] and bridge._seq_ids == {}
    assert bridge.engine.io_processor.requests == {}


# ── P/D ───────────────────────────────────────────────────────────────────


def test_a_pd_leg_reaches_the_engine_and_a_prefill_hands_its_kv_back():
    bridge = _bridge()
    sent = {"do_remote_decode": True, "transfer_id": "x"}
    _submit(bridge, 7, [1, 2], {"kv_transfer_params": json.dumps(sent)})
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
        _submit(bridge, 7, [1, 2], {"kv_transfer_params": json.dumps(sent)})
    assert bridge.engine.added == [] and bridge._seq_ids == {}


def test_a_pd_leg_with_siblings_is_refused_before_preprocessing():
    """Each sampled sibling would hold a transfer of its own while the
    response names one handoff; greedy sampling's n collapses to 1 first."""
    bridge = _bridge()
    leg = json.dumps({"do_remote_decode": True})
    sampled = {"kv_transfer_params": leg, "n": 2, "temperature": 0.5}
    with pytest.raises(ValueError, match="n > 1 on a P/D leg"):
        _submit(bridge, 7, [1, 2], sampled)
    assert bridge.engine.io_processor.requests == {} and bridge.engine.added == []
    greedy = {"kv_transfer_params": leg, "n": 2, "temperature": 0}
    assert _submit(bridge, 8, [1, 2], greedy) == 1


@pytest.mark.parametrize(
    "key, value",
    [
        ("cache_seed", 2**64),
        ("cache_seed", -1),
        ("cache_seed", "7"),
        ("mrope_position_delta", 9),
        ("mrope_position_delta", -9),
        ("mrope_position_delta", 1.0),
    ],
)
def test_an_image_handoff_key_out_of_range_never_reaches_the_engine(key, value):
    """As `_validate_kv_transfer_params` (`check_media_handoff`): a
    `cache_seed` outside the 64-bit hash chain's, or an
    `mrope_position_delta` past the context, is refused (400) before the
    leg is enqueued; one in range goes to the engine with the rest."""
    bridge = _bridge(max_model_len=8)
    sent = {"do_remote_prefill": True, key: value}
    with pytest.raises(ValueError, match=rf"kv_transfer_params\['{key}'\]"):
        _submit(bridge, 7, [1, 2], {"kv_transfer_params": json.dumps(sent)})
    assert bridge.engine.added == [] and bridge._seq_ids == {}
    assert bridge.engine.io_processor.requests == {}
    in_range = {"do_remote_prefill": True, "cache_seed": 2**64 - 1}
    in_range["mrope_position_delta"] = -8
    assert _submit(bridge, 8, [1, 2], {"kv_transfer_params": json.dumps(in_range)}) == 1
    assert bridge.engine.kwargs["kv_transfer_params"] == in_range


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
        _submit(bridge, 7, [1, 2], {"kv_transfer_params": json.dumps(sent)})
    assert bridge.engine.added == [] and bridge._seq_ids == {}


# ── the prompt ────────────────────────────────────────────────────────────


def test_the_prompt_reaches_preprocessing_as_the_ids_rust_rendered():
    """Rust renders every chat: Python takes its ids, and has nothing to
    render with."""
    bridge = _bridge()
    _submit(bridge, 7, [1, 2, 3], {})
    assert bridge.engine.prompt == [1, 2, 3]
    assert not hasattr(bridge, "render_chat")


def test_a_chat_body_is_checked_against_the_tool_call_grammar():
    bridge = _bridge()
    checked = []
    bridge._format = types.SimpleNamespace(
        refuse_unheld_tool_calls=lambda chat, ids: checked.append((chat, ids))
    )
    _submit(bridge, 7, [1, 2], {"chat": '{"messages": []}'})
    _submit(bridge, 8, [3], {})
    assert checked == [({"messages": []}, [1, 2])]


# ── a lost step ───────────────────────────────────────────────────────────


def test_a_step_rust_could_not_take_ends_its_requests_with_an_error():
    bridge = _bridge()
    bridge.sink = _Sink(broken=True)
    _submit(bridge, 7, [1, 2], {"n": 2, "temperature": 0.5})
    _submit(bridge, 8, [3], {})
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


def test_a_request_the_server_ended_fails_instead_of_finishing():
    # A weight cache daemon's `stop` or `load`: no reply cut short as whole.
    bridge = _bridge()
    _submit(bridge, 7, [1, 2], {"n": 3, "temperature": 0.5})
    a, b, c = bridge.engine.added[0]
    # One sibling finished before, so the key's list no longer starts with the
    # first one: it is the sequence the engine ended that needs no abort.
    a.callback(_output(a, [11], finished=True, reason="eos"))
    b.callback(_output(b, [], finished=True, reason=SERVER_ABORT_REASON + "why"))
    bridge._flush()
    # Only what finished before is passed on, nothing of the ended one.
    passed = [[(7, 0, [11], True, "eos", 0, None)]]
    assert bridge.sink.failed == [([7], "why")] and bridge.sink.pushes == passed
    # Its sibling may not have reached the engine by then: stopped as well.
    assert bridge.engine.aborted == [c.id]
    assert bridge._seq_ids == {} and bridge.engine.io_processor.requests == {}
    # A stop ends the sibling too: Rust is told of the key once.
    c.callback(_output(c, [], finished=True, reason=SERVER_ABORT_REASON + "why"))
    bridge._flush()
    assert bridge.sink.failed == [([7], "why")] and bridge.sink.pushes == passed
    assert bridge.engine.aborted == [c.id]


# ── tool calls the OpenAI server holds to a grammar ───────────────────────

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


def _refusal(monkeypatch, parser_cls, grammar_on):
    """`ChatFormat`'s check, for a K3 prompt that opens its think channel."""
    from atom.entrypoints.openai import kimi_k3_tokens

    monkeypatch.setenv("ATOM_TOOL_CALL_GRAMMAR", "1" if grammar_on else "0")
    monkeypatch.setattr(token_bridge.structured_output, "available", lambda: True)
    chat_format = token_bridge.ChatFormat.__new__(token_bridge.ChatFormat)
    chat_format.tool_parser_cls = parser_cls
    chat_format.checks_tool_call_grammar = token_bridge.ChatFormat.holds_tool_calls(
        parser_cls
    )
    think = kimi_k3_tokens.THINK_START
    chat_format.tokenizer = types.SimpleNamespace(decode=lambda ids: "prompt" + think)
    chat_format.dialect = types.SimpleNamespace(prompt_open_marker=think)
    chat_format.model_starts_in_reasoning = False

    def refuse(tools, tool_choice=None):
        chat = {"messages": [{"role": "user", "content": "hi"}], "tools": tools}
        if tool_choice is not None:
            chat["tool_choice"] = tool_choice
        chat_format.refuse_unheld_tool_calls(chat, [1, 2])

    return refuse


def test_a_k3_chat_with_tools_the_server_would_hold_is_refused(monkeypatch):
    from atom.entrypoints.openai.tool_parser.kimi_k3_tool_parser import KimiK3Parser

    refuse = _refusal(monkeypatch, KimiK3Parser, grammar_on=True)
    with pytest.raises(ValueError, match="ATOM_TOOL_CALL_GRAMMAR"):
        refuse(_TOOLS)
    # tool_choice "none" or no tools: nothing to hold, nothing refused.
    refuse(_TOOLS, "none")
    refuse([])


def test_the_bridge_is_unhealthy_once_the_weights_are_lost(monkeypatch):
    # As /health: its daemon went while the launch was stopped.
    bridge = _bridge()
    assert bridge.is_healthy()
    monkeypatch.setattr(token_bridge.weight_session, "lost", lambda: "gone")
    assert not bridge.is_healthy()


@pytest.mark.parametrize("parser", ["k3_grammar_off", "dsml"])
def test_tool_calls_the_server_leaves_unconstrained_are_served(monkeypatch, parser):
    from atom.entrypoints.openai.tool_parser.deepseekv4_tool_parser import DsmlParser
    from atom.entrypoints.openai.tool_parser.kimi_k3_tool_parser import KimiK3Parser

    if parser == "dsml":  # a format that declares no grammar
        _refusal(monkeypatch, DsmlParser, grammar_on=True)(_TOOLS)
    else:  # the server's default: ATOM_TOOL_CALL_GRAMMAR off
        _refusal(monkeypatch, KimiK3Parser, grammar_on=False)(_TOOLS)
