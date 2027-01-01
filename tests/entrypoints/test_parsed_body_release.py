# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""An in-flight request holds no token-sized list in the API server.

Starlette caches a route's parsed JSON body as ``Request._json``, and a
stream keeps its Request until the stream ends. A decode leg's body carries
the whole prompt as a JSON ``prompt_token_ids`` list (twice when the router
echoes the prefill's ids in ``kv_transfer_params``): one boxed int per
context token that every gen-2 pass walked. The whole ASGI app is driven here,
with a real ``InputOutputProcessor`` and ``CoreManager`` routing; only the
engine socket send is a stub.
"""

import array
import asyncio
import gc
import json
import threading
from threading import Lock
from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter
from conftest import MockConfig
from wait_helpers import until

from atom.entrypoints.openai import api_server
from atom.entrypoints.openai.protocol import (
    BetaCompletionRequest,
    ChatCompletionRequest,
    CompletionRequest,
)
from atom.entrypoints.openai.streaming_dispatch import StreamBatchDispatcher
from atom.model_engine.dp_routing.backlog import BacklogLedger
from atom.model_engine.engine_core_mgr import CoreManager
from atom.model_engine.request import RequestOutput

with stubbed_aiter():
    from atom.model_engine.llm_engine import InputOutputProcessor

NUM_PROMPT_TOKENS = 60_000
BLOCK = 128
RANKS = 4
IN_FLIGHT = 3


class _Socket:
    def __init__(self):
        self.frames = 0

    def send_multipart(self, parts, copy=False):
        self.frames += 1  # the engine core process is not part of this test


def _core_mgr() -> CoreManager:
    """A CoreManager's routing state, as `test_dp_load_balance` builds it."""
    mgr = CoreManager.__new__(CoreManager)
    mgr.label = "mgr"
    mgr.local_engine_count = RANKS
    mgr.pp_size = 1
    mgr._dp_lb_strategy = "least_tokens"
    mgr._dp_lb_req_equiv = 512
    mgr._dp_session_affinity_enabled = True
    mgr._dp_session_owners = {}
    mgr._dp_session_prompt_tokens = {}
    mgr._dp_route_counters = dict.fromkeys(
        (
            "affinity_new_total",
            "affinity_owner_hit_total",
            "affinity_spill_total",
            "affinity_parent_ignored_total",
            "explicit_total",
            "load_balanced_total",
        ),
        0,
    )
    mgr._rank_routed_total = [0] * RANKS
    mgr._rank_rotation_cursor = 0
    mgr._rank_reqs = [0] * RANKS
    mgr._rank_tokens = [0] * RANKS
    mgr._seq_load = {}
    mgr._seq_id_to_callback = {}
    mgr._callbacks_lock, mgr._engine_failed = Lock(), threading.Event()
    mgr._prefix_router = None
    mgr._lb_lock = Lock()
    mgr._backlog = BacklogLedger(RANKS)
    mgr.engine_core_identities = [b"e%d" % r for r in range(RANKS)]
    mgr.input_sockets = [_Socket() for _ in range(RANKS)]
    mgr.control_identities = mgr.engine_core_identities
    mgr.control_sockets = [_Socket() for _ in range(RANKS)]
    mgr._control_send_lock = Lock()
    mgr.structured_request_prepare = None
    return mgr


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("ATOM_DP_SESSION_AFFINITY", "1")
    for name, value in {
        "model_name": "m",
        "_request_logger": None,
        "default_chat_template_kwargs": {},
        "reasoning_toggle": None,
        "custom_message_encoder": None,
        "tool_call_parser_cls": None,
        "_seq_id_to_request_id": {},
        "_stream_loops": {},
        "_request_start_times": {},
    }.items():
        monkeypatch.setattr(api_server, name, value)
    tokenizer = SimpleNamespace(
        encode=lambda text, **_kw: [1, 2],
        decode=lambda _ids, **_kw: "tail",
        eos_token_id=2,
        apply_chat_template=lambda _messages, **_kw: "x",
    )
    monkeypatch.setattr(api_server, "tokenizer", tokenizer)
    config = MockConfig(
        kv_cache_block_size=BLOCK, enable_prefix_caching=True, max_model_len=1 << 20
    )
    config.enable_rapidserve = False
    config.end_token_ids = [2]
    config.enable_dp_attention = True
    config.generation_config = None
    engine = SimpleNamespace(
        io_processor=InputOutputProcessor(config, tokenizer, BLOCK),
        core_mgr=_core_mgr(),
        config=config,
    )
    monkeypatch.setattr(api_server, "engine", engine)
    monkeypatch.setattr(
        api_server, "_stream_batch_dispatcher", StreamBatchDispatcher(tokenizer)
    )
    return engine


def _decode_leg_body(path, ids, i, field="prompt_token_ids", stream=True):
    """A decode leg as the PD router sends it: the prefill's kv_transfer_params,
    with its echoed prompt ids."""
    num_blocks = -(-len(ids) // BLOCK)
    kv = {
        "do_remote_prefill": True,
        "do_remote_decode": False,
        "remote_block_ids": list(range(num_blocks)),
        "remote_swa_block_ids": [],
        "remote_engine_id": "p0",
        "remote_host": "10.0.0.1",
        "remote_handshake_port": 6301,
        "remote_port": 6302,
        "remote_tp_size": 4,
        "remote_dp_rank": 1,
        "remote_dp_size": RANKS,
        "transfer_id": 100 + i,
        "first_token_id": 7,
        "remote_slot_index": -1,
        "prompt_token_ids": ids,
    }
    body = {
        "model": "m",
        "stream": stream,
        "max_tokens": 64,
        "kv_transfer_params": kv,
    }
    if path.endswith("chat/completions"):
        body["messages"] = [{"role": "user", "content": "x"}]
    else:
        body["prompt"] = "x"
    body[field] = ids
    return json.dumps(body).encode()


def _text_body(path, ids, stream):
    """A request whose prompt the server tokenizes itself, whatever ids it echoes."""
    if path == "/v1/responses":
        body = {"input": "x", "max_output_tokens": 64}
    else:
        body = {"messages": [{"role": "user", "content": "x"}], "max_tokens": 64}
    body["kv_transfer_params"] = {"prompt_token_ids": ids}
    return json.dumps({"model": "m", "stream": stream, **body}).encode()


async def _open_stream(path, body, sent, i):
    chunks = [{"type": "http.request", "body": body, "more_body": False}]

    async def receive():
        if chunks:
            return chunks.pop()
        await asyncio.Event().wait()  # the client stays connected

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "headers": [
            (b"content-type", b"application/json"),
            (b"x-correlation-id", b"session-%d" % i),
        ],
        "query_string": b"",
        "client": ("127.0.0.1", 1),
        "server": ("d", 80),
    }
    await api_server.app(scope, receive, send)


@pytest.mark.parametrize(
    "path, field",
    [
        ("/v1/chat/completions", "prompt_token_ids"),
        ("/beta/chat/completions", "prompt_token_ids"),
        ("/v1/completions", "prompt_token_ids"),
        ("/v1/completions", "prompt"),
        ("/beta/completions", "prompt_token_ids"),
        ("/beta/completions", "prompt"),
        ("/v1/messages", None),
        ("/v1/responses", None),
    ],
)
@pytest.mark.parametrize("stream", [True, False])
def test_an_in_flight_request_holds_no_token_sized_list(
    server, monkeypatch, path, field, stream
):
    mgr = server.core_mgr
    prompts = []
    preprocess = server.io_processor.preprocess

    def spy(prompt, *args, **kwargs):
        prompts.append(type(getattr(prompt, "token_ids", prompt)))
        return preprocess(prompt, *args, **kwargs)

    monkeypatch.setattr(server.io_processor, "preprocess", spy)

    monkeypatch.setattr(
        api_server.tokenizer,
        "encode",
        lambda text, **_kw: list(range(3, NUM_PROMPT_TOKENS + 3)),
    )

    def token_sized_lists():
        return [
            obj
            for obj in gc.get_objects()
            if type(obj) is list and len(obj) >= NUM_PROMPT_TOKENS
        ]

    # Whatever other tests of this process keep alive, held here so that no list
    # of a request can take its id.
    kept = token_sized_lists()
    others = {id(obj) for obj in kept}

    async def run():
        ids = list(range(3, NUM_PROMPT_TOKENS + 3))
        bodies = [
            (
                _text_body(path, ids, stream)
                if field is None
                else _decode_leg_body(path, ids, i, field, stream)
            )
            for i in range(IN_FLIGHT)
        ]
        del ids
        sent = [[] for _ in range(IN_FLIGHT)]
        streams = [
            asyncio.create_task(_open_stream(path, bodies[i], sent[i], i))
            for i in range(IN_FLIGHT)
        ]
        del bodies
        for _ in range(500):
            if len(mgr._seq_id_to_callback) == IN_FLIGHT:
                break
            await asyncio.sleep(0.01)
        assert len(mgr._seq_id_to_callback) == IN_FLIGHT, sent
        assert sum(sock.frames for sock in mgr.input_sockets) == IN_FLIGHT
        for _ in range(3):  # a few decode steps reach every stream
            for seq_id, callback in list(mgr._seq_id_to_callback.items()):
                callback(RequestOutput(seq_id, [5, 6], False))
            api_server.flush_stream_batch()
            await asyncio.sleep(0.01)
        # A reply that does not stream sends nothing until it is whole.
        assert [bool(s) for s in sent] == [stream] * IN_FLIGHT
        assert all(s[0]["type"] == "http.response.start" for s in sent if s)

        gc.collect()
        # Each request is in flight: its Sequence, callback, stream and
        # Request are all alive. None of them may hold a list per token.
        token_sized = [len(obj) for obj in token_sized_lists() if id(obj) not in others]
        for task in streams:
            task.cancel()
        await asyncio.gather(*streams, return_exceptions=True)
        return token_sized

    assert asyncio.run(run()) == []
    assert prompts == [array.array] * IN_FLIGHT


@pytest.mark.parametrize("stream", [True, False])
def test_an_engine_death_ends_what_is_in_flight_and_refuses_the_rest(server, stream):
    mgr, sent = server.core_mgr, [[], [], []]
    mgr._closed = mgr.keep_finished_outputs = mgr._stop_all_on_rank_death = False
    mgr._flush_stream_batch_fn = api_server.flush_stream_batch
    mgr._shutdown_engine_core_rank = lambda rank: None
    body = json.dumps({"model": "m", "prompt": "x", "stream": stream}).encode()
    sockets = mgr.input_sockets + mgr.control_sockets

    async def run():
        posts = [_open_stream("/v1/completions", body, sent[i], i) for i in range(3)]
        ended = asyncio.gather(*posts[:2])
        await until(lambda: len(mgr._seq_id_to_callback) == 2, "two requests")
        await asyncio.to_thread(mgr._on_engine_rank_dead, 1)
        frames = sum(sock.frames for sock in sockets)
        await asyncio.wait_for(asyncio.gather(ended, posts[2]), 10)
        assert sum(sock.frames for sock in sockets) == frames  # nor an abort

    asyncio.run(run())
    assert [s[0]["status"] for s in sent] == [200 if stream else 503] * 2 + [503]
    assert all("engine process stopped" in str(messages) for messages in sent)


ROUTES = [
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}]}),
    ("/beta/chat/completions", {"messages": [{"role": "user", "content": "x"}]}),
    ("/v1/completions", {"prompt": "x"}),
    ("/beta/completions", {"prompt": "x"}),
]
MESSAGES_ROUTE = (
    "/v1/messages",
    {"messages": [{"role": "user", "content": "x"}], "max_tokens": 8},
)
RESPONSES_ROUTE = ("/v1/responses", {"input": "x"})


@pytest.mark.parametrize("path, body", [*ROUTES, MESSAGES_ROUTE])
def test_every_route_with_a_model_releases_the_parsed_body(
    server, monkeypatch, path, body
):
    released = []
    release = api_server._release_parsed_body

    def spy(raw_request):
        parsed = raw_request.__dict__["_json"]  # the route's body was parsed
        assert parsed
        release(raw_request)
        # FastAPI holds the dict too, so it must be emptied, not only dropped.
        released.append("_json" not in raw_request.__dict__ and not parsed)
        raise RuntimeError("released")

    monkeypatch.setattr(api_server, "_release_parsed_body", spy)
    with pytest.raises(RuntimeError, match="released"):
        asyncio.run(
            _open_stream(path, json.dumps({"model": "m", **body}).encode(), [], 0)
        )
    assert released == [True]


PACKED = array.array("i", [5, 6, 7])


@pytest.mark.parametrize(
    "path, body, expected",
    [
        *((*route, PACKED) for route in ROUTES),
        (api_server.PD_LATE_KV_PATH, None, PACKED),
        (*MESSAGES_ROUTE, "dropped"),
        (*RESPONSES_ROUTE, "dropped"),
    ],
)
def test_ids_echoed_in_kv_transfer_params_are_packed_or_dropped_if_not_read(
    server, monkeypatch, path, body, expected
):
    monkeypatch.setenv("ATOM_PD_LATE_KV", "1")
    held = []

    def spy(params, _max_model_len):
        held.append(params.get("prompt_token_ids", "dropped"))
        raise RuntimeError("checked")

    monkeypatch.setattr(api_server, "check_media_handoff", spy)
    echoed = {"do_remote_prefill": True, "prompt_token_ids": [5, 6, 7]}
    kv = {"kv_transfer_params": echoed}
    if body is None:  # the handoff is a second line
        head = {"model": "m", "messages": [{"role": "user", "content": "x"}]}
        data = b"".join(json.dumps(part).encode() + b"\n" for part in (head, kv))
    else:
        data = json.dumps({"model": "m", **body, **kv}).encode()
    with pytest.raises(RuntimeError, match="checked"):
        asyncio.run(_open_stream(path, data, [], 0))
    assert held == [expected]


@pytest.mark.parametrize("path, body", ROUTES)
@pytest.mark.parametrize("ids", [["a"], [1, -2], [1.5], 7, [], [1, 2**31]])
def test_malformed_ids_echoed_in_kv_transfer_params_are_a_400(server, path, body, ids):
    sent = []
    data = {"model": "m", **body, "kv_transfer_params": {"prompt_token_ids": ids}}
    asyncio.run(_open_stream(path, json.dumps(data).encode(), sent, 0))
    assert sent[0]["status"] == 400


@pytest.mark.parametrize(
    "request_type, prompt",
    [
        (CompletionRequest, {"prompt": [5, 6]}),
        (ChatCompletionRequest, {"messages": [{"role": "user", "content": "x"}]}),
    ],
)
@pytest.mark.parametrize("echoed", [{"prompt_token_ids": [5, 6]}, {}])
def test_the_request_log_records_packed_ids_as_lists(
    monkeypatch, request_type, prompt, echoed
):
    lines = []
    monkeypatch.setattr(
        api_server, "_request_logger", SimpleNamespace(info=lines.append)
    )
    monkeypatch.setattr(api_server, "_get_engine_max_model_len", lambda: None)
    kv = {"do_remote_prefill": True, **echoed}
    request = request_type(**prompt, prompt_token_ids=[5, 6], kv_transfer_params=kv)
    api_server._validate_kv_transfer_params(request.kv_transfer_params)
    held = request.kv_transfer_params.get("prompt_token_ids")
    assert isinstance(held, array.array) == bool(echoed)
    api_server._log_request_model("request", "r", request)
    data = json.loads(lines[0])["data"]
    assert data["prompt_token_ids"] == [5, 6]
    assert {name: data[name] for name in prompt} == prompt
    assert data["kv_transfer_params"] == kv


@pytest.fixture
def token_prompt(monkeypatch):
    """A packed prompt that records the thread each unpacking runs on."""
    threads = []

    class Prompt(array.array):
        def __iter__(self):
            threads.append(threading.current_thread())
            return super().__iter__()

    def decode(ids):
        assert type(ids) is list
        return f"text of {ids}"

    monkeypatch.setattr(api_server, "tokenizer", SimpleNamespace(decode=decode))
    monkeypatch.setattr(api_server, "_get_engine_max_model_len", lambda: 8)
    return Prompt("i", [5, 6]), threads


def test_echo_unpacks_a_token_prompt_off_the_event_loop(token_prompt):
    prompt, threads = token_prompt
    request = BetaCompletionRequest(prompt=[5, 6], echo=True)
    request.prompt = prompt
    assert asyncio.run(api_server._echo_text(request)) == "text of [5, 6]"
    assert threads and threading.main_thread() not in threads


@pytest.mark.parametrize("return_ids", [False, True])
def test_a_zero_token_reply_unpacks_only_ids_it_returns_off_the_loop(
    token_prompt, return_ids
):
    prompt, threads = token_prompt
    request = BetaCompletionRequest(
        prompt=[5, 6], max_tokens=0, return_token_ids=return_ids
    )
    output = asyncio.run(api_server._zero_token_output(request, prompt))
    assert output["num_tokens_input"] == 2
    assert output.get("prompt_token_ids") == ([5, 6] if return_ids else None)
    assert len(threads) == return_ids and threading.main_thread() not in threads
