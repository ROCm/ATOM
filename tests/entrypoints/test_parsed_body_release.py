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

import asyncio
import gc
import json
from threading import Lock
from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter
from conftest import MockConfig

from atom.entrypoints.openai import api_server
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
    )
    monkeypatch.setattr(api_server, "tokenizer", tokenizer)
    config = MockConfig(
        kv_cache_block_size=BLOCK, enable_prefix_caching=True, max_model_len=1 << 20
    )
    config.enable_rapidserve = False
    config.end_token_ids = [2]
    config.enable_dp_attention = True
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


def _decode_leg_body(path, ids, i):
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
        "stream": True,
        "max_tokens": 64,
        "prompt_token_ids": ids,
        "kv_transfer_params": kv,
    }
    if path.endswith("chat/completions"):
        body["messages"] = [{"role": "user", "content": "x"}]
    else:
        body["prompt"] = "x"
    return json.dumps(body).encode()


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


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/completions"])
def test_in_flight_decode_leg_holds_no_token_sized_list(server, path):
    mgr = server.core_mgr

    async def run():
        ids = list(range(3, NUM_PROMPT_TOKENS + 3))
        bodies = [_decode_leg_body(path, ids, i) for i in range(IN_FLIGHT)]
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
        assert all(m["type"] == "http.response.start" for m in (s[0] for s in sent))

        gc.collect()
        # Each request is in flight: its Sequence, callback, stream and
        # Request are all alive. None of them may hold a list per token.
        token_sized = [
            len(obj)
            for obj in gc.get_objects()
            if type(obj) is list and len(obj) >= NUM_PROMPT_TOKENS
        ]
        for stream in streams:
            stream.cancel()
        await asyncio.gather(*streams, return_exceptions=True)
        return token_sized

    assert asyncio.run(run()) == []


@pytest.mark.parametrize(
    "path, body",
    [
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}]}),
        ("/beta/chat/completions", {"messages": [{"role": "user", "content": "x"}]}),
        ("/v1/completions", {"prompt": "x"}),
        ("/beta/completions", {"prompt": "x"}),
        (
            "/v1/messages",
            {"messages": [{"role": "user", "content": "x"}], "max_tokens": 8},
        ),
        ("/v1/responses", {"input": "x"}),
    ],
)
def test_every_route_releases_the_parsed_body(server, monkeypatch, path, body):
    released = []
    release = api_server._release_parsed_body

    def spy(raw_request):
        assert "_json" in raw_request.__dict__  # the route's body was parsed
        release(raw_request)
        released.append("_json" not in raw_request.__dict__)
        raise RuntimeError("released")

    monkeypatch.setattr(api_server, "_release_parsed_body", spy)
    with pytest.raises(RuntimeError, match="released"):
        asyncio.run(
            _open_stream(path, json.dumps({"model": "m", **body}).encode(), [], 0)
        )
    assert released == [True]
