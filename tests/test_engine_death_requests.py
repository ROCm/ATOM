# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""An engine process that dies ends what waits on it.

The requests in flight are answered with an error, new ones are refused, and
offline `generate` and the utility commands raise, instead of all of them
waiting on a process that is gone. The API app, `InputOutputProcessor` and
`CoreManager` are real; only the engine's end of the sockets is the test's."""

import asyncio
import pickle
import threading
import time
import uuid
from types import SimpleNamespace

import httpx
import pytest
import zmq
from aiter_stub import stubbed_aiter
from wait_helpers import WAIT_S, until, wait_until

from atom.entrypoints.openai import api_server
from atom.entrypoints.openai.frontend_workers import FrontendHub, RemoteCoreManager
from atom.entrypoints.openai.protocol import ServerAborted
from atom.model_engine.engine_core_mgr import CoreManager, DisaggCoreManager
from atom.model_engine.engine_core_protocol import EngineCoreRequestType
from atom.model_engine.request import EngineDeadError, server_abort
from atom.sampling_params import SamplingParams
from atom.structured_output.validation import WorkerGrammarPreflight
from tests.entrypoints.test_parsed_body_release import _Socket, stub_server
from tests.test_engine_core_mgr_shared_state import _bare_manager

with stubbed_aiter():
    from atom.model_engine.llm_engine import LLMEngine
    from atom.rollout.async_engine import AsyncLLMEngine

RANKS = 2
# An answer after this one waited for a deadline, not for the death.
PROMPT_S = 10.0
ROUTES = {
    "/v1/chat/completions": {"messages": [{"role": "user", "content": "x"}]},
    "/v1/completions": {"prompt": "x"},
}
OTHER_ROUTES = {
    "/v1/messages": ROUTES["/v1/chat/completions"],
    "/v1/responses": {"input": "x"},
}


class _ControlSocket:
    closed = False

    def __init__(self):
        self.commands = []

    def send_multipart(self, parts, copy=False):
        request_type, body = pickle.loads(parts[1])
        if request_type == EngineCoreRequestType.UTILITY:
            self.commands.append(body["cmd"])


def _manager(cls=CoreManager, **kwargs):
    mgr = _bare_manager(cls, local_engine_count=RANKS, **kwargs)
    mgr.pp_size = 1
    mgr.input_sockets = [_Socket() for _ in range(RANKS)]
    mgr.control_sockets = [_ControlSocket() for _ in range(RANKS)]
    mgr.engine_core_identities = mgr.control_identities = [b"e0", b"e1"]
    return mgr


@pytest.fixture
def mgr():
    mgr = _manager()
    yield mgr
    mgr.ctx.term()


@pytest.fixture
def app(mgr, monkeypatch):
    engine = stub_server(monkeypatch)
    engine.core_mgr = mgr
    mgr._flush_stream_batch_fn = api_server.flush_stream_batch
    return engine


def _die(mgr, rank=1):
    """The engine of `rank` reports its death to its real output thread."""
    url = f"inproc://death-{uuid.uuid4().hex}"
    receiver, sender = mgr.ctx.socket(zmq.PULL), mgr.ctx.socket(zmq.PUSH)
    receiver.bind(url)
    sender.connect(url)
    thread = mgr._create_output_thread(rank, receiver, url + "-shutdown")
    thread.start()
    sender.send(pickle.dumps((EngineCoreRequestType.SHUTDOWN, None)))
    thread.join(timeout=WAIT_S)
    sender.close(linger=0)
    assert not thread.is_alive()


def _seq(seq_id, callback):
    return SimpleNamespace(
        id=seq_id,
        stream_callback=callback,
        prompt_hash_chain=None,
        json_schema=None,
        structured_tool_format=None,
    )


async def _post(path, stream=None):
    prompt = {**ROUTES, **OTHER_ROUTES}.get(path)
    body = prompt and {"model": "m", "stream": stream, "max_tokens": 8, **prompt}
    transport = httpx.ASGITransport(app=api_server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        return await client.post(path, json=body)


def _assert_ended_by_the_server(reply, stream):
    assert "an engine process stopped" in reply.text
    if stream:  # its 200 left before the engine died
        assert reply.status_code == 200
        assert '"code":"server_abort"' in reply.text
        assert reply.text.rstrip().endswith("data: [DONE]")
    else:
        assert reply.status_code == 503


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("path", ROUTES)
def test_the_requests_in_flight_on_every_rank_end(app, mgr, path, stream):
    async def run():
        posts = [asyncio.create_task(_post(path, stream)) for _ in range(4)]
        await until(lambda: len(mgr._seq_id_to_callback) == 4, "the requests to start")
        assert [sock.frames for sock in mgr.input_sockets] == [2, 2]
        await asyncio.to_thread(_die, mgr)
        return await asyncio.wait_for(asyncio.gather(*posts), PROMPT_S)

    for reply in asyncio.run(run()):
        _assert_ended_by_the_server(reply, stream)
    assert mgr._seq_id_to_callback == {} and app.io_processor.requests == {}


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("path", [*ROUTES, *OTHER_ROUTES])
def test_a_request_after_the_death_is_answered_503(app, mgr, path, stream):
    _die(mgr)
    reply = asyncio.run(asyncio.wait_for(_post(path, stream), PROMPT_S))
    _assert_ended_by_the_server(reply, stream=False)
    assert [sock.frames for sock in mgr.input_sockets] == [0, 0]
    # No engine has the request: none is told to abort it.
    assert [sock.commands for sock in mgr.control_sockets] == [[], []]
    assert mgr._seq_id_to_callback == {} and app.io_processor.requests == {}


@pytest.mark.parametrize("workers", [0, 1])
@pytest.mark.parametrize("dies", ["before", "during"])
def test_structured_admission_on_a_dead_engine_is_a_503(
    app, mgr, monkeypatch, dies, workers
):
    """The grammar is prepared before the submit, by an RPC to every rank: here
    through the real preflight, and with a front-end worker through the hub."""
    preflight = WorkerGrammarPreflight(
        app,
        SimpleNamespace(backend_tokenizer=SimpleNamespace(to_str=lambda: "{}")),
        SimpleNamespace(hf_config=SimpleNamespace(vocab_size=8), end_token_ids=[2]),
    )

    def prepare(params, kv_transfer=None, multimodal=False):
        preflight.submit(params.json_schema, None).result(timeout=WAIT_S)

    async def configure(*args, **kwargs):
        await asyncio.to_thread(
            worker.prepare_structured_request if workers else prepare,
            SamplingParams(json_schema="{}"),
        )

    monkeypatch.setattr(api_server, "configure_request", configure)
    monkeypatch.setattr(api_server, "_get_engine_config", lambda: None)
    if workers:
        hub = FrontendHub(mgr, num_workers=1, prepare_structured=prepare)
        hub.start()
        worker = RemoteCoreManager(hub.connection_info(0))
    if dies == "before":
        _die(mgr)
    else:
        send = mgr._send_control

        def send_and_die(rank, payload, copy=False):
            send(rank, payload, copy=copy)
            if not mgr._engine_failed.is_set() and rank == RANKS - 1:
                _die(mgr)

        mgr._send_control = send_and_die
    try:
        with pytest.raises(ServerAborted, match="an engine process stopped"):
            asyncio.run(api_server._configure_structured_output(None, {}, None))
    finally:
        if workers:
            worker.close()
            hub.close()
        preflight.close()
    asked = [] if dies == "before" else ["collective_rpc"]
    assert [sock.commands for sock in mgr.control_sockets] == [asked] * RANKS


def test_a_recapture_after_the_death_is_a_503(app, mgr, monkeypatch):
    """Not the 409 of an engine that kept its graphs."""
    monkeypatch.setenv("ATOM_ENABLE_RECAPTURE", "1")
    app.recapture = lambda *timeouts: mgr.broadcast_utility_command_sync("recapture")
    _die(mgr)
    assert asyncio.run(_post("/recapture")).status_code == 503


@pytest.mark.parametrize("cls", [CoreManager, DisaggCoreManager])
def test_an_engine_dying_as_a_request_registers_ends_it_once(cls):
    """The death is let run between the check and the registration: it waits
    for the registration, then finds the request."""
    mgr = _manager(cls)
    death = threading.Thread(target=_die, args=(mgr,), daemon=True)
    ended = []

    class Registering(SimpleNamespace):
        # What the engine is sent does not matter here.
        def __reduce__(self):
            return SimpleNamespace, ()

        @property
        def stream_callback(self):
            if not death.ident:
                death.start()
                death.join(timeout=0.5)
            return ended.append

        @stream_callback.setter
        def stream_callback(self, value):
            pass

    seq = _seq(7, None)
    del seq.stream_callback
    mgr.add_request([Registering(**vars(seq))])
    death.join(timeout=WAIT_S)
    assert not death.is_alive() and mgr._seq_id_to_callback == {}
    assert [(o.request_id, o.finished) for o in ended] == [(7, True)]
    assert server_abort(ended[0].finish_reason)
    refused = _seq(8, ended.append)
    with pytest.raises(EngineDeadError):
        mgr.add_request([refused])
    assert mgr._seq_id_to_callback == {} and len(ended) == 1
    mgr.ctx.term()


def test_one_failing_callback_does_not_keep_the_others_waiting(mgr):
    ended, flushed = [], []

    def first(output):
        # A request that comes while the others are being ended is refused.
        with pytest.raises(EngineDeadError):
            mgr.add_request([_seq(3, ended.append)])
        raise RuntimeError("client gone")

    mgr._flush_stream_batch_fn = lambda: flushed.append(len(ended))
    mgr.add_request([_seq(1, first), _seq(2, ended.append)])
    _die(mgr, rank=0)
    _die(mgr, rank=1)  # a second death ends nothing twice
    assert [o.request_id for o in ended] == [2] and flushed == [1]
    assert mgr._seq_id_to_callback == {}


def test_a_failing_flush_keeps_neither_the_error_nor_the_shutdown_back():
    mgr, stopped = _manager(keep_finished_outputs=True), []
    mgr._shutdown_engine_core_rank = stopped.append

    def flush():
        raise RuntimeError("event loop closed")

    mgr._flush_stream_batch_fn = flush
    _die(mgr, rank=1)
    assert stopped == [1]
    mgr.outputs_queue.put([])  # a missing error fails the test, not hangs it
    with pytest.raises(EngineDeadError):
        mgr.get_output()
    mgr.ctx.term()


class _OfflineEngine:
    add_request = LLMEngine.add_request
    generate = LLMEngine.generate
    generate_multimodal = LLMEngine.generate_multimodal
    generate_hidden_states = AsyncLLMEngine.generate_hidden_states
    step = LLMEngine.step
    is_finished = LLMEngine.is_finished

    def __init__(self, mgr):
        self.core_mgr = mgr
        self.pending = {}
        self.io_processor = SimpleNamespace(
            preprocess_fanout=self._preprocess,
            has_pending_requests=lambda: bool(self.pending),
            postprocess=lambda seqs: {s.id: self.pending.pop(s.id) for s in seqs},
        )

    def _preprocess(self, prompt, params, **kwargs):
        seq = _seq(len(self.pending), None)
        self.pending[seq.id] = prompt
        return [seq]


@pytest.mark.parametrize(
    "call",
    [
        lambda engine: engine.generate(["a", "b"], None),
        lambda engine: engine.generate_multimodal([[1], [2]], None, [{}, {}]),
        lambda engine: engine.generate_hidden_states([[1], [2]], ["a", "b"]),
    ],
    ids=["generate", "generate_multimodal", "generate_hidden_states"],
)
def test_offline_generate_raises(mgr, call):
    """Not a hang, nor the outputs of the prompts that did finish."""
    engine = _OfflineEngine(mgr)

    def start():
        raised = []

        def run():
            try:
                call(engine)
            except EngineDeadError as error:
                raised.append(error)

        caller = threading.Thread(target=run, daemon=True)
        caller.start()
        return caller, raised

    first = start()
    wait_until(
        lambda: sum(sock.frames for sock in mgr.input_sockets) == RANKS,
        "both prompts to be sent",
    )
    mgr.outputs_queue.put([SimpleNamespace(id=0)])
    _die(mgr)
    for caller, raised in (first, start()):  # and so does the next batch
        caller.join(timeout=PROMPT_S)
        assert not caller.is_alive() and len(raised) == 1


@pytest.mark.parametrize("dies", ["before", "during"])
def test_a_utility_command_raises_at_once(mgr, dies):
    if dies == "before":
        _die(mgr)
    else:
        timer = threading.Timer(0.2, _die, args=(mgr,))
        timer.start()
    start = time.monotonic()
    with pytest.raises(EngineDeadError, match="an engine process stopped"):
        mgr.broadcast_utility_command_sync("is_sleeping", timeout=60)
    assert time.monotonic() - start < PROMPT_S
    # The ranks still running are not asked to do what will not be waited for.
    asked = [] if dies == "before" else ["is_sleeping"]
    assert [sock.commands for sock in mgr.control_sockets] == [asked] * RANKS


def test_collective_rpc_stops_waiting_and_keeps_the_answers(mgr):
    slow = mgr.collective_rpc("ping", timeout=0)  # a missed deadline is no death
    assert [(r.ok, r.engine_stopped) for r in slow] == [(False, False)] * RANKS

    def answer_and_die(payload):
        request = pickle.loads(payload)[1]
        body = {"request_id": request["request_id"], "results": [{"value": 5}]}
        mgr._route_utility_response(0, body)
        _die(mgr)

    mgr._send_control = lambda rank, payload, copy=False: (
        answer_and_die(payload) if rank == 0 else None
    )
    start = time.monotonic()
    alive, dead = mgr.collective_rpc("ping", timeout=60)
    assert time.monotonic() - start < PROMPT_S
    assert alive.value == 5 and "an engine process stopped" in dead.error
    assert (alive.engine_stopped, dead.engine_stopped) == (False, True)
    with pytest.raises(EngineDeadError):
        mgr.collective_rpc("ping", timeout=60)
