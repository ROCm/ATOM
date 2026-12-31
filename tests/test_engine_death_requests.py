# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Nothing waits on an engine process that has died."""

import asyncio
import functools
from threading import Thread, Timer
from types import SimpleNamespace

import httpx
import pytest
from aiter_stub import stubbed_aiter
from wait_helpers import until

from atom.entrypoints.openai import api_server
from atom.entrypoints.openai.protocol import ServerAborted
from atom.model_engine.request import EngineDeadError
from atom.structured_output.validation import WorkerGrammarPreflight
from tests import test_engine_core_mgr_shared_state as managers
from tests.entrypoints.test_parsed_body_release import stub_server

with stubbed_aiter():
    from atom.rollout.async_engine import AsyncLLMEngine

# A SHUTDOWN frame from the rank's engine, read by its real output thread.
die = managers.RankDeathTest()._send_shutdown_from_rank


@pytest.fixture
def mgr():
    mgr = managers._bare_manager(managers.CoreManager, keep_finished_outputs=True)
    mgr.pp_size, mgr.sent = 1, []
    mgr.control_sockets = [SimpleNamespace(closed=False)] * 2
    mgr._send_request = mgr._send_control = lambda *a, **kw: mgr.sent.append(a)
    yield mgr
    mgr.ctx.term()


async def _post(stream):
    transport = httpx.ASGITransport(app=api_server.app)
    body = {"model": "m", "prompt": "x", "stream": stream}
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        return await client.post("/v1/completions", json=body)


@pytest.mark.parametrize("stream", [True, False])
def test_requests_in_flight_end_and_new_ones_are_refused(mgr, monkeypatch, stream):
    stub_server(monkeypatch).core_mgr = mgr
    mgr._flush_stream_batch_fn = api_server.flush_stream_batch

    async def run():
        posts = [asyncio.create_task(_post(stream)) for _ in range(2)]
        await until(lambda: len(mgr._seq_id_to_callback) == 2, "one request a rank")
        await asyncio.to_thread(die, mgr, 1)
        mgr.sent.clear()
        return await asyncio.wait_for(asyncio.gather(*posts, _post(stream)), 10)

    *ended, refused = asyncio.run(run())
    assert [reply.status_code for reply in ended] == [200 if stream else 503] * 2
    assert all("engine process stopped" in reply.text for reply in ended)
    assert refused.status_code == 503 and mgr.sent == []  # nor an abort for it


def test_a_death_during_the_registration_loses_no_request(mgr):
    ended, death = [], Thread(target=die, args=(mgr, 1), daemon=True)

    def seqs():  # read between the check for a dead engine and the registration
        death.start()
        death.join(timeout=0.5)
        yield SimpleNamespace(id=7, stream_callback=ended.append)

    mgr._register_callbacks(seqs())
    death.join(timeout=10)
    assert [output.request_id for output in ended] == [7]


@pytest.mark.parametrize("kind", ["", "_multimodal", "_hidden_states"])
def test_offline_generate_raises_instead_of_returning_a_part(mgr, kind):
    engine = AsyncLLMEngine.__new__(AsyncLLMEngine)
    engine.core_mgr, engine.add_request = mgr, lambda *args, **kwargs: None
    engine.io_processor = SimpleNamespace(
        has_pending_requests=lambda: True, postprocess=lambda seqs: {0: "done"}
    )
    mgr.outputs_queue.get = functools.partial(mgr.outputs_queue.get, timeout=10)
    mgr.outputs_queue.put([])
    Timer(0.2, die, (mgr, 1)).start()
    with pytest.raises(EngineDeadError):
        third = [None] if kind == "_multimodal" else []
        getattr(engine, f"generate{kind}")([[1], [2]], ["a", "b"], *third)


def test_a_death_while_a_grammar_is_prepared_is_a_503(mgr, monkeypatch):
    preflight = WorkerGrammarPreflight(SimpleNamespace(core_mgr=mgr), None, None)
    preflight.fingerprint = "tokenizer"
    prepare = functools.partial(preflight.prepare, "{}", None)
    monkeypatch.setattr(api_server, "configure_request", lambda *a, **kw: prepare())
    monkeypatch.setattr(api_server, "_get_engine_config", lambda: None)
    assert not mgr.collective_rpc("ping", timeout=0)[0].engine_stopped  # only late
    Timer(0.2, die, (mgr, 1)).start()
    configured = api_server._configure_structured_output(None, {}, None)
    with pytest.raises(ServerAborted):
        asyncio.run(asyncio.wait_for(configured, 10))
    with pytest.raises(EngineDeadError):
        mgr.collective_rpc("ping")


def test_failing_callbacks_hold_nothing_back_and_a_death_counts_once(mgr):
    stopped, ended, mgr._flush_stream_batch_fn = [], [], lambda: 1 / 0
    mgr._shutdown_engine_core_rank = stopped.append
    lock = mgr._callbacks_lock
    callbacks = {1: lambda output: 1 / 0, 2: lambda _: ended.append(lock.locked())}
    seqs = [SimpleNamespace(id=i, stream_callback=f) for i, f in callbacks.items()]
    mgr._register_callbacks(seqs)
    die(mgr, 1)
    die(mgr, 0)
    assert stopped == [1, 0] and mgr.outputs_queue.qsize() == 1  # the error
    assert ended == [False]  # called once, free to come back to the manager
    with pytest.raises(EngineDeadError):
        managers.DisaggCoreManager.add_request(mgr, seqs)
