# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOMRayServer stops waiting on a generation once the ATOM engine has lost its workers."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest
from atomrl.engine.inference import atom_ray_server
from atomrl.engine.inference.atom_ray_server import ATOMRayServer


class _CoreMgr:
    def __init__(self, healthy: bool = True) -> None:
        self.healthy = healthy
        self.engine_core_processes = [object()]

    def is_healthy(self) -> bool:
        return self.healthy


def _server(engine) -> ATOMRayServer:
    server = object.__new__(ATOMRayServer)
    server.engine, server.replica_rank, server._pump = engine, 3, None
    server._build_sampling_params = lambda sp, prompt_length: SimpleNamespace(n=1)
    return server


@pytest.fixture(autouse=True)
def _poll_fast(monkeypatch):
    monkeypatch.setattr(atom_ray_server, "_ENGINE_POLL_S", 0.01)


def test_a_batch_on_an_engine_that_lost_its_workers_raises_instead_of_hanging() -> None:
    """ATOM marks the core manager unhealthy when a runner dies, while engine.generate stays
    blocked on the output queue: the server waits while the engine is healthy, then gives up.
    """
    release = threading.Event()
    mgr = _CoreMgr()
    engine = SimpleNamespace(core_mgr=mgr, generate=lambda *a, **k: release.wait())

    async def run():
        call = asyncio.ensure_future(
            _server(engine).generate_batch([[1, 2]], {"max_tokens": 4})
        )
        try:
            await asyncio.sleep(0.05)
            assert not call.done()
            mgr.healthy = False
            return await asyncio.wait_for(call, timeout=2)
        finally:
            release.set()  # before asyncio.run waits on the executor's blocked thread

    with pytest.raises(
        RuntimeError,
        match=r"ATOMRayServer\[3\]: generate_batch abandoned: the ATOM engine lost its workers",
    ):
        asyncio.run(run())


def test_a_streamed_group_on_a_dead_engine_raises() -> None:
    server = _server(SimpleNamespace(core_mgr=_CoreMgr(healthy=False)))
    server._pump = SimpleNamespace(
        submit=lambda ids, sp, rid: asyncio.get_running_loop().create_future()
    )

    with pytest.raises(RuntimeError, match="a generation abandoned"):
        asyncio.run(
            asyncio.wait_for(server._generate_on_pump([1, 2], 2, {}), timeout=2)
        )


def test_an_engine_that_cannot_say_whether_it_is_healthy_is_waited_on() -> None:
    """An ATOM without EngineCoreMgr.is_healthy: the generation is awaited as before."""
    server = _server(
        SimpleNamespace(core_mgr=SimpleNamespace(engine_core_processes=[1]))
    )

    async def run():
        future = asyncio.get_running_loop().create_future()
        asyncio.get_running_loop().call_later(0.05, future.set_result, ["done"])
        return await server._while_engine_serves(future, "a generation")

    assert asyncio.run(run()) == ["done"]
