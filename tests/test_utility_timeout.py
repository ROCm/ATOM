# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""`ATOM_UTILITY_TIMEOUT_S`: how long a utility command sent with no timeout of
its own waits, on the sender and in each engine."""

import threading
from functools import partial
from types import SimpleNamespace

from atom.model_engine.engine_core_mgr import CoreManager
from atom.model_engine.engine_utility import EngineUtilityHandler


def test_the_sender_waits_as_long_as_the_variable_says(monkeypatch):
    seen = []
    mgr = SimpleNamespace(
        label="test",
        pp_size=1,
        _weight_sync_context=SimpleNamespace(active=False),
        _refuse_unowned_drain_cmd=lambda cmd, args, dispatch_token: None,
        _drain_lock=threading.Lock(),
        _broadcast_and_wait=lambda cmd, timeout, **kw: seen.append(timeout),
    )

    CoreManager.broadcast_utility_command_sync(mgr, "resume_memory", tags=["kv_cache"])
    monkeypatch.setenv("ATOM_UTILITY_TIMEOUT_S", "900")
    CoreManager.broadcast_utility_command_sync(mgr, "resume_memory", tags=["kv_cache"])
    CoreManager.broadcast_utility_command_sync(mgr, "resume_memory", timeout=5.0)

    assert seen == [300.0, 900.0, 5.0]


def test_an_engine_waits_on_its_runners_as_long_as_the_variable_says(monkeypatch):
    seen = []
    handler = SimpleNamespace(
        runner_mgr=SimpleNamespace(
            utility_rpc=lambda method, payload, timeout: seen.append(timeout)
            or [SimpleNamespace(ok=True, value=None)]
        )
    )
    handler._call_every_rank = partial(EngineUtilityHandler._call_every_rank, handler)
    monkeypatch.setenv("ATOM_UTILITY_TIMEOUT_S", "900")

    EngineUtilityHandler._utility_on_every_rank(handler, "c", "m")
    EngineUtilityHandler._utility_on_every_rank(handler, "c", "m", timeout=5.0)

    assert seen == [900.0, 5.0]
