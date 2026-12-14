# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""scripts/parallel_switch/switch.py's order of steps, with one guest and
with two (a DEP8 owner, two PP4 guests)."""

import importlib.util
import threading
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "parallel_switch" / "switch.py"


@pytest.fixture
def switch(monkeypatch):
    spec = importlib.util.spec_from_file_location("ps_switch", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    calls, lock = [], threading.Lock()

    def post(url, body, timeout=900.0):
        with lock:
            calls.append((url, body["action"]))
        return {"seconds": 0.0, "results": []}

    monkeypatch.setattr(mod, "post", post)
    return mod, calls


def _run(switch, to, guests, shared_kv=True):
    mod, calls = switch
    argv = ["--owner", "o", "--to", to, "--drain-s", "0"]
    for g in guests:
        argv += ["--guest", g]
    assert mod.main(argv + (["--shared-kv"] if shared_kv else [])) == 0
    return calls


def test_one_guest(switch):
    calls = _run(switch, "guest", ["g"])
    assert calls == [
        ("o", "drain"),
        ("o", "stop"),
        ("o", "clear"),
        ("o", "move"),
        ("g", "clear"),
        ("g", "start"),
    ]
    calls.clear()
    calls = _run(switch, "owner", ["g"])
    assert calls[:2] == [("g", "drain"), ("g", "stop")]
    assert set(calls[2:4]) == {("g", "clear"), ("o", "move")}
    assert calls[4:] == [("o", "clear"), ("o", "start")]
    calls.clear()
    assert _run(switch, "guest", ["g"], shared_kv=False) == [
        ("o", "drain"),
        ("o", "stop"),
        ("o", "move"),
        ("g", "start"),
    ]


def test_two_guests(switch):
    calls = _run(switch, "guest", ["g1", "g2"])
    assert calls == [
        ("o", "drain"),
        ("o", "stop"),
        ("o", "clear"),
        ("o", "move"),
        ("g1", "clear"),
        ("g2", "clear"),
        ("g1", "start"),
        ("g2", "start"),
    ]
    calls.clear()
    calls = _run(switch, "owner", ["g1", "g2"])
    assert calls[:4] == [
        ("g1", "drain"),
        ("g2", "drain"),
        ("g1", "stop"),
        ("g2", "stop"),
    ]
    assert set(calls[4:7]) == {("g1", "clear"), ("g2", "clear"), ("o", "move")}
    assert calls[7:] == [("o", "clear"), ("o", "start")]
