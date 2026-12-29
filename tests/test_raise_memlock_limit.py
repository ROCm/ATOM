# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import resource
import runpy
import subprocess
import sys
from types import ModuleType

import pytest

import atom.process_env
import atom.utils
from atom.utils import raise_memlock_limit


def _limits(monkeypatch, soft, hard):
    calls = []
    monkeypatch.setattr(resource, "getrlimit", lambda kind: (soft, hard))
    monkeypatch.setattr(
        resource, "setrlimit", lambda kind, lim: calls.append((kind, lim))
    )
    return calls


@pytest.mark.parametrize("hard", [resource.RLIM_INFINITY, 64 << 30])
def test_the_soft_limit_rises_to_the_hard_limit(monkeypatch, hard):
    calls = _limits(monkeypatch, 8 << 20, hard)

    raise_memlock_limit()

    assert calls == [(resource.RLIMIT_MEMLOCK, (hard, hard))]


def test_a_soft_limit_already_at_the_hard_limit_is_left_alone(monkeypatch):
    calls = _limits(monkeypatch, resource.RLIM_INFINITY, resource.RLIM_INFINITY)

    raise_memlock_limit()

    assert calls == []


def test_a_refused_raise_only_warns(monkeypatch, caplog):
    monkeypatch.setattr(resource, "getrlimit", lambda kind: (8 << 20, 64 << 30))

    def refuse(kind, lim):
        raise OSError("refused")

    monkeypatch.setattr(resource, "setrlimit", refuse)

    raise_memlock_limit()

    assert "Failed to raise RLIMIT_MEMLOCK" in caplog.text


@pytest.mark.parametrize(
    "atomesh, server",
    [
        ("0", "atom.entrypoints.openai.api_server"),
        ("1", "atom.entrypoints.atomesh.server"),
    ],
)
def test_the_entry_point_raises_the_limit_before_the_server(
    monkeypatch, atomesh, server
):
    """The engine processes inherit it only if it is raised before they spawn."""
    calls = []
    stub = ModuleType(server)
    stub.main = lambda: calls.append("main")
    monkeypatch.setitem(sys.modules, server, stub)
    monkeypatch.setenv("USE_ATOMESH_ENTRYPOINTS", atomesh)
    monkeypatch.setattr(atom.process_env, "setup_api_server_metrics", lambda: None)
    monkeypatch.setattr(
        atom.utils, "raise_process_limits", lambda: calls.append("raise")
    )

    runpy.run_module("atom.entrypoints.openai_server", run_name="__main__")

    assert calls == ["raise", "main"]


@pytest.mark.parametrize(
    "start",
    [
        'runpy.run_module("atom.entrypoints.openai.api_server", run_name="__main__")',
        'runpy.run_module("atom.entrypoints.atomesh.server", run_name="__main__")',
        "atom.entrypoints.openai.main()",
    ],
)
def test_a_server_not_started_through_openai_server_raises_the_limits(start):
    """In a process of its own: a server module sets its metrics up as it loads.
    Its `main` ends in the argument parser, so the limits were raised before it."""
    _, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    low = 4096
    if hard != resource.RLIM_INFINITY and hard <= low:
        pytest.skip(f"the hard limit is {hard}: no room to raise a soft limit")
    code = f"""
import resource, runpy, sys, types
import atom.entrypoints.openai
resource.setrlimit(resource.RLIMIT_MEMLOCK, ({low}, {hard}))
sys.modules["atomesh_runner"] = types.ModuleType("atomesh_runner")
sys.argv = ["server", "--help"]
try:
    {start}
except SystemExit:
    assert resource.getrlimit(resource.RLIMIT_MEMLOCK) == ({hard}, {hard})
else:
    raise AssertionError("the server did not stop in its argument parser")
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


def test_the_process_limits_are_open_files_and_locked_memory(monkeypatch):
    calls = []
    monkeypatch.setattr(atom.utils, "set_ulimit", lambda: calls.append("nofile"))
    monkeypatch.setattr(
        atom.utils, "raise_memlock_limit", lambda: calls.append("memlock")
    )

    atom.utils.raise_process_limits()

    assert calls == ["nofile", "memlock"]
