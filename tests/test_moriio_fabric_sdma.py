# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_MORIIO_FABRIC_SDMA: a MoRIIO fabric push's copies on the GPU's SDMA
engines (MoRI's MORI_IO_FABRIC_COPY_SDMA, ROCm/mori#1215).

- What a model runner worker starts with (`model_runner_spawn_env`): nothing
  with the switch off; MORI_IO_FABRIC_COPY_SDMA=1 and HSA_SDMA_LINEAR_B2B=0
  with it on; a value already set is kept, and HSA_SDMA_LINEAR_B2B kept at
  anything but 0 is warned about.
- Every spawn of a worker runs inside it, the engine's and a worker node's:
  ROCr reads HSA_SDMA_LINEAR_B2B at the worker's first HIP call, which comes
  before any setup of the worker's own.

The producer's start-up line is in `test_moriio_fabric.py` (`TestConfigPath`).
Plain Python: no GPU, no aiter, no mori.
"""

import ast
import logging
import os
from pathlib import Path

import pytest

from atom.process_env import model_runner_spawn_env, scoped_env
from atom.utils import envs

ROOT = Path(__file__).resolve().parents[1]
COPY_SDMA = "MORI_IO_FABRIC_COPY_SDMA"
LINEAR_B2B = "HSA_SDMA_LINEAR_B2B"


@pytest.fixture(autouse=True)
def _neither_set(monkeypatch):
    """Both variables unset, and put back whatever a test leaves."""
    for name in (COPY_SDMA, LINEAR_B2B):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def test_the_switch_is_off_by_default(monkeypatch):
    monkeypatch.delenv("ATOM_MORIIO_FABRIC_SDMA", raising=False)
    assert envs.ATOM_MORIIO_FABRIC_SDMA is False
    monkeypatch.setenv("ATOM_MORIIO_FABRIC_SDMA", "1")
    assert envs.ATOM_MORIIO_FABRIC_SDMA is True


def test_off_leaves_the_environment_untouched(monkeypatch, caplog):
    # Not even a value that would be warned about with the switch on.
    monkeypatch.setenv(LINEAR_B2B, "1")
    before = dict(os.environ)
    with caplog.at_level(logging.WARNING, logger="atom"):
        worker_env = model_runner_spawn_env(moriio_fabric_sdma=False)
    assert worker_env == {}
    with scoped_env(**worker_env):
        assert dict(os.environ) == before
    assert dict(os.environ) == before
    assert _warnings(caplog) == []


def test_on_starts_a_worker_with_both_variables(caplog):
    with caplog.at_level(logging.WARNING, logger="atom"):
        worker_env = model_runner_spawn_env(moriio_fabric_sdma=True)
    assert worker_env == {COPY_SDMA: "1", LINEAR_B2B: "0"}
    # What a worker spawned inside inherits; this process's is as it was.
    with scoped_env(**worker_env):
        assert (os.environ[COPY_SDMA], os.environ[LINEAR_B2B]) == ("1", "0")
    assert COPY_SDMA not in os.environ and LINEAR_B2B not in os.environ
    assert _warnings(caplog) == []


def test_another_b2b_mode_is_kept_and_warned_about(monkeypatch, caplog):
    monkeypatch.setenv(LINEAR_B2B, "1")
    with caplog.at_level(logging.WARNING, logger="atom"):
        worker_env = model_runner_spawn_env(moriio_fabric_sdma=True)
    assert worker_env == {COPY_SDMA: "1"}
    with scoped_env(**worker_env):
        assert (os.environ[COPY_SDMA], os.environ[LINEAR_B2B]) == ("1", "1")
    assert os.environ[LINEAR_B2B] == "1"
    [warning] = _warnings(caplog)
    assert f"{LINEAR_B2B}=1 is kept" in warning and "slower" in warning


@pytest.mark.parametrize(
    "name, value, worker_env",
    [(LINEAR_B2B, "0", {COPY_SDMA: "1"}), (COPY_SDMA, "0", {LINEAR_B2B: "0"})],
)
def test_a_value_already_set_is_kept(monkeypatch, caplog, name, value, worker_env):
    monkeypatch.setenv(name, value)
    with caplog.at_level(logging.WARNING, logger="atom"):
        assert model_runner_spawn_env(moriio_fabric_sdma=True) == worker_env
    assert os.environ[name] == value
    assert _warnings(caplog) == []


def test_an_empty_value_reads_as_unset(monkeypatch):
    # `VAR=` is how a shell script clears a variable inline.
    monkeypatch.setenv(LINEAR_B2B, "")
    worker_env = model_runner_spawn_env(moriio_fabric_sdma=True)
    assert worker_env == {COPY_SDMA: "1", LINEAR_B2B: "0"}


def _is_worker_process(node) -> bool:
    """``<context>.Process(target=AsyncIOProc, ...)``."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "Process"
        and any(
            keyword.arg == "target" and ast.unparse(keyword.value) == "AsyncIOProc"
            for keyword in node.keywords
        )
    )


def _worker_spawns() -> list[tuple[str, ast.FunctionDef]]:
    """(module path, function) of every function under ``atom/`` that makes a
    model runner worker's process."""
    spawns = []
    for path in sorted((ROOT / "atom").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if "AsyncIOProc" not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.FunctionDef) and any(
                _is_worker_process(inner) for inner in ast.walk(node)
            ):
                spawns.append((path.relative_to(ROOT).as_posix(), node))
    return spawns


def test_every_worker_is_spawned_inside_that_environment():
    """A worker's first HIP call comes before `setup_model_runner_process`
    (`numa_bind_to_node` reads its device), so the worker's entrypoint cannot
    set what ROCr reads then: each spawn of one runs inside `scoped_env`."""
    spawns = _worker_spawns()
    assert [path for path, _ in spawns] == [
        "atom/model_engine/async_proc.py",
        "atom/model_engine/tp_multinode.py",
    ]
    decided = "model_runner_spawn_env(moriio_fabric_sdma=envs.ATOM_MORIIO_FABRIC_SDMA)"
    for path, function in spawns:
        [process] = [
            ast.unparse(target)
            for node in ast.walk(function)
            if isinstance(node, ast.Assign) and _is_worker_process(node.value)
            for target in node.targets
        ]
        start = f"{process}.start()"
        scopes = [
            ([ast.unparse(i) for i in node.items], [ast.unparse(s) for s in node.body])
            for node in ast.walk(function)
            if isinstance(node, ast.With) and start in ast.unparse(node)
        ]
        # around just the spawn, the only one
        assert scopes == [(["scoped_env(**worker_env)"], [start])], path
        body = ast.unparse(function)
        assert body.count(start) == 1, path
        assert body.count(f"worker_env = {decided}") == 1, path
