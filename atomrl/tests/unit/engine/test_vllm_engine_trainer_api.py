# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The non-Ray trainer drives ``VLLMEngine`` through the AtomEngine API.

The vLLM worker subprocess is faked: no vLLM import, no GPU.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
from atomrl.engine.inference import vllm_engine
from atomrl.engine.inference.vllm_engine import VLLMEngine


class FakeWorker:
    """Stands in for the vLLM worker subprocess."""

    def __init__(self, model_path: str) -> None:
        self.pid = 4242
        self.model_path = model_path
        self.alive = True
        self.commands: list[dict] = []

    def poll(self):
        return None if self.alive else 0

    def terminate(self) -> None:
        self.alive = False

    def wait(self, timeout=None) -> int:
        return 0

    def kill(self) -> None:
        self.alive = False


@pytest.fixture
def engine(monkeypatch):
    eng = VLLMEngine(config=SimpleNamespace(), model_name="base-model")
    eng.started = []

    def start_worker(model_path=None):
        if eng._proc is not None and eng._proc.poll() is None:
            return
        worker = FakeWorker(model_path or eng._weight_dir or eng._model_name)
        eng.started.append(worker)
        eng._proc = worker
        eng._initialized = True

    def send_cmd(cmd):
        eng._proc.commands.append(cmd)
        return {"status": "ok"}

    eng._start_worker = start_worker
    eng._send_cmd = send_cmd
    monkeypatch.setattr(
        "atomrl.engine.inference.vllm_engine._kill_proc_tree", lambda _pid: None
    )
    return eng


def _trainer_engine_attrs() -> set[str]:
    trainer = (
        Path(vllm_engine.__file__).resolve().parents[2] / "trainer" / "rl_trainer.py"
    )
    attrs = set()
    for node in ast.walk(ast.parse(trainer.read_text())):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "_atom_engine"
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id == "self"
        ):
            attrs.add(node.attr)
    return attrs


def test_vllm_engine_has_every_member_the_trainer_uses() -> None:
    attrs = _trainer_engine_attrs()
    assert {"wake_up", "set_weight_path", "is_sleeping"} <= attrs
    missing = sorted(a for a in attrs if not hasattr(VLLMEngine, a))
    assert missing == []


def test_persistent_cycle_keeps_one_worker_and_reloads_in_place(
    engine, tmp_path
) -> None:
    engine.wake_up()
    assert [w.model_path for w in engine.started] == ["base-model"]

    # Weight sync on the persistent path.
    engine.set_weight_path(tmp_path)
    engine.reload_weights(str(tmp_path))

    engine.wake_up()
    assert len(engine.started) == 1
    assert engine.started[0].commands == [
        {"cmd": "reload", "model_path": str(tmp_path)}
    ]
    assert engine.is_awake
    assert not engine.is_sleeping


def test_non_persistent_cycle_restarts_worker_from_synced_weights(
    engine, tmp_path
) -> None:
    engine.wake_up()
    first = engine.started[0]

    # After generation the trainer releases the engine.
    assert not engine.is_sleeping
    engine.sleep_inprocess()
    assert not first.alive
    assert first.commands == [{"cmd": "shutdown"}]
    assert not engine.is_awake

    # Weight sync: release again if needed (a no-op now), point at new weights.
    if not engine.is_sleeping:
        engine.sleep_inprocess()
    engine.set_weight_path(tmp_path)
    assert engine._weight_dir == str(tmp_path)
    assert isinstance(engine._weight_dir, str)

    # Next rollout.
    engine.wake_up()
    assert [w.model_path for w in engine.started] == ["base-model", str(tmp_path)]
    assert engine.is_awake
