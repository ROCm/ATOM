# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The KV-ready barrier never touches the default device group."""

import ast
import pathlib

import torch

from atom.distributed import group_agreement

RUNNER = (
    pathlib.Path(__file__).resolve().parent.parent / "atom/model_engine/model_runner.py"
)


def _record(monkeypatch):
    calls = []
    monkeypatch.setattr(
        group_agreement.dist,
        "barrier",
        lambda group=None: calls.append(("barrier", group)),
    )
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda device=None: calls.append(("sync", None))
    )
    return calls


def test_syncs_the_device_then_waits_on_the_cpu_group(monkeypatch):
    calls = _record(monkeypatch)
    group_agreement.kv_ready_barrier("world_cpu")
    assert calls == [("sync", None), ("barrier", "world_cpu")]


def test_the_runner_waits_on_the_world_cpu_group_after_the_kv_build():
    """`ModelRunner.allocate_kv_cache` waits through `kv_ready_barrier` on the
    world CPU group, and calls no barrier of its own on the default group."""
    tree = ast.parse(RUNNER.read_text(), filename=str(RUNNER))
    (fn,) = [
        node
        for cls in ast.walk(tree)
        if isinstance(cls, ast.ClassDef) and cls.name == "ModelRunner"
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "allocate_kv_cache"
    ]
    calls = [
        ast.unparse(node)
        for node in ast.walk(fn)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func).split(".")[-1] in ("barrier", "kv_ready_barrier")
    ]
    assert calls == ["kv_ready_barrier(get_world_group().cpu_group)"]
