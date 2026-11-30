# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""``ModelRunner.rebuild_cudagraphs``: drop the graphs and record them again.

It is the release and the recapture a sleep / wake cycle already performs
(`rollout.memory_manager`), without the memory moving: for whatever else changes what
a recorded step reads. Opened to ``collective_rpc`` by name.
"""


import pytest
import torch

from atom.model_engine.collective_rpc import COLLECTIVE_RPC_METHODS
from atom.rollout import memory_manager



class _Buckets:
    def __init__(self, *keys):
        self._keys = dict.fromkeys(keys)

    def keys(self):
        return self._keys.keys()

    def release_graphs(self):
        dropped = len(self._keys)
        self._keys.clear()
        return dropped


class _Runner:
    """What `rebuild_cudagraphs` reads of a runner, and what it records."""

    def __init__(self, *, enforce_eager=False, fail=None):
        self.label = "test"
        self.enforce_eager = enforce_eager
        self.req_graph = _Buckets(1, 2)
        self.drafter = None
        self.captured = []
        self.fail = fail

    def capture_cudagraph(self):
        if self.fail is not None:
            raise self.fail
        self.captured.append(sorted(self.req_graph.keys()))
        self.req_graph = _Buckets(1, 2)
        return 1.5, [1, 2], 0


@pytest.fixture(autouse=True)
def _no_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(memory_manager, "release_registered_graphs", lambda: 0)


def test_the_graphs_are_dropped_and_recorded_again_and_the_reply_is_plain_data():
    runner = _Runner()
    runner._graphs_backup_keys = [9]  # a stale record of an earlier release

    reply = memory_manager.rebuild_cudagraphs(runner)

    assert reply == {"rebuilt": True, "capture_sizes": [1, 2], "seconds": 1.5}
    # Released before it recorded: the old buckets were gone when capture ran.
    assert runner.captured == [[]]
    assert runner._graphs_released_for_sleep is False
    assert not hasattr(runner, "_graphs_backup_keys")


def test_an_eager_runner_has_no_graphs_to_rebuild():
    runner = _Runner(enforce_eager=True)

    assert memory_manager.rebuild_cudagraphs(runner) == {"rebuilt": False}
    assert runner.captured == [] and list(runner.req_graph.keys()) == [1, 2]


def test_a_failed_recapture_raises_and_leaves_the_graphs_dropped():
    runner = _Runner(fail=RuntimeError("capture faulted"))

    with pytest.raises(RuntimeError, match="capture faulted"):
        memory_manager.rebuild_cudagraphs(runner)

    assert list(runner.req_graph.keys()) == []  # eager until the next rebuild


def test_a_wake_and_a_rebuild_share_one_recapture():
    runner = _Runner()
    runner._graphs_released_for_sleep = True
    runner._graphs_backup_keys = [1]

    result = memory_manager.recapture_cudagraphs(runner)

    assert result == (1.5, [1, 2], 0)
    assert runner._graphs_released_for_sleep is False
    assert not hasattr(runner, "_graphs_backup_keys")


def test_the_runner_method_is_this_function_and_collective_rpc_runs_it_by_name():
    import ast
    from pathlib import Path

    assert "rebuild_cudagraphs" in COLLECTIVE_RPC_METHODS
    source = Path(memory_manager.__file__).parents[1] / "model_engine/model_runner.py"
    runner_cls = next(
        n
        for n in ast.parse(source.read_text(encoding="utf-8")).body
        if isinstance(n, ast.ClassDef) and n.name == "ModelRunner"
    )
    method = next(
        n
        for n in runner_cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "rebuild_cudagraphs"
    )
    calls = [ast.unparse(n.func) for n in ast.walk(method) if isinstance(n, ast.Call)]
    assert calls == ["rebuild_cudagraphs"]
