# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`atom.utils.capture_stream.graph_capture`: one capture stream for the process, aiter's groups
entered in its order with one context."""

import contextlib
import sys
import types
from dataclasses import dataclass

import pytest
import torch

from atom.utils import capture_stream


@dataclass
class _Context:
    stream: object


class _Group:
    def __init__(self, name, log, communicator=True):
        self.name, self.log = name, log
        self.device_communicator = object() if communicator else None

    @contextlib.contextmanager
    def graph_capture(self, context):
        self.log.append(("enter", self.name, context.stream))
        yield context
        self.log.append(("exit", self.name))


@pytest.fixture
def aiter_groups(monkeypatch):
    log = []
    ps = types.ModuleType("aiter.dist.parallel_state")
    ps.GraphCaptureContext = _Context
    ps.get_tp_group = lambda: _Group("tp", log)
    ps.get_pp_group = lambda: _Group("pp", log, communicator=False)
    ps.get_dp_group = lambda: _Group("dp", log)
    ps.get_ep_group = lambda: None
    ps._DCP = None
    ps._CUSTOM = {"x": _Group("custom", log)}
    pkg = types.ModuleType("aiter.dist")
    pkg.parallel_state = ps
    monkeypatch.setitem(sys.modules, "aiter.dist", pkg)
    monkeypatch.setitem(sys.modules, "aiter.dist.parallel_state", ps)
    made = []
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: made.append(object()) or made[-1])
    monkeypatch.setattr(capture_stream, "_streams", {})
    return log, made


def test_every_capture_runs_on_the_same_stream(aiter_groups):
    log, made = aiter_groups

    with capture_stream.graph_capture() as first:
        pass
    with capture_stream.graph_capture() as second:
        pass

    assert len(made) == 1, "one stream made, not one per capture"
    assert first.stream is second.stream is made[0]


def test_the_groups_are_entered_in_aiters_order_with_the_one_context(aiter_groups):
    log, made = aiter_groups

    with capture_stream.graph_capture() as context:
        log.append(("body",))

    entered = [entry[1] for entry in log if entry[0] == "enter"]
    assert entered == ["tp", "dp", "custom"], "pp has no communicator, ep is absent"
    assert all(entry[2] is context.stream for entry in log if entry[0] == "enter")
    assert [entry[0] for entry in log] == ["enter"] * 3 + ["body"] + ["exit"] * 3
    assert [entry[1] for entry in log if entry[0] == "exit"] == ["custom", "dp", "tp"]


def test_each_device_has_its_own_stream(aiter_groups, monkeypatch):
    log, made = aiter_groups
    device = [0]
    monkeypatch.setattr(torch.cuda, "current_device", lambda: device[0])

    first = capture_stream.capture_stream()
    device[0] = 1
    second = capture_stream.capture_stream()
    device[0] = 0

    assert first is not second and capture_stream.capture_stream() is first
