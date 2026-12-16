# SPDX-License-Identifier: MIT
"""rfwd.gidle: the compute stream's idle time between forwards (ATOM_REQ_TRACE)."""

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def ModelRunner():
    with atom_without_aiter() as load:
        yield load("atom.model_engine.model_runner").ModelRunner


class _Event:
    clock = 0.0

    def __init__(self, enable_timing=False):
        self.t = None

    def record(self, stream=None):
        _Event.clock += 1.0
        self.t = _Event.clock

    def query(self):
        return True

    def elapsed_time(self, other):
        if self.t is None or other.t is None:
            raise RuntimeError("event not recorded")
        return other.t - self.t


def _make(ModelRunner, monkeypatch):
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    return object.__new__(ModelRunner)


def _forward(runner, idle, *, emit=True):
    start, end = runner._rt_gpu_events()
    _Event.clock += idle
    start.record()
    _Event.clock += 10.0  # the forward's own work
    end.record()
    return runner._rt_gpu_idle() if emit else None


def test_gidle_is_the_previous_forwards_gap(ModelRunner, monkeypatch):
    runner = _make(ModelRunner, monkeypatch)
    # forward k starts after an idle of k ms (+1 ms for the record tick)
    got = [_forward(runner, idle) for idle in (5.0, 2.0, 3.0, 7.0, 0.0)]
    # Two forwards of warm-up, then each reports the gap before the one before it.
    assert got[:2] == [-1.0, -1.0]
    assert got[2:] == [3.0, 4.0, 8.0]


def test_gidle_unknown_while_pending(ModelRunner, monkeypatch):
    runner = _make(ModelRunner, monkeypatch)
    for idle in (1.0, 1.0, 1.0):
        _forward(runner, idle)
    monkeypatch.setattr(_Event, "query", lambda self: False)
    assert _forward(runner, 1.0) == -1.0


def test_gidle_survives_an_unrecorded_event(ModelRunner, monkeypatch):
    runner = _make(ModelRunner, monkeypatch)
    for idle in (1.0, 1.0, 1.0):
        _forward(runner, idle)
    start, _ = runner._rt_gpu_events()
    start.record()  # a forward whose end was never recorded
    runner._rt_ev_ring[runner._rt_ev_idx][1].t = None
    _forward(runner, 1.0)
    assert _forward(runner, 1.0) == -1.0
