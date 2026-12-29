# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What a token graph's recording keeps of an eager region's arguments.

A replay calls the region with the arguments its ``live`` reads afresh and
the rest as recorded. DeepSeek-V4.1's regions take the step live; a recording
that kept the recorded step kept that bucket's step tables alive beside the
shared graph pool, one set per bucket. Runs without a GPU: the segment
captures around the call are stubbed; the region call, what is recorded of
it and its replay are the real code.
"""

import contextlib
import gc
import weakref

import pytest
import torch

from atom.utils import region_graph

# What the live step reads at the time: the recorded forward's step, then
# the step being served.
LIVE = {}


class Step:
    def __init__(self, name):
        self.name = name


class Owner:
    def __init__(self):
        self.calls = []

    @region_graph.eager_region(live=lambda: {"step": LIVE["step"]})
    def takes_step_live(self, step, scale):
        self.calls.append((step.name, scale))

    @region_graph.eager_region()
    def takes_nothing_live(self, step, scale):
        self.calls.append((step.name, scale))


@pytest.fixture
def recorder(monkeypatch):
    monkeypatch.setattr(region_graph._Recorder, "begin", lambda self: None)
    monkeypatch.setattr(region_graph._Recorder, "end", lambda self: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    recording = region_graph._Recorder(pool=None)
    monkeypatch.setattr(region_graph._local, "recorder", recording, raising=False)
    yield recording
    LIVE.clear()


def _record(owner, region):
    """One recorded call of ``region`` on a step that only the recording
    can still hold afterwards; a weak reference to that step."""
    step = LIVE["step"] = Step("recorded")
    getattr(owner, region)(step, 2.0)
    LIVE["step"] = Step("served")
    held = weakref.ref(step)
    del step
    gc.collect()
    return held


def test_a_recording_keeps_no_argument_its_region_takes_live(recorder):
    owner = Owner()
    held = _record(owner, "takes_step_live")
    assert held() is None
    recorder._steps[-1]()
    assert owner.calls == [("recorded", 2.0), ("served", 2.0)]


def test_a_region_without_live_arguments_replays_what_it_recorded(recorder):
    owner = Owner()
    held = _record(owner, "takes_nothing_live")
    assert held() is not None
    recorder._steps[-1]()
    assert owner.calls == [("recorded", 2.0), ("recorded", 2.0)]


@pytest.fixture
def forks(monkeypatch):
    """`side_stream` replaced by a spy: the streams a region forked to."""
    forked = []

    @contextlib.contextmanager
    def side_stream(stream):
        forked.append(stream)
        yield stream, None

    monkeypatch.setattr(region_graph.forward_context, "side_stream", side_stream)
    return forked


def test_a_main_stream_region_off_a_recording_is_a_direct_call(forks):
    """Nothing records and nothing forks: no fork context around the call,
    so a forward that records nothing pays no more than the method."""
    owner = Owner()
    owner.takes_nothing_live(Step("eager"), 1.0)

    @region_graph.eager_region(stream=lambda owner: None)
    def on_no_side_stream(owner, scale):
        owner.calls.append(("unforked", scale))

    on_no_side_stream(owner, 3.0)
    assert owner.calls == [("eager", 1.0), ("unforked", 3.0)]
    assert forks == []


def test_a_side_stream_region_off_a_recording_forks_as_side_stream_does(forks):
    side = object()

    @region_graph.eager_region(stream=lambda owner: side)
    def on_side_stream(owner):
        owner.calls.append("forked")

    owner = Owner()
    on_side_stream(owner)
    assert owner.calls == ["forked"] and forks == [side]


def test_a_later_pp_stages_received_tensors_are_token_graph_inputs(monkeypatch):
    """A pipeline stage after the first takes `IntermediateTensors`: its
    recording is keyed by their shapes and reads each from an input buffer of
    its own, which a replay fills from what the stage received."""
    from atom.models.utils import IntermediateTensors

    monkeypatch.setattr(region_graph, "graph_pool", lambda: "pool")
    monkeypatch.setattr(region_graph, "drain_nccl_works", lambda: None)

    def record(forward, *args, pool=None, **kwargs):
        output = forward(*args, **kwargs)
        return region_graph._Segments([], output), output

    monkeypatch.setattr(region_graph.TokenGraph, "_record", staticmethod(record))

    def received(value):
        return IntermediateTensors(
            {
                "hidden_states": torch.full((4, 2), value),
                "block_residual": torch.full((4, 1, 2), -value),
            }
        )

    ids = torch.zeros(4, dtype=torch.long)
    graph = region_graph.TokenGraph()
    graph.record(lambda ids, it: it["hidden_states"], (ids, received(1.0)))
    key = region_graph.TokenGraph.key((ids, received(2.0)), {})
    assert key == ((4,), (4, 1, 2), (4, 2))
    assert graph.has(key)

    graph.replay((ids, received(2.0)))
    held = graph.inputs(key)[1]
    assert torch.equal(held["hidden_states"], torch.full((4, 2), 2.0))
    assert torch.equal(held["block_residual"], torch.full((4, 1, 2), -2.0))


def test_a_permuted_input_keeps_its_strides_in_every_bucket(monkeypatch):
    """A block-major residual bank (`PPIpcReceiver._bank`) is a transposed dense
    tensor; a compiled forward checks the strides it was traced with, so each
    bucket's input keeps the strides of the tensor it records, over one storage."""
    monkeypatch.setattr(region_graph, "graph_pool", lambda: "pool")
    monkeypatch.setattr(region_graph, "drain_nccl_works", lambda: None)
    monkeypatch.setattr(
        region_graph.TokenGraph,
        "_record",
        staticmethod(
            lambda f, *a, pool=None, **k: (region_graph._Segments([], None), None)
        ),
    )

    def bank(rows, value):
        return torch.full((3, rows, 2), value).transpose(0, 1)

    graph = region_graph.TokenGraph()
    for rows in (6, 4):
        graph.record(lambda x: None, (bank(rows, 1.0),))
    graph.replay((bank(4, 2.0),))
    held = graph.inputs(((4, 3, 2),))[0]
    assert held.stride() == bank(4, 0.0).stride()
    assert torch.equal(held, bank(4, 2.0))


def test_a_recorded_later_stage_hands_back_its_intermediate_tensors():
    """A non-last pipeline stage's recording returns `IntermediateTensors`: the
    replay hands back the same keys over the same storage, none of it held."""
    from atom.models.utils import IntermediateTensors

    out = IntermediateTensors({"hidden_states": torch.ones(2, 4)})
    weak = region_graph._weak_output(out)
    assert isinstance(weak, IntermediateTensors)
    assert weak.tensors.keys() == out.tensors.keys()
    assert weak["hidden_states"].data_ptr() == out["hidden_states"].data_ptr()
    assert region_graph._weak_output(None) is None
