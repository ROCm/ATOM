# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A token graph's recording without a GPU: the captures of its segments are stubbed,
the calls of its eager regions and their replay are the real code."""

import contextlib

import torch


def recording(monkeypatch, region_graph):
    """A `_Recorder` of the module ``region_graph``, recording on this thread."""
    monkeypatch.setattr(region_graph._Recorder, "begin", lambda self: None)
    monkeypatch.setattr(region_graph._Recorder, "end", lambda self: None)
    monkeypatch.setattr(region_graph, "weak_ref_tensor", lambda t: t)
    # as it is, to have it back: a recording with the switch replaces it
    monkeypatch.setattr(region_graph, "region_output", region_graph.region_output)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    recorder = region_graph._Recorder(pool=None)
    monkeypatch.setattr(region_graph._local, "recorder", recorder, raising=False)
    return recorder


def replayed_in_place(monkeypatch, region_graph, region):
    """What the next segment reads of ``region``, a call of an eager region, once the
    call was recorded and replayed with ATOM_TOKEN_GRAPH_DIRECT_OUTPUT. The replay must
    have written it there itself: a result it copied there fails."""
    monkeypatch.setenv("ATOM_TOKEN_GRAPH_DIRECT_OUTPUT", "1")
    recorder = recording(monkeypatch, region_graph)
    target = region().fill_(3)
    region_graph._local.recorder = None
    (step,) = recorder._steps
    call, returned = step._fn, []
    step._fn = lambda **kwargs: returned.append(call(**kwargs)) or returned[-1]
    step()
    assert returned[0].data_ptr() == target.data_ptr()
    return target
