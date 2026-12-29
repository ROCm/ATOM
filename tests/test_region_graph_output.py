# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Where a replayed eager region writes its result (ATOM_TOKEN_GRAPH_DIRECT_OUTPUT).

The next segment of a token graph reads a region's result from a buffer of its
own. A region that takes its result tensor from ``region_output`` writes it
there; any other result is copied there, as without the switch. Runs without a
GPU: the segment captures around the call are stubbed, the region call and its
replay are the real code.
"""

import contextlib

import pytest
import torch

from atom.utils import region_graph


@pytest.fixture
def recorder(monkeypatch):
    monkeypatch.setattr(region_graph._Recorder, "begin", lambda self: None)
    monkeypatch.setattr(region_graph._Recorder, "end", lambda self: None)
    monkeypatch.setattr(region_graph, "weak_ref_tensor", lambda t: t)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    recording = region_graph._Recorder(pool=None)
    monkeypatch.setattr(region_graph._local, "recorder", recording, raising=False)
    return recording


class Owner:
    def __init__(self):
        self.results = []

    @region_graph.eager_region()
    def writes_in_place(self, x):
        out = region_graph.region_output(x.shape, dtype=x.dtype, device=x.device)
        torch.add(x, 1, out=out)
        self.results.append(out)
        return out

    @region_graph.eager_region()
    def returns_a_view(self, x):
        out = region_graph.region_output((x.numel(),), dtype=x.dtype, device=x.device)
        torch.add(x.view(-1), 1, out=out)
        self.results.append(out)
        return out.view(x.shape)

    @region_graph.eager_region()
    def returns_a_transpose(self, x):
        out = region_graph.region_output(x.shape[::-1], dtype=x.dtype, device=x.device)
        torch.add(x.t(), 1, out=out)
        self.results.append(out)
        return out.t()

    @region_graph.eager_region()
    def asks_twice(self, x):
        parts = [
            region_graph.region_output(x.shape, dtype=x.dtype, device=x.device)
            for _ in range(2)
        ]
        torch.add(x, 1, out=parts[0])
        torch.add(x, 2, out=parts[1])
        self.results += parts
        return parts[0]

    @region_graph.eager_region()
    def returns_another(self, x):
        # no tensor of another size, dtype or device is the target
        row = region_graph.region_output((1, 4), dtype=x.dtype, device=x.device)
        ids = region_graph.region_output(x.shape, dtype=torch.int32, device=x.device)
        away = region_graph.region_output(x.shape, dtype=x.dtype, device="meta")
        assert away.is_meta
        self.results += [row, ids]
        row.fill_(7)
        ids.fill_(1)
        return x + row + ids


@pytest.mark.parametrize("direct", [False, True])
def test_a_replayed_region_writes_the_next_segments_buffer(
    recorder, monkeypatch, direct
):
    monkeypatch.setenv("ATOM_TOKEN_GRAPH_DIRECT_OUTPUT", "1" if direct else "0")
    owner, x = Owner(), torch.arange(8.0).view(2, 4)
    target = owner.writes_in_place(x)  # recorded: what the next segment reads
    assert target.data_ptr() != owner.results[0].data_ptr()
    x += 10
    recorder._steps[-1]()
    assert torch.equal(target, x + 1)
    assert (owner.results[1].data_ptr() == target.data_ptr()) is direct
    # a call outside a replay gets a tensor of its own
    region_graph._local.recorder = None
    assert owner.writes_in_place(x).data_ptr() != target.data_ptr()


def test_a_region_may_shape_the_buffer_its_own_way(recorder, monkeypatch):
    monkeypatch.setenv("ATOM_TOKEN_GRAPH_DIRECT_OUTPUT", "1")
    owner, x = Owner(), torch.arange(8.0).view(2, 4)
    target = owner.returns_a_view(x)
    x += 10
    recorder._steps[-1]()
    assert torch.equal(target, x + 1)
    assert owner.results[1].data_ptr() == target.data_ptr()


def test_a_result_of_another_layout_is_copied(recorder, monkeypatch):
    monkeypatch.setenv("ATOM_TOKEN_GRAPH_DIRECT_OUTPUT", "1")
    owner, x = Owner(), torch.arange(8.0).view(2, 4)
    target = owner.returns_a_transpose(x)
    assert not target.is_contiguous()
    x += 10
    recorder._steps[-1]()
    assert torch.equal(target, x + 1)
    assert owner.results[1].data_ptr() != target.data_ptr()


def test_the_buffer_is_handed_out_once(recorder, monkeypatch):
    monkeypatch.setenv("ATOM_TOKEN_GRAPH_DIRECT_OUTPUT", "1")
    owner, x = Owner(), torch.arange(8.0).view(2, 4)
    target = owner.asks_twice(x)
    recorder._steps[-1]()
    first, second = owner.results[2:]
    assert first.data_ptr() == target.data_ptr() != second.data_ptr()
    assert torch.equal(target, x + 1) and torch.equal(second, x + 2)


def test_a_result_the_region_allocated_is_copied(recorder, monkeypatch):
    monkeypatch.setenv("ATOM_TOKEN_GRAPH_DIRECT_OUTPUT", "1")
    owner, x = Owner(), torch.arange(8.0).view(2, 4)
    target = owner.returns_another(x)
    target.zero_()
    owner.results.clear()
    recorder._steps[-1]()
    assert torch.equal(target, x + 8)
    assert all(t.data_ptr() != target.data_ptr() for t in owner.results)
    # nor does the buffer the region left wait for a call outside a replay
    later = region_graph.region_output(x.shape, dtype=x.dtype, device=x.device)
    assert later.data_ptr() != target.data_ptr()
