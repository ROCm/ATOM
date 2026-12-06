# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Exercise the host-side conditional graph dispatch without a device."""

import gc
import weakref

from aiter_stub import atom_without_aiter


def test_conditional_region_replays_graph_or_uses_current_step(monkeypatch):
    with atom_without_aiter() as load:
        graph = load("atom.utils.region_graph")

        class Step:
            pass

        replayed = []

        class DeviceGraph:
            def capture_begin(self, **kwargs):
                pass

            def capture_end(self):
                pass

            def replay(self):
                replayed.append(self)

        monkeypatch.setattr(graph.torch.cuda, "CUDAGraph", DeviceGraph)
        active = True
        current = Step()
        capture_step = weakref.ref(current)
        calls = []

        @graph.conditional_region(lambda: active, live=lambda: {"step": current})
        def region(step):
            calls.append(weakref.ref(step))

        segments, _ = graph._record_segments(region, current)
        assert calls == [capture_step]
        current = Step()
        gc.collect()
        assert capture_step() is None

        segments.replay()
        graph_path = replayed.copy()
        assert len(graph_path) == 3
        assert len(calls) == 1

        replayed.clear()
        active = False
        segments.replay()
        assert replayed == [graph_path[0], graph_path[-1]]
        assert [ref() for ref in calls] == [None, current]

        replayed.clear()
        active = True
        segments.replay()
        assert replayed == graph_path
        assert len(calls) == 2
