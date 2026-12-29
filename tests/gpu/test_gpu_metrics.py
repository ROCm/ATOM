# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Device forward metrics on real device events and a captured graph; the
event lifecycle without a GPU is tests/test_gpu_metrics.py."""

import torch
from metrics_helpers import histogram_values_by_name
from test_gpu_metrics import batch

from atom.metrics.gpu import GPUForwardMetrics


def test_device_events_measure_graph_replay_on_a_nondefault_stream():
    metrics = GPUForwardMetrics(lambda: torch.cuda.Event(enable_timing=True))
    stream = torch.cuda.Stream()
    x = torch.ones((64, 64), device="cuda")
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            torch.mm(x, x)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = torch.mm(x, x)
    with torch.cuda.stream(stream), metrics.measure(batch()):
        graph.replay()
    # Synchronization is only in this test, never in the telemetry path.
    stream.synchronize()
    snapshot = histogram_values_by_name(metrics)
    assert len(metrics.pending) == 0
    assert snapshot["steps"]["buckets"][-1][1] == 1
    assert snapshot["steps"]["sum"] > 0
    assert output[0, 0].item() == 64
