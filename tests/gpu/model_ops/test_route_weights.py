# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Route rounding preserves the FP32 buffer and neighboring metadata."""

import pytest
import torch

from atom.model_ops.fused_moe.route_weights import round_route_weights_bf16_


@pytest.mark.parametrize("num_tokens", [0, 1, 31, 32, 33, 2048, 12288])
@pytest.mark.parametrize("suffix", [0, 1, 2])
def test_round_route_weights(num_tokens, suffix):
    # An offset microbatch in a slab with optional shared and EP columns.
    slab = torch.randn(num_tokens + 2, 8 + suffix, device="cuda", dtype=torch.float32)
    routed = slab[1:-1, :8]
    if num_tokens:
        routed[0, :4] = torch.tensor(
            [1.00390625, 1.49609375, 0.0, -0.0], device="cuda", dtype=torch.float32
        )
    expected = slab.clone()
    expected[1:-1, :8] = routed.bfloat16().float()
    round_route_weights_bf16_(routed)
    assert torch.equal(slab.view(torch.int32), expected.view(torch.int32))


def test_round_route_weights_strided_columns():
    slab = torch.randn(37, 20, device="cuda", dtype=torch.float32)
    routed = slab[1:-1, 1:17:2]
    routed[0, :3] = torch.tensor(
        [float("inf"), -float("inf"), float("nan")], device="cuda"
    )
    expected = slab.clone()
    expected[1:-1, 1:17:2] = routed.bfloat16().float()
    round_route_weights_bf16_(routed)
    torch.testing.assert_close(slab, expected, rtol=0, atol=0, equal_nan=True)


def test_round_route_weights_replay():
    slab = torch.randn(67, 10, device="cuda", dtype=torch.float32)
    routed = slab[1:-1, :8]
    round_route_weights_bf16_(routed)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        round_route_weights_bf16_(routed)
    for _ in range(3):
        slab.normal_()
        expected = slab.clone()
        expected[1:-1, :8] = routed.bfloat16().float()
        graph.replay()
        assert torch.equal(slab.view(torch.int32), expected.view(torch.int32))
