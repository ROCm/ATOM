# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import pytest
import torch


@pytest.mark.arch("gfx942")
def test_decode_woa_fp8_graph():
    """Exercise both Split-K halves, one scale across groups and fresh GPU graph inputs."""
    from aiter.ops.quant import dynamic_per_token_scaled_quant

    from atom.model_ops.deepseek_v41.woa_m1 import woa_m1_fp8, woa_m1_supported_device

    # The kernel works on gfx942. Only the tuned 80-CU shape is dispatched.
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    assert woa_m1_supported_device() == (props.multi_processor_count == 80)
    x = torch.zeros((1, 2, 4096), dtype=torch.bfloat16, device="cuda")
    weight = torch.zeros((2, 1024, 4096), dtype=x.dtype, device=x.device)
    # Each output uses one value from either side of the K split. Unequal
    # group magnitudes distinguish the per-token scale from a per-group one.
    cols = torch.arange(1024, device=x.device)
    weight[:, cols, cols] = -1
    weight[:, cols, 2048 + cols] = 2
    woa_m1_fp8(x, weight)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result, scale = woa_m1_fp8(x, weight)

    for row in (
        torch.zeros_like(x),
        torch.arange(x.numel(), device=x.device).view_as(x) % 19,
    ):
        x.copy_(row)
        x[:, 1].mul_(4)
        graph.replay()
        expected = torch.bmm(x.transpose(0, 1), weight.transpose(1, 2)).reshape(1, 2048)
        expected_q, expected_s = torch.empty_like(result), torch.empty_like(scale)
        dynamic_per_token_scaled_quant(expected_q, expected, expected_s)
        torch.testing.assert_close(scale, expected_s, atol=0, rtol=0)
        if torch.count_nonzero(expected):
            assert torch.equal(result.view(torch.uint8), expected_q.view(torch.uint8))
        else:
            assert not result.float().count_nonzero()
