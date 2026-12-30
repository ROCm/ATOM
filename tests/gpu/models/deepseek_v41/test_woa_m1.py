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
    # Touch every K column, with distinct coefficients in each quarter.
    # Unequal group magnitudes distinguish per-token from per-group scaling.
    cols = torch.arange(1024, device=x.device)
    for quarter, coefficient in enumerate((-1, 3, 2, -2)):
        weight[:, cols, quarter * 1024 + cols] = coefficient
    woa_m1_fp8(x, weight)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result, scale = woa_m1_fp8(x, weight)

    # Both first halves sum to 257. The second half subtracts 256 only
    # in column 0. Early BF16 rounding loses the 1 there, and skipping
    # the final BF16 rounding sets the peak to 257 instead of 256.
    rounding = torch.zeros_like(x)
    rounding[0, 0, :2] = -254
    rounding[0, 0, 1024:1026] = 1
    rounding[0, 0, 2048] = -128
    for row in (
        rounding,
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


@pytest.mark.arch("gfx942")
@pytest.mark.parametrize("peak", [2.0**-121, 2.0**-131])
def test_decode_woa_fp8_tiny_row_replay(peak):
    """The FP32 scale is representable, but its reciprocal overflows."""
    from atom.model_ops.deepseek_v41.woa_m1 import woa_m1_fp8

    x = torch.zeros((1, 2, 4096), dtype=torch.bfloat16, device="cuda")
    weight = x.new_zeros((2, 1024, 4096))
    weight[0, :3, 0] = x.new_tensor([1.0, -0.5, 0.25])
    woa_m1_fp8(x, weight)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result, scale = woa_m1_fp8(x, weight)

    x[0, 0, 0] = peak
    graph.replay()
    # Use the exact ratios here. The reference quantizer also takes a reciprocal.
    expected = torch.zeros_like(result, dtype=torch.float32)
    expected[0, :3] = expected.new_tensor([240.0, -120.0, 60.0])
    expected_scale = torch.tensor([[peak / 240.0]], dtype=torch.float32, device="cuda")
    torch.testing.assert_close(result.float(), expected, atol=0, rtol=0)
    torch.testing.assert_close(scale, expected_scale, atol=0, rtol=0)
