# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import pytest
import torch

from atom.model_ops.quant_v4 import dequant_fp4_e2m1


@pytest.mark.parametrize("out_dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_dequant_fp4_byte_pairs(out_dtype):
    # Every packed byte crossed with every E8M0 scale, in a noncontiguous input.
    codes = torch.arange(256, dtype=torch.uint8)
    packed = codes[:, None].expand(256, 256).T
    scale = codes[:, None].expand(256, 16).view(torch.float8_e8m0fnu)
    nibbles = torch.stack((packed & 15, packed >> 4), dim=-1).long()
    magnitudes = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
    values = magnitudes[nibbles % 8]
    values = torch.where(nibbles > 8, -values, values)
    ref = (values.reshape(256, 16, 32) * scale.float().unsqueeze(-1)).reshape(256, 512)
    actual = dequant_fp4_e2m1(packed.view(torch.int8), scale, out_dtype=out_dtype)
    assert torch.equal(actual.view(torch.uint8), ref.to(out_dtype).view(torch.uint8))


def test_dequant_fp4_odd_block_and_scale_gradient():
    packed = torch.tensor([[[0x21, 0x43, 0x65]]], dtype=torch.int8)
    scale = torch.tensor([[[2.0, -3.0]]], requires_grad=True)
    out = dequant_fp4_e2m1(packed, scale, fp4_block_size=3, out_dtype=torch.float32)
    torch.testing.assert_close(
        out, torch.tensor([[[1.0, 2.0, 3.0, -6.0, -9.0, -12.0]]])
    )
    out.sum().backward()
    torch.testing.assert_close(scale.grad, torch.tensor([[[3.0, 9.0]]]))


def test_dequant_fp4_bf16_output_preserves_fp32_scale_gradient():
    packed = torch.tensor([[0x77]], dtype=torch.int8)
    scale = torch.ones(1, 1, requires_grad=True)
    out = dequant_fp4_e2m1(packed, scale, fp4_block_size=2)
    out.backward(torch.tensor([[1.0, 1.0 / 256]], dtype=torch.bfloat16))
    # Each nibble is 6. The sum of the contributions needs more than BF16 precision.
    assert scale.grad.item() == 6 + 6 / 256


@pytest.mark.parametrize("shape", [(0, 3, 16), (2, 0, 16), (2, 3, 0)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_dequant_fp4_empty_partition(shape, dtype):
    packed = torch.empty(shape, dtype=torch.int8)
    unpacked_width = shape[-1] * 2
    scale = torch.empty((*shape[:-1], unpacked_width // 32), dtype=torch.float32)
    actual = dequant_fp4_e2m1(packed, scale, out_dtype=dtype)
    assert actual.shape == (*shape[:-1], unpacked_width)
    assert actual.dtype == dtype
    assert actual.device == packed.device
