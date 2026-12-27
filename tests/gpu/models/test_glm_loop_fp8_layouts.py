# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""How the shared DeepSeek layers read GLM-5.4's MXFP8 checkpoint, one E8M0
scale per 1x32 block, beside the FP8 one of 128x128 blocks. The model module
imports aiter's GPU kernels, so it is imported at use."""

import torch


def test_the_indexer_key_projection_reads_a_one_byte_scale():
    """The MXFP8 checkpoint stores ``indexer.wk`` with an E8M0 exponent for
    every 1x32 block, the FP8 one with an fp32 scale for every 128x128 block."""
    from atom.models.deepseek_v2 import _dequant_fp8_block_to_bf16

    codes = torch.randint(0, 120, (128, 256), dtype=torch.uint8)
    weight = codes.view(torch.float8_e4m3fn)
    exponents = torch.randint(118, 127, (128, 8), dtype=torch.uint8)
    want = weight.float() * torch.exp2(exponents.float() - 127).repeat_interleave(32, 1)
    got = _dequant_fp8_block_to_bf16(weight, exponents)
    assert got.dtype == torch.bfloat16
    assert torch.equal(got, want.bfloat16())

    scale = torch.tensor([[0.5, 0.25]])
    want = weight.float() * scale.repeat_interleave(128, 1)
    assert torch.equal(_dequant_fp8_block_to_bf16(weight, scale), want.bfloat16())


def test_the_fused_norm_leaves_a_1x32_projection_to_quantize_its_input():
    from aiter import QuantType, dtypes

    from atom.models.deepseek_v2 import _fused_qk_norm_output

    assert _fused_qk_norm_output(dtypes.fp8, QuantType.per_1x32) == (
        torch.bfloat16,
        None,
    )
    for kept in (
        (dtypes.fp8, QuantType.per_1x128),
        (dtypes.fp8, QuantType.per_Token),
        (dtypes.fp4x2, QuantType.per_1x32),
        (torch.bfloat16, None),
    ):
        assert _fused_qk_norm_output(*kept) == kept
