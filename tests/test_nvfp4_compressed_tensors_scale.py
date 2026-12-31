# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""compressed-tensors' NVFP4 global scale against ATOM's dequantization one."""

import pytest
import torch
from aiter_stub import atom_under_stubs


@pytest.fixture
def quant_spec():
    with atom_under_stubs() as load:
        yield load("atom.quant_spec")


def test_compressed_tensors_global_scale_becomes_its_reciprocal(quant_spec):
    # MiniMax-M3.1-Flash, layer 3, expert 0, w1.
    scale = torch.tensor(15123.6923828125)
    converted = quant_spec.nvfp4_dequant_scale_from_compressed_tensors(scale, "e")
    assert converted.dtype == torch.float32
    torch.testing.assert_close(converted, 1.0 / scale)
    torch.testing.assert_close(
        quant_spec.nvfp4_dequant_scale_from_compressed_tensors(torch.tensor(1.0), "e"),
        torch.tensor(1.0),
    )


@pytest.mark.parametrize("value", [0.999, 1e-4, 0.0, -2.0, float("nan"), float("inf")])
def test_a_value_that_is_no_quantization_scale_is_refused(quant_spec, value):
    with pytest.raises(RuntimeError, match="layer.w1: .*not a quantization scale"):
        quant_spec.nvfp4_dequant_scale_from_compressed_tensors(
            torch.tensor(value), "layer.w1"
        )


def test_minimax_nvfp4_pack_quantized_experts_take_the_compressed_tensors_rule(
    quant_spec,
):
    parsed = quant_spec.GenericParser().parse(
        {
            "quant_method": "mxfp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [1, 32],
            "group_size": 16,
            "moe_quant_algo": "NVFP4",
            "moe_quant_format": "nvfp4-pack-quantized",
        }
    )
    assert parsed.routed_expert_spec.quant_dtype == quant_spec.NVFP4_DTYPE
    assert parsed.routed_expert_spec.quant_method == "compressed-tensors"
