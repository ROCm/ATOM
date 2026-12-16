# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""V4.1's FP4 PTPC quantization config through the AITER quant types; the
published block's parse, which needs no GPU, is in
tests/compile_only/models/deepseek_v41/test_config.py, the rest of the config
in tests/models/deepseek_v41/test_config.py."""

from tests.models.deepseek_v41.reference import fp4ptpc_config


def test_fp4ptpc_keeps_online_quant_and_fp4_routed_experts():
    """The two readers the native contract is for: online quant (the routed
    experts' FP4 -> FP8) stays enabled, and V4's routed-expert detection still
    sees FP4 experts."""
    from aiter import QuantType

    from atom.models.deepseek_v4 import make_v4_quant_config

    ptpc = fp4ptpc_config()
    config = make_v4_quant_config(
        ptpc,
        online_quant_config={"layer_quant_config": {"*.ffn.experts*": "ptpc_fp8"}},
    )
    assert config.online_quant
    routed = config.get_layer_quant_config("layers.0.ffn.experts")
    assert routed.quant_type == QuantType.per_1x32
