# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""V4.1's FP4 PTPC quantization config, and its BF16 routed experts, through the
AITER quant types; the
published block's parse, which needs no GPU, is in
tests/compile_only/models/deepseek_v41/test_config.py, the rest of the config
in tests/models/deepseek_v41/test_config.py."""

import json

from atom.models.deepseek_v41.config import normalize_hf_config
from tests.models.deepseek_v41.reference import FIXTURES, fp4ptpc_config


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


def test_bf16_routed_experts_run_unquantized():
    """Only the routed experts change: the shared expert keeps the native
    FP8 spec."""
    from aiter import QuantType

    from atom.models.deepseek_v4 import make_v4_quant_config

    raw_config = json.loads((FIXTURES / "config.json").read_text())
    bf16 = {**raw_config["quantization_config"], "expert_dtype": "bf16"}
    config = normalize_hf_config({**raw_config, "quantization_config": bf16})
    quant = make_v4_quant_config(config)
    assert quant.get_layer_quant_config("layers.0.ffn.experts").quant_type == (
        QuantType.No
    )
    shared = quant.get_layer_quant_config("layers.0.ffn.shared_experts.w1")
    native = make_v4_quant_config(normalize_hf_config(raw_config))
    assert native.get_layer_quant_config("layers.0.ffn.experts").quant_type == (
        QuantType.per_1x32
    )
    assert shared == native.get_layer_quant_config("layers.0.ffn.shared_experts.w1")
