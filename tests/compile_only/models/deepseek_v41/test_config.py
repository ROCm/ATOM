# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""V4.1's published quantization block through the parser that resolves AITER
quant types, without a GPU; the FP4 PTPC config is checked in
tests/gpu/models/deepseek_v41/test_config.py, the rest of the config in
tests/models/deepseek_v41/test_config.py."""

import json

from atom.quant_spec import get_quant_parser
from tests.models.deepseek_v41.reference import FIXTURES


def test_the_published_block_parses_to_the_group32_spec():
    """The parser resolves AITER quant types, so it needs the runtime."""
    raw_config = json.loads((FIXTURES / "config.json").read_text())
    parsed = get_quant_parser("fp8").parse(raw_config["quantization_config"])
    assert parsed.global_spec.quant_type.name == "per_1x32"
    assert parsed.global_spec.weight_block_size == (32, 32)
    for shape, expected in [
        ([1, 32], "per_1x32"),
        ([1, 128], "per_1x128"),
        ([128, 128], "per_1x128"),
    ]:
        cfg = {**raw_config["quantization_config"], "weight_block_size": shape}
        assert (
            get_quant_parser("fp8").parse(cfg).global_spec.quant_type.name == expected
        )
