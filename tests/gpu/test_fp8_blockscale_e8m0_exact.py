# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""tests/test_fp8_blockscale_e8m0_exact.py's test at ``device="cuda"``, where the
old fp32 ``torch.ldexp`` build of an E8M0 scale was one ulp low (gfx950, torch
2.10 / ROCm 7.2.4); that file runs it on the CPU."""

import pytest
import test_fp8_blockscale_e8m0_exact as cpu_half


@pytest.mark.parametrize("top", [448.0, 256.0], ids=["exact", "rounded_up"])
def test_e8m0_block_scales_are_exact_powers_of_two(monkeypatch, top):
    cpu_half.test_e8m0_block_scales_are_exact_powers_of_two(monkeypatch, "cuda", top)
