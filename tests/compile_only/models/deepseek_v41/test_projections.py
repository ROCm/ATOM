# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Projection contracts on CPU tensors, without a GPU; the small-chunk,
batched-decode and graph-replay contracts are in
tests/gpu/models/deepseek_v41/test_projections.py."""

import torch
import torch.nn.functional as F

from atom.model_ops.deepseek_v41.projections import (
    grouped_output_projection,
    hc_projection,
)


def test_cpu_projections_preserve_native_arithmetic():
    torch.manual_seed(2)
    hidden = torch.randn(1, 2, 2, 128, dtype=torch.bfloat16)
    weight = torch.randn(2, 32, 128, dtype=torch.bfloat16)
    coefficients = torch.randn(1, 2, 128) * 1e-8
    fn = torch.randn(24, 128)
    assert torch.equal(
        grouped_output_projection(hidden, weight),
        torch.einsum("bsgd,grd->bsgr", hidden, weight),
    )
    assert torch.equal(hc_projection(coefficients, fn), F.linear(coefficients, fn))
