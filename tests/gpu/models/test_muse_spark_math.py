# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""Muse Spark's post-load coefficients against its reference arithmetic. The
model module imports aiter; the helpers it is pinned to are checked on CPU in
tests/models/test_muse_spark_math.py."""

import torch

from atom.models.muse_spark.math_ops import muse_rms, residual_gate_coeffs
from atom.models.muse_spark.model import MuseResidualGate, MuseRMSNorm


def test_post_load_coefficients_are_bit_identical_to_the_per_step_ones():
    # The norm weights and the gate's alpha/beta are computed once after
    # loading; the forward outputs must not change by one bit.
    torch.manual_seed(2)
    x = torch.randn(3, 64, dtype=torch.bfloat16)
    stream = torch.randn(3, 64)
    for gain_center, input_scale in [(1.0, False), (1.0, True), (0.0, False)]:
        norm = MuseRMSNorm(64, 1e-5, gain_center, input_scale)
        norm.weight.data.copy_(torch.randn(64) * 0.01)
        w = (norm.weight.float() + gain_center).to(norm.weight.dtype)
        ref = muse_rms(w * x, None, 1e-5) if input_scale else muse_rms(x, w, 1e-5)
        norm.process_weights_after_loading()
        assert norm.effective_weight.dtype == torch.bfloat16
        assert torch.equal(norm.effective_weight, w)
        assert torch.equal(norm(x), ref)

    gate = MuseResidualGate(64, temperature=0.3)
    gate.gate.data.copy_(torch.randn(64))
    alpha, beta = residual_gate_coeffs(gate.gate, 0.3)
    gate.process_weights_after_loading()
    assert torch.equal(gate(stream, x), alpha * stream + beta * x.float())
