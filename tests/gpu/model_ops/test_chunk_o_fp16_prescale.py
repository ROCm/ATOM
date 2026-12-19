# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Regression tests for FP16 pre-scale overflow in fla_ops chunk_o kernels."""

import pytest
import torch

from atom.model_ops.fla_ops.chunk_fused import chunk_gated_delta_rule_fused
from atom.model_ops.fla_ops.chunk_o import chunk_fwd_o
from atom.model_ops.fla_ops.chunk_o_vk import chunk_fwd_o_vk

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires GPU"
)


def _make_fp16_overflow_inputs():
    """Inputs where |q @ k^T| = 65536 > FP16 max (65504) while scaled fits."""
    b, t, h, k, v = 1, 64, 2, 64, 64
    scale = k**-0.5
    q = torch.full((b, t, h, k), 32.0, dtype=torch.float16, device="cuda")
    k_t = torch.full((b, t, h, k), 32.0, dtype=torch.float16, device="cuda")
    v_t = torch.ones((b, t, h, v), dtype=torch.float16, device="cuda") * 1e-3
    # Trigger (+inf) * 0.0 = NaN if b_A overflows FP16 before scaling.
    v_t[:, 0, :, :] = 0.0
    return q, k_t, v_t, scale


def test_chunk_fwd_o_fp16_prescale_no_overflow():
    q, k, v, scale = _make_fp16_overflow_inputs()
    b, _, h, k_dim = q.shape
    h_state = torch.zeros(
        (b, 1, h, k_dim, v.shape[-1]), dtype=torch.float16, device="cuda"
    )
    o = chunk_fwd_o(q=q, k=k, v=v, h=h_state, g=None, scale=scale, chunk_size=64)
    assert torch.isfinite(o).all(), (
        f"chunk_fwd_o produced {(~torch.isfinite(o)).sum().item()} non-finite"
    )


def test_chunk_fwd_o_vk_fp16_prescale_no_overflow():
    q, k, v, scale = _make_fp16_overflow_inputs()
    b, _, h, k_dim = q.shape
    h_vk = torch.zeros(
        (b, 1, h, v.shape[-1], k_dim), dtype=torch.float16, device="cuda"
    )
    o = chunk_fwd_o_vk(q=q, k=k, v=v, h=h_vk, g=None, scale=scale, chunk_size=64)
    assert torch.isfinite(o).all(), (
        f"chunk_fwd_o_vk produced {(~torch.isfinite(o)).sum().item()} non-finite"
    )


def test_chunk_gated_delta_rule_fused_fp16_prescale_no_overflow():
    q, k, v, scale = _make_fp16_overflow_inputs()
    b, t, h, _ = q.shape
    g = torch.zeros((b, t, h), dtype=torch.float32, device="cuda")
    beta = torch.ones((b, t, h), dtype=torch.float32, device="cuda")
    o, _ = chunk_gated_delta_rule_fused(q=q, k=k, v=v, g=g, beta=beta, scale=scale)
    assert torch.isfinite(o).all(), (
        "chunk_gated_delta_rule_fused produced "
        f"{(~torch.isfinite(o)).sum().item()} non-finite"
    )
