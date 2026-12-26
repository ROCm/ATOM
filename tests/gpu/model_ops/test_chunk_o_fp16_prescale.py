# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Regression tests for FP16 pre-scale overflow in fla_ops chunk_o kernels."""

import torch

from atom.model_ops.fla_ops.chunk_fused import chunk_gated_delta_rule_fused
from atom.model_ops.fla_ops.chunk_o import chunk_fwd_o
from atom.model_ops.fla_ops.chunk_o_vk import chunk_fwd_o_vk


def _make_fp16_overflow_inputs():
    """Inputs where |q @ k^T| = 65536 > FP16 max (65504) while scaled fits."""
    b, t, h, k, v = 1, 64, 2, 64, 64
    scale = k**-0.5
    q = torch.full((b, t, h, k), 32.0, dtype=torch.float16, device="cuda")
    k_t = torch.full((b, t, h, k), 32.0, dtype=torch.float16, device="cuda")
    v_t = torch.full((b, t, h, v), 1e-3, dtype=torch.float16, device="cuda")
    # Trigger (+inf) * 0.0 = NaN if b_A overflows FP16 before scaling.
    v_t[:, 0, :, :] = 0.0
    return q, k_t, v_t, scale


def _make_scale_gt_one_inputs():
    """Single-token inputs where scale=2.0 would overflow b_A*scale to inf."""
    b, t, h, k, v = 1, 1, 2, 64, 64
    scale = 2.0
    q = torch.full((b, t, h, k), 512.0, dtype=torch.float16, device="cuda")
    k_t = torch.full((b, t, h, k), 1.0, dtype=torch.float16, device="cuda")
    v_t = torch.full((b, t, h, v), 0.25, dtype=torch.float16, device="cuda")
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
    # q @ k^T = 64 * 8192 * 0.125 = 65536 > 65504, while k @ k^T = 1.0 keeps
    # the upstream triangular inverse exact and isolates the output cast.
    b, t, h, k_dim, v_dim = 1, 64, 2, 64, 64
    scale = k_dim**-0.5
    q = torch.full((b, t, h, k_dim), 8192.0, dtype=torch.float16, device="cuda")
    k = torch.full((b, t, h, k_dim), 0.125, dtype=torch.float16, device="cuda")
    v = torch.full((b, t, h, v_dim), 2**-10, dtype=torch.float16, device="cuda")
    v[:, 0, :, :] = 0.0
    g = torch.zeros((b, t, h), dtype=torch.float32, device="cuda")
    beta = torch.ones((b, t, h), dtype=torch.float32, device="cuda")
    o, _ = chunk_gated_delta_rule_fused(q=q, k=k, v=v, g=g, beta=beta, scale=scale)
    assert torch.isfinite(o).all(), (
        "chunk_gated_delta_rule_fused produced "
        f"{(~torch.isfinite(o)).sum().item()} non-finite"
    )
    torch.testing.assert_close(o[:, 0], torch.zeros_like(o[:, 0]), rtol=0, atol=1e-2)
    torch.testing.assert_close(
        o[:, 1:], torch.full_like(o[:, 1:], 8.0), rtol=1e-2, atol=1e-2
    )


def test_chunk_o_entries_fp16_scale_gt_one_no_overflow():
    q, k, v, scale = _make_scale_gt_one_inputs()
    b, t, h, k_dim = q.shape
    v_dim = v.shape[-1]
    expected = torch.full((b, t, h, v_dim), 16384.0, dtype=torch.float16, device="cuda")

    h_kv = torch.zeros((b, 1, h, k_dim, v_dim), dtype=torch.float16, device="cuda")
    o_kv = chunk_fwd_o(q=q, k=k, v=v, h=h_kv, g=None, scale=scale, chunk_size=64)
    assert torch.isfinite(o_kv).all()
    torch.testing.assert_close(o_kv, expected, rtol=1e-2, atol=1e-2)

    h_vk = torch.zeros((b, 1, h, v_dim, k_dim), dtype=torch.float16, device="cuda")
    o_vk = chunk_fwd_o_vk(q=q, k=k, v=v, h=h_vk, g=None, scale=scale, chunk_size=64)
    assert torch.isfinite(o_vk).all()
    torch.testing.assert_close(o_vk, expected, rtol=1e-2, atol=1e-2)

    g = torch.zeros((b, t, h), dtype=torch.float32, device="cuda")
    beta = torch.ones((b, t, h), dtype=torch.float32, device="cuda")
    o_fused, _ = chunk_gated_delta_rule_fused(
        q=q, k=k, v=v, g=g, beta=beta, scale=scale
    )
    assert torch.isfinite(o_fused).all()
    torch.testing.assert_close(o_fused, expected, rtol=1e-2, atol=1e-2)
