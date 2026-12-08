# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import pytest
import torch
import torch.nn.functional as F
from atomrl.lumen.ops import fused_swiglu as swiglu


def test_fused_swiglu_uses_aiter_main_forward(monkeypatch):
    x = torch.randn(2, 8, requires_grad=True)
    expected = torch.randn(2, 4)
    monkeypatch.setattr(swiglu, "_AITER_SWIGLU_FWD", lambda value: expected)

    result = swiglu.fused_swiglu(x)
    assert result is expected


def test_fused_swiglu_uses_aiter_main_backward(monkeypatch):
    x = torch.randn(2, 8, requires_grad=True)
    grad_output = torch.randn(2, 4)
    expected = torch.randn(2, 8)
    monkeypatch.setattr(swiglu, "_AITER_SWIGLU_BWD", lambda grad, value: expected)

    result = swiglu.fused_swiglu_backward(grad_output, x)
    assert result is expected


def test_fused_swiglu_pair_cpu_reference_and_gradients():
    gate = torch.randn(2, 8, requires_grad=True)
    up = torch.randn(2, 8, requires_grad=True)
    actual = swiglu.fused_swiglu_pair(gate, up)
    expected = F.silu(gate) * up

    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert gate.grad is not None
    assert up.grad is not None


def test_fused_swiglu_quant_bridge_accepts_the_output_tensor_only():
    from atomrl.lumen.models._swiglu_fp8_fuse import try_fused_swiglu_fp8

    assert try_fused_swiglu_fp8(torch.randn(2, 8)) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm GPU required")
def test_fused_swiglu_pair_gpu_forward_backward():
    gate_ref = torch.randn(
        8, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    up_ref = torch.randn(
        8, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    gate = gate_ref.detach().clone().requires_grad_(True)
    up = up_ref.detach().clone().requires_grad_(True)
    grad = torch.randn_like(gate)

    expected = F.silu(gate_ref) * up_ref
    actual = swiglu.fused_swiglu_pair(gate, up)
    expected.backward(grad)
    actual.backward(grad)

    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(gate.grad, gate_ref.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(up.grad, up_ref.grad, atol=2e-2, rtol=2e-2)
