# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Unit tests for GemmaRMSNorm RDNA (gfx11*/gfx120*) Triton fallback routing."""

import sys
import types

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip(
        "atom.model_ops.layernorm imports aiter/triton, which needs a ROCm device",
        allow_module_level=True,
    )

import atom.model_ops.layernorm as ln


@pytest.mark.parametrize(
    ("arch", "expected_hip_supported"),
    [
        ("gfx942", True),
        ("gfx950", True),
        ("gfx1250", True),
        ("gfx1201", False),
        ("gfx1200", False),
        ("gfx1100", False),
    ],
)
def test_gemma_rmsnorm_hip_supported_four_arch_matrix(
    monkeypatch, arch, expected_hip_supported
):
    from aiter.jit.utils import chip_info

    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: arch)
    assert ln._gemma_rmsnorm_hip_supported() is expected_hip_supported


def test_gemma_rmsnorm_forward_cuda_routes_to_triton_on_rdna(monkeypatch):
    monkeypatch.setattr(ln, "_GEMMA_RMSNORM_USE_TRITON", True)
    calls = []

    def fake_nores(x_2d, weight, eps):
        calls.append(("nores", tuple(x_2d.shape), eps))
        return x_2d + 1.0

    def fake_res(x_2d, weight, residual_2d, eps):
        calls.append(("res", tuple(x_2d.shape), tuple(residual_2d.shape), eps))
        return x_2d + residual_2d, residual_2d + 2.0

    monkeypatch.setattr(ln, "_triton_gemma_rmsnorm_nores", fake_nores)
    monkeypatch.setattr(ln, "_triton_gemma_rmsnorm_res", fake_res)

    norm = ln.GemmaRMSNorm(64, eps=1e-6)
    x = torch.zeros((2, 4, 64), dtype=torch.bfloat16)
    r = torch.ones((2, 4, 64), dtype=torch.bfloat16)

    out = norm.forward_cuda(x)
    assert out.shape == (2, 4, 64)
    assert calls[-1] == ("nores", (8, 64), 1e-6)

    out_r, res_out = norm.forward_cuda(x, r)
    assert out_r.shape == (2, 4, 64)
    assert res_out.shape == (2, 4, 64)
    assert calls[-1] == ("res", (8, 64), (8, 64), 1e-6)


def test_gemma_rmsnorm_forward_cuda_preserves_cdna_hip_path(monkeypatch):
    monkeypatch.setattr(ln, "_GEMMA_RMSNORM_USE_TRITON", False)
    seen = []

    fake_mod = types.ModuleType("aiter.ops.fused_qk_rmsnorm_group_quant")

    def fake_hip(**kwargs):
        seen.append(kwargs)

    fake_mod.fused_qk_rmsnorm_group_quant = fake_hip
    monkeypatch.setitem(sys.modules, "aiter.ops.fused_qk_rmsnorm_group_quant", fake_mod)

    norm = ln.GemmaRMSNorm(64, eps=1e-6)
    x = torch.zeros((4, 64), dtype=torch.bfloat16)
    out = norm.forward_cuda(x)
    assert out.shape == (4, 64)
    assert len(seen) == 1
    assert seen[0]["gemma_norm"] is True
    assert seen[0]["q_residual"] is None


def test_gemma_rmsnorm_per_group_fp8_fails_fast_on_rdna(monkeypatch):
    monkeypatch.setattr(ln, "_GEMMA_RMSNORM_USE_TRITON", True)
    norm = ln.GemmaRMSNorm(128, eps=1e-6)
    norm.use_fused_quant = True
    norm.per_token_quant = False
    x = torch.zeros((4, 128), dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match="v_pk_mul_f32"):
        norm._forward_fused_fp8(x)
