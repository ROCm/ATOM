# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Unit and GPU numerical tests for GemmaRMSNorm RDNA Triton fallback."""

import logging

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
        ("", False),
        (None, False),
    ],
)
def test_gemma_rmsnorm_hip_supported_four_arch_matrix(
    monkeypatch, caplog, arch, expected_hip_supported
):
    from aiter.jit.utils import chip_info

    monkeypatch.setattr(ln, "_GEMMA_RMSNORM_HIP_SUPPORTED", None)
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: arch)
    with caplog.at_level(logging.WARNING, logger="atom"):
        assert ln._gemma_rmsnorm_hip_supported() is expected_hip_supported
        # Second call hits cached bool and must not re-emit any warning.
        assert ln._gemma_rmsnorm_hip_supported() is expected_hip_supported
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    if not isinstance(arch, str) or not arch:
        assert len(warnings) == 1
        assert "falling back to Triton" in warnings[0].message
    else:
        assert warnings == []


def test_gemma_rmsnorm_hip_supported_defaults_to_triton_on_probe_error(
    monkeypatch, caplog
):
    from aiter.jit.utils import chip_info

    def _boom():
        raise OSError("rocminfo unavailable")

    monkeypatch.setattr(ln, "_GEMMA_RMSNORM_HIP_SUPPORTED", None)
    monkeypatch.setattr(chip_info, "get_gfx_runtime", _boom)
    with caplog.at_level(logging.WARNING, logger="atom"):
        assert ln._gemma_rmsnorm_hip_supported() is False
        # Second call hits cached bool and warns only once.
        assert ln._gemma_rmsnorm_hip_supported() is False
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "rocminfo unavailable" in warnings[0].message
    assert "falling back to Triton" in warnings[0].message


def test_gemma_rmsnorm_init_primes_arch_probe_for_torch_compile(monkeypatch):
    """__init__ primes _gemma_rmsnorm_hip_supported so torch.compile never
    invokes get_gfx_runtime() inside a traced forward frame (CDNA or RDNA)."""
    from aiter.jit.utils import chip_info

    # 1) RDNA path under real torch.compile(fullgraph=True)
    probe_calls = []

    def _probe_rdna():
        probe_calls.append("rdna")
        return "gfx1201"

    monkeypatch.setattr(ln, "_GEMMA_RMSNORM_HIP_SUPPORTED", None)
    monkeypatch.setattr(chip_info, "get_gfx_runtime", _probe_rdna)
    norm = ln.GemmaRMSNorm(256, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
    assert probe_calls == ["rdna"]

    x = torch.randn((8, 256), device="cuda", dtype=torch.bfloat16)
    compiled = torch.compile(norm, fullgraph=True)
    got = compiled(x)
    ref = ln.GemmaRMSNorm.forward_static(
        norm.weight.data, norm.variance_epsilon, x, None
    )
    torch.testing.assert_close(got, ref, atol=2e-2, rtol=1e-2)
    assert probe_calls == ["rdna"]

    # 2) Simulated CDNA path under torch.compile(fullgraph=True): probe runs in
    # __init__, and Dynamo traces the HIP dispatch branch with 0 graph breaks.
    cdna_calls = []

    def _probe_cdna():
        cdna_calls.append("gfx950")
        return "gfx950"

    @torch.library.custom_op("atom_test::fake_gemma_hip", mutates_args=("q_out",))
    def _fake_gemma_hip(q: torch.Tensor, q_out: torch.Tensor) -> None:
        q_out.copy_(q)

    def _fake_hip_wrapper(**kwargs):
        _fake_gemma_hip(kwargs["q"], kwargs["q_out_unquantized"])

    monkeypatch.setattr(ln, "_GEMMA_RMSNORM_HIP_SUPPORTED", None)
    monkeypatch.setattr(chip_info, "get_gfx_runtime", _probe_cdna)
    monkeypatch.setattr(ln, "fused_qk_rmsnorm_group_quant", _fake_hip_wrapper)
    norm = ln.GemmaRMSNorm(256, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
    assert cdna_calls == ["gfx950"]

    x = torch.randn((8, 256), device="cuda", dtype=torch.bfloat16)
    compiled = torch.compile(norm, fullgraph=True)
    got = compiled(x)
    torch.testing.assert_close(got, x)
    assert cdna_calls == ["gfx950"]


def test_gemma_rmsnorm_routes_to_triton_across_all_entry_points_on_rdna(monkeypatch):
    monkeypatch.setattr(ln, "_gemma_rmsnorm_hip_supported", lambda: False)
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

    # GemmaRMSNorm.forward_cuda
    out = norm.forward_cuda(x)
    assert out.shape == (2, 4, 64)
    assert calls[-1] == ("nores", (8, 64), 1e-6)

    out_r, res_out = norm.forward_cuda(x, r)
    assert out_r.shape == (2, 4, 64)
    assert res_out.shape == (2, 4, 64)
    assert calls[-1] == ("res", (8, 64), (8, 64), 1e-6)

    # Direct gemma_rms_norm() and add_rms_norm(..., gemma_norm=True)
    out_direct = ln.gemma_rms_norm(x, None, norm.weight.data, 1e-6)
    assert out_direct.shape == (2, 4, 64)
    assert calls[-1] == ("nores", (8, 64), 1e-6)

    out_add, res_add = ln.add_rms_norm(x, r, norm.weight.data, 1e-6, gemma_norm=True)
    assert out_add.shape == (2, 4, 64)
    assert res_add.shape == (2, 4, 64)
    assert calls[-1] == ("res", (8, 64), (8, 64), 1e-6)


def test_gemma_rmsnorm_forward_cuda_preserves_cdna_hip_path(monkeypatch):
    monkeypatch.setattr(ln, "_gemma_rmsnorm_hip_supported", lambda: True)
    seen = []

    def fake_hip(**kwargs):
        seen.append(kwargs)

    monkeypatch.setattr(ln, "fused_qk_rmsnorm_group_quant", fake_hip)

    norm = ln.GemmaRMSNorm(64, eps=1e-6)
    x = torch.zeros((4, 64), dtype=torch.bfloat16)
    out = norm.forward_cuda(x)
    assert out.shape == (4, 64)
    assert len(seen) == 1
    assert seen[0]["gemma_norm"] is True
    assert seen[0]["q_residual"] is None


def test_gemma_rmsnorm_per_group_fp8_fails_fast_on_rdna(monkeypatch):
    monkeypatch.setattr(ln, "_gemma_rmsnorm_hip_supported", lambda: False)
    norm = ln.GemmaRMSNorm(128, eps=1e-6)
    norm.use_fused_quant = True
    norm.per_token_quant = False
    x = torch.zeros((4, 128), dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match="v_pk_mul_f32"):
        norm._forward_fused_fp8(x)
    with pytest.raises(NotImplementedError, match="v_pk_mul_f32"):
        ln.rms_norm_per_group_fp8_quant(
            x,
            None,
            norm.weight,
            1e-6,
            group_size=128,
            transpose_scale=False,
            emit_bf16=False,
            gemma_norm=True,
        )
    r = torch.zeros_like(x)
    with pytest.raises(NotImplementedError, match="v_pk_mul_f32"):
        ln.add_rms_norm_per_token_fp8_quant(
            x,
            r,
            norm.weight,
            1e-6,
            emit_bf16=False,
            gemma_norm=True,
        )


@pytest.mark.parametrize("shape", [(16, 256), (16, 4096), (2, 8, 256), (2, 8, 4096)])
@pytest.mark.parametrize("with_residual", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_gemma_rmsnorm_triton_kernel_matches_forward_static(
    monkeypatch, shape, with_residual, dtype
):
    """Run the real Triton kernel on GPU against GemmaRMSNorm.forward_static."""
    monkeypatch.setattr(ln, "_gemma_rmsnorm_hip_supported", lambda: False)
    hidden = shape[-1]
    torch.manual_seed(0)
    norm = ln.GemmaRMSNorm(hidden, eps=1e-6).to(device="cuda", dtype=dtype)
    norm.weight.data.normal_(mean=0.0, std=0.2)
    x = torch.randn(shape, device="cuda", dtype=dtype)
    residual = torch.randn(shape, device="cuda", dtype=dtype) if with_residual else None

    got = norm.forward_cuda(x, residual)
    ref = ln.GemmaRMSNorm.forward_static(
        norm.weight.data, norm.variance_epsilon, x, residual
    )

    atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    rtol = 1e-2 if dtype == torch.bfloat16 else 5e-3
    if with_residual:
        got_y, got_r = got
        ref_y, ref_r = ref
        torch.testing.assert_close(got_r, ref_r.to(dtype), atol=atol, rtol=rtol)
        torch.testing.assert_close(got_y, ref_y, atol=atol, rtol=rtol)
    else:
        torch.testing.assert_close(got, ref, atol=atol, rtol=rtol)


@pytest.mark.parametrize("with_residual", [False, True])
def test_gemma_rmsnorm_triton_non_contiguous_and_empty_batch(
    monkeypatch, with_residual
):
    """Verify non-unit inner stride inputs and empty (M == 0) batches."""
    monkeypatch.setattr(ln, "_gemma_rmsnorm_hip_supported", lambda: False)
    torch.manual_seed(11)
    norm = ln.GemmaRMSNorm(256, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
    norm.weight.data.normal_(mean=0.0, std=0.2)

    # Non-contiguous transpose where stride(-1) != 1
    x_nc = torch.randn((256, 12), device="cuda", dtype=torch.bfloat16).transpose(0, 1)
    assert x_nc.stride(-1) != 1
    r_nc = (
        torch.randn((256, 12), device="cuda", dtype=torch.bfloat16).transpose(0, 1)
        if with_residual
        else None
    )
    got = ln.gemma_rms_norm(x_nc, r_nc, norm.weight.data, norm.variance_epsilon)
    ref = ln.GemmaRMSNorm.forward_static(
        norm.weight.data, norm.variance_epsilon, x_nc, r_nc
    )
    if with_residual:
        torch.testing.assert_close(got[1], ref[1], atol=2e-2, rtol=1e-2)
        torch.testing.assert_close(got[0], ref[0], atol=2e-2, rtol=1e-2)
    else:
        torch.testing.assert_close(got, ref, atol=2e-2, rtol=1e-2)

    # Empty batch (M == 0) early return
    x_empty = torch.empty((0, 256), device="cuda", dtype=torch.bfloat16)
    r_empty = (
        torch.empty((0, 256), device="cuda", dtype=torch.bfloat16)
        if with_residual
        else None
    )
    got_empty = ln.gemma_rms_norm(
        x_empty, r_empty, norm.weight.data, norm.variance_epsilon
    )
    if with_residual:
        assert got_empty[0].shape == (0, 256) and got_empty[1].shape == (0, 256)
    else:
        assert got_empty.shape == (0, 256)


@pytest.mark.parametrize("write_bf16", [False, True])
@pytest.mark.parametrize("with_residual", [False, True])
def test_gemma_rmsnorm_per_token_fp8_on_gpu(monkeypatch, write_bf16, with_residual):
    """Verify per-token _forward_fused_fp8 uses Triton norm + per-token FP8 quant."""
    from aiter import QuantType, get_hip_quant
    from aiter.utility.dtypes import fp8 as aiter_fp8

    monkeypatch.setattr(ln, "_gemma_rmsnorm_hip_supported", lambda: False)
    torch.manual_seed(7)
    norm = ln.GemmaRMSNorm(4096, eps=1e-6, write_bf16=write_bf16).to(
        device="cuda", dtype=torch.bfloat16
    )
    norm.weight.data.normal_(mean=0.0, std=0.2)
    norm.use_fused_quant = True
    norm.per_token_quant = True

    x = torch.randn((16, 4096), device="cuda", dtype=torch.bfloat16)
    r = (
        torch.randn((16, 4096), device="cuda", dtype=torch.bfloat16)
        if with_residual
        else None
    )

    out = norm._forward_fused_fp8(x, r)
    ref_n = ln.GemmaRMSNorm.forward_static(
        norm.weight.data, norm.variance_epsilon, x, r
    )
    if with_residual:
        out_fp8, out_scale, out_bf16, res_out = out
        ref_y, ref_r = ref_n
        torch.testing.assert_close(res_out, ref_r, atol=1e-2, rtol=1e-2)
    else:
        out_fp8, out_scale, out_bf16 = out
        ref_y = ref_n

    ref_fp8, ref_scale = get_hip_quant(QuantType.per_Token)(
        ref_y, quant_dtype=aiter_fp8
    )
    assert out_fp8.dtype == aiter_fp8
    assert out_scale.shape == (16, 1)
    torch.testing.assert_close(
        out_fp8.float() * out_scale.float(),
        ref_fp8.float() * ref_scale.float(),
        atol=5e-2,
        rtol=2e-2,
    )
    if write_bf16:
        torch.testing.assert_close(out_bf16, ref_y, atol=2e-2, rtol=1e-2)
    else:
        assert out_bf16 is None
