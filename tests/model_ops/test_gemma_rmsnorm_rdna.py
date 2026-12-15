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
    # Single-kernel Triton fuses FP32 norm -> FP8 directly (avoiding BF16
    # double-rounding), so ~1% of boundary elements may differ by 1 FP8 E4M3
    # ULP (12.5%) vs the 2-kernel BF16->FP8 ref while matching/beating its MAE.
    torch.testing.assert_close(
        out_scale.float(), ref_scale.float(), atol=1e-3, rtol=1e-2
    )
    dq_fused = out_fp8.float() * out_scale.float()
    dq_ref = ref_fp8.float() * ref_scale.float()
    cos = torch.nn.functional.cosine_similarity(
        dq_fused.flatten(), dq_ref.flatten(), dim=0
    )
    assert cos.item() > 0.9995, f"cos_sim too low: {cos.item()}"
    assert (dq_fused - ref_y.float()).abs().mean().item() <= (
        dq_ref - ref_y.float()
    ).abs().mean().item() + 1e-3
    if write_bf16:
        torch.testing.assert_close(out_bf16, ref_y, atol=2e-2, rtol=1e-2)
    else:
        assert out_bf16 is None


@pytest.mark.parametrize(
    ("arch", "expected"),
    [
        ("gfx942", False),
        ("gfx950", False),
        ("gfx1250", False),
        ("gfx1100", False),
        ("gfx1201", True),
    ],
)
def test_rdna4_fused_norm_arch_whitelist_excludes_cdna_and_rdna3(
    monkeypatch, arch, expected
):
    monkeypatch.setattr(ln, "_IS_RDNA4_FUSED_NORM_ARCH", None)
    monkeypatch.setattr("aiter.jit.utils.chip_info.get_gfx_runtime", lambda: arch)
    assert ln._is_rdna4_fused_norm_arch() is expected


def test_rdna4_probe_is_primed_in_both_constructors(monkeypatch):
    """Both RMSNormGated (BF16) and GemmaRMSNorm (PT-FP8) prime the probe in __init__ for torch.compile."""
    import aiter
    from aiter import QuantType
    from aiter.jit.utils import chip_info

    from atom.quant_spec import LayerQuantConfig

    # 1) RMSNormGated BF16 (quant_config=None) under torch.compile(fullgraph=True)
    rg_calls = []

    def _probe_rg():
        rg_calls.append("gfx1201")
        return "gfx1201"

    monkeypatch.setattr(ln, "_IS_RDNA4_FUSED_NORM_ARCH", None)
    monkeypatch.setattr(chip_info, "get_gfx_runtime", _probe_rg)
    rg = ln.RMSNormGated(128, eps=1e-6, group_size=None, norm_before_gate=True).to(
        device="cuda", dtype=torch.bfloat16
    )
    assert ln._IS_RDNA4_FUSED_NORM_ARCH is True
    assert rg_calls == ["gfx1201"]
    x_rg = torch.randn((4, 8, 128), device="cuda", dtype=torch.bfloat16)
    z_rg = torch.randn((4, 8, 128), device="cuda", dtype=torch.bfloat16)
    compiled_rg = torch.compile(rg, fullgraph=True)
    out_rg, s_rg = compiled_rg(x_rg, z_rg)
    assert s_rg is None and out_rg.shape == (4, 1024)
    assert rg_calls == ["gfx1201"]  # never re-probed inside Dynamo frame

    # 2) GemmaRMSNorm PT-FP8 under torch.compile(fullgraph=True)
    gn_calls = []

    def _probe_gn():
        gn_calls.append("gfx1201")
        return "gfx1201"

    monkeypatch.setattr(ln, "_GEMMA_RMSNORM_HIP_SUPPORTED", None)
    monkeypatch.setattr(ln, "_IS_RDNA4_FUSED_NORM_ARCH", None)
    monkeypatch.delenv("ATOM_FUSED_NORM_PER_TOKEN_QUANT", raising=False)
    monkeypatch.setattr(chip_info, "get_gfx_runtime", _probe_gn)
    qcfg = LayerQuantConfig(
        quant_type=QuantType.per_Token, quant_dtype=aiter.dtypes.fp8
    )
    norm_g = ln.GemmaRMSNorm(128, eps=1e-6, quant_config=qcfg).to(
        device="cuda", dtype=torch.bfloat16
    )
    assert ln._IS_RDNA4_FUSED_NORM_ARCH is True
    assert norm_g.use_fused_quant is True and norm_g.per_token_quant is True
    assert gn_calls == ["gfx1201"]
    x_gn = torch.randn((4, 128), device="cuda", dtype=torch.bfloat16)
    compiled_gn = torch.compile(norm_g, fullgraph=True)
    out_fp8, out_scale, _ = compiled_gn(x_gn)
    assert out_fp8.dtype == aiter.dtypes.fp8 and out_scale.shape == (4, 1)
    assert gn_calls == ["gfx1201"]  # never re-probed inside Dynamo frame


def test_gemma_rmsnorm_pt_fp8_default_on_gfx1201_and_env_override(monkeypatch):
    """Auto-enables on gfx1201 when unset, respects =0 override, stays off on CDNA."""
    import aiter
    from aiter import QuantType

    from atom.quant_spec import LayerQuantConfig

    qcfg = LayerQuantConfig(
        quant_type=QuantType.per_Token, quant_dtype=aiter.dtypes.fp8
    )

    # gfx1201 unset -> auto True
    monkeypatch.delenv("ATOM_FUSED_NORM_PER_TOKEN_QUANT", raising=False)
    monkeypatch.setattr(ln.envs, "ATOM_FUSED_NORM_PER_TOKEN_QUANT", False)
    monkeypatch.setattr(ln, "_IS_RDNA4_FUSED_NORM_ARCH", True)
    norm_auto = ln.GemmaRMSNorm(4096, eps=1e-6, quant_config=qcfg)
    assert norm_auto.use_fused_quant is True and norm_auto.per_token_quant is True

    # gfx1201 explicit =0 -> False (preserves BF16 return arity)
    monkeypatch.setenv("ATOM_FUSED_NORM_PER_TOKEN_QUANT", "0")
    monkeypatch.setattr(ln.envs, "ATOM_FUSED_NORM_PER_TOKEN_QUANT", False)
    norm_off = ln.GemmaRMSNorm(4096, eps=1e-6, quant_config=qcfg)
    assert norm_off.use_fused_quant is False and norm_off.per_token_quant is False

    # CDNA unset -> False
    monkeypatch.delenv("ATOM_FUSED_NORM_PER_TOKEN_QUANT", raising=False)
    monkeypatch.setattr(ln, "_IS_RDNA4_FUSED_NORM_ARCH", False)
    norm_cdna = ln.GemmaRMSNorm(4096, eps=1e-6, quant_config=qcfg)
    assert norm_cdna.use_fused_quant is False and norm_cdna.per_token_quant is False


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("hidden_size", [8, 128])
def test_gemma_rmsnorm_pt_fp8_strided_small_n_and_fp16(monkeypatch, dtype, hidden_size):
    """Compare strided/small-N/FP16 fused output against independent forward_static + FP32 ref."""
    import aiter
    from aiter import QuantType

    from atom.quant_spec import LayerQuantConfig

    monkeypatch.delenv("ATOM_FUSED_NORM_PER_TOKEN_QUANT", raising=False)
    monkeypatch.setattr(ln, "_IS_RDNA4_FUSED_NORM_ARCH", True)
    qcfg = LayerQuantConfig(
        quant_type=QuantType.per_Token, quant_dtype=aiter.dtypes.fp8
    )
    norm = ln.GemmaRMSNorm(hidden_size, eps=1e-6, quant_config=qcfg).to(
        device="cuda", dtype=dtype
    )
    torch.manual_seed(17)
    x_t = torch.randn((hidden_size, 12), device="cuda", dtype=dtype).transpose(0, 1)
    r_t = torch.randn((hidden_size, 12), device="cuda", dtype=dtype).transpose(0, 1)
    assert x_t.stride(-1) != 1 and r_t.stride(-1) != 1

    out_fp8, out_scale, _, res_out = norm(x_t, r_t)
    # Independent PyTorch reference via GemmaRMSNorm.forward_static
    ref_y, ref_res = ln.GemmaRMSNorm.forward_static(
        norm.weight, norm.variance_epsilon, x_t, r_t
    )
    torch.testing.assert_close(res_out, ref_res.to(dtype), atol=1e-3, rtol=1e-3)
    fp8_max = float(torch.finfo(aiter.dtypes.fp8).max)
    ref_scale = (
        ref_y.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-10) / fp8_max
    )
    torch.testing.assert_close(out_scale.float(), ref_scale, atol=2e-3, rtol=2e-2)
    dq = out_fp8.float() * out_scale.float()
    cos = torch.nn.functional.cosine_similarity(
        dq.flatten(), ref_y.float().flatten(), dim=0
    )
    assert cos.item() > 0.998, f"cos_sim too low: {cos.item()}"


@pytest.mark.parametrize("use_fp8", [False, True])
def test_rmsnorm_gated_zero_copy_strided_gpu(monkeypatch, use_fp8):
    import aiter
    from aiter import QuantType, get_hip_quant

    from atom.quant_spec import LayerQuantConfig

    monkeypatch.setattr(ln, "_IS_RDNA4_FUSED_NORM_ARCH", True)
    qcfg = (
        LayerQuantConfig(quant_type=QuantType.per_Token, quant_dtype=aiter.dtypes.fp8)
        if use_fp8
        else None
    )
    norm = ln.RMSNormGated(
        128, eps=1e-6, group_size=None, norm_before_gate=True, quant_config=qcfg
    ).to(device="cuda", dtype=torch.bfloat16)
    torch.manual_seed(11)
    x = torch.randn((16, 32, 128), device="cuda", dtype=torch.bfloat16)
    big_z = torch.randn((16, 12288), device="cuda", dtype=torch.bfloat16)
    z_strided = big_z[:, :4096].view(16, 32, 128)
    assert not z_strided.is_contiguous()

    ref_bf16, _ = norm.forward_native(x, z_strided)
    out, scale = norm(x, z_strided)
    if use_fp8:
        ref_fp8, ref_s = get_hip_quant(QuantType.per_Token)(
            ref_bf16, quant_dtype=aiter.dtypes.fp8
        )
        assert out.dtype == aiter.dtypes.fp8 and scale.shape == (16, 1)
        cos = torch.nn.functional.cosine_similarity(
            (out.float() * scale.float()).flatten(),
            (ref_fp8.float() * ref_s.float()).flatten(),
            dim=0,
        )
        assert cos.item() > 0.9995
    else:
        assert scale is None
        torch.testing.assert_close(out, ref_bf16, atol=2e-2, rtol=1e-2)


def test_rmsnorm_gated_guards_weight_numel_and_non_pow2_fallback(monkeypatch):
    """Mismatched weight size must raise (not silently truncate); non-pow2 H falls back."""
    monkeypatch.setattr(ln, "_IS_RDNA4_FUSED_NORM_ARCH", True)
    H, D = 4, 32
    norm_bad = ln.RMSNormGated(
        H * D, eps=1e-6, group_size=None, norm_before_gate=True
    ).to(device="cuda", dtype=torch.bfloat16)
    x = torch.randn((8, H, D), device="cuda", dtype=torch.bfloat16)
    z = torch.randn((8, H, D), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        norm_bad(x, z)

    norm_np2 = ln.RMSNormGated(D, eps=1e-6, group_size=None, norm_before_gate=True).to(
        device="cuda", dtype=torch.bfloat16
    )
    x3 = torch.randn((8, 3, D), device="cuda", dtype=torch.bfloat16)
    z3 = torch.randn((8, 3, D), device="cuda", dtype=torch.bfloat16)
    ref_out, _ = norm_np2.forward_native(x3, z3)
    out, scale = norm_np2(x3, z3)
    assert scale is None
    torch.testing.assert_close(out, ref_out, atol=0.0, rtol=0.0)
