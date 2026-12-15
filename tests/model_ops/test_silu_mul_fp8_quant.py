# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""GPU numerical and contract tests for single-pass SiluAndMul per-token FP8."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip(
        "atom.model_ops.activation imports aiter/triton, which needs a ROCm device",
        allow_module_level=True,
    )

import triton
from aiter import QuantType

from atom.model_ops.activation import (
    _ACT_FP8_DTYPE,
    _ACT_FP8_MAX,
    _ACT_FP8_MIN,
    SiluAndMul,
    _silu_mul_pt_fp8_fake,
    _silu_mul_pt_fp8_triton_kernel,
    silu_mul_fp8_per_token_quant,
)
from atom.quant_spec import LayerQuantConfig


@pytest.mark.parametrize("N", [8, 1024, 4096, 12288, 20480])
@pytest.mark.parametrize("M", [0, 1, 16, 128])
def test_silu_mul_fp8_single_pass_matches_two_pass_and_ref(M, N):
    torch.manual_seed(42)
    x = torch.randn((M, 2 * N), device="cuda", dtype=torch.bfloat16)
    q1, s1 = silu_mul_fp8_per_token_quant(x)
    assert q1.shape == (M, N) and q1.dtype == _ACT_FP8_DTYPE
    assert s1.shape == (M, 1) and s1.dtype == torch.float32
    if M == 0:
        return

    q2 = torch.empty((M, N), dtype=_ACT_FP8_DTYPE, device=x.device)
    s2 = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    bn2 = 4096 if N >= 4096 else max(16, triton.next_power_of_2(N))
    _silu_mul_pt_fp8_triton_kernel[(M,)](
        x,
        q2,
        s2,
        x.stride(0),
        q2.stride(0),
        N,
        BLOCK_N=bn2,
        SINGLE_PASS=False,
        FP8_MAX=_ACT_FP8_MAX,
        FP8_MIN=_ACT_FP8_MIN,
        num_warps=8,
    )
    torch.testing.assert_close(q1.float(), q2.float(), atol=0.0, rtol=0.0)
    torch.testing.assert_close(s1, s2, atol=0.0, rtol=0.0)

    g, u = x[:, :N].float(), x[:, N:].float()
    v = g * torch.sigmoid(g) * u
    ref_s = v.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10) / _ACT_FP8_MAX
    ref_q = (v * (1.0 / ref_s)).clamp(_ACT_FP8_MIN, _ACT_FP8_MAX).to(_ACT_FP8_DTYPE)
    cos = torch.nn.functional.cosine_similarity(
        (q1.float() * s1).flatten(), (ref_q.float() * ref_s).flatten(), dim=0
    )
    assert cos.item() > 0.99999


def test_silu_mul_fp8_3d_shape_strided_and_odd_width():
    x = torch.randn((2, 4, 2048), device="cuda", dtype=torch.bfloat16)
    fq, fs = _silu_mul_pt_fp8_fake(x)
    q, s = silu_mul_fp8_per_token_quant(x)
    assert q.shape == fq.shape == (2, 4, 1024)
    assert s.shape == fs.shape == (2, 4, 1)

    x_t = torch.randn((512, 16), device="cuda", dtype=torch.bfloat16).transpose(0, 1)
    assert x_t.stride(-1) != 1
    qt, st = silu_mul_fp8_per_token_quant(x_t)
    qc, sc = silu_mul_fp8_per_token_quant(x_t.contiguous())
    torch.testing.assert_close(qt.float(), qc.float(), atol=0.0, rtol=0.0)
    torch.testing.assert_close(st, sc, atol=0.0, rtol=0.0)

    with pytest.raises(ValueError, match="even last dim"):
        silu_mul_fp8_per_token_quant(
            torch.randn((4, 17), device="cuda", dtype=torch.bfloat16)
        )


def test_silu_and_mul_opt_in_preserves_legacy_caller_contract():
    class _FakeQC:
        def get_layer_quant_config(self, prefix):
            return LayerQuantConfig(
                quant_type=QuantType.per_Token, quant_dtype=_ACT_FP8_DTYPE
            )

    x = torch.randn((16, 24576), device="cuda", dtype=torch.bfloat16)
    mod_legacy = SiluAndMul(
        fused_quant=True, quant_config=_FakeQC(), prefix="mlp"
    ).cuda()
    out_legacy = mod_legacy(x)
    assert isinstance(out_legacy, torch.Tensor) and out_legacy.dtype == torch.bfloat16

    mod_optin = SiluAndMul(
        fused_quant=True,
        quant_config=_FakeQC(),
        prefix="mlp",
        fused_per_token_fp8=True,
    ).cuda()
    out_optin = mod_optin(x)
    assert isinstance(out_optin, tuple) and len(out_optin) == 2
    q, s = out_optin
    assert q.shape == (16, 12288) and q.dtype == _ACT_FP8_DTYPE
    assert s.shape == (16, 1) and s.dtype == torch.float32
