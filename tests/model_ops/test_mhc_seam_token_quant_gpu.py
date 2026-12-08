# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The V4.1 attention seam's per-token FP8 output on gfx942's ASM seam
(`pre_delayed(token_quant=True)`, aiter mega_mhc out_dtype="fp8_per_token")
against the two launches it replaces: the BF16 RMSNorm, then the per-token
quantize `wqkv_a` runs on it (aiter `dynamic_per_token_scaled_quant`).

Residual, gates and combination are the same launches, so bit for bit. The
FP8 pair is not: the fused norm quantizes its FP32 value where the unfused pair
quantizes the BF16 rounding of it. The documented tolerance: per-row scales
within 1 BF16 ulp of each other, every FP8 code within one step of the
unfused one, at most 3% of the codes differing (measured 0.9-2.8% over 1-256
rows), and the pair's mean error against the norm within 1% of the unfused
pair's."""

import pytest
import torch

if not torch.cuda.is_available() or torch.version.hip is None:
    pytest.skip("requires a real ROCm GPU", allow_module_level=True)

aiter = pytest.importorskip("aiter")
from aiter import QuantType, dtypes  # noqa: E402
from aiter.jit.utils.chip_info import get_gfx_runtime  # noqa: E402
from aiter.ops.quant import get_hip_quant  # noqa: E402

from atom.model_ops.deepseek_v41 import mhc_pre_delayed as seam  # noqa: E402

if get_gfx_runtime() != "gfx942":
    pytest.skip("the per-token seam is gfx942's ASM seam", allow_module_level=True)

H, HC = 5120, 4
OPTIONS = dict(
    rms_eps=1e-20, hc_eps=1e-6, sinkhorn_iters=20, post_mult=2.0, norm_eps=1e-20
)


def _inputs(tokens, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    residual = (torch.randn(1, tokens, HC, H, device="cuda", generator=g) * 1.5).to(
        torch.bfloat16
    )
    sublayer = torch.randn(1, tokens, H, device="cuda", generator=g).to(
        torch.bfloat16
    )
    fn = torch.randn(HC * (HC + 2), HC * H, device="cuda", generator=g) * 0.01
    scale = torch.tensor([0.7, 1.3, 0.9], device="cuda")
    base = torch.randn(HC * (HC + 2), device="cuda", generator=g) * 0.5
    post = torch.rand(1, tokens, HC, device="cuda", generator=g) * 2
    comb = torch.softmax(
        torch.randn(1, tokens, HC, HC, device="cuda", generator=g), -1
    )
    pre = torch.sigmoid(torch.randn(1, tokens, HC, device="cuda", generator=g)) + 1e-6
    weight = (1 + 0.2 * torch.randn(H, device="cuda", generator=g)).to(
        torch.bfloat16
    )
    return residual, pre, fn, scale, base, weight, sublayer, post, comb


@pytest.mark.parametrize("tokens", [1, 6, 8, 48, 96, 256])
def test_token_quant_seam_matches_norm_then_quant(tokens):
    if not seam.token_quant_supported(HC, H):
        pytest.skip("installed aiter lacks per-token FP8 output")
    residual, pre, fn, scale, base, weight, sublayer, post, comb = _inputs(
        tokens, tokens
    )
    common = dict(sublayer_output=sublayer, post_mix=post, combination=comb)
    ref = seam.pre_delayed(
        residual, pre, fn, scale, base, weight, **OPTIONS, **common
    )
    out = seam.pre_delayed(
        residual, pre, fn, scale, base, weight, **OPTIONS, token_quant=True, **common
    )
    torch.cuda.synchronize()
    # residual, next pre, post, combination: the same launches.
    for i in (0, 2, 3, 4):
        assert torch.equal(out[i], ref[i]), i
    none, q, s = out[1]
    assert none is None and q.dtype == dtypes.fp8 and s.dtype == torch.float32
    assert q.shape == (1, tokens, H) and s.shape == (1, tokens, 1)
    norm = ref[1]
    # What wqkv_a ran before: the GEMM's own per-token quantize of the BF16 norm.
    ref_q, ref_s = get_hip_quant(QuantType.per_Token)(
        norm.view(tokens, H), quant_dtype=dtypes.fp8
    )
    ref_s = ref_s.view(tokens, 1)
    q2, s2 = q.view(tokens, H), s.view(tokens, 1)
    # Scales: the FP32 vs BF16-rounded row amax, so within 1 BF16 ulp.
    rel = ((s2 - ref_s).abs() / ref_s).max().item()
    assert rel <= 2**-8, rel
    # Codes: within one FP8 step of each other (the scales differ by far less
    # than a step's 2^-3), and few of them differ at all.
    qf, qr = q2.float(), ref_q.float()
    mag = torch.maximum(qf.abs(), qr.abs())
    step = torch.exp2(torch.floor(torch.log2(mag.clamp_min(2.0**-7))) - 3)
    assert ((qf - qr).abs() <= step).all()
    mismatch = (q2.view(torch.uint8) != ref_q.view(torch.uint8)).float().mean().item()
    assert mismatch <= 0.03, mismatch
    # The FP8 pair approximates the norm as well as the unfused one does.
    exact = norm.float().view(tokens, H)
    err_f = (qf * s2 - exact).abs().mean().item()
    err_u = (qr * ref_s - exact).abs().mean().item()
    assert err_f <= err_u * 1.01, (err_f, err_u)


def test_token_quant_falls_back_without_post():
    """A seam without a post (layer 0, Engram's settled seam) stays BF16."""
    residual, pre, fn, scale, base, weight, *_ = _inputs(6, 1)
    out = seam.pre_delayed(
        residual, pre, fn, scale, base, weight, **OPTIONS, token_quant=True
    )
    assert torch.is_tensor(out[1]) and out[1].dtype == torch.bfloat16


def test_token_quant_off_by_env(monkeypatch):
    monkeypatch.setenv("ATOM_DSV41_SEAM_TOKEN_QUANT", "0")
    assert not seam.token_quant_supported(HC, H)
