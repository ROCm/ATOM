# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`GemmaRMSNorm` in its per_1x32 FP8 fused-quant mode (`gemma_rmsnorm_mxfp8`,
the MXFP8 input of the next linear) against the unfused pair it replaces:
GemmaRMSNorm then `quantize_fp8`."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _dequant(q, s):
    return q.float() * s.float().repeat_interleave(32, dim=-1)


def _e4m3_code_rank(device):
    """Rank each of the 256 ``float8_e4m3fn`` byte codes by its decoded value, so
    an ordered rank distance of 1 is exactly one representable code step. NaN
    codes get a sentinel far from every finite code, so a NaN<->finite mismatch
    still fails."""
    vals = (
        torch.arange(256, dtype=torch.uint8, device=device)
        .view(torch.float8_e4m3fn)
        .float()
    )
    finite = torch.isfinite(vals)
    rank = torch.full((256,), 1 << 20, dtype=torch.long, device=device)
    idx = finite.nonzero().flatten()
    rank[idx[vals[idx].argsort()]] = torch.arange(idx.numel(), device=device)
    return rank


@pytest.mark.parametrize("rows", [1, 7, 56, 448])
@pytest.mark.parametrize("with_res", [False, True])
def test_gemma_rmsnorm_mxfp8(rows, with_res):
    from aiter import QuantType

    from atom.model_ops.blockscale import quantize_fp8
    from atom.model_ops.gemma_rmsnorm_mxfp8 import gemma_rmsnorm_mxfp8
    from atom.model_ops.layernorm import GemmaRMSNorm
    from atom.quant_spec import LayerQuantConfig

    torch.manual_seed(rows)
    K = 6144
    norm = GemmaRMSNorm(K, eps=1e-6).cuda()
    norm.weight.data = (torch.randn(K, device="cuda") * 0.3).to(torch.bfloat16)
    x = (torch.randn(rows, K, device="cuda") * 3).to(torch.bfloat16)
    res = (
        (torch.randn(rows, K, device="cuda") * 3).to(torch.bfloat16)
        if with_res
        else None
    )
    if with_res:
        ref_y, ref_res = norm(x.clone(), res.clone())
    else:
        ref_y, ref_res = norm(x.clone()), None
    ref_q, ref_s = quantize_fp8(ref_y)
    mx = GemmaRMSNorm(
        K,
        eps=1e-6,
        quant_config=LayerQuantConfig(
            quant_type=QuantType.per_1x32, quant_dtype=torch.float8_e4m3fn
        ),
        mxfp8_out=True,
    ).cuda()
    mx.weight.data = norm.weight.data
    out = mx(x, res) if with_res else mx(x)
    assert len(out) == (4 if with_res else 3) and out[2] is None
    q, s, res_out = out[0], out[1], out[3] if with_res else None
    direct = gemma_rmsnorm_mxfp8(x, norm.weight, 1e-6, res)
    assert torch.equal(direct[0].view(torch.uint8), q.view(torch.uint8))
    if with_res:
        torch.testing.assert_close(res_out, ref_res, atol=0, rtol=0)
    # The e8m0 scales are bit-identical (the norm's last bf16 bit never moved a
    # group amax across a scale boundary here), so a per-element code comparison
    # is exact: each e4m3 value is at most ONE code step off the reference.
    assert torch.equal(s.view(torch.uint8), ref_s.view(torch.uint8))
    rank = _e4m3_code_rank(q.device)
    step = (
        rank[q.view(torch.uint8).long()] - rank[ref_q.view(torch.uint8).long()]
    ).abs()
    assert int(step.max()) <= 1, int(step.max())
    exact = (q.view(torch.uint8) == ref_q.view(torch.uint8)).float().mean().item()
    assert exact > 0.995, exact


@pytest.mark.parametrize("rows", [1, 17, 136, 200, 512])
@pytest.mark.parametrize("with_res", [False, True])
def test_gemma_rmsnorm_mxfp8_shuffled(rows, with_res):
    """``shuffle=True`` writes the row-major call's bytes in the preshuffled GEMM
    operand layout (aiter ``shuffle_weight(layout=(16, 16))`` codes,
    ``shuffle_scale_a16w4`` scales; padding rows unwritten, not compared)."""
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight

    from atom.model_ops.gemma_rmsnorm_mxfp8 import gemma_rmsnorm_mxfp8

    torch.manual_seed(rows)
    K = 6144
    w = (torch.randn(K, device="cuda") * 0.3).to(torch.bfloat16)
    x = (torch.randn(rows, K, device="cuda") * 3).to(torch.bfloat16)
    res = (torch.randn(rows, K, device="cuda") * 3).to(torch.bfloat16)
    q, s, r = gemma_rmsnorm_mxfp8(x, w, 1e-6, res if with_res else None)
    qs, ss, rs = gemma_rmsnorm_mxfp8(
        x, w, 1e-6, res if with_res else None, shuffle=True
    )
    r16, r32 = -(-rows // 16) * 16, -(-rows // 32) * 32
    assert qs.shape == (r16, K) and ss.shape == (r32, K // 32)
    # the expected bytes, and which of them the real rows own (a marker through the same shuffles)
    qp = torch.zeros(r16, K, dtype=torch.uint8, device="cuda")
    qp[:rows] = q.view(torch.uint8)
    sp = torch.zeros(r32, K // 32, dtype=torch.uint8, device="cuda")
    sp[:rows] = s.view(torch.uint8)
    qm = torch.zeros_like(qp)
    qm[:rows] = 1
    sm = torch.zeros_like(sp)
    sm[:rows] = 1
    want_q = shuffle_weight(qp, layout=(16, 16)).view(-1)
    own_q = shuffle_weight(qm, layout=(16, 16)).view(-1).bool()
    shuf_s = lambda t: shuffle_scale_a16w4(t, 1, False).contiguous().view(-1)
    want_s, own_s = shuf_s(sp), shuf_s(sm).bool()
    assert torch.equal(qs.view(torch.uint8).view(-1)[own_q], want_q[own_q])
    assert torch.equal(ss.view(torch.uint8).view(-1)[own_s], want_s[own_s])
    if with_res:
        assert torch.equal(r, rs)
