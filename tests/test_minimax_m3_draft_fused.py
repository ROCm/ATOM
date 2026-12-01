# SPDX-License-Identifier: MIT
"""The MiniMax-M3.1 DSpark draft's fused MXFP8 norm (`draft_fused`)
against the unfused pair it replaces: GemmaRMSNorm then `quantize_fp8`."""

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
    from atom.model_ops.blockscale import quantize_fp8
    from atom.model_ops.layernorm import GemmaRMSNorm
    from atom.models.minimax_m3.draft_fused import gemma_rmsnorm_mxfp8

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
    q, s, res_out = gemma_rmsnorm_mxfp8(x, norm.weight, 1e-6, res)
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
