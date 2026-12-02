# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Ergo's routed experts (`atom.model_ops.ergo_moe`) against a plain-PyTorch
transcription of the reference (transformers' `modeling_ergo.ErgoExperts`, with
the MXFP8 activations the reference serves with).

The MXFP4 weights are random bytes, so every E2M1 code and many E8M0 scales
show up; the torch side dequantizes them exactly."""

import pytest
import torch

pytest.importorskip("aiter")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from atom.model_ops.ergo_moe import (
    ergo_experts,
    ergo_experts_torch,
    ergo_route_torch,
    expert_rmsnorm_weighted_sum,
    expert_rmsnorm_weighted_sum_torch,
    make_expert_map,
    mxfp4_dequant,
    mxfp8_quant_dequant,
)

DEV = "cuda"


def _random_mxfp4(e, n, k, gen, scale_lo=118, scale_hi=124):
    packed = torch.randint(0, 256, (e, n, k // 2), generator=gen, dtype=torch.uint8)
    scale = torch.randint(
        scale_lo, scale_hi, (e, n, k // 32), generator=gen, dtype=torch.uint8
    )
    return packed.to(DEV), scale.to(DEV)


def test_mxfp4_dequant_codes():
    # 0x21: low nibble 1 (0.5) first, high nibble 2 (1.0); 0x9F: -6 then -0.5
    packed = torch.tensor([[0x21, 0x9F] + [0] * 14], dtype=torch.uint8)
    scale = torch.tensor([[128]], dtype=torch.uint8)  # 2^1
    out = mxfp4_dequant(packed, scale)
    assert out.shape == (1, 32)
    assert out[0, :4].tolist() == [1.0, 2.0, -12.0, -1.0]


def test_mxfp8_matches_aiter_downcast():
    from aiter.ops.triton.moe.quant_moe import downcast_to_mxfp

    gen = torch.Generator().manual_seed(0)
    x = (torch.randn(64, 1024, generator=gen) * 3).to(DEV, torch.bfloat16)
    x[3, :32] = 0  # an all-zero block
    q, s = downcast_to_mxfp(x, torch.float8_e4m3fn, axis=-1)
    aiter = (
        q.float().unflatten(-1, (-1, 32)) * torch.exp2(s.float() - 127).unsqueeze(-1)
    ).flatten(-2)
    ref = mxfp8_quant_dequant(x)
    torch.testing.assert_close(aiter, ref, atol=0, rtol=0)


def test_route_matches_reference():
    gen = torch.Generator().manual_seed(1)
    logits = torch.randn(33, 256, generator=gen).to(DEV)
    bias = (torch.randn(256, generator=gen) * 0.1).to(DEV)
    w, ids = ergo_route_torch(logits, bias, 8, 8**0.5)
    # transformers' ErgoTopkRouter.forward
    scores = logits.sigmoid()
    ref_ids = (scores + bias).topk(8, sorted=False).indices
    ref_w = scores.gather(1, ref_ids)
    ref_w = ref_w / (ref_w.sum(-1, keepdim=True) + 1e-20) * 8**0.5
    ref_w = ref_w.to(torch.bfloat16).float()
    order = ids.long().sort(-1).indices
    ref_order = ref_ids.sort(-1).indices
    assert torch.equal(ids.long().gather(1, order), ref_ids.gather(1, ref_order))
    torch.testing.assert_close(w.gather(1, order), ref_w.gather(1, ref_order))


@pytest.mark.parametrize("with_valid", [False, True])
def test_expert_rmsnorm_weighted_sum(with_valid):
    gen = torch.Generator().manual_seed(2)
    T, k, H, E = 19, 8, 8192, 64
    rows = torch.randn(T * k + 5, H, generator=gen).to(DEV, torch.bfloat16)
    perm = torch.randperm(T * k, generator=gen).to(DEV, torch.int32)
    ids = torch.randint(0, E, (T, k), generator=gen, dtype=torch.int32).to(DEV)
    w = torch.rand(T, k, generator=gen).to(DEV)
    scales = (1 + 0.1 * torch.randn(E, H, generator=gen)).to(DEV)
    valid = None
    ref_ids = ids
    if with_valid:
        valid = (torch.rand(T * k, generator=gen) > 0.4).to(DEV, torch.int32)
        ref_ids = torch.where(valid.view(T, k) != 0, ids, -1)
    out = expert_rmsnorm_weighted_sum(
        rows, perm, ids, w, scales, 1e-12, gate_valid=valid
    )
    route_rows = rows[perm.long()].view(T, k, H)
    ref = expert_rmsnorm_weighted_sum_torch(route_rows, w, ref_ids, scales, 1e-12)
    # The fp32 rstd may differ in its last bit, which moves a bf16-rounded
    # normed value across a rounding boundary now and then: one bf16 ulp.
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
    assert (out - ref).abs().mean() < 1e-5


@pytest.mark.parametrize(
    "T,E,H,I,k,first,num_local",
    [
        (37, 16, 512, 256, 4, 0, 16),  # every expert local
        (61, 32, 1024, 512, 8, 8, 8),  # expert parallel: a quarter of them here
        (1, 32, 1024, 512, 8, 24, 8),  # one token
    ],
)
def test_ergo_experts_against_torch(T, E, H, I, k, first, num_local):
    gen = torch.Generator().manual_seed(3)
    x = torch.randn(T, H, generator=gen).to(DEV, torch.bfloat16)
    logits = torch.randn(T, E, generator=gen).to(DEV)
    bias = torch.zeros(E, device=DEV)
    w, ids = ergo_route_torch(logits, bias, k, k**0.5)
    w1, w1s = _random_mxfp4(num_local, I, H, gen)
    w2, w2s = _random_mxfp4(num_local, H, I, gen)
    scales = (1 + 0.1 * torch.randn(num_local, H, generator=gen)).to(DEV)
    expert_map = make_expert_map(E, first, num_local, DEV)
    out = ergo_experts(x, w, ids, w1, w1s, w2, w2s, expert_map, scales, 1e-12)
    ref = ergo_experts_torch(x, w, ids, w1, w1s, w2, w2s, scales, 1e-12, first)
    # Both sides quantize the activations to MXFP8 the same way; what is left
    # is the GEMMs' accumulation order and the requantization of the
    # intermediate it moves across a rounding boundary now and then.
    err = (out - ref).abs()
    assert torch.isfinite(out).all()
    rel = err.norm() / ref.norm().clamp_min(1e-6)
    assert rel < 5e-3, f"relative error {rel:.3e}"
    assert err.max() < 0.1 * ref.abs().max() + 1e-3
