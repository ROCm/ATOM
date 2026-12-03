# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``fused_moe_triton``'s non-gated ``ActivationType.Relu2`` experts and its
``RouteNorm`` combine, against plain-PyTorch transcriptions (Amazon Ergo's experts:
transformers' ``modeling_ergo.ErgoExperts``, with the MXFP8 activations it is
served with).

The MXFP4 weights are random bytes, so every E2M1 code and many E8M0 scales show
up; the torch side dequantizes them exactly."""

import pytest
import torch

pytest.importorskip("aiter")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from aiter import ActivationType

from atom.model_ops.fused_moe_triton import (
    RouteNorm,
    route_rmsnorm_weighted_sum,
    routing_from_dispatched,
    triton_kernel_fused_experts,
)
from atom.model_ops.moe import MoEActivationQuant

DEV = "cuda"
MX_BLOCK = 32
FP8_E4M3_MAX = 448.0
# OCP MX E2M1 values by code (bit 3 the sign); two codes a byte, low nibble first.
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1 = E2M1 + tuple(-v for v in E2M1)


# -- plain-PyTorch transcriptions --------------------------------------------------


def mxfp4_dequant(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Exact fp32 values of MXFP4 ``packed`` [..., K/2] with E8M0 ``scale`` [..., K/32]."""
    table = torch.tensor(E2M1, dtype=torch.float32, device=packed.device)
    lo, hi = table[(packed & 0x0F).long()], table[(packed >> 4).long()]
    values = torch.stack((lo, hi), dim=-1).flatten(-2)
    s = torch.exp2(scale.float() - 127.0)
    return (values.unflatten(-1, (-1, MX_BLOCK)) * s.unsqueeze(-1)).flatten(-2)


def mxfp8_quant_dequant(x: torch.Tensor) -> torch.Tensor:
    """``x`` rounded to MXFP8 (E4M3, one E8M0 scale per 32 along the last dim,
    rounded up: 2^ceil(log2(amax / 448))), in fp32."""
    xf = x.float().unflatten(-1, (-1, MX_BLOCK))
    amax = xf.abs().amax(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    exp = torch.ceil(torch.log2(amax / FP8_E4M3_MAX)).clamp(-127.0, 127.0)
    q = (xf * torch.exp2(-exp)).to(torch.float8_e4m3fn).float()
    return (q * torch.exp2(exp)).flatten(-2)


def route_norm_sum_torch(rows, weights, ids, scale, eps):
    """``rows`` [T, k, H] -> [T, H] fp32: each route RMS-normed in fp32 with its
    expert's scale, rounded to bf16, weighted and summed in fp32. A negative id
    drops the route."""
    normed = torch.nn.functional.rms_norm(rows.float(), (rows.shape[-1],), eps=eps)
    normed = (normed * scale[ids.clamp_min(0).long()]).to(torch.bfloat16).float()
    w = torch.where(ids >= 0, weights.float(), 0.0)
    return (normed * w.unsqueeze(-1)).sum(1)


def relu2_experts_torch(x, weights, ids, w1, w1s, w2, w2s, first, norm=None):
    """Non-gated ReLU^2 experts ``first .. first + E_local - 1`` on MXFP8
    activations; routes to other experts are dropped. With ``norm`` = (scale,
    eps) each route is normed before the sum."""
    T, k = ids.shape
    rows = torch.zeros(T, k, x.shape[-1], dtype=torch.float32, device=x.device)
    local = ids.long() - first
    xq = mxfp8_quant_dequant(x.to(torch.bfloat16))
    for e in torch.unique(local).tolist():
        if e < 0 or e >= w1.shape[0]:
            continue
        tok, slot = torch.nonzero(local == e, as_tuple=True)
        h = (xq[tok] @ mxfp4_dequant(w1[e], w1s[e]).t()).to(torch.bfloat16)
        h = torch.relu(h.float()).square().to(torch.bfloat16)
        y = mxfp8_quant_dequant(h) @ mxfp4_dequant(w2[e], w2s[e]).t()
        rows[tok, slot] = y.to(torch.bfloat16).float()
    in_range = (local >= 0) & (local < w1.shape[0])
    local = torch.where(in_range, local, -1)
    if norm is not None:
        return route_norm_sum_torch(rows, weights, local, *norm)
    w = torch.where(in_range, weights.float(), 0.0)
    return (rows * w.unsqueeze(-1)).sum(1)


# -- helpers -------------------------------------------------------------------------


def _random_mxfp4(e, n, k, gen):
    packed = torch.randint(0, 256, (e, n, k // 2), generator=gen, dtype=torch.uint8)
    scale = torch.randint(118, 124, (e, n, k // 32), generator=gen, dtype=torch.uint8)
    return packed.to(DEV), scale.to(DEV)


def _expert_map(num_experts, first, num_local):
    expert_map = torch.full((num_experts + 1,), -1, dtype=torch.int32)
    expert_map[first : first + num_local] = torch.arange(num_local, dtype=torch.int32)
    return expert_map.to(DEV)


def _route(T, E, k, gen):
    """Sigmoid top-k with renormalised weights, as Ergo's router."""
    scores = torch.randn(T, E, generator=gen).to(DEV).sigmoid()
    ids = scores.topk(k, dim=-1, sorted=False).indices
    w = scores.gather(1, ids)
    return (w / w.sum(-1, keepdim=True)).float(), ids.to(torch.int32)


# -- tests -------------------------------------------------------------------------


def test_mxfp4_dequant_codes():
    # 0x21: low nibble 1 (0.5) first, high nibble 2 (1.0); 0x9F: -6 then -0.5
    packed = torch.tensor([[0x21, 0x9F] + [0] * 14], dtype=torch.uint8)
    out = mxfp4_dequant(packed, torch.tensor([[128]], dtype=torch.uint8))  # 2^1
    assert out[0, :4].tolist() == [1.0, 2.0, -12.0, -1.0]


def test_mxfp8_matches_aiter_downcast():
    from aiter.ops.triton.moe.quant_moe import downcast_to_mxfp

    gen = torch.Generator().manual_seed(0)
    x = (torch.randn(64, 1024, generator=gen) * 3).to(DEV, torch.bfloat16)
    x[3, :32] = 0  # an all-zero block
    q, s = downcast_to_mxfp(x, torch.float8_e4m3fn, axis=-1)
    got = q.float().unflatten(-1, (-1, 32)) * torch.exp2(s.float() - 127).unsqueeze(-1)
    torch.testing.assert_close(got.flatten(-2), mxfp8_quant_dequant(x), atol=0, rtol=0)


# 8192: Ergo's width. 7168: BLOCK 8192, so a masked tail. 1024: fewer warps.
@pytest.mark.parametrize("H", [8192, 7168, 1024])
@pytest.mark.parametrize("with_valid", [False, True])
def test_route_rmsnorm_weighted_sum(with_valid, H):
    gen = torch.Generator().manual_seed(2)
    T, k, E = 19, 8, 64
    rows = torch.randn(T * k + 5, H, generator=gen).to(DEV, torch.bfloat16)
    perm = torch.randperm(T * k, generator=gen).to(DEV, torch.int32)
    ids = torch.randint(0, E, (T, k), generator=gen, dtype=torch.int32).to(DEV)
    w = torch.rand(T, k, generator=gen).to(DEV)
    scales = (1 + 0.1 * torch.randn(E, H, generator=gen)).to(DEV)
    valid, ref_ids = None, ids
    if with_valid:
        valid = (torch.rand(T * k, generator=gen) > 0.4).to(DEV, torch.int32)
        ref_ids = torch.where(valid.view(T, k) != 0, ids, -1)
    out = route_rmsnorm_weighted_sum(
        rows, perm, ids, w, scales, 1e-12, gate_valid=valid
    )
    ref = route_norm_sum_torch(
        rows[perm.long()].view(T, k, H), w, ref_ids, scales, 1e-12
    )
    # The fp32 rstd may differ in its last bit, which moves a bf16-rounded normed
    # value across a rounding boundary now and then: one bf16 ulp.
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
    assert (out - ref).abs().mean() < 1e-5


@pytest.mark.parametrize("route_norm", [True, False])
@pytest.mark.parametrize(
    "T,E,H,I,k,first,num_local",
    [
        (37, 16, 512, 256, 4, 0, 16),  # every expert local
        (61, 32, 1024, 512, 8, 8, 8),  # expert parallel: a quarter of them here
        (1, 32, 1024, 512, 8, 24, 8),  # one token
    ],
)
def test_relu2_experts_against_torch(T, E, H, I, k, first, num_local, route_norm):
    gen = torch.Generator().manual_seed(3)
    x = torch.randn(T, H, generator=gen).to(DEV, torch.bfloat16)
    w, ids = _route(T, E, k, gen)
    w1, w1s = _random_mxfp4(num_local, I, H, gen)  # [E, N, K/2], as stored
    w2, w2s = _random_mxfp4(num_local, H, I, gen)
    scales = (1 + 0.1 * torch.randn(num_local, H, generator=gen)).to(DEV)
    expert_map = _expert_map(E, first, num_local)
    routing_data, gather_idx, scatter_idx, gate_valid, _ = routing_from_dispatched(
        w, ids, expert_map, num_local, None
    )
    out = triton_kernel_fused_experts(
        None,
        x,
        w1.transpose(-2, -1),
        w2.transpose(-2, -1),
        routing_data,
        gather_idx,
        scatter_idx,
        k,
        activation=ActivationType.Relu2,
        w13_scale=w1s.transpose(-2, -1),
        w2_scale=w2s.transpose(-2, -1),
        act_quant=MoEActivationQuant.FP8,
        gate_valid=gate_valid,
        expert_map=expert_map,
        route_norm=RouteNorm(scales, 1e-12, ids, w) if route_norm else None,
    ).float()
    norm = (scales, 1e-12) if route_norm else None
    ref = relu2_experts_torch(x, w, ids, w1, w1s, w2, w2s, first, norm)
    # Both sides quantize the activations to MXFP8 the same way; what is left is
    # the GEMMs' accumulation order, the requantization of the intermediate it
    # moves across a rounding boundary now and then, and (without the norm) the
    # bf16 output of the reducing GEMM.
    err = (out - ref).abs()
    assert torch.isfinite(out).all()
    rel = err.norm() / ref.norm().clamp_min(1e-6)
    assert rel < 5e-3, f"relative error {rel:.3e}"
    assert err.max() < 0.1 * ref.abs().max() + 1e-3


@pytest.mark.parametrize(
    "dropped",
    ["a13_scale", "a2_scale", "w13_swizzle_layout", "w2_swizzle_layout", "preshuffled"],
)
def test_relu2_refuses_what_it_would_drop(dropped):
    """The gated paths' arguments that would change the result are refused."""
    value = True if dropped == "preshuffled" else torch.ones(1, device=DEV)
    with pytest.raises(AssertionError, match="Relu2"):
        triton_kernel_fused_experts(
            None,
            torch.zeros(1, 64, dtype=torch.bfloat16, device=DEV),
            None,
            None,
            None,
            None,
            None,
            1,
            activation=ActivationType.Relu2,
            act_quant=MoEActivationQuant.FP8,
            **{dropped: value},
        )


def test_relu2_takes_mxfp8_activations_only():
    with pytest.raises(NotImplementedError, match="MXFP8"):
        triton_kernel_fused_experts(
            None,
            torch.zeros(1, 64, dtype=torch.bfloat16, device=DEV),
            None,
            None,
            None,
            None,
            None,
            1,
            activation=ActivationType.Relu2,
            act_quant=MoEActivationQuant.BF16,
        )
