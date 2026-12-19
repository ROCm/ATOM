# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""128x128 block-FP8 experts on aiter's Triton MoE GEMM against a dequantized reference."""

import pytest
import torch
from conftest import gpu_stack_import

BLOCK = 128


@pytest.fixture(scope="module")
def fp8_moe():
    return gpu_stack_import("atom.model_ops.fused_moe_triton_fp8")


def _quant_blockscale(w: torch.Tensor):
    """[E, N, K] bf16 -> fp8 weight and [E, N/128, K/128] fp32 scale, as checkpoints store them."""
    e, n, k = w.shape
    blocks = w.float().view(e, n // BLOCK, BLOCK, k // BLOCK, BLOCK)
    scale = blocks.abs().amax(dim=(2, 4)).clamp_min(1e-8) / 448.0
    q = (blocks / scale[:, :, None, :, None]).to(torch.float8_e4m3fn)
    return q.view(e, n, k), scale


def _dequant(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    e, n, k = q.shape
    blocks = q.float().view(e, n // BLOCK, BLOCK, k // BLOCK, BLOCK)
    return (blocks * scale[:, :, None, :, None]).view(e, n, k)


def _fake_quant_rows(a: torch.Tensor) -> torch.Tensor:
    """Per-token 1x128 FP8 round trip, as the kernel quantizes its activations."""
    m, k = a.shape
    groups = a.float().view(m, k // BLOCK, BLOCK)
    scale = groups.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 448.0
    return ((groups / scale).to(torch.float8_e4m3fn).float() * scale).view(m, k)


def _reference(
    x, w13, w2, topk_weights, topk_ids, router_weight_on_input, swiglu_limit=0.0
):
    inter = w13.shape[1] // 2
    x = _fake_quant_rows(x)
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for slot in range(topk_ids.shape[1]):
        for e in topk_ids[:, slot].unique().tolist():
            rows = (topk_ids[:, slot] == e).nonzero(as_tuple=True)[0]
            weight = topk_weights[rows, slot, None]
            h = x[rows] @ w13[e].T
            if router_weight_on_input:
                h = h * weight
            gate, up = h[:, :inter], h[:, inter:]
            if swiglu_limit > 0:
                # DeepSeek-V4: the gate is clamped from above only.
                gate = gate.clamp(max=swiglu_limit)
                up = up.clamp(-swiglu_limit, swiglu_limit)
            act = torch.nn.functional.silu(gate) * up
            y = _fake_quant_rows(act.bfloat16()) @ w2[e].T
            out[rows] += y if router_weight_on_input else weight * y
    return out


def _random_experts(experts, hidden, inter):
    w13_q, w13_s = _quant_blockscale(
        torch.randn(experts, 2 * inter, hidden, device="cuda") / 20
    )
    w2_q, w2_s = _quant_blockscale(
        torch.randn(experts, hidden, inter, device="cuda") / 20
    )
    return w13_q, w13_s, w2_q, w2_s


def _softmax_topk(tokens, experts, topk):
    topk_weights, topk_ids = torch.rand(tokens, experts, device="cuda").topk(topk)
    return topk_weights.softmax(-1).float(), topk_ids.to(torch.int32)


def _grouped_topk_with_shared(
    tokens, routed, groups, topk_group, topk, routed_scaling_factor
):
    """DeepSeek-V3 noaux_tc routing plus one fused shared expert, as ATOM lays it out.

    The shared expert sits after the routed ones (id ``routed``) and is appended
    as an extra top-k column with weight 1.
    """
    scores = torch.randn(tokens, routed, device="cuda").sigmoid()
    biased = scores + torch.randn(routed, device="cuda") / 10
    group_scores = biased.view(tokens, groups, -1).topk(2, dim=-1)[0].sum(-1)
    group_idx = group_scores.topk(topk_group, dim=-1)[1]
    group_mask = torch.zeros_like(group_scores).scatter_(1, group_idx, 1)
    expert_mask = group_mask.repeat_interleave(routed // groups, dim=1)
    topk_ids = biased.masked_fill(expert_mask == 0, float("-inf")).topk(topk)[1]
    topk_weights = scores.gather(1, topk_ids)
    topk_weights = topk_weights / topk_weights.sum(-1, keepdim=True)
    topk_weights = topk_weights * routed_scaling_factor
    shared_ids = torch.full((tokens, 1), routed, device="cuda")
    shared_weights = torch.ones(tokens, 1, device="cuda")
    return (
        torch.cat([topk_weights, shared_weights], 1).float(),
        torch.cat([topk_ids, shared_ids], 1).to(torch.int32),
    )


def _run_and_compare(
    fp8_moe,
    weights,
    x,
    topk_weights,
    topk_ids,
    router_weight_on_input=False,
    swiglu_limit=0.0,
):
    w13_q, w13_s, w2_q, w2_s = weights
    w13, w13_scale = fp8_moe.triton_blockscale_layout(w13_q, w13_s)
    w2, w2_scale = fp8_moe.triton_blockscale_layout(w2_q, w2_s)
    out = fp8_moe.triton_blockscale_fused_experts(
        x,
        w13,
        w13_scale,
        w2,
        w2_scale,
        topk_weights,
        topk_ids,
        fp8_moe.identity_expert_map(w13_q.shape[0], x.device),
        swiglu_limit=swiglu_limit,
        apply_router_weight_on_input=router_weight_on_input,
    )
    ref = _reference(
        x,
        _dequant(w13_q, w13_s),
        _dequant(w2_q, w2_s),
        topk_weights,
        topk_ids,
        router_weight_on_input,
        swiglu_limit,
    )
    assert out.shape == x.shape and out.dtype == torch.bfloat16
    rel = (out.float() - ref).norm() / ref.norm()
    # The FP8 intermediate rounds differently wherever the two GEMM1 outputs differ.
    assert rel < 0.03, f"relative error {rel:.4f}"
    return ref


@pytest.mark.parametrize("tokens", [1, 7, 300])
@pytest.mark.parametrize("router_weight_on_input", [False, True])
def test_matches_dequantized_reference(fp8_moe, tokens, router_weight_on_input):
    torch.manual_seed(0)
    experts, hidden, inter, topk = 16, 2048, 512, 4
    weights = _random_experts(experts, hidden, inter)
    x = (torch.randn(tokens, hidden, device="cuda") / 2).to(torch.bfloat16)
    _run_and_compare(
        fp8_moe,
        weights,
        x,
        *_softmax_topk(tokens, experts, topk),
        router_weight_on_input=router_weight_on_input,
    )


@pytest.mark.parametrize("tokens", [1, 300])
def test_grouped_topk_with_fused_shared_expert(fp8_moe, tokens):
    torch.manual_seed(2)
    routed, groups, topk_group, topk, hidden, inter = 32, 8, 4, 6, 2048, 256
    weights = _random_experts(routed + 1, hidden, inter)
    x = (torch.randn(tokens, hidden, device="cuda") / 2).to(torch.bfloat16)
    topk_weights, topk_ids = _grouped_topk_with_shared(
        tokens, routed, groups, topk_group, topk, routed_scaling_factor=2.5
    )
    _run_and_compare(fp8_moe, weights, x, topk_weights, topk_ids)


@pytest.mark.parametrize("router_weight_on_input", [False, True])
def test_swiglu_limit(fp8_moe, router_weight_on_input):
    torch.manual_seed(3)
    tokens, experts, hidden, inter, topk, limit = 64, 16, 2048, 512, 4, 0.5
    weights = _random_experts(experts, hidden, inter)
    x = (torch.randn(tokens, hidden, device="cuda") / 2).to(torch.bfloat16)
    topk_weights, topk_ids = _softmax_topk(tokens, experts, topk)
    clamped = _run_and_compare(
        fp8_moe,
        weights,
        x,
        topk_weights,
        topk_ids,
        router_weight_on_input=router_weight_on_input,
        swiglu_limit=limit,
    )
    w13_q, w13_s, w2_q, w2_s = weights
    unclamped = _reference(
        x,
        _dequant(w13_q, w13_s),
        _dequant(w2_q, w2_s),
        topk_weights,
        topk_ids,
        router_weight_on_input,
    )
    # The limit has to bite for the comparison above to test the clamp.
    assert (clamped - unclamped).norm() / unclamped.norm() > 0.1


def test_padded_rows_do_not_touch_real_rows(fp8_moe):
    torch.manual_seed(1)
    experts, hidden, inter, topk, real, padded = 8, 1024, 256, 2, 5, 16
    w13_q, w13_s, w2_q, w2_s = _random_experts(experts, hidden, inter)
    x = (torch.randn(padded, hidden, device="cuda") / 2).to(torch.bfloat16)
    topk_weights, topk_ids = torch.rand(padded, experts, device="cuda").topk(topk)
    topk_ids = topk_ids.to(torch.int32)
    topk_ids[real:] = -1
    args = (
        *fp8_moe.triton_blockscale_layout(w13_q, w13_s),
        *fp8_moe.triton_blockscale_layout(w2_q, w2_s),
    )
    expert_map = fp8_moe.identity_expert_map(experts, x.device)
    out = fp8_moe.triton_blockscale_fused_experts(
        x,
        *args,
        topk_weights.float(),
        topk_ids,
        expert_map,
        scheduled_tokens_gpu=torch.tensor([real], dtype=torch.int32, device="cuda"),
    )
    full = fp8_moe.triton_blockscale_fused_experts(
        x[:real], *args, topk_weights[:real].float(), topk_ids[:real], expert_map
    )
    torch.testing.assert_close(out[:real], full, rtol=0, atol=0)


def test_only_gfx1250_tp_takes_the_triton_path(fp8_moe, monkeypatch):
    from aiter import QuantType

    for gfx, use_ep, quant_type, expected in [
        ("gfx1250", False, QuantType.per_1x128, True),
        ("gfx1250-strict", False, QuantType.per_1x128, True),
        ("gfx1250", True, QuantType.per_1x128, False),
        ("gfx950", False, QuantType.per_1x128, False),
        ("gfx1250", False, QuantType.per_1x32, False),
        ("gfx1250", False, QuantType.per_Token, False),
    ]:
        monkeypatch.setattr(fp8_moe, "get_gfx_runtime", lambda gfx=gfx: gfx)
        assert fp8_moe.use_triton_blockscale_experts(quant_type, use_ep) is expected
