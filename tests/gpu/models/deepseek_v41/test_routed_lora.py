# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""V4.1's routed-expert adapters on AITER's kernels (GPU): the two adapter
kernels against their torch references, and a whole adapted MoE against the
same arithmetic in torch over the dequantized weights."""

from types import SimpleNamespace

import pytest
import torch

from atom.model_ops import routed_expert_lora as rel
from atom.model_ops.lora import interleave_rows

RANK, SCALE, LIMIT = 16, 2.0, 10.0
EXPERTS, TOPK, DIM, INTER = 8, 3, 512, 256


def _randn(*shape, seed, scale=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, generator=g, device="cuda") * scale).bfloat16()


def _routes(tokens, seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    score = torch.rand(tokens, EXPERTS, generator=g, device="cuda")
    weights, ids = score.topk(TOPK, dim=-1)
    return weights.float(), ids.int()


@pytest.mark.parametrize("tokens", [1, 40, 2100])
@pytest.mark.parametrize("rank", rel.RANKS)
def test_the_kernels_compute_what_their_references_do(tokens, rank):
    from aiter.fused_moe import moe_sorting

    weights, ids = _routes(tokens)
    block_m = rel.block_m_for(tokens)
    sorted_ids, sorted_w, sorted_eids, num_valid, _ = moe_sorting(
        ids, weights, EXPERTS, DIM, torch.bfloat16, block_m
    )
    t = _randn(tokens, rank, seed=2)
    b = _randn(EXPERTS, 2 * INTER, rank, seed=3, scale=0.1)
    a = _randn(EXPERTS, rank, INTER, seed=4, scale=0.1)
    rows = (sorted_ids, sorted_eids, num_valid)
    h = _randn(tokens, TOPK, 2 * INTER, seed=5)
    want_h = h.clone()
    rel.expand(t, *rows, b, h, block_m)
    rel.expand_reference(t, *rows, b, want_h, block_m)
    torch.testing.assert_close(h, want_h, rtol=2e-2, atol=2e-2)
    u = torch.zeros(tokens, TOPK, rank, device="cuda")
    want_u = u.clone()
    rel.shrink(want_h, *rows, sorted_w, a, u, block_m, LIMIT)
    rel.shrink_reference(want_h, *rows, sorted_w, a, want_u, block_m, LIMIT)
    assert want_u.any()
    torch.testing.assert_close(u, want_u, rtol=2e-2, atol=2e-2)


def _quantized(weight, gate_up):
    """[E, N, K] BF16 -> its MXFP4 bytes and scale as the experts hold them,
    and the values they stand for."""
    from aiter import dtypes
    from aiter.ops.quant import per_1x32_f4_quant
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4
    from aiter.utility.fp4_utils import e8m0_to_f32, mxfp4_to_f32

    e, n, k = weight.shape
    packed, scale = per_1x32_f4_quant(weight, quant_dtype=dtypes.fp4x2)
    values = mxfp4_to_f32(packed).view(e, n, k // 32, 32)
    values = values * e8m0_to_f32(scale).view(e, n, k // 32, 1)
    return (
        shuffle_weight_a16w4(packed.view(e, n, k // 2), 16, gate_up),
        shuffle_scale_a16w4(scale, e, gate_up),
        values.view(e, n, k).float(),
    )


@pytest.mark.arch("gfx950")
@pytest.mark.parametrize("tokens", [1, 40, 2100])
@pytest.mark.parametrize("ep", [False, True])
@pytest.mark.parametrize("pad", [0, 24])
@pytest.mark.parametrize("limit", [LIMIT, 0.0])
def test_an_adapted_moe_adds_every_routes_deltas(tokens, ep, pad, limit):
    """``ep``: a rank that holds experts 4 to 7 of 8, and adds their part.
    ``pad``: rows past the scheduled ones, as a captured graph has.
    ``limit``: 0 clamps nothing."""
    from atom.model_ops.blockscale import quantize_fp8

    assert rel.unsupported_reason(RANK) is None
    local = range(4, 8) if ep else range(EXPERTS)
    held = len(local)
    w1, w1_scale, w1_values = _quantized(
        _randn(held, 2 * INTER, DIM, seed=10, scale=DIM**-0.5), True
    )
    w2, w2_scale, w2_values = _quantized(
        _randn(held, DIM, INTER, seed=11, scale=INTER**-0.5), False
    )
    gate_up_a = _randn(RANK, DIM, seed=12, scale=DIM**-0.5)
    gate_up_b = _randn(held, 2 * INTER, RANK, seed=13, scale=0.1)
    down_a = _randn(held, RANK, INTER, seed=14, scale=INTER**-0.5)
    down_b = _randn(DIM, RANK, seed=15, scale=0.2)
    held_b = torch.stack([interleave_rows(b[:INTER], b[INTER:], 16) for b in gate_up_b])
    experts = SimpleNamespace(
        w13_weight=w1,
        w13_weight_scale=w1_scale,
        w2_weight=w2,
        w2_weight_scale=w2_scale,
        global_num_experts=EXPERTS,
        lora_scale=SCALE,
        lora_gate_up_A=SimpleNamespace(weight=gate_up_a),
        lora_gate_up_B=SimpleNamespace(weight=held_b),
        lora_down_A=SimpleNamespace(weight=down_a),
        lora_down_B=SimpleNamespace(weight=down_b),
    )
    mask = None
    if ep:
        mask = torch.zeros(EXPERTS, dtype=torch.int32, device="cuda")
        mask[list(local)] = 1
    x = _randn(tokens + pad, DIM, seed=16)
    weights, ids = _routes(tokens + pad)
    scheduled = torch.tensor([tokens], dtype=torch.int32, device="cuda")
    out = rel.fused_moe_with_adapters(
        experts,
        x,
        weights,
        ids,
        expert_mask=mask,
        num_local_tokens=scheduled if pad else None,
        swiglu_limit=limit,
    )[:tokens]
    x, weights, ids = x[:tokens], weights[:tokens], ids[:tokens]

    def moe(adapted):
        rows = quantize_fp8(x, dequantize=True).float()
        total = torch.zeros(tokens, DIM, device="cuda")
        for slot, e in enumerate(local):
            token, route = (ids == e).nonzero(as_tuple=True)
            gate_up = rows[token] @ w1_values[slot].t()
            if adapted:
                low = x[token].float() @ gate_up_a.float().t()
                gate_up = gate_up + SCALE * low @ gate_up_b[slot].float().t()
            act = rel.swiglu(
                gate_up[:, :INTER], gate_up[:, INTER:], limit or float("inf")
            )
            if not token.numel():
                continue
            act_q = quantize_fp8(act.bfloat16(), dequantize=True).float()
            down = act_q @ w2_values[slot].t()
            if adapted:
                down = down + SCALE * (
                    act @ down_a[slot].float().t() @ down_b.float().t()
                )
            total.index_add_(0, token, down * weights[token, route][:, None])
        return total

    def off(got, want):
        return float((got.float() - want).norm() / want.norm().clamp_min(1e-9))

    want = moe(True)
    if not want.any():  # one token whose routes all go to the other ranks
        assert not out.any()
        return
    assert off(moe(False), want) > 0.1, "the adapters must matter here"
    assert off(out, want) < 0.02
