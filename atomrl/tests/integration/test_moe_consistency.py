# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Qwen3-MoE train/infer consistency kernels (ATOMRL_CONSISTENT=1).

Run inside the ATOM image: pytest tests/integration/test_moe_consistency.py
"""

from __future__ import annotations

import types

import pytest
import torch

bi = pytest.importorskip("atomrl.moe.batch_invariant_experts")
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

E, H, I, K = 16, 2048, 768, 8
SIZES = (1, 3, 16, 33, 255, 1024, 1025)


def _rows_invariant(fn, x):
    full = fn(x)
    for m in SIZES:
        for off in (0, x.shape[0] - m):
            assert torch.equal(fn(x[off : off + m]), full[off : off + m]), (m, off)
    assert torch.equal(fn(x), full)
    return full


@pytest.fixture
def moe_weights():
    torch.manual_seed(0)
    gate_up = (torch.randn(E, 2 * I, H, device="cuda") * 0.02).bfloat16()
    down = (torch.randn(E, H, I, device="cuda") * 0.02).bfloat16()
    gate = (torch.randn(E, H, device="cuda") * 0.02).bfloat16()
    x = torch.randn(2048, H, device="cuda").bfloat16()
    return gate_up, down, gate, x


@gpu
def test_router_gemm_rows_do_not_depend_on_m(moe_weights):
    _, _, gate, x = moe_weights
    full = _rows_invariant(lambda t: bi.router_gemm(t, gate), x)
    assert (full.float() - x.float() @ gate.float().t()).abs().max() < 0.05
    w = gate.clone().requires_grad_(True)
    xg = x[:64].clone().requires_grad_(True)
    bi.router_gemm(xg, w).float().sum().backward()
    xr, wr = x[:64].clone().requires_grad_(True), gate.clone().requires_grad_(True)
    torch.nn.functional.linear(xr, wr).float().sum().backward()
    assert torch.allclose(xg.grad.float(), xr.grad.float(), atol=1e-2)
    assert torch.allclose(w.grad.float(), wr.grad.float(), atol=1e-1)


@gpu
def test_fused_route_matches_softmax_topk():
    torch.manual_seed(0)
    logits = torch.randn(500, 128, device="cuda").bfloat16()
    w, ids, ones = bi.fused_route(logits, K, True)
    probs = torch.softmax(logits.float(), dim=-1)
    top, _ = torch.topk(probs, K, dim=-1)
    # bf16 logits tie at the K-th probability, and which tied expert torch.topk
    # keeps differs between torch builds: compare what the chosen experts score.
    assert torch.equal(probs.gather(1, ids.long()).sort(-1).values, top.sort(-1).values)
    assert bool((ids.long().sort(-1).values.diff(dim=-1) > 0).all())
    assert torch.allclose(w.float(), top / top.sum(-1, keepdim=True), atol=1e-2)
    assert ones.shape == (500 * K, 1) and bool((ones == 1).all())
    x = torch.randn(500, H, device="cuda").bfloat16()
    w2, ids2, _, x_rep = bi.fused_route_expand(logits, x, K, True)
    assert torch.equal(w2, w) and torch.equal(ids2, ids)
    assert torch.equal(x_rep, x.repeat_interleave(K, dim=0))


@gpu
def test_bf16_experts_rows_do_not_depend_on_batch(moe_weights):
    from aiter.ops.shuffle import shuffle_weight

    gate_up, down, gate, x = moe_weights
    w13 = shuffle_weight(gate_up, layout=(16, 16))
    w2 = shuffle_weight(down, layout=(16, 16))

    def rollout(t):
        w, ids, ones, x_rep = bi.fused_route_expand(bi.router_gemm(t, gate), t, K, True)
        return bi.batch_invariant_experts_core(
            t, w13, w2, w, ids, ones=ones, x_rep=x_rep
        )

    full = _rows_invariant(rollout, x)
    # The trainer's experts equal rollout's on the same rows and routing.
    xt = x[:300]
    w, ids, _ = bi.fused_route(bi.router_gemm(xt, gate), K, True)
    experts = bi.BatchInvariantHFExperts(
        types.SimpleNamespace(gate_up_proj=gate_up, down_proj=down)
    )
    assert torch.equal(experts(xt, ids, w), full[:300])
    ref = bi.grouped_experts_reference(xt, ids.long(), w, gate_up, down)
    assert (ref.float() - full[:300].float()).abs().max() < 0.05


@gpu
def test_bf16_experts_backward_matches_reference(moe_weights):
    gate_up, down, gate, x = moe_weights
    xt = x[:64].clone().requires_grad_(True)
    w, ids, _ = bi.fused_route(bi.router_gemm(xt.detach(), gate), K, True)
    w = w.clone().requires_grad_(True)
    gu = gate_up.clone().requires_grad_(True)
    dn = down.clone().requires_grad_(True)
    experts = bi.BatchInvariantHFExperts(
        types.SimpleNamespace(gate_up_proj=gu, down_proj=dn)
    )
    experts(xt, ids, w).float().pow(2).sum().backward()
    grads = [t.grad.clone() for t in (xt, gu, dn, w)]
    for t in (xt, gu, dn, w):
        t.grad = None
    bi.grouped_experts_reference(xt, ids.long(), w, gu, dn).float().pow(
        2
    ).sum().backward()
    for got, t in zip(grads, (xt, gu, dn, w)):
        assert torch.allclose(got.float(), t.grad.float(), rtol=0.05, atol=0.05)


@gpu
def test_fp8_expert_quant_matches_atom_online_quant(moe_weights):
    from aiter import QuantType, dtypes
    from aiter.ops.shuffle import shuffle_weight

    quark = pytest.importorskip("atom.quantization.quark.utils")
    bf = pytest.importorskip("atomrl.moe.batch_invariant_fp8_experts")
    gate_up = moe_weights[0][:4]
    q, s = bf.quant_weight_atom(gate_up)
    ref_q = torch.empty_like(q)
    ref_s = torch.empty_like(s)
    for e in range(gate_up.shape[0]):
        rq, rs = quark.quant_weight_online(
            gate_up[e],
            online_quant_type=QuantType.per_1x128,
            online_quant_dtype=dtypes.fp8,
        )
        ref_q[e], ref_s[e] = rq, rs
    ref_q = shuffle_weight(ref_q, layout=(16, 16))
    assert torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(s, ref_s)


@gpu
def test_dense_and_expert_fp8_weight_quantizers_agree():
    """The two weight quantizers write the same bytes, so a weight that flowed through
    either one (a fallback, a moved layer) would not change value."""
    bf = pytest.importorskip("atomrl.moe.batch_invariant_fp8_experts")
    fp8_dense = pytest.importorskip("atomrl.lumen.ops.gemm.fp8_dense")
    torch.manual_seed(3)
    # Magnitudes over five decades per row, so blocks reach the e4m3 subnormal range
    # and values land close to rounding ties.
    scale = 10 ** (torch.rand(512, 1, device="cuda") * 5 - 3)
    w = (torch.randn(512, 512, device="cuda") * scale).to(torch.bfloat16)
    q, s, _t, _t_s = fp8_dense._quant_weights([w])
    q_e, s_e = bf.quant_weight_atom(w[None])
    assert torch.equal(q.view(torch.uint8), q_e[0].view(torch.uint8))
    assert torch.equal(s, s_e[0])


@gpu
def test_fp8_experts_rows_do_not_depend_on_batch(moe_weights):
    bf = pytest.importorskip("atomrl.moe.batch_invariant_fp8_experts")
    gate_up, down, gate, x = moe_weights
    q13, s13 = bf.quant_weight_atom(gate_up)
    q2, s2 = bf.quant_weight_atom(down)

    def rollout(t):
        w, ids, ones, x_rep = bi.fused_route_expand(bi.router_gemm(t, gate), t, K, True)
        return bf.batch_invariant_fp8_experts_core(
            t, q13, q2, s13, s2, w, ids, ones=ones, x_rep=x_rep
        )

    full = _rows_invariant(rollout, x)
    xt = x[:300]
    w, ids, _ = bi.fused_route(bi.router_gemm(xt, gate), K, True)
    experts = bf.BatchInvariantFp8HFExperts(
        types.SimpleNamespace(gate_up_proj=gate_up, down_proj=down)
    )
    assert torch.equal(experts(xt, ids, w), full[:300])
    ref = bi.grouped_experts_reference(xt, ids.long(), w, gate_up, down)
    assert (ref.float() - full[:300].float()).abs().max() < 0.1


def test_fp8_moe_sync_allows_only_block_fp8_expert_buffers():
    sync = pytest.importorskip("atomrl.engine.inference.atom_fp8_moe_sync")

    class Fp8MoEMethod:
        quant_type = types.SimpleNamespace(name="per_1x128")
        need_normalize_e4m3fn_to_e4m3fnuz = False

    fp8 = torch.empty(2, 128, 128, dtype=torch.float8_e4m3fn)
    module = types.SimpleNamespace(quant_method=Fp8MoEMethod())
    assert sync._is_block_fp8_experts(module, fp8)
    assert not sync._is_block_fp8_experts(module, fp8.to(torch.bfloat16))
    Fp8MoEMethod.quant_type = types.SimpleNamespace(name="per_Token")
    assert not sync._is_block_fp8_experts(module, fp8)
