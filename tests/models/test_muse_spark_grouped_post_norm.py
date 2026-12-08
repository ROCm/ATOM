# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Muse Spark under TP + EP on gfx1250 runs the real top-k routes on AITER's
grouped MoE with the post-expert norm applied per route, instead of top_k
expanded slots. Every other configuration keeps the slots.

CPU checks of the gate and the forward wiring, with AITER's fused_moe stubbed.
"""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs
from torch import nn


@pytest.fixture(scope="module")
def ms():
    with atom_under_stubs() as load:
        yield load("atom.models.muse_spark")


def _method(ms, **overrides):
    method = object.__new__(ms.Mxfp4MoEMethod)
    attrs = {
        "is_gfx1250": True,
        "quant_type": ms.QuantType.per_1x32,
        "is_guinterleave": True,
        "use_triton_ep": False,
        "static_input_scales": False,
        "fp8_activations": False,
    }
    attrs.update(overrides)
    for name, value in attrs.items():
        setattr(method, name, value)
    return method


def _experts(ms, method=None, **overrides):
    attrs = {
        "quant_method": _method(ms) if method is None else method,
        "use_ep": True,
        "tp_size": 1,
        "dp_size": 1,
        "has_bias": False,
    }
    attrs.update(overrides)
    return SimpleNamespace(**attrs)


@pytest.mark.parametrize(
    "case",
    [
        "single_gpu",
        "tp_experts",
        "ep_over_tp_sharded_experts",
        "dp",
        "eplb",
        "not_mxfp4",
        "per_token",
        "gate_up_separated",
        "triton_ep",
        "static_scales",
        "fp8_activations",
        "bias",
        "gfx950",
    ],
)
def test_other_paths_keep_the_slots(ms, case):
    config = SimpleNamespace(eplb_enable=case == "eplb")
    experts = {
        "single_gpu": lambda: _experts(ms, use_ep=False),
        "tp_experts": lambda: _experts(ms, use_ep=False, tp_size=4),
        "ep_over_tp_sharded_experts": lambda: _experts(ms, tp_size=4),
        "dp": lambda: _experts(ms, dp_size=2),
        "not_mxfp4": lambda: _experts(ms, method=SimpleNamespace()),
        "per_token": lambda: _experts(
            ms, method=_method(ms, quant_type=ms.QuantType.per_Token)
        ),
        "gate_up_separated": lambda: _experts(
            ms, method=_method(ms, is_guinterleave=False)
        ),
        "triton_ep": lambda: _experts(ms, method=_method(ms, use_triton_ep=True)),
        "static_scales": lambda: _experts(
            ms, method=_method(ms, static_input_scales=True)
        ),
        "fp8_activations": lambda: _experts(
            ms, method=_method(ms, fp8_activations=True)
        ),
        "bias": lambda: _experts(ms, has_bias=True),
        "gfx950": lambda: _experts(ms, method=_method(ms, is_gfx1250=False)),
    }.get(case, lambda: _experts(ms))()
    assert not ms._grouped_post_norm_supported(experts, config)


def test_init_binds_the_gate(ms, monkeypatch):
    extra, calls = {"gate_mode": object()}, []

    def experts(**kwargs):
        ex = _experts(ms, activation=object())
        ex.quant_method.fused_moe_extra_args = lambda layer, activation: (
            calls.append((layer, activation)) or extra
        )
        return ex

    monkeypatch.setattr(ms, "FusedMoE", experts)
    monkeypatch.setattr(ms, "ReplicatedLinear", lambda *args, **kwargs: nn.Identity())
    hf_config = SimpleNamespace(
        num_shared_experts=0,
        num_experts_per_tok=2,
        output_multiplier=1.0,
        routed_scaling_factor=1.0,
        moe_hidden_size=8,
        post_norm_eps=1e-5,
        hidden_size=16,
        num_local_experts=4,
        rms_norm_eps=1e-5,
        moe_intermediate_size=8,
    )
    config = SimpleNamespace(
        hf_config=hf_config,
        quant_config=None,
        enable_dp_attention=False,
        moe_backend="standard",
        fake_eplb=False,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        eplb_enable=False,
    )
    moe = ms.MuseSparkMoE(config, prefix="mlp")
    assert moe.grouped_post_norm
    # The method's extra args are resolved once, outside the compiled forward.
    assert moe.grouped_moe_args is extra
    assert calls == [(moe.experts, moe.experts.activation)]
    config.eplb_enable = True
    moe = ms.MuseSparkMoE(config, prefix="mlp")
    assert not moe.grouped_post_norm and moe.grouped_moe_args is None
    assert len(calls) == 1


class _Gate(nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.logits = logits
        self.e_score_correction_bias = torch.zeros(logits.shape[1])

    def forward(self, x):
        return self.logits


class _SlotExperts:
    tp_size = 1
    ep_size = 4

    def __init__(self, dim):
        self.dim = dim
        self.rows = None
        self.w13_weight = torch.empty(1)
        self.w2_weight = torch.empty(2)
        self.w13_weight_scale = torch.empty(3)
        self.w2_weight_scale = torch.empty(4)
        self.expert_mask = torch.ones(4, dtype=torch.int32)
        self.activation = object()
        self.quant_method = SimpleNamespace(
            hidden_pad=object(), intermediate_pad=object()
        )

    def __call__(self, slots, ids):
        self.rows = slots.shape[0]
        return torch.ones(slots.shape[0], self.dim, dtype=slots.dtype)


def _moe(ms, grouped_post_norm, tokens=3, hidden=16, dim=8, top_k=2, experts=4):
    moe = object.__new__(ms.MuseSparkMoE)
    nn.Module.__init__(moe)
    moe.top_k = top_k
    moe.multiplier = 1.0
    moe.route_scale = 1.0
    moe.expert_dim = dim
    moe.post_norm_eps = 1e-5
    moe.grouped_post_norm = grouped_post_norm
    moe.grouped_moe_args = {"gate_mode": object(), "swiglu_limit": object()}
    moe.gate = _Gate(torch.randn(tokens, experts))
    moe.pre_expert_proj = lambda x: x[:, :dim]
    moe.pre_expert_norm = lambda h: h * 2
    moe.post_expert_norm = SimpleNamespace(
        effective_weight=torch.ones(dim, dtype=torch.bfloat16)
    )
    moe.experts = _SlotExperts(dim)
    moe.post_expert_proj = lambda out: out * 3
    return moe, torch.randn(tokens, hidden, dtype=torch.bfloat16)


def test_forward_runs_the_real_routes_with_the_post_norm(ms, monkeypatch):
    moe, x = _moe(ms, grouped_post_norm=True)
    calls = []

    def fake_fused_moe(h, w1, w2, topk_weight, topk_ids, **kwargs):
        calls.append((h, w1, w2, topk_weight, topk_ids, kwargs))
        return torch.ones(h.shape[0], moe.expert_dim, dtype=h.dtype)

    monkeypatch.setattr(ms, "fused_moe", fake_fused_moe)
    monkeypatch.setattr(ms, "tensor_model_parallel_all_reduce", lambda t: t + 10)

    out = moe.forward(x)

    assert moe.experts.rows is None  # the slot experts never ran
    ((h, w1, w2, scores, ids, kwargs),) = calls
    ex = moe.experts
    expected_scores, expected_ids = ms.muse_route(
        moe.gate.logits, moe.gate.e_score_correction_bias, moe.top_k, 1.0, 1.0
    )
    torch.testing.assert_close(h, (x[:, : moe.expert_dim] * 2).to(x.dtype))
    torch.testing.assert_close(scores, expected_scores)
    assert ids.dtype == torch.int32 and torch.equal(ids, expected_ids)
    assert w1 is ex.w13_weight and w2 is ex.w2_weight
    assert kwargs["w1_scale"] is ex.w13_weight_scale
    assert kwargs["w2_scale"] is ex.w2_weight_scale
    assert kwargs["expert_mask"] is ex.expert_mask
    assert kwargs["activation"] is ex.activation
    assert kwargs["quant_type"] is ms.QuantType.per_1x32
    method = ex.quant_method
    assert kwargs["hidden_pad"] is method.hidden_pad
    assert kwargs["intermediate_pad"] is method.intermediate_pad
    for name, value in moe.grouped_moe_args.items():
        assert kwargs[name] is value
    assert kwargs["post_gemm2_rms_weight"] is moe.post_expert_norm.effective_weight
    assert kwargs["post_gemm2_rms_eps"] == moe.post_norm_eps
    torch.testing.assert_close(out, torch.full_like(out, (1 + 10) * 3))


def test_forward_without_it_keeps_the_slots(ms, monkeypatch):
    moe, x = _moe(ms, grouped_post_norm=False)
    monkeypatch.setattr(ms, "fused_moe", None)
    monkeypatch.setattr(ms, "tensor_model_parallel_all_reduce", lambda t: t)
    moe.forward(x)
    assert moe.experts.rows == x.shape[0] * moe.top_k
