# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Exercise the Muse fusion gates and gfx950 call sites with real AITER."""

from types import SimpleNamespace

import pytest
import torch
from conftest import gpu_stack_import
from torch import nn


def _config():
    return SimpleNamespace(
        torch_dtype=torch.bfloat16, hf_config=SimpleNamespace(hidden_size=8192)
    )


def test_muse_gfx1250_dispatch_does_not_require_gfx950_operators(monkeypatch):
    muse = gpu_stack_import("atom.models.muse_spark")
    monkeypatch.setattr(muse, "get_gfx", lambda: "gfx1250")
    monkeypatch.delenv("ATOM_MUSE_FLYDSL", raising=False)
    assert muse._use_muse_flydsl(_config())
    assert muse._has_muse_attention_output_gate()
    assert not muse._use_muse_split_topk_gfx950()
    monkeypatch.setenv("ATOM_MUSE_FLYDSL", "0")
    assert not muse._use_muse_flydsl(_config())


def test_muse_gfx950_dispatch_with_older_aiter(monkeypatch):
    muse = gpu_stack_import("atom.models.muse_spark")
    monkeypatch.setattr(muse, "get_gfx", lambda: "gfx950")
    monkeypatch.delenv("ATOM_MUSE_FLYDSL", raising=False)
    topk = gpu_stack_import("aiter.ops.topk")
    monkeypatch.delattr(topk, "MUSE_SPLIT_TOPK_ARCHS", raising=False)
    try:
        from aiter.ops.flydsl import muse_residual_gate
    except ImportError:
        pass
    else:
        monkeypatch.delattr(
            muse_residual_gate, "MUSE_RESIDUAL_GATE_ARCHS", raising=False
        )
    assert not muse._use_muse_flydsl(_config())
    assert not muse._use_muse_split_topk_gfx950()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@torch.inference_mode()
def test_muse_gfx950_atom_fusions(monkeypatch):
    muse = gpu_stack_import("atom.models.muse_spark")
    if muse.get_gfx() != "gfx950":
        pytest.skip("requires gfx950")
    monkeypatch.delenv("ATOM_MUSE_FLYDSL", raising=False)
    if not (
        muse._use_muse_flydsl(_config())
        and muse._use_muse_split_topk_gfx950()
        and muse._has_muse_attention_output_gate()
    ):
        pytest.skip("requires AITER's gfx950 Muse operators")

    from aiter.ops.flydsl import (
        flydsl_muse_post_expert_combine,
        flydsl_muse_residual_gate_rmsnorm,
    )

    torch.manual_seed(4186)
    shape = (66, 8192)
    x = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    positions = torch.arange(shape[0], device=x.device)

    class IdentityAttention(nn.Module):
        def forward(self, positions, x):
            return x

    layer = muse.MuseSparkDecoderLayer.__new__(muse.MuseSparkDecoderLayer)
    nn.Module.__init__(layer)
    layer.input_layernorm = muse.MuseRMSNorm(8192, 1e-5)
    layer.pre_feedforward_layernorm = muse.MuseRMSNorm(8192, 1e-5)
    layer.post_feedforward_layernorm = muse.MuseRMSNorm(8192, 1e-8, input_scale=True)
    layer.post_attention_residual_gate = muse.MuseResidualGate(8192, 0.3)
    layer.post_feedforward_residual_gate = muse.MuseResidualGate(8192, 0.3)
    layer.self_attn = IdentityAttention()
    layer.mlp = nn.Identity()
    layer.post_attn_eps = 1e-8
    layer._flydsl_gate = flydsl_muse_residual_gate_rmsnorm
    layer.cuda()
    for child in layer.children():
        if isinstance(child, (muse.MuseRMSNorm, muse.MuseResidualGate)):
            child.process_weights_after_loading()

    expected = layer(positions, x.float())
    next_norm = layer.input_layernorm
    actual, next_x = layer(
        positions, x.float(), next_norm(x.float()).bfloat16(), next_norm
    )
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.032)
    torch.testing.assert_close(
        next_x, next_norm(expected).bfloat16(), rtol=0.02, atol=0.032
    )

    class Experts(nn.Module):
        tp_size = ep_size = 1

        def forward(self, x, ids):
            return (x.float() * (1 + ids / 256)).bfloat16()

    moe = muse.MuseSparkMoE.__new__(muse.MuseSparkMoE)
    nn.Module.__init__(moe)
    moe.top_k, moe.expert_dim = 8, 4096
    moe.multiplier, moe.route_scale, moe.post_norm_eps = 0.3, 1.0, 1e-8
    moe.use_native_slots = False
    moe.use_aiter_routing = moe.use_split_routing = moe.use_muse_flydsl = True
    moe.gate = muse.MuseRouter(8192, 256).cuda()
    moe.gate.weight.normal_(std=5e-4)
    moe.gate.e_score_correction_bias.copy_(torch.arange(256, device=x.device) / 1024)
    moe.gate.process_weights_after_loading()
    assert moe.gate.split_weight is not None
    moe.pre_expert_proj = lambda hidden: hidden[:, :4096].contiguous()
    moe.post_expert_proj = nn.Identity()
    moe.pre_expert_norm = muse.MuseRMSNorm(4096, 1e-5).cuda()
    moe.post_expert_norm = muse.MuseRMSNorm(4096, 1e-8, input_scale=True).cuda()
    moe.pre_expert_norm.process_weights_after_loading()
    moe.post_expert_norm.process_weights_after_loading()
    moe.experts = Experts()
    moe._flydsl_combine = flydsl_muse_post_expert_combine

    scores, ids = moe._route(x)
    ref_scores, ref_ids = muse.muse_route(
        torch.nn.functional.linear(x.float(), moe.gate.weight),
        moe.gate.e_score_correction_bias,
        moe.top_k,
        moe.multiplier,
        moe.route_scale,
    )
    torch.testing.assert_close(ids.sort(-1).values, ref_ids.int().sort(-1).values)
    torch.testing.assert_close(
        scores.gather(1, ids.argsort(-1)),
        ref_scores.gather(1, ref_ids.argsort(-1)),
        rtol=1e-3,
        atol=1e-5,
    )
    expected = moe(x)
    moe.use_aiter_routing = moe.use_muse_flydsl = False
    torch.testing.assert_close(moe(x), expected, rtol=0.02, atol=0.016)

    o, gate = x[:, :512], x[:, 512:1024]
    actual = muse._muse_attention_output_gate(o, gate, 64, 1e-5, None)
    expected = muse.muse_rms(o.reshape(-1, 64), None, 1e-5).view_as(o)
    expected = expected.bfloat16() * gate.sigmoid()
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.016)
