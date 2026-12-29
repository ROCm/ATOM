# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Muse Spark's gfx1250 AITER fusions (`muse_flydsl_decision`): when they turn
on, the DSpark taps of the fused layer loop, and the fused call sites against
the unfused modules with the real AITER operators, on any arch those support.
"""

import importlib
from types import SimpleNamespace

import pytest
import torch
from aiter.jit.utils.chip_info import get_gfx_runtime
from torch import nn

import atom.models.muse_spark.model as muse


def _config(hidden_size=8192, torch_dtype=torch.bfloat16):
    return SimpleNamespace(
        torch_dtype=torch_dtype, hf_config=SimpleNamespace(hidden_size=hidden_size)
    )


def test_the_fusions_are_wired_for_gfx1250_only(monkeypatch):
    monkeypatch.delenv("ATOM_MUSE_FLYDSL", raising=False)
    monkeypatch.setattr(muse, "get_gfx_runtime", lambda: "gfx950")
    enabled, reason = muse.muse_flydsl_decision(_config())
    assert not enabled and "gfx950" in reason


def test_the_fusions_follow_the_switch_and_the_model(monkeypatch):
    monkeypatch.setattr(muse, "get_gfx_runtime", lambda: "gfx1250")
    monkeypatch.setenv("ATOM_MUSE_FLYDSL", "0")
    assert muse.muse_flydsl_decision(_config()) == (False, "ATOM_MUSE_FLYDSL=0")
    monkeypatch.delenv("ATOM_MUSE_FLYDSL")
    assert not muse.muse_flydsl_decision(_config(hidden_size=4096))[0]
    assert not muse.muse_flydsl_decision(_config(torch_dtype=torch.float16))[0]


def test_the_fusions_need_the_aiter_operators(monkeypatch):
    monkeypatch.setattr(muse, "get_gfx_runtime", lambda: "gfx1250")
    monkeypatch.delenv("ATOM_MUSE_FLYDSL", raising=False)
    topk = importlib.import_module("aiter.ops.topk")
    monkeypatch.delattr(topk, "MUSE_SPLIT_TOPK_ARCHS", raising=False)
    enabled, reason = muse.muse_flydsl_decision(_config())
    assert not enabled and "AITER" in reason


def test_the_fused_layer_loop_writes_the_drafter_taps():
    # The loop calls forward_flydsl directly, as the k1 loop calls forward_k1, so
    # it writes the DSpark aux buffers itself (set_aux_hidden_state_rows).
    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.Identity()

        def forward_flydsl(self, positions, stream, attn_in, next_norm):
            return stream + 1, None if next_norm is None else attn_in

    model = muse.MuseSparkTextModel.__new__(muse.MuseSparkTextModel)
    nn.Module.__init__(model)
    model.k1, model.use_muse_flydsl = False, True
    model.layers = nn.ModuleList(Layer() for _ in range(3))
    model.start_layer, model.end_layer = 0, 3
    model.norm = nn.Identity()
    taps = [torch.zeros(8, 8, dtype=torch.bfloat16) for _ in range(2)]
    model.set_aux_hidden_state_rows((0, 2), taps)
    hidden = torch.randn(5, 8, dtype=torch.bfloat16)

    out = muse.MuseSparkTextModel.forward(
        model, None, torch.arange(5), inputs_embeds=hidden
    )

    assert torch.equal(taps[0][:5], (hidden.float() + 1).bfloat16())
    assert torch.equal(taps[1][:5], (hidden.float() + 3).bfloat16())
    assert not taps[0][5:].any() and not taps[1][5:].any()
    assert torch.equal(out, (hidden.float() + 3).to(torch.bfloat16))


def _aiter_muse_operators():
    try:
        from aiter.ops.flydsl.muse_post_expert_combine import (
            flydsl_muse_post_expert_combine,
        )
        from aiter.ops.flydsl.muse_residual_gate import (
            MUSE_RESIDUAL_GATE_ARCHS,
            flydsl_muse_residual_gate_rmsnorm,
        )
        from aiter.ops.topk import MUSE_SPLIT_TOPK_ARCHS
    except ImportError:
        pytest.skip("requires AITER's Muse operators (ROCm/aiter#9212, #9215)")
    gfx = get_gfx_runtime()
    if gfx not in MUSE_RESIDUAL_GATE_ARCHS or gfx not in MUSE_SPLIT_TOPK_ARCHS:
        pytest.skip(f"AITER's Muse operators do not run on {gfx}")
    return flydsl_muse_residual_gate_rmsnorm, flydsl_muse_post_expert_combine


@torch.inference_mode()
def test_the_fused_block_boundary_matches_the_unfused_layer():
    gate_op, _ = _aiter_muse_operators()
    torch.manual_seed(4186)
    x = torch.randn(66, 8192, dtype=torch.bfloat16, device="cuda")
    positions = torch.arange(x.shape[0], device=x.device)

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
    layer._flydsl_gate = gate_op
    layer.cuda()
    for child in layer.children():
        if isinstance(child, muse.MuseRMSNorm):
            child.weight.data.normal_(std=0.02)
        elif isinstance(child, muse.MuseResidualGate):
            child.gate.data.normal_()
        else:
            continue
        child.process_weights_after_loading()

    expected = layer(positions, x.float())
    norm = layer.input_layernorm
    attn_in = norm(x.float()).bfloat16()
    actual, next_in = layer.forward_flydsl(positions, x.float(), attn_in, norm)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.032)
    torch.testing.assert_close(
        next_in, norm(expected).bfloat16(), rtol=0.02, atol=0.032
    )
    # The last layer hands the final norm an unfused, BF16-rounded stream.
    last, none = layer.forward_flydsl(positions, x.float(), attn_in, None)
    assert none is None
    torch.testing.assert_close(last, expected, rtol=0.02, atol=0.032)


@torch.inference_mode()
def test_the_fused_moe_matches_the_unfused_moe():
    _, combine_op = _aiter_muse_operators()
    torch.manual_seed(4186)
    x = torch.randn(66, 8192, dtype=torch.bfloat16, device="cuda")

    class Experts(nn.Module):
        tp_size = ep_size = 1

        def forward(self, x, ids):
            return (x.float() * (1 + ids / 256)).bfloat16()

    moe = muse.MuseSparkMoE.__new__(muse.MuseSparkMoE)
    nn.Module.__init__(moe)
    moe.top_k, moe.expert_dim = 8, 4096
    moe.multiplier, moe.route_scale, moe.post_norm_eps = 0.3, 1.0, 1e-8
    moe.k1 = moe.use_native_slots = moe.prep_experts = moe.use_k2_route = False
    moe.use_aiter_routing = moe.use_muse_flydsl = True
    moe.gate = muse.MuseRouter(8192, 256).cuda()
    moe.gate.weight.normal_(std=5e-4)
    moe.gate.e_score_correction_bias.copy_(torch.arange(256, device=x.device) / 1024)
    # The split of MuseRouter.process_weights_after_loading on gfx1250.
    high = moe.gate.weight.to(torch.bfloat16)
    low = (moe.gate.weight - high.float()).to(torch.bfloat16)
    moe.gate.split_weight = torch.cat((high, low), dim=0)
    moe.pre_expert_proj = lambda hidden: hidden[:, :4096].contiguous()
    moe.post_expert_proj = nn.Identity()
    moe.pre_expert_norm = muse.MuseRMSNorm(4096, 1e-5).cuda()
    moe.post_expert_norm = muse.MuseRMSNorm(4096, 1e-8, input_scale=True).cuda()
    moe.pre_expert_norm.process_weights_after_loading()
    moe.post_expert_norm.process_weights_after_loading()
    moe.experts = Experts()
    moe._flydsl_combine = combine_op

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


@torch.inference_mode()
def test_the_grouped_attention_output_gate_matches_out_prep():
    fused_sigmoid_mul = importlib.import_module(
        "aiter.ops.triton.fusions.fused_sigmoid_mul"
    ).fused_sigmoid_mul
    if "rms_group_size" not in muse.inspect.signature(fused_sigmoid_mul).parameters:
        pytest.skip("requires AITER's grouped RMSNorm gate (ROCm/aiter#9214)")
    torch.manual_seed(4186)
    x = torch.randn(66, 1024, dtype=torch.bfloat16, device="cuda")
    # Strided views of one projection, as forward_heads hands them over.
    o, gate = x[:, :512], x[:, 512:]
    expected = muse._out_prep(o, gate, 1e-5, 64, torch.bfloat16)
    for unit_weight in (None, torch.ones(64, dtype=torch.bfloat16, device="cuda")):
        source = o if unit_weight is None else o.contiguous()
        actual = muse._muse_attention_output_gate(source, gate, 64, 1e-5, unit_weight)
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.016)
