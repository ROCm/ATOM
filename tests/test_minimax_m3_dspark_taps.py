# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3 DSpark taps: a tap on layer k reads layer k+1's input-norm
residual (the post-layer sum, all-reduced by that fused norm) instead of a
forward hook that all-reduces layer k's output once more; the stage's last
layer, and every other model, keep the forward hook."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture
def model(monkeypatch):
    if not torch.cuda.is_available():
        dispatch = types.ModuleType("atom.models.minimax_m3.mono.dispatch")
        dispatch.MonoDecode = type("MonoDecode", (), {})
        monkeypatch.setitem(sys.modules, dispatch.__name__, dispatch)
    with atom_without_aiter() as load:
        yield load("atom.models.minimax_m3.model")


def _drafter():
    from atom.spec_decode import drafter

    return drafter


def _layer(model):
    """A dense `MiniMaxM3DecoderLayer` without its constructor; attention and
    MLP pass their input through."""
    layer = model.MiniMaxM3DecoderLayer.__new__(model.MiniMaxM3DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.is_moe_layer = False
    layer.input_layernorm = layer.post_attention_layernorm = "norm"
    layer.self_attn = lambda positions, hidden_states, hidden_states_scale: (
        hidden_states
    )
    layer.self_attn.qkv_proj = SimpleNamespace()
    layer.mlp = lambda hidden: hidden
    layer.mlp.gate_up_proj = SimpleNamespace()
    layer.input_ar_mxfp8 = layer.post_attention_ar_mxfp8 = False
    # (attributes a TP MegaMoE build of the layer reads; inert here)
    layer.prev_tp_small_block, layer.input_reduced = None, False
    return layer


def _stage(model, monkeypatch, n=3, taps=(0, 2)):
    reduced = []

    def fused(hidden, residual, norm, **kwargs):
        reduced.append(hidden)  # the fused all-reduce + add + norm
        return hidden + residual, hidden + residual

    monkeypatch.setattr(model, "fused_allreduce_gemma_rms_norm", fused)
    layers = torch.nn.ModuleList([_layer(model) for _ in range(n)])
    stage = SimpleNamespace(layers=layers, start_layer=0, end_layer=n)
    model.MiniMaxM3Model._wire_output_taps(stage)
    seen = []
    drafter = _drafter()
    spec = drafter.AuxCaptureSpec(
        layer_ids=taps, hidden_size=8, extract=lambda out, m: m.aux_hidden_state(out)
    )
    drafter.install_aux_taps(
        SimpleNamespace(model=SimpleNamespace(layers=layers)),
        spec,
        taps,
        lambda lid, extract: lambda m, inputs, out: seen.append((lid, extract(out, m))),
    )
    return layers, seen, reduced


def test_a_tap_is_read_off_the_next_input_norm(model, monkeypatch):
    layers, seen, reduced = _stage(model, monkeypatch)
    assert not layers[0]._forward_hooks and len(layers[0].output_taps) == 1
    # the stage's last layer keeps the forward hook
    assert len(layers[2]._forward_hooks) == 1 and not layers[2].output_taps
    hidden, residual = torch.full((5, 8), 2.0), torch.ones(5, 8)
    layers[1].forward(None, hidden, residual)
    assert [lid for lid, _ in seen] == [0]
    torch.testing.assert_close(seen[0][1], hidden + residual, rtol=0, atol=0)
    # no all-reduce beyond the layer's own two fused norms
    assert len(reduced) == 2


def test_sp_prefill_fires_the_installed_taps(model, monkeypatch):
    from atom.models.minimax_m3 import sp_prefill

    layers, seen, _ = _stage(model, monkeypatch)
    full = torch.ones(3, 8)
    sp_prefill._fire_output_hooks(layers[0], None, full)
    assert [lid for lid, _ in seen] == [0]
    torch.testing.assert_close(seen[0][1], full)


def test_other_layers_keep_the_forward_hook(model):
    drafter = _drafter()
    layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
    spec = drafter.AuxCaptureSpec(layer_ids=(0,), hidden_size=8, extract=None)
    drafter.install_aux_taps(
        SimpleNamespace(model=SimpleNamespace(layers=layers)),
        spec,
        (0,),
        lambda lid, ex: lambda *a: None,
    )
    assert len(layers[0]._forward_hooks) == 1
