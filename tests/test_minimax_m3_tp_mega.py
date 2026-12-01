# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3 under TP MegaMoE: a MoE layer's output is all-reduced exactly
once a step, whichever path the step takes.

The MoE op owns the decision: the kernel all-reduces the steps it takes, the
block all-reduces the others itself. So whatever reads the output next -- the
next layer's input norm, the final norm, the DSpark tap -- skips its own
all-reduce statically, for every row count.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter
from torch import nn

SERVED_MAX = 64


@pytest.fixture(scope="module")
def m3():
    """The model module; on a host without a usable AITER (the CPU job)
    against its stand-ins."""
    with atom_without_aiter() as load:
        yield load("atom.models.minimax_m3.model")


@pytest.fixture
def reductions(monkeypatch, m3):
    """A log of every all-reduce: by the kernel, the block, or a consumer
    (a fused all-reduce norm called without ``reduced``, the DSpark tap)."""
    log = []

    def all_reduce(hidden):
        log.append("all_reduce")
        return hidden

    def fused(hidden, residual, norm, reduced=False):
        log.append(("norm", norm, reduced))
        if not reduced:
            log.append("all_reduce")
        return hidden + residual, hidden + residual

    def fused_quant(hidden, residual, norm, reduced=False):
        out, residual_out = fused(hidden, residual, norm, reduced)
        return out, None, residual_out

    monkeypatch.setattr(m3, "tensor_model_parallel_all_reduce", all_reduce)
    monkeypatch.setattr(m3, "fused_allreduce_gemma_rms_norm", fused)
    monkeypatch.setattr(m3, "fused_allreduce_gemma_rms_norm_quant", fused_quant)
    monkeypatch.setattr(m3, "get_tensor_model_parallel_world_size", lambda: 4)
    return log


def _moe(m3, backend):
    moe = object.__new__(m3.MiniMaxM3MoE)
    nn.Module.__init__(moe)
    moe.tp_mega = True
    moe.tp_mega_shared = {"w1_shared": torch.ones(1)}
    moe._forward = lambda hidden: hidden * 2
    moe.gate = lambda hidden: hidden[:, :2]
    moe.experts = SimpleNamespace(sp_mega_moe=backend)
    return moe


def _backend(reductions, calls):
    def forward(experts, hidden, logits, shared):
        calls.append(shared)
        reductions.append("all_reduce")  # inside the kernel's launch
        return hidden * 3

    return SimpleNamespace(runs=lambda rows: 0 < rows <= SERVED_MAX, forward=forward)


@pytest.mark.parametrize("rows", [1, SERVED_MAX, SERVED_MAX + 1, 4096])
def test_the_moe_op_returns_an_all_reduced_output_on_every_step(m3, reductions, rows):
    calls = []
    moe = _moe(m3, _backend(reductions, calls))
    hidden = torch.ones(rows, 4)
    out = moe.tp_mega_forward(hidden)
    served = rows <= SERVED_MAX
    torch.testing.assert_close(out, hidden * (3 if served else 2))
    assert reductions == ["all_reduce"]
    # The block hands the backend its own shared expert, explicitly.
    assert calls == ([moe.tp_mega_shared] if served else [])


def test_before_the_backend_exists_the_block_still_reduces(m3, reductions):
    moe = _moe(m3, None)
    moe.tp_mega_forward(torch.ones(8, 4))
    assert reductions == ["all_reduce"]


def _decoder(m3, monkeypatch, input_reduced, tp_mega, fp8_qkv=False):
    """A MoE decoder layer; ``fp8_qkv``: its qkv_proj takes per-token FP8, so
    the input norm is the fused all-reduce + norm + quant."""
    layer = object.__new__(m3.MiniMaxM3DecoderLayer)
    nn.Module.__init__(layer)
    monkeypatch.setattr(
        m3, "_linear_consumes_per_token_fp8", lambda linear: fp8_qkv and linear == "qkv"
    )
    layer.self_attn = lambda positions, hidden_states, hidden_states_scale: (
        hidden_states
    )
    layer.self_attn.qkv_proj = "qkv"  # (read by the stubbed check only)
    layer.is_moe_layer = True
    layer.block_sparse_moe = lambda hidden: hidden
    layer.block_sparse_moe.tp_mega = tp_mega
    layer.input_layernorm = "input_layernorm"
    layer.post_attention_layernorm = "post_attention_layernorm"
    layer.input_reduced = input_reduced
    return layer


@pytest.mark.parametrize("fp8_qkv", [True, False])
@pytest.mark.parametrize("input_reduced", [True, False])
def test_the_input_norm_after_a_tp_mega_layer_skips_its_all_reduce(
    m3, monkeypatch, reductions, input_reduced, fp8_qkv
):
    layer = _decoder(m3, monkeypatch, input_reduced, False, fp8_qkv)
    x = torch.ones(SERVED_MAX + 1, 4)
    layer.forward(None, x, torch.zeros_like(x))
    norms = [entry for entry in reductions if isinstance(entry, tuple)]
    assert norms == [
        ("norm", "input_layernorm", input_reduced),
        # The attention output is TP-partial: that norm always reduces it.
        ("norm", "post_attention_layernorm", False),
    ]


@pytest.mark.parametrize("tp_mega", [True, False])
def test_the_dspark_tap_reduces_only_a_partial_output(
    m3, monkeypatch, reductions, tp_mega
):
    layer = _decoder(m3, monkeypatch, False, tp_mega)
    out = layer.aux_hidden_state((torch.ones(4, 4), torch.ones(4, 4)))
    torch.testing.assert_close(out, torch.full((4, 4), 2.0))
    assert reductions == ([] if tp_mega else ["all_reduce"])


@pytest.mark.parametrize("selected", [True, False])
def test_the_reduced_flags_follow_the_layer_before(m3, monkeypatch, selected):
    """`_tp_mega_layer` is what sets `input_reduced` (layer i - 1) and the
    final norm's flag (the last layer): MoE layers under TP MegaMoE only."""
    monkeypatch.setattr(m3, "tp_mega_moe_selected", lambda config: selected)
    monkeypatch.setattr(m3, "get_current_atom_config", lambda: None)
    monkeypatch.setattr(m3, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(m3, "_is_moe_layer", lambda config, i: i != 1)
    assert [m3._tp_mega_layer(None, i) for i in (-1, 0, 1, 2)] == [
        False,
        selected,
        False,
        selected,
    ]
    monkeypatch.setattr(m3, "get_tensor_model_parallel_world_size", lambda: 1)
    assert not m3._tp_mega_layer(None, 0)
