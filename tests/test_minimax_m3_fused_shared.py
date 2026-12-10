# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_M3_MEGA_FUSED_SHARED: the MiniMax-M3 MoE block hands its MXFP8 shared expert to MegaMoE (CPU stand-ins)."""

import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

pytest.importorskip("aiter")

from atom.model_ops.fused_moe import mega_shared_experts as msh
from atom.models.minimax_m3 import model as m3_model


class _FakeSharedExperts:
    made = []

    def __init__(self, x, x_scale, w1, w1_scale, w2, w2_scale):
        self.args = (x, x_scale, w1, w1_scale, w2, w2_scale)
        self.output = torch.zeros(1, x.shape[0], 8, dtype=torch.bfloat16)
        _FakeSharedExperts.made.append(self)


@pytest.fixture
def fake_aiter_shared(monkeypatch):
    _FakeSharedExperts.made.clear()
    mod = types.ModuleType("aiter.ops.flydsl.shared_expert")
    mod.SharedExperts = _FakeSharedExperts
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.shared_expert", mod)
    return _FakeSharedExperts


def _moe(take: bool, log: list):
    """A stand-in block whose routed MoE (`_routed_plus_shared`) takes the hand-off as MoriV2's kernel would."""
    fsh = {k: f"prepared {k}" for k in ("w1", "w1_scale", "w2", "w2_scale")}
    moe = SimpleNamespace(_fsh=fsh, _fsh_ready=True, alt_stream=MagicMock())
    moe.shared_experts = MagicMock(side_effect=AssertionError("no side-stream MLP"))

    def routed_plus_shared(hidden, addend, before_add=None):
        taken = msh.take_mega_fused_shared() if take else None
        log.append(("routed", taken, addend, before_add))
        return MagicMock(view=lambda *_: "out")

    moe._routed_plus_shared = routed_plus_shared
    moe._fused_shared_forward = lambda h, s: m3_model.MiniMaxM3MoE._fused_shared_forward(
        moe, h, s
    )
    return moe


@pytest.mark.parametrize("entry", ["dual", "single"])
def test_the_shared_expert_rides_megamoe_and_the_glue_epilogue_adds_it(
    fake_aiter_shared, entry, monkeypatch
):
    monkeypatch.setattr(
        torch.cuda, "current_stream", MagicMock(side_effect=AssertionError("no streams"))
    )
    log = []
    moe = _moe(take=True, log=log)
    hidden = torch.zeros(4, 64, dtype=torch.bfloat16)
    x = torch.zeros(4, 64, dtype=torch.float8_e4m3fn)
    x_scale = torch.zeros(4, 2, dtype=torch.float8_e8m0fnu)
    fn = (
        m3_model.MiniMaxM3MoE.dual_stream_moe_forward
        if entry == "dual"
        else m3_model.MiniMaxM3MoE.single_stream_moe_forward
    )

    out = fn(moe, hidden, (x, x_scale))

    (se,) = fake_aiter_shared.made
    assert se.args[0] is x or torch.equal(se.args[0], x)
    assert se.args[1].dtype == torch.uint8, "SharedExperts takes raw E8M0 bytes"
    assert se.args[2:] == ("prepared w1", "prepared w1_scale", "prepared w2", "prepared w2_scale")
    ((_, taken, addend, before),) = log
    assert taken is se, "MegaMoE got the shared expert"
    assert addend.data_ptr() == se.output[0].data_ptr(), "the epilogue adds its output"
    assert before is None, "one stream: nothing to join"
    assert out == "out"
    moe.shared_experts.assert_not_called()


def test_a_megamoe_that_did_not_take_it_is_an_error(fake_aiter_shared):
    moe = _moe(take=False, log=[])
    hidden = torch.zeros(4, 64, dtype=torch.bfloat16)
    shared_in = (
        torch.zeros(4, 64, dtype=torch.float8_e4m3fn),
        torch.zeros(4, 2, dtype=torch.float8_e8m0fnu),
    )
    with pytest.raises(RuntimeError, match="never written"):
        m3_model.MiniMaxM3MoE._fused_shared_forward(moe, hidden, shared_in)


def test_no_prepared_weights_keeps_the_second_stream():
    moe = SimpleNamespace(_fsh=None)
    assert not m3_model._fused_shared_serves(moe, torch.zeros(2, 8))
    moe = SimpleNamespace()  # older stand-ins without the attribute
    assert not m3_model._fused_shared_serves(moe, torch.zeros(2, 8))


def test_a_non_mxfp8_shared_expert_is_refused_at_load():
    lin = SimpleNamespace(quant_type=None, params_dtype=torch.bfloat16)
    moe = SimpleNamespace(
        _fused_shared=True,
        _fsh=None,
        shared_experts=SimpleNamespace(gate_up_proj=lin, down_proj=lin),
    )
    m3_model.MiniMaxM3MoE._prepare_fused_shared(moe)
    assert moe._fused_shared is False and moe._fsh is None
