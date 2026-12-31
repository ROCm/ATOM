# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_M3_MEGA_SHARED_INSIDE: MegaMoE runs the MiniMax-M3 shared expert, the routed scale and the add (CPU stand-ins)."""

import sys
import types
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import MagicMock

import pytest
import torch
from aiter_stub import atom_under_stubs

# AITER, Triton and FlyDSL are stand-ins, and so is MoRI (MoriV2's module imports
# it): nothing is launched here, so the CPU job runs these too.
_MORI = ("mori", "mori.cco", "mori.cco.device", "mori.cco.device.flydsl")
with atom_under_stubs() as _load:
    _added = [n for n in _MORI if n not in sys.modules]
    sys.modules.update({n: MagicMock(name=n) for n in _added})
    try:
        msh = _load("atom.model_ops.fused_moe.mega_shared_experts")
        mv2 = _load("atom.model_ops.fused_moe.mori_v2_prepare_finalize")
        m3_model = _load("atom.models.minimax_m3.model")
    finally:
        for _n in _added:
            sys.modules.pop(_n, None)


@pytest.fixture(autouse=True)
def _loaded_modules(monkeypatch):
    """The lazy imports of the code under test get the modules loaded above: one
    hand-off slot for the block and for MoriV2's call, not a second copy's."""
    monkeypatch.setitem(sys.modules, msh.__name__, msh)
    monkeypatch.setitem(sys.modules, mv2.__name__, mv2)


class _FakeSharedExperts:
    made: ClassVar[list] = []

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


def _never(name):
    return MagicMock(side_effect=AssertionError(f"{name} must not run"))


def _moe(take: bool, log: list, inside: bool = True):
    """A stand-in block whose routed branch (`_route_and_experts`) reaches MoriV2's call as the real one does."""
    fsh = {k: f"prepared {k}" for k in ("w1", "w1_scale", "w2", "w2_scale")}
    moe = SimpleNamespace(
        _fsh=fsh,
        _fsh_ready=False,
        _fused_shared=False,
        _shared_inside=inside,
        _shared_inside_ok=True,
        _use_dual_stream=True,
        _glue_epilogue=None,
        alt_stream=MagicMock(),
        routed_scaling_factor=2.0,
        fuse_shared_experts=False,
    )
    moe.shared_experts = _never("the side-stream shared MLP")
    moe._routed_plus_shared = _never("the block's scale + add")
    moe._scale_routed = _never("the block's scale")
    moe.combine = _never("the block's combine")
    moe.routed_expert_forward = _never("the scaled routed branch")
    moe._routed_scale = lambda: m3_model.MiniMaxM3MoE._routed_scale(moe)

    def route_and_experts(hidden):
        kwargs = mv2._shared_inside_kwargs(None, None) if take else None
        log.append(("routed", kwargs))
        return MagicMock(view=lambda *_: "out")

    moe._route_and_experts = route_and_experts
    moe._shared_inside_forward = (
        lambda h, s: m3_model.MiniMaxM3MoE._shared_inside_forward(moe, h, s)
    )
    moe._tap_to_next_ar = lambda out: out
    moe._single_stream_moe_forward = (
        lambda h, s=None: m3_model.MiniMaxM3MoE._single_stream_moe_forward(moe, h, s)
    )
    moe._dual_stream_moe_forward = (
        lambda h, s=None: m3_model.MiniMaxM3MoE._dual_stream_moe_forward(moe, h, s)
    )
    return moe


@pytest.fixture
def no_moe_front(monkeypatch):
    monkeypatch.setattr(m3_model.launch_a, "take_moe_front", lambda *a, **k: None)


@pytest.mark.parametrize("entry", ["dual", "single"])
def test_megamoe_gets_the_shared_expert_and_the_routed_scale_and_the_block_adds_nothing(
    fake_aiter_shared, no_moe_front, entry, monkeypatch
):
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        MagicMock(side_effect=AssertionError("no streams")),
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
    assert se.args[2:] == (
        "prepared w1",
        "prepared w1_scale",
        "prepared w2",
        "prepared w2_scale",
    )
    ((_, kwargs),) = log
    assert kwargs == {"shared_experts": se, "routed_scale": 2.0}
    assert "shared_add_by_caller" not in kwargs, "MegaMoE adds; the block does not"
    assert (
        out == "out"
    ), "MegaMoE's return is the block's output, unscaled and unadded here"
    moe.alt_stream.wait_stream.assert_not_called()


def test_a_megamoe_that_did_not_take_it_is_an_error(fake_aiter_shared):
    moe = _moe(take=False, log=[])
    hidden = torch.zeros(4, 64, dtype=torch.bfloat16)
    shared_in = (
        torch.zeros(4, 64, dtype=torch.float8_e4m3fn),
        torch.zeros(4, 2, dtype=torch.float8_e8m0fnu),
    )
    with pytest.raises(RuntimeError, match="did not take"):
        m3_model.MiniMaxM3MoE._shared_inside_forward(moe, hidden, shared_in)


def test_switch_off_or_no_prepared_weights_keeps_the_usual_path():
    hidden = torch.zeros(2, 8)
    assert not m3_model._shared_inside_serves(
        SimpleNamespace(), hidden
    )  # older stand-ins
    assert not m3_model._shared_inside_serves(_moe(True, [], inside=False), hidden)
    moe = _moe(True, [])
    moe._fsh = None  # refused at load
    assert not m3_model._shared_inside_serves(moe, hidden)
    assert not m3_model._shared_inside_serves(_moe(True, []), torch.zeros(0, 8))


def test_with_the_switch_off_the_kernel_call_is_the_old_one():
    """No pending hand-off: `_shared_inside_kwargs` is None and the fused-shared slot is read as before."""
    assert mv2._shared_inside_kwargs(None, None) is None
    assert mv2._shared_inside_kwargs("a shared_add", "an event") is None
    se = object()
    with msh.mega_fused_shared(se) as pending:
        assert mv2._shared_inside_kwargs(None, None) is None
        assert not pending.consumed, "the other switch's hand-off is not touched"
        assert msh.take_mega_fused_shared() is se


def test_the_hand_off_is_taken_once_and_carries_the_scale():
    se = object()
    with msh.mega_shared_inside(se, 2) as pending:
        assert isinstance(pending.routed_scale, float)
        assert mv2._shared_inside_kwargs(None, None) == {
            "shared_experts": se,
            "routed_scale": 2.0,
        }
        assert pending.consumed
        assert mv2._shared_inside_kwargs(None, None) is None, "one MegaMoE call a scope"
    assert msh.take_mega_shared_inside() is None


def test_nested_hand_off_restores_the_outer_one():
    outer, inner = object(), object()
    with msh.mega_shared_inside(outer, 2.0) as p_outer:
        with msh.mega_shared_inside(inner, 1.0):
            assert msh.take_mega_shared_inside().shared_experts is inner
        assert not p_outer.consumed
        assert msh.take_mega_shared_inside().shared_experts is outer


def test_a_second_stream_output_with_the_hand_off_is_an_error():
    with (
        msh.mega_shared_inside(object(), 2.0),
        pytest.raises(RuntimeError, match="at once"),
    ):
        mv2._shared_inside_kwargs(torch.zeros(1), None)


class _Mega:
    def __init__(self, forward, kinds=(True, True)):
        self.forward = forward
        self.kinds = kinds


def _new_forward(x, w, ids, *, shared_experts=None, routed_scale=1.0):
    return None


def _old_forward(x, w, ids, *, shared_experts=None, shared_add_by_caller=False):
    return None


def test_only_a_megamoe_with_both_arguments_and_the_fused_kinds_is_taken(monkeypatch):
    monkeypatch.setattr(mv2, "_mega_kinds", lambda mega: mega.kinds)
    assert mv2.mega_runs_shared_inside(_Mega(_new_forward)) is None
    assert "routed_scale" in mv2.mega_runs_shared_inside(_Mega(_old_forward))
    assert "compact" in mv2.mega_runs_shared_inside(_Mega(_new_forward, (True, False)))
    assert "no MegaMoE" in mv2.mega_runs_shared_inside(None)
    # the older hand-off keeps its own requirement
    assert mv2.mega_takes_fused_shared(_Mega(_old_forward)) is None
    assert "shared_add_by_caller" in mv2.mega_takes_fused_shared(_Mega(_new_forward))


def test_both_switches_set_keeps_the_older_one():
    """`_shared_inside` is built with `not self._fused_shared` (model.py): stand-in for that line."""
    moe = _moe(True, [])
    moe._fused_shared, moe._shared_inside = True, False
    assert not m3_model._shared_inside_serves(moe, torch.zeros(2, 8))
