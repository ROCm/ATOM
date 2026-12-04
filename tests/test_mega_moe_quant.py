# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_MEGA_MOE_QUANT: which activation x weight format the MegaMoE method
builds its MegaMoEV2 instances and asks AITER's fused-route query for.

`atom.model_ops.moe` is imported against the stand-in AITER, so Pre Checkin
(no AITER) runs this file. The MegaMoE module the method imports at call time
is replaced by a fake that records the `quant` each call passes."""

import pathlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
from aiter_stub import atom_under_stubs

with atom_under_stubs() as load:
    moe_mod = load("atom.model_ops.moe")

Method = moe_mod.MegaMxfp4MoEMethod
MEGA_MODULE = "atom.model_ops.fused_moe.flydsl_mega_experts"


@pytest.fixture
def mega(monkeypatch):
    """A stand-in MegaMoE module recording each call's ``quant``."""
    calls = SimpleNamespace(route=[], built=[])
    fake = ModuleType(MEGA_MODULE)

    def mega_builds_fused_route(**kwargs):
        calls.route.append(kwargs["quant"])
        return True

    class MegaFusedExperts:
        def __init__(self, layer, **kwargs):
            calls.built.append(kwargs["quant"])

    fake.mega_builds_fused_route = mega_builds_fused_route
    fake.mega_swiglu_limit = lambda layer: 0.0
    fake.MegaFusedExperts = MegaFusedExperts
    monkeypatch.setitem(sys.modules, MEGA_MODULE, fake)
    monkeypatch.delenv("ATOM_MEGA_MOE_QUANT", raising=False)
    return calls


def _method():
    """A MegaMoE method with only what init_prepare_finalize reads."""
    method = object.__new__(Method)
    method.hidden_size = 64
    method.intermediate_size = 32
    method.moe = SimpleNamespace(max_num_tokens=256)
    method.get_fused_moe_quant_config = lambda layer: None
    return method


def _build_and_query(calls):
    """Build the instances and ask the shared-stream question once."""
    _method().init_prepare_finalize(SimpleNamespace())
    moe = SimpleNamespace(ep_size=8, num_experts=384, experts_per_token=6)
    Method.shared_stream_allowed(moe, SimpleNamespace(), model_dim=64, inter_dim=32)
    return calls.built, calls.route


def test_default_builds_a8w4(mega):
    assert Method.mega_quant() == "a8w4"
    assert _build_and_query(mega) == (["a8w4"], ["a8w4"])


@pytest.mark.parametrize(
    "raw, quant",
    [("auto", "a8w4"), ("a8w4", "a8w4"), ("a4w4", "a4w4"), (" A4W4 ", "a4w4")],
)
def test_env_selects_the_quant_of_every_instance_and_route_query(
    monkeypatch, mega, raw, quant
):
    monkeypatch.setenv("ATOM_MEGA_MOE_QUANT", raw)
    assert Method.mega_quant() == quant
    # The instances and AITER's fused-route query see the same format: a
    # mismatch would hold the shared expert off the stream for a layout the
    # instances do not run (or run it concurrently next to a fused kernel).
    assert _build_and_query(mega) == ([quant], [quant])


@pytest.mark.parametrize("raw", ["fp4", "a16w4", "a4w8"])
def test_unknown_quant_fails_at_build(monkeypatch, mega, raw):
    monkeypatch.setenv("ATOM_MEGA_MOE_QUANT", raw)
    with pytest.raises(ValueError, match="ATOM_MEGA_MOE_QUANT"):
        _method().init_prepare_finalize(SimpleNamespace())
    assert mega.built == []


def test_env_is_registered_and_documented():
    from atom.utils import envs

    assert "ATOM_MEGA_MOE_QUANT" in envs.environment_variables
    doc = (
        pathlib.Path(__file__).parents[1] / "docs" / "environment_variables.md"
    ).read_text()
    assert "**ATOM_MEGA_MOE_QUANT**" in doc


class _Log:
    def __init__(self):
        self.warnings = []

    def warning(self, msg, *args):
        self.warnings.append(msg % args)


@pytest.mark.parametrize("sp, raw", [(True, "auto"), (False, "a4w4")])
def test_no_warning_off_sp_or_on_auto(monkeypatch, sp, raw):
    log = _Log()
    monkeypatch.setattr(moe_mod, "logger", log)
    monkeypatch.setattr(moe_mod, "sp_is_enabled", lambda: sp)
    monkeypatch.setattr(
        moe_mod,
        "get_current_atom_config",
        lambda: SimpleNamespace(moe_backend="mega"),
    )
    monkeypatch.setenv("ATOM_MEGA_MOE_QUANT", raw)
    moe_mod._warn_mega_quant_ignored_under_sp.cache_clear()
    expected = Method if not sp else moe_mod.Mxfp4MoEMethod
    assert moe_mod._mxfp4_moe_method_cls() is expected
    assert log.warnings == []


def test_sp_warns_once_that_a_set_quant_is_ignored(monkeypatch):
    """Under -sp > 1, `mega` takes SP MegaMoE, which never calls mega_quant():
    a non-auto value is logged once (not per MoE layer) and does not fail."""
    log = _Log()
    monkeypatch.setattr(moe_mod, "logger", log)
    monkeypatch.setattr(moe_mod, "sp_is_enabled", lambda: True)
    monkeypatch.setattr(
        moe_mod,
        "get_current_atom_config",
        lambda: SimpleNamespace(moe_backend="mega"),
    )
    monkeypatch.setenv("ATOM_MEGA_MOE_QUANT", "a4w4")
    moe_mod._warn_mega_quant_ignored_under_sp.cache_clear()
    for _ in range(3):  # one call per MoE layer
        assert moe_mod._mxfp4_moe_method_cls() is moe_mod.Mxfp4MoEMethod
    assert len(log.warnings) == 1
    assert "ATOM_MEGA_MOE_QUANT=a4w4 is ignored under Ulysses SP" in log.warnings[0]
