# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""TE's Triton RMSNorm in backward only, autotuned once per hidden size."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from atomrl.engine.training import megatron_te_rmsnorm as rn

_BACKWARD_ONLY = "ATOMRL_TE_TRITON_RMSNORM_BACKWARD_ONLY"
_TUNERS = ("_rmsnorm_bwd_triton", "_rmsnorm_bwd_dg_reduce_triton")


@pytest.fixture
def te(monkeypatch):
    kernels = ModuleType("transformer_engine.pytorch.triton_kernels.rmsnorm")
    for name in _TUNERS:
        setattr(kernels, name, SimpleNamespace(keys=["n_rows", "n_cols"]))
    common = ModuleType("transformer_engine.pytorch.module._common")
    common._get_normalization_func = lambda normalization, forward: (
        f"triton {normalization} {'fwd' if forward else 'bwd'}"
    )
    tex = ModuleType("transformer_engine_torch")
    tex.rmsnorm_fwd = "te rmsnorm fwd"
    for name, mod in (
        ("transformer_engine.pytorch.triton_kernels.rmsnorm", kernels),
        ("transformer_engine.pytorch.triton_kernels", ModuleType("tk")),
        ("transformer_engine.pytorch.module._common", common),
        ("transformer_engine.pytorch.module", ModuleType("module")),
        ("transformer_engine_torch", tex),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    sys.modules["transformer_engine.pytorch.triton_kernels"].rmsnorm = kernels
    sys.modules["transformer_engine.pytorch.module"]._common = common
    return SimpleNamespace(kernels=kernels, common=common)


def _untouched(te, choose):
    """TE's selector and autotune keys are the ones it came with."""
    assert te.common._get_normalization_func is choose
    assert [getattr(te.kernels, n).keys for n in _TUNERS] == [["n_rows", "n_cols"]] * 2


def test_triton_rmsnorm_runs_backward_only_and_is_tuned_per_width(te, monkeypatch):
    monkeypatch.setenv("NVTE_USE_RMSNORM_TRITON", "1")
    monkeypatch.setenv(_BACKWARD_ONLY, "1")
    assert rn.install() is True
    assert rn.install() is True  # one wrapper, not two

    # Keyed on n_rows, every new micro-batch token count re-ran the config sweep.
    assert [getattr(te.kernels, n).keys for n in _TUNERS] == [["n_cols"]] * 2
    choose = te.common._get_normalization_func
    assert choose("RMSNorm", True) == "te rmsnorm fwd"
    assert choose("RMSNorm", False) == "triton RMSNorm bwd"
    assert choose("LayerNorm", True) == "triton LayerNorm fwd"


class _TeRMSNorm(torch.nn.Module):
    """Stands for TE's class, whose instances choose Triton when they are built."""


def _switch_on(monkeypatch):
    monkeypatch.setenv("NVTE_USE_RMSNORM_TRITON", "1")
    monkeypatch.setenv(_BACKWARD_ONLY, "1")


@pytest.fixture
def te_ops(te, monkeypatch):
    ops = ModuleType("transformer_engine.pytorch.ops")
    ops.RMSNorm = _TeRMSNorm
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.ops", ops)
    for parent in ("transformer_engine", "transformer_engine.pytorch"):
        monkeypatch.setitem(sys.modules, parent, ModuleType(parent))


@pytest.mark.parametrize("known", [True, False])
def test_standalone_rmsnorm_modules_stay_on_te(te_ops, monkeypatch, caplog, known):
    _switch_on(monkeypatch)
    assert rn.install() is True
    q_norm, other = _TeRMSNorm(), torch.nn.Linear(2, 2)
    if known:
        q_norm.use_rmsnorm_triton = True

    rn.keep_te_modules(torch.nn.Sequential(other, q_norm))

    assert getattr(q_norm, "use_rmsnorm_triton", None) is (False if known else None)
    # a TE that keeps the choice elsewhere is reported, not passed over
    assert ["use_rmsnorm_triton" in r.getMessage() for r in caplog.records] == (
        [] if known else [True]
    )


@pytest.mark.parametrize("why", ["not asked for", "TE's switch alone", "TE left alone"])
def test_standalone_rmsnorm_modules_are_te_s_own_where_the_patch_is_not_in(
    te, te_ops, monkeypatch, why
):
    for name in ("NVTE_USE_RMSNORM_TRITON", _BACKWARD_ONLY):
        monkeypatch.delenv(name, raising=False)
    if why == "TE's switch alone":
        monkeypatch.setenv("NVTE_USE_RMSNORM_TRITON", "1")
    elif why == "TE left alone":
        _switch_on(monkeypatch)
        te.kernels._rmsnorm_bwd_triton.keys = ["rows", "width"]
    assert rn.install() is False
    norm = _TeRMSNorm()
    norm.use_rmsnorm_triton = True

    rn.keep_te_modules(torch.nn.Sequential(norm))

    assert norm.use_rmsnorm_triton is True


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_real_te_rmsnorm_runs_tes_kernels_after_the_reset(monkeypatch):
    pytest.importorskip("triton", exc_type=ImportError)
    te = pytest.importorskip("transformer_engine.pytorch", exc_type=ImportError)

    def build(triton):
        monkeypatch.setenv("NVTE_USE_RMSNORM_TRITON", triton)
        return te.RMSNorm(128, eps=1e-6, params_dtype=torch.bfloat16, device="cuda")

    def run(norm):
        gen = torch.Generator(device="cuda").manual_seed(7)
        x = torch.randn(512, 128, device="cuda", generator=gen).bfloat16()
        x.requires_grad_()
        out = norm(x)
        out.backward(torch.sin(out.detach().float() * 3).bfloat16())
        return out.detach(), x.grad, norm.weight.grad

    own, ours = build("0"), build("1")
    assert own.use_rmsnorm_triton is False and ours.use_rmsnorm_triton is True

    monkeypatch.setattr(rn, "_installed", lambda: True)
    rn.keep_te_modules(torch.nn.Sequential(ours))

    assert ours.use_rmsnorm_triton is False
    for a, b in zip(run(own), run(ours)):
        assert torch.equal(a, b)


@pytest.mark.parametrize(
    "te_switch, ours", [(None, None), ("1", None), ("1", "0"), (None, "1")]
)
def test_te_keeps_its_own_meaning_unless_both_variables_are_set(
    te, monkeypatch, caplog, te_switch, ours
):
    """`NVTE_USE_RMSNORM_TRITON=1` alone is TE's switch: Triton in both directions."""
    for name, value in (("NVTE_USE_RMSNORM_TRITON", te_switch), (_BACKWARD_ONLY, ours)):
        monkeypatch.delenv(name, raising=False)
        if value is not None:
            monkeypatch.setenv(name, value)
    choose = te.common._get_normalization_func

    assert rn.install() is False

    _untouched(te, choose)
    # asking for the backward alone does nothing without TE's switch, and says so
    assert [_BACKWARD_ONLY in r.getMessage() for r in caplog.records] == (
        [True] if ours == "1" else []
    )


@pytest.mark.parametrize(
    "change",
    [
        "no selector",
        "a third argument",
        "no C++ kernel",
        "no backward kernel",
        "a kernel without an autotune",
        "an autotune on other keys",
    ],
)
def test_a_te_the_patch_does_not_fit_is_left_untouched_with_a_warning(
    te, monkeypatch, caplog, change
):
    monkeypatch.setenv("NVTE_USE_RMSNORM_TRITON", "1")
    monkeypatch.setenv(_BACKWARD_ONLY, "1")
    if change == "no selector":
        del te.common._get_normalization_func
    elif change == "a third argument":
        te.common._get_normalization_func = lambda normalization, forward, dtype: "new"
    elif change == "no C++ kernel":
        del sys.modules["transformer_engine_torch"].rmsnorm_fwd
    elif change == "no backward kernel":
        del te.kernels._rmsnorm_bwd_dg_reduce_triton
    elif change == "a kernel without an autotune":
        te.kernels._rmsnorm_bwd_dg_reduce_triton = SimpleNamespace()
    else:
        te.kernels._rmsnorm_bwd_dg_reduce_triton.keys = ["rows", "width"]
    choose = getattr(te.common, "_get_normalization_func", None)

    # False: the engine then leaves the standalone norms as TE built them, too
    assert rn.install() is False

    assert getattr(te.common, "_get_normalization_func", None) is choose
    assert te.kernels._rmsnorm_bwd_triton.keys == ["n_rows", "n_cols"]
    (record,) = caplog.records
    assert record.levelname == "WARNING" and _BACKWARD_ONLY in record.getMessage()
