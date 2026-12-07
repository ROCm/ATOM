# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""TE's Triton RMSNorm in backward only, autotuned once per hidden size."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from atomrl.engine.training import megatron_native_engine as eng

_TUNERS = (
    "_rmsnorm_fwd_triton",
    "_rmsnorm_bwd_triton",
    "_rmsnorm_bwd_dg_reduce_triton",
)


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


def test_triton_rmsnorm_runs_backward_only_and_is_tuned_per_width(te, monkeypatch):
    monkeypatch.setenv("NVTE_USE_RMSNORM_TRITON", "1")
    eng._triton_rmsnorm_backward_only()
    eng._triton_rmsnorm_backward_only()  # idempotent: one wrapper, not two

    # Keyed on n_rows, every new micro-batch token count re-ran the config sweep.
    assert [getattr(te.kernels, n).keys for n in _TUNERS] == [["n_cols"]] * 3
    choose = te.common._get_normalization_func
    assert choose("RMSNorm", True) == "te rmsnorm fwd"
    assert choose("RMSNorm", False) == "triton RMSNorm bwd"
    assert choose("LayerNorm", True) == "triton LayerNorm fwd"


def test_standalone_rmsnorm_modules_stay_on_te(monkeypatch):
    monkeypatch.setenv("NVTE_USE_RMSNORM_TRITON", "1")
    q_norm = torch.nn.Module()
    q_norm.use_rmsnorm_triton = True
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), q_norm)

    eng._keep_te_rmsnorm_modules(model)

    assert q_norm.use_rmsnorm_triton is False


def test_nothing_changes_without_the_variable(te, monkeypatch):
    monkeypatch.delenv("NVTE_USE_RMSNORM_TRITON", raising=False)
    q_norm = torch.nn.Module()
    q_norm.use_rmsnorm_triton = True

    eng._triton_rmsnorm_backward_only()
    eng._keep_te_rmsnorm_modules(q_norm)

    assert [getattr(te.kernels, n).keys for n in _TUNERS] == [["n_rows", "n_cols"]] * 3
    assert te.common._get_normalization_func("RMSNorm", True) == "triton RMSNorm fwd"
    assert q_norm.use_rmsnorm_triton is True
