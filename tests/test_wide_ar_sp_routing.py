# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The wide-row all-reduce + RMSNorm hook (`ATOM_M3_WIDE_AR_MAX_ROWS`,
`atom/model_ops/wide_ar_rms.py`) on ATOM's sequence-parallel entries: which
calls reach the extension, that they carry `sp=True`, and that a declined or
out-of-window call runs aiter's sequence-parallel entry (never the replicated
one). CPU only: aiter's entries and the extension are fakes."""

import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

NAME = "minimax_m3.gfx1250.wide_ar_rms"
HIDDEN = 6144
ENTRIES = {  # aiter's entry -> how many tensors it returns
    "tensor_model_parallel_fused_allreduce_rmsnorm": 2,
    "tensor_model_parallel_fused_allreduce_rmsnorm_quant": 3,
    "tensor_model_parallel_sp_fused_allreduce_rmsnorm": 2,
    "tensor_model_parallel_sp_fused_allreduce_rmsnorm_mxfp8_quant": 3,
}


@pytest.fixture(scope="module")
def mods():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            co=load("atom.model_ops.communication_op"),
            wide=load("atom.model_ops.wide_ar_rms"),
            ln=load("atom.model_ops.layernorm"),
            ext=load("atom.model_ops.ext_kernels"),
        )


@pytest.fixture
def aiter_calls(mods, monkeypatch):
    """aiter's four entries, logged by name, rows and keywords."""
    comm = importlib.import_module("aiter.dist.communication_op")
    calls = []

    def entry(name, n):
        def run(x, residual, weight, eps, **kwargs):
            calls.append((name, x.shape[0], kwargs))
            return (name,) * n

        return run

    for name, n in ENTRIES.items():
        monkeypatch.setattr(comm, name, entry(name, n), raising=False)
    # the op bodies directly: what is tested is the routing in them, not the op registry
    monkeypatch.setattr(
        mods.co,
        "wide_fused_allreduce_rmsnorm_op",
        mods.wide.wide_fused_allreduce_rmsnorm,
    )
    monkeypatch.setattr(
        mods.co,
        "wide_fused_allreduce_rmsnorm_mxfp8_op",
        mods.wide.wide_fused_allreduce_rmsnorm_mxfp8,
    )
    monkeypatch.setattr(mods.co, "_tbo_aware_tp_reduce", lambda tp: False)
    return calls


def _extension(mods, monkeypatch, takes_sp=True):
    """A registered extension module whose `fused_ar_rms` logs (rows, mxfp8, sp) and returns `ext.result`."""
    ext = types.ModuleType("wide_ar_ext_fake")
    ext.calls, ext.result = [], None

    if takes_sp:

        def fused_ar_rms(x, residual, weight, eps, gemma_norm, mxfp8, sp=False):
            ext.calls.append((x.shape[0], mxfp8, sp))
            return ext.result

    else:

        def fused_ar_rms(x, residual, weight, eps, gemma_norm, mxfp8):
            ext.calls.append((x.shape[0], mxfp8, None))
            return ext.result

    ext.fused_ar_rms = fused_ar_rms
    monkeypatch.setitem(sys.modules, ext.__name__, ext)
    monkeypatch.setitem(mods.ext._MODULES, NAME, ext.__name__)
    mods.wide._takes_sp.cache_clear()
    return ext


def _args(rows):
    return (
        torch.zeros(rows, HIDDEN),
        torch.zeros(rows, HIDDEN),
        torch.zeros(HIDDEN),
        1e-6,
    )


def test_off_by_default_the_sp_entries_are_aiters(mods, aiter_calls, monkeypatch):
    monkeypatch.delenv("ATOM_M3_WIDE_AR_MAX_ROWS", raising=False)
    ext = _extension(mods, monkeypatch)
    got = mods.co.tensor_model_parallel_sp_fused_allreduce_rmsnorm(
        *_args(192), gemma_norm=True
    )
    assert (
        got[0] == "tensor_model_parallel_sp_fused_allreduce_rmsnorm" and ext.calls == []
    )
    got = mods.co.tensor_model_parallel_sp_fused_allreduce_rmsnorm_mxfp8_quant(
        *_args(192), gemma_norm=True
    )
    assert (
        got[0] == "tensor_model_parallel_sp_fused_allreduce_rmsnorm_mxfp8_quant"
        and ext.calls == []
    )


@pytest.mark.parametrize("mxfp8", [False, True])
def test_sp_calls_reach_the_extension_with_sp(mods, aiter_calls, monkeypatch, mxfp8):
    monkeypatch.setenv("ATOM_M3_WIDE_AR_MAX_ROWS", "256")
    ext = _extension(mods, monkeypatch)
    ext.result = ("ext",) * (3 if mxfp8 else 2)
    entry = (
        mods.co.tensor_model_parallel_sp_fused_allreduce_rmsnorm_mxfp8_quant
        if mxfp8
        else mods.co.tensor_model_parallel_sp_fused_allreduce_rmsnorm
    )
    assert entry(*_args(192), gemma_norm=True) == ext.result
    assert ext.calls == [(192, mxfp8, True)] and aiter_calls == []


@pytest.mark.parametrize("mxfp8", [False, True])
def test_a_declined_sp_call_runs_aiters_sp_entry(mods, aiter_calls, monkeypatch, mxfp8):
    monkeypatch.setenv("ATOM_M3_WIDE_AR_MAX_ROWS", "256")
    ext = _extension(mods, monkeypatch)  # returns None: declined (a prefill step, say)
    co = mods.co
    entry = (
        co.tensor_model_parallel_sp_fused_allreduce_rmsnorm_mxfp8_quant
        if mxfp8
        else co.tensor_model_parallel_sp_fused_allreduce_rmsnorm
    )
    name = (
        "tensor_model_parallel_sp_fused_allreduce_rmsnorm_mxfp8_quant"
        if mxfp8
        else "tensor_model_parallel_sp_fused_allreduce_rmsnorm"
    )
    assert entry(*_args(256), gemma_norm=True)[0] == name
    assert ext.calls == [(256, mxfp8, True)]
    assert aiter_calls == [(name, 256, {"gemma_norm": True})]


@pytest.mark.parametrize("rows", [128, 257, 4096])
def test_rows_outside_the_window_are_not_asked(mods, aiter_calls, monkeypatch, rows):
    monkeypatch.setenv("ATOM_M3_WIDE_AR_MAX_ROWS", "256")
    ext = _extension(mods, monkeypatch)
    got = mods.co.tensor_model_parallel_sp_fused_allreduce_rmsnorm(
        *_args(rows), gemma_norm=True
    )
    assert (
        got[0] == "tensor_model_parallel_sp_fused_allreduce_rmsnorm" and ext.calls == []
    )


def test_replicated_calls_keep_their_route_without_sp(mods, aiter_calls, monkeypatch):
    monkeypatch.setenv("ATOM_M3_WIDE_AR_MAX_ROWS", "256")
    ext = _extension(mods, monkeypatch)
    got = mods.co.tensor_model_parallel_fused_allreduce_rmsnorm(
        *_args(192), gemma_norm=True
    )
    assert got[0] == "tensor_model_parallel_fused_allreduce_rmsnorm"
    assert ext.calls == [(192, False, False)]


def test_an_extension_without_sp_is_not_asked_for_sp_calls(
    mods, aiter_calls, monkeypatch
):
    monkeypatch.setenv("ATOM_M3_WIDE_AR_MAX_ROWS", "256")
    ext = _extension(mods, monkeypatch, takes_sp=False)
    got = mods.co.tensor_model_parallel_sp_fused_allreduce_rmsnorm(
        *_args(192), gemma_norm=True
    )
    assert (
        got[0] == "tensor_model_parallel_sp_fused_allreduce_rmsnorm" and ext.calls == []
    )
    mods.co.tensor_model_parallel_fused_allreduce_rmsnorm(*_args(192), gemma_norm=True)
    assert ext.calls == [(192, False, None)]


def test_the_norm_helpers_and_the_moe_front_take_atoms_sp_entries(mods):
    assert mods.ln.tensor_model_parallel_sp_fused_allreduce_rmsnorm is (
        mods.co.tensor_model_parallel_sp_fused_allreduce_rmsnorm
    )
    assert mods.ln.tensor_model_parallel_sp_fused_allreduce_rmsnorm_mxfp8_quant is (
        mods.co.tensor_model_parallel_sp_fused_allreduce_rmsnorm_mxfp8_quant
    )
    # MiniMaxM3MoE.sp_front_forward's branch below the sequence-parallel range (decode steps)
    src = (
        Path(mods.co.__file__).parents[1] / "models" / "minimax_m3" / "model.py"
    ).read_text()
    front = src[src.index("    def sp_front_forward(") :]
    replicated = front[
        front.index("if not comm.sp_moe_front_eligible(") : front.index(
            "ca = comm.ca_comm"
        )
    ]
    assert "tensor_model_parallel_sp_fused_allreduce_rmsnorm(" in replicated
    assert "comm.sp_fused_allreduce_rmsnorm(" not in replicated


def test_replicated_mxfp8_calls_reach_the_extension_and_fall_back_to_aiters_quant(
    mods, aiter_calls, monkeypatch
):
    monkeypatch.setenv("ATOM_M3_WIDE_AR_MAX_ROWS", "256")
    ext = _extension(mods, monkeypatch)
    quant = mods.co.tensor_model_parallel_fused_allreduce_rmsnorm_quant
    got = quant(
        *_args(192),
        quant_type="per_1x32",
        gemma_norm=True,
        quant_dtype=torch.float8_e4m3fn,
    )
    assert got[0] == "tensor_model_parallel_fused_allreduce_rmsnorm_quant"
    assert ext.calls == [(192, True, False)]
    assert aiter_calls[0][2]["quant_type"] == "per_1x32"
    # a quant the wide op does not take never reaches the extension
    quant(*_args(192), quant_type="per_token", gemma_norm=True)
    assert ext.calls == [(192, True, False)]
