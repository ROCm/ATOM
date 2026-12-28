# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""SonicMoE entry points resolve to mainline AITER and nothing else."""

import sys
import types

import pytest
import torch
from atomrl.lumen.ops.moe import sonic_aiter


def _module(name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


@pytest.fixture
def mainline(monkeypatch):
    """Install a fake mainline AITER SonicMoE module; returns the call log."""
    calls = []

    def gemm(
        A,
        B,
        cu_seqlens,
        out=None,
        A_is_transposed=False,
        A_scale=None,
        B_scale=None,
        block_size=128,
        out_dtype=None,
    ):
        calls.append(("gemm", A_scale, B_scale, out_dtype))
        return torch.full((2, 2), 2.0, dtype=out_dtype or torch.bfloat16)

    def pre_routed(*args, **kwargs):
        calls.append(("pre_routed", kwargs))
        return "mainline", None

    for name in list(sys.modules):
        if name.startswith("aiter"):
            monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setitem(sys.modules, "aiter", _module("aiter"))
    monkeypatch.setitem(
        sys.modules,
        sonic_aiter.MAINLINE,
        _module(
            sonic_aiter.MAINLINE,
            grouped_gemm=gemm,
            moe_pre_routed_inputs=pre_routed,
            SonicMoEActivationType="mainline-act",
        ),
    )
    sonic_aiter._sonicmoe.cache_clear()
    yield calls
    sonic_aiter._sonicmoe.cache_clear()


def test_entry_points_call_mainline(mainline):
    assert sonic_aiter.activation_type() == "mainline-act"
    assert sonic_aiter.moe_pre_routed_inputs(1)[0] == "mainline"
    assert mainline == [("pre_routed", {})]


def test_missing_sonicmoe_raises_instead_of_falling_back(monkeypatch):
    for name in list(sys.modules):
        if name.startswith("aiter"):
            monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setitem(sys.modules, "aiter", None)
    sonic_aiter._sonicmoe.cache_clear()
    try:
        with pytest.raises(ImportError):
            sonic_aiter.activation_type()
        with pytest.raises(ImportError):
            sonic_aiter.grouped_gemm(None, None, None)
    finally:
        sonic_aiter._sonicmoe.cache_clear()


def test_accumulate_adds_an_fp32_product_into_out(mainline):
    out = torch.ones(2, 2, dtype=torch.float32)
    cu = torch.tensor([0, 2], dtype=torch.int32)
    result = sonic_aiter.grouped_gemm(None, None, cu, out=out, accumulate=True)
    assert result is out
    assert torch.equal(out, torch.full((2, 2), 3.0))
    assert mainline[-1][3] == torch.float32


def test_wgrad_scales_are_cut_to_the_written_rows(mainline):
    counts = torch.tensor([130, 0, 5], dtype=torch.int32)
    cu = torch.cat(
        [torch.zeros(1, dtype=torch.int32), counts.cumsum(0, dtype=torch.int32)]
    )
    rows_allocated = -(-int(counts.sum()) // 128) + len(counts)
    a_scale = torch.zeros(rows_allocated, 4)
    b_scale = torch.zeros(rows_allocated, 6)
    sonic_aiter.grouped_gemm(
        None,
        None,
        cu,
        A_is_transposed=True,
        A_scale=a_scale,
        B_scale=b_scale,
        block_size=128,
    )
    _, a_used, b_used, _ = mainline[-1]
    assert a_used.shape == (3, 4) and b_used.shape == (3, 6)


def test_patch_grouped_gemm_replaces_the_mainline_entry(mainline):
    seen = []

    def make(original):
        def replacement(*args, **kwargs):
            seen.append(original)
            return original(*args, **kwargs)

        return replacement

    original = sys.modules[sonic_aiter.MAINLINE].grouped_gemm
    sonic_aiter.patch_grouped_gemm(make)
    sonic_aiter.grouped_gemm(None, None, torch.tensor([0, 2], dtype=torch.int32))
    assert seen == [original]
