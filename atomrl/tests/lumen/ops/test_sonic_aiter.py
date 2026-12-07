# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""SonicMoE entry points resolve to mainline AITER first, the lumen/moe layout second."""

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
def layouts(monkeypatch):
    """Install fake AITER modules; returns a function that selects the layout."""
    calls = []

    def install(mainline: bool):
        for name in list(sys.modules):
            if name.startswith("aiter"):
                monkeypatch.delitem(sys.modules, name, raising=False)
        monkeypatch.setitem(sys.modules, "aiter", _module("aiter"))
        if mainline:

            def gemm(A, B, cu_seqlens, out=None, A_is_transposed=False,
                     A_scale=None, B_scale=None, block_size=128, out_dtype=None):
                calls.append(("gemm", A_scale, B_scale, out_dtype))
                return torch.full((2, 2), 2.0, dtype=out_dtype or torch.bfloat16)

            def pre_routed(*args, **kwargs):
                calls.append(("pre_routed", kwargs))
                return "mainline", None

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
        else:

            def gemm(A, B, cu_seqlens, out=None, A_is_transposed=False,
                     A_scale=None, B_scale=None, block_size=128, out_dtype=None,
                     accumulate=False):
                calls.append(("gemm", A_scale, B_scale, accumulate))
                return out

            def pre_routed(*args, **kwargs):
                calls.append(("pre_routed", kwargs))
                return "branch", None

            monkeypatch.setitem(
                sys.modules,
                sonic_aiter.BRANCH_API,
                _module(
                    sonic_aiter.BRANCH_API,
                    moe_pre_routed_inputs=pre_routed,
                    SonicMoEActivationType="branch-act",
                ),
            )
            monkeypatch.setitem(
                sys.modules, sonic_aiter.BRANCH_GEMM, _module(sonic_aiter.BRANCH_GEMM, grouped_gemm=gemm)
            )
        sonic_aiter._mainline.cache_clear()
        sonic_aiter._accepts_accumulate.cache_clear()
        return calls

    yield install
    sonic_aiter._mainline.cache_clear()
    sonic_aiter._accepts_accumulate.cache_clear()


def test_mainline_is_preferred_and_drops_scores_are_one(layouts):
    calls = layouts(mainline=True)
    assert sonic_aiter.is_available() and sonic_aiter.is_mainline()
    assert sonic_aiter.activation_type() == "mainline-act"
    assert sonic_aiter.moe_pre_routed_inputs(1, scores_are_one=True)[0] == "mainline"
    assert calls == [("pre_routed", {})]


def test_branch_layout_is_the_fallback_and_keeps_scores_are_one(layouts):
    calls = layouts(mainline=False)
    assert sonic_aiter.is_available() and not sonic_aiter.is_mainline()
    assert sonic_aiter.activation_type() == "branch-act"
    assert sonic_aiter.moe_pre_routed_inputs(1, scores_are_one=True)[0] == "branch"
    assert calls == [("pre_routed", {"scores_are_one": True})]


def test_missing_sonicmoe_reports_unavailable(monkeypatch):
    for name in list(sys.modules):
        if name.startswith("aiter"):
            monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setitem(sys.modules, "aiter", None)
    sonic_aiter._mainline.cache_clear()
    try:
        assert not sonic_aiter.is_available()
        assert not sonic_aiter.grouped_gemm_supports_scales()
        with pytest.raises(ImportError):
            sonic_aiter.activation_type()
    finally:
        sonic_aiter._mainline.cache_clear()


def test_mainline_accumulate_adds_an_fp32_product_into_out(layouts):
    calls = layouts(mainline=True)
    out = torch.ones(2, 2, dtype=torch.float32)
    cu = torch.tensor([0, 2], dtype=torch.int32)
    result = sonic_aiter.grouped_gemm(None, None, cu, out=out, accumulate=True)
    assert result is out
    assert torch.equal(out, torch.full((2, 2), 3.0))
    assert calls[-1][3] == torch.float32


def test_branch_accumulate_stays_in_kernel(layouts):
    calls = layouts(mainline=False)
    out = torch.ones(2, 2)
    cu = torch.tensor([0, 2], dtype=torch.int32)
    assert sonic_aiter.grouped_gemm(None, None, cu, out=out, accumulate=True) is out
    assert calls[-1][3] is True


def test_mainline_wgrad_scales_are_cut_to_the_written_rows(layouts):
    calls = layouts(mainline=True)
    counts = torch.tensor([130, 0, 5], dtype=torch.int32)
    cu = torch.cat([torch.zeros(1, dtype=torch.int32), counts.cumsum(0, dtype=torch.int32)])
    rows_allocated = -(-int(counts.sum()) // 128) + len(counts)
    a_scale = torch.zeros(rows_allocated, 4)
    b_scale = torch.zeros(rows_allocated, 6)
    sonic_aiter.grouped_gemm(None, None, cu, A_is_transposed=True,
                             A_scale=a_scale, B_scale=b_scale, block_size=128)
    _, a_used, b_used, _ = calls[-1]
    assert a_used.shape == (3, 4) and b_used.shape == (3, 6)
