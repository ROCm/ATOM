# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The fused router launch (`moe._flydsl_moe_router_topk`) is aiter's `flydsl_moe_router_topk` unless
ATOM_M3_EXT_ROUTER=1 and an extension registered `minimax_m3.gfx1250.moe_router`; then it is the extension's,
called with the same arguments. Launches are stubbed (CPU)."""

import sys
import types

import pytest
from aiter_stub import atom_under_stubs

with atom_under_stubs() as _load:
    moe_ops = _load("atom.model_ops.moe")

NAME = "minimax_m3.gfx1250.moe_router"


@pytest.fixture
def routers(monkeypatch):
    """aiter's launch and an extension module's, both recording their calls; an empty registry."""
    calls = []

    def aiter_router(*args, **kwargs):
        calls.append(("aiter", args, kwargs))
        return "aiter"

    def ext_router(*args, **kwargs):
        calls.append(("ext", args, kwargs))
        return "ext"

    fake = types.ModuleType("fake_ext_moe_router")
    fake.flydsl_moe_router_topk = ext_router
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    monkeypatch.setattr(moe_ops, "_aiter_moe_router_topk", aiter_router)
    monkeypatch.setattr(moe_ops.ext_kernels, "_MODULES", {})
    moe_ops._ext_router_topk.cache_clear()
    yield calls, fake.__name__
    moe_ops._ext_router_topk.cache_clear()


def _route():
    return moe_ops._flydsl_moe_router_topk(
        "x", "w", "bias", 4, 8, need_renorm=True, quant_rows=("q", "s")
    )


def _expected(kind):
    return [
        (
            kind,
            ("x", "w", "bias", 4, 8),
            {"need_renorm": True, "quant_rows": ("q", "s")},
        )
    ]


def test_off_is_aiters_launch_even_with_an_extension(routers, monkeypatch):
    calls, module = routers
    monkeypatch.delenv("ATOM_M3_EXT_ROUTER", raising=False)
    moe_ops.ext_kernels.register(NAME, module)
    assert _route() == "aiter"
    assert calls == _expected("aiter")


def test_on_is_the_extensions_launch(routers, monkeypatch):
    calls, module = routers
    monkeypatch.setenv("ATOM_M3_EXT_ROUTER", "1")
    moe_ops.ext_kernels.register(NAME, module)
    assert _route() == "ext"
    assert calls == _expected("ext")


def test_on_without_an_extension_is_aiters_launch(routers, monkeypatch):
    calls, _ = routers
    monkeypatch.setenv("ATOM_M3_EXT_ROUTER", "1")
    assert _route() == "aiter"
    assert calls == _expected("aiter")


def test_an_extension_module_that_does_not_import_is_aiters_launch(
    routers, monkeypatch
):
    calls, _ = routers
    monkeypatch.setenv("ATOM_M3_EXT_ROUTER", "1")
    moe_ops.ext_kernels.register(NAME, "no_such_extension_module")
    assert _route() == "aiter"
    assert calls == _expected("aiter")
