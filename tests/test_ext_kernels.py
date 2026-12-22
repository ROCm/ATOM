# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`atom.model_ops.ext_kernels` (CPU): a hook gets the module an extension
registered under the name it asks for, and an ImportError (its decline) when no
extension registered one or the module does not import."""

import sys
import types

import pytest

from atom.model_ops import ext_kernels


@pytest.fixture(autouse=True)
def _empty_registry(monkeypatch):
    monkeypatch.setattr(ext_kernels, "_MODULES", {})


def test_a_registered_module_is_loaded(monkeypatch):
    fake = types.ModuleType("fake_ext_kernel")
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    ext_kernels.register("minimax_m3.gfx1250.aq", fake.__name__)
    assert ext_kernels.registered("minimax_m3.gfx1250.aq")
    assert ext_kernels.load("minimax_m3.gfx1250.aq") is fake


def test_nothing_registered_is_an_import_error():
    assert not ext_kernels.registered("minimax_m3.gfx1250.aq")
    with pytest.raises(ImportError, match="no extension provides"):
        ext_kernels.load("minimax_m3.gfx1250.aq")


def test_registered_needs_every_name():
    ext_kernels.register("dspark_draft.pre", "a")
    ext_kernels.register("dspark_draft.post", "b")
    assert ext_kernels.registered("dspark_draft.pre", "dspark_draft.post")
    assert not ext_kernels.registered("dspark_draft.pre", "dspark_draft.pa")


def test_a_module_that_does_not_import_is_an_import_error():
    ext_kernels.register("minimax_m3.gfx1250.dmf", "no_such_extension_module")
    with pytest.raises(ImportError):
        ext_kernels.load("minimax_m3.gfx1250.dmf")


def test_optional_decode_falls_back_only_before_launch(monkeypatch):
    name = "minimax_m3.gfx1250.sparse_pa"

    def fallback():
        pytest.fail("unexpected retry of the native launch")

    assert ext_kernels.resolve(name, "pa_decode_m31", fallback) is fallback
    ext_kernels.register(name, "no_such_extension_module")
    assert ext_kernels.resolve(name, "pa_decode_m31", fallback) is fallback

    def launch():
        raise ImportError("after dispatch")

    fake = types.ModuleType("fake_pa")
    fake.pa_decode_m31 = launch
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    ext_kernels.register(name, fake.__name__)
    selected = ext_kernels.resolve(name, "pa_decode_m31", fallback)
    assert selected is launch
    with pytest.raises(ImportError, match="after dispatch"):
        selected()
