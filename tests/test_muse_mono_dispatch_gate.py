# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The prebuilt Muse mono runtime's public dispatch gate: switched off by
``ATOM_MONO_ENABLE=0`` leaves the model untouched before anything else; a
non-3.12 or non-x86_64 interpreter leaves it untouched; the supported platform
delegates to the prebuilt ``_dispatch`` module."""

import sys
import types

import pytest

from atom.models.muse_mono import dispatch


@pytest.mark.parametrize(
    "version, machine",
    [
        ((3, 11, 9), "x86_64"),
        ((3, 13, 0), "x86_64"),
        ((3, 12, 3), "aarch64"),
    ],
)
def test_other_interpreter_or_arch_returns_the_model(monkeypatch, version, machine):
    model = object()
    monkeypatch.setattr(dispatch.sys, "version_info", version)
    monkeypatch.setattr(dispatch.platform, "machine", lambda: machine)
    out = dispatch.install_mono_decode(model, object(), object(), metadata_builder=None)
    assert out is model


def test_atom_mono_enable_off_returns_the_model_before_the_platform_check(
    monkeypatch,
):
    model = object()
    fake = types.ModuleType("atom.models.muse_mono._dispatch")

    def install(*args, **kwargs):
        raise AssertionError("prebuilt dispatch imported while ATOM_MONO_ENABLE=0")

    fake.install_mono_decode = install
    monkeypatch.setitem(sys.modules, "atom.models.muse_mono._dispatch", fake)
    monkeypatch.setattr(dispatch.envs, "ATOM_MONO_ENABLE", False)
    monkeypatch.setattr(dispatch.sys, "version_info", (3, 11, 9))
    monkeypatch.setattr(dispatch.platform, "machine", lambda: "aarch64")
    out = dispatch.install_mono_decode(model, object(), object(), metadata_builder=None)
    assert out is model


def test_supported_platform_delegates_to_the_prebuilt_dispatch(monkeypatch):
    calls = {}
    sentinel = object()

    def install(model, atom_config, drafter, *, metadata_builder=None):
        calls["args"] = (model, atom_config, drafter, metadata_builder)
        return sentinel

    fake = types.ModuleType("atom.models.muse_mono._dispatch")
    fake.install_mono_decode = install
    monkeypatch.setitem(sys.modules, "atom.models.muse_mono._dispatch", fake)
    monkeypatch.setattr(dispatch.envs, "ATOM_MONO_ENABLE", True)
    monkeypatch.setattr(dispatch.sys, "version_info", (3, 12, 3))
    monkeypatch.setattr(dispatch.platform, "machine", lambda: "x86_64")
    model, config, drafter, builder = object(), object(), object(), object()
    out = dispatch.install_mono_decode(model, config, drafter, metadata_builder=builder)
    assert out is sentinel
    assert calls["args"] == (model, config, drafter, builder)
