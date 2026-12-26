# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU unit tests for use_triton_gemm() architecture default on RDNA4 (gfx1201)."""

from types import SimpleNamespace

import pytest
from aiter_stub import atom_under_stubs


@pytest.fixture(scope="module")
def modules():
    with atom_under_stubs() as load:
        yield SimpleNamespace(
            chip_info=load("aiter.jit.utils.chip_info"),
            linear=load("atom.model_ops.linear"),
        )


@pytest.mark.parametrize(
    ("arch", "expected"),
    [
        ("gfx942", False),
        ("gfx950", False),
        ("gfx1250", False),
        ("gfx1201", True),
        ("gfx1100", False),
    ],
)
def test_use_triton_gemm_four_arch_default(monkeypatch, modules, arch, expected):
    linear = modules.linear
    monkeypatch.delenv("ATOM_USE_TRITON_GEMM", raising=False)
    monkeypatch.setattr(linear.envs, "ATOM_USE_TRITON_GEMM", False)
    monkeypatch.setattr(linear, "_TRITON_GEMM_ARCH_DEFAULT", None)
    monkeypatch.setattr(modules.chip_info, "get_gfx_runtime", lambda: arch)
    assert linear.use_triton_gemm() is expected


def test_use_triton_gemm_explicit_zero_overrides_gfx1201(monkeypatch, modules):
    linear = modules.linear
    monkeypatch.setenv("ATOM_USE_TRITON_GEMM", "0")
    monkeypatch.setattr(linear.envs, "ATOM_USE_TRITON_GEMM", False)
    monkeypatch.setattr(linear, "_TRITON_GEMM_ARCH_DEFAULT", None)
    monkeypatch.setattr(modules.chip_info, "get_gfx_runtime", lambda: "gfx1201")
    assert linear.use_triton_gemm() is False


def test_use_triton_gemm_explicit_one_enables_all_archs(monkeypatch, modules):
    linear = modules.linear
    monkeypatch.setenv("ATOM_USE_TRITON_GEMM", "1")
    monkeypatch.setattr(linear.envs, "ATOM_USE_TRITON_GEMM", True)
    monkeypatch.setattr(linear, "_TRITON_GEMM_ARCH_DEFAULT", None)
    monkeypatch.setattr(modules.chip_info, "get_gfx_runtime", lambda: "gfx950")
    assert linear.use_triton_gemm() is True


def test_use_triton_gemm_probe_failure_falls_back_false(monkeypatch, modules):
    linear = modules.linear
    monkeypatch.delenv("ATOM_USE_TRITON_GEMM", raising=False)
    monkeypatch.setattr(linear.envs, "ATOM_USE_TRITON_GEMM", False)
    monkeypatch.setattr(linear, "_TRITON_GEMM_ARCH_DEFAULT", None)

    def _boom():
        raise RuntimeError("rocminfo unavailable")

    monkeypatch.setattr(modules.chip_info, "get_gfx_runtime", _boom)
    assert linear.use_triton_gemm() is False
