# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU unit tests for AMD Wave32 FLA/GDN arch dispatch and fork safety."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs


@pytest.fixture(scope="module")
def modules():
    with atom_under_stubs() as load:
        yield SimpleNamespace(
            chip_info=load("aiter.jit.utils.chip_info"),
            fla_utils=load("atom.model_ops.fla_ops.utils"),
        )


def test_is_validated_amd_wave32_excludes_nvidia_and_is_fork_safe_on_cdna(
    monkeypatch, modules
):
    fla_utils = modules.fla_utils
    chip_info = modules.chip_info

    # On CDNA (gfx942/gfx950), is_validated_amd_wave32() must short-circuit via
    # get_gfx_runtime() WITHOUT touching torch.cuda.current_device() (fork-safe).
    def _forbid_cuda():
        raise AssertionError("torch.cuda.current_device() must not run on CDNA")

    for cdna_arch in ("gfx942", "gfx950", "gfx1250", "gfx1100"):
        monkeypatch.setattr(fla_utils, "_IS_VALIDATED_AMD_WAVE32", None)
        monkeypatch.setattr(fla_utils, "is_amd", True)
        monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda a=cdna_arch: a)
        monkeypatch.setattr(torch.cuda, "current_device", _forbid_cuda)
        assert fla_utils.is_validated_amd_wave32() is False

    # Missing CUDA availability on gfx1201 returns False without current_device().
    monkeypatch.setattr(fla_utils, "_IS_VALIDATED_AMD_WAVE32", None)
    monkeypatch.setattr(fla_utils, "is_amd", True)
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx1201")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", _forbid_cuda)
    assert fla_utils.is_validated_amd_wave32() is False

    # NVIDIA CUDA (is_amd=False) must return False; gfx1201 wave32 returns True.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for is_amd_val, warp_sz, arch, expect in [
        (False, 32, "gfx1201", False),
        (True, 64, "gfx1201", False),
        (True, 32, "gfx1201", True),
    ]:
        monkeypatch.setattr(fla_utils, "_IS_VALIDATED_AMD_WAVE32", None)
        monkeypatch.setattr(fla_utils, "is_amd", is_amd_val)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _d=0, ws=warp_sz: SimpleNamespace(warp_size=ws),
        )
        monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda a=arch: a)
        assert fla_utils.is_validated_amd_wave32() is expect
