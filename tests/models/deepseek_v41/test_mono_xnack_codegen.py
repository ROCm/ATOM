# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The mono step kernel's xnack-off code generation is chosen by the device's xnack mode and by the driver's ``noretry``
parameter: on for noretry != 0 (-1 the driver default, 1), kept default for noretry 0 (a retrying driver), a value that
cannot be read, and an xnack+ device. CPU only: torch.cuda and the sysfs file are replaced.
"""

import os
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
xnack = pytest.importorskip("atom.models.deepseek_v41.mono.gfx1250.xnack")

ENV = "LLVM_GFX1250_ANY_XNACK_CODEGEN"


@pytest.fixture
def device(monkeypatch):
    def set_arch(arch="gfx1250"):
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda i: SimpleNamespace(gcnArchName=arch),
        )

    monkeypatch.delenv(ENV, raising=False)
    set_arch()
    return set_arch


def _param(monkeypatch, tmp_path, text):
    p = tmp_path / (
        "noretry" if text is not None else "absent"
    )  # None: the file does not exist
    if text is not None:
        p.write_text(text)
    monkeypatch.setattr(xnack, "NORETRY_PARAM", str(p))


@pytest.mark.parametrize(
    "text, off",
    [
        ("-1\n", True),
        ("1\n", True),
        ("0\n", False),
        ("garbage\n", False),
        ("", False),
        (None, False),
    ],
)
def test_xnack_off_follows_the_noretry_parameter(
    monkeypatch, tmp_path, device, text, off
):
    _param(monkeypatch, tmp_path, text)
    xnack.xnack_off_codegen()
    assert (os.environ.get(ENV) == "0") is off
    if not off:
        assert ENV not in os.environ


def test_an_xnack_plus_device_keeps_the_default_codegen(monkeypatch, tmp_path, device):
    device("gfx1250:xnack+")
    _param(monkeypatch, tmp_path, "-1\n")
    monkeypatch.setenv(ENV, "0")  # a stale setting is cleared
    xnack.xnack_off_codegen()
    assert ENV not in os.environ


def test_a_stale_setting_is_cleared_where_the_driver_retries(
    monkeypatch, tmp_path, device
):
    _param(monkeypatch, tmp_path, "0\n")
    monkeypatch.setenv(ENV, "0")
    xnack.xnack_off_codegen()
    assert ENV not in os.environ


def test_noretry_parameter_reader(monkeypatch, tmp_path):
    _param(monkeypatch, tmp_path, " -1 \n")
    assert xnack._amdgpu_noretry() == -1
    _param(monkeypatch, tmp_path, None)
    assert xnack._amdgpu_noretry() is None
