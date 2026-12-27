# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Compile-only probes and isolation from other suites."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def test_capability_queries_see_no_devices_and_initialization_fails(monkeypatch):
    monkeypatch.setattr(torch.cuda, "_device_count_amdsmi", lambda: 8)
    assert torch.cuda.is_available() is False
    assert torch.cuda.device_count() == 0
    with pytest.raises(pytest.fail.Exception, match="CUDA access"):
        torch.cuda._lazy_init()
    for name in ("_cuda_getDeviceCount", "_cuda_init"):
        if hasattr(torch._C, name):
            with pytest.raises(pytest.fail.Exception, match="CUDA access"):
                getattr(torch._C, name)()


def test_guard_does_not_replace_probes_for_sibling_suites(pytestconfig, monkeypatch):
    here = Path(__file__)
    guard = pytestconfig.pluginmanager.get_plugin(str(here.with_name("conftest.py")))
    probe = object()
    monkeypatch.setattr(torch.cuda, "is_available", probe)
    sibling = SimpleNamespace(path=here.parents[1] / "gpu" / "test_example.py")
    protocol = guard.pytest_runtest_protocol(sibling, None)
    next(protocol)
    try:
        assert torch.cuda.is_available is probe
    finally:
        protocol.close()
    assert torch.cuda.is_available is probe
