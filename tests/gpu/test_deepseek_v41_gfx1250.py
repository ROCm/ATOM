# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The gfx1250 DeepSeek-V4.1 single-launch decode step against the stack: the
gfx950 mono dispatch (which needs aiter) routing to it. Its step kernel traced
compile-only through FlyDSL is in
tests/compile_only/test_deepseek_v41_gfx1250_kernels.py; which deployments and
steps it takes, and its kernel's per-step arithmetic, are checked on the CPU in
tests/test_deepseek_v41_gfx1250.py; the served deployment (`atom_config`) and
the gate stand-down both modules' `cpu` fixtures apply are in
tests/deepseek_v41_gfx1250_deployment.py.
"""

import pytest
from deepseek_v41_gfx1250_deployment import atom_config, stand_down_device_gate

from atom.models.deepseek_v41.mono import dispatch as mono_dispatch
from atom.models.deepseek_v41.mono import gfx1250
from atom.models.deepseek_v41.mono.gfx1250 import dispatch


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    stand_down_device_gate(monkeypatch)


def test_mono_dispatch_routes_to_the_single_launch_when_enabled(monkeypatch):
    monkeypatch.setattr(gfx1250, "enabled", lambda: True)
    seen = {}

    def install(model, cfg, drafter):
        seen["args"] = (model, cfg, drafter)
        return "single"

    monkeypatch.setattr(dispatch, "install_single_step", install)
    cfg = atom_config()
    assert mono_dispatch.install_mono_decode("m", cfg, "d", metadata_builder=None) == (
        "single"
    )
    assert seen["args"] == ("m", cfg, "d")
