# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The target and draft constructors must mark every single-launch reader."""

import pytest
from aiter_stub import atom_under_stubs


@pytest.fixture(autouse=True)
def stub_kernels():
    # The shared model fixtures import the kernel modules during setup.
    with atom_under_stubs():
        yield


@pytest.mark.parametrize("entrypoint", ["runtime", "draft"])
def test_mono_marks_experts_before_loading(
    monkeypatch, single_rank, engine_config, build_v41, entrypoint
):
    from atom.models.deepseek_v41 import moe

    engine_config.tensor_parallel_size = 4
    from atom.models.deepseek_v41.mono import gfx1250

    monkeypatch.setattr(moe, "is_sglang", lambda: False)
    monkeypatch.setattr(gfx1250, "enabled", lambda: True)
    monkeypatch.setattr(gfx1250, "refusal", lambda config: None)

    model = build_v41(entrypoint)
    blocks = model.mtp if entrypoint == "draft" else model.layers
    assert blocks
    assert all(block.ffn.experts.has_inplace_expert_reader for block in blocks)
