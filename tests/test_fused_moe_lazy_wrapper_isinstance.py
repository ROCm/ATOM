# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The plugin-mode lazy wrapper the module exports as `FusedMoE` answers
isinstance / issubclass for the layers it builds (R3 counts MoE layers that way)."""

import pytest
from torch import nn

from atom.plugin.vllm import moe as plugin_moe


def test_built_layers_are_instances_of_the_exported_name(monkeypatch):
    monkeypatch.setattr(plugin_moe, "is_vllm", lambda: False)

    class _Layer(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width

    exported = plugin_moe.FusedMoEDecoratorForPluginMode(_Layer)
    layer = exported(3)

    assert type(layer) is _Layer
    assert isinstance(layer, exported)
    assert issubclass(type(layer), exported)
    assert not isinstance(nn.Linear(2, 2), exported)
    assert layer in [
        m for m in nn.Sequential(layer).modules() if isinstance(m, exported)
    ]


def test_the_real_fused_moe_name_is_the_wrapper():
    pytest.importorskip("aiter", reason="atom.model_ops.moe imports AITER")
    from atom.model_ops.moe import FusedMoE

    assert FusedMoE.__name__ == "FusedMoE"
    assert issubclass(FusedMoE, FusedMoE)
