# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The plugin-mode lazy wrapper the module exports as `FusedMoE` answers
isinstance / issubclass for the layers it builds."""

import pytest
from torch import nn

from atom.plugin.vllm import moe as plugin_moe


@pytest.mark.parametrize("plugin", [False, True])
def test_built_layers_are_instances_of_the_exported_name(monkeypatch, plugin):
    monkeypatch.setattr(plugin_moe, "is_vllm", lambda: plugin)

    class _Layer(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width

    exported = plugin_moe.FusedMoEDecoratorForPluginMode(_Layer)
    assert _Layer.__name__ == "_Layer"
    layer = exported(3)

    assert type(layer) is _Layer
    assert _Layer.__name__ == ("ATOMFusedMoE" if plugin else "_Layer")
    assert isinstance(layer, exported)
    assert issubclass(type(layer), exported)
    assert not isinstance(nn.Linear(2, 2), exported)
