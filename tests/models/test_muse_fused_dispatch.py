# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The fused Muse Spark layer bodies step aside while a drafter's aux capture hooks the layers.

CPU-only. A drafter taps the target's decoder layers with forward hooks, which fire only when
a layer is called as a module; the fused bodies call the pieces of a layer directly.
"""

import pytest
import torch
from torch import nn

from atom.models.muse_fused_ops import layers_hooked


def _layers(n=3):
    return [nn.Linear(2, 2) for _ in range(n)]


def test_unhooked_layers_may_run_fused():
    assert not layers_hooked(_layers())
    assert not layers_hooked([])


@pytest.mark.parametrize("kind", ["forward", "pre"])
def test_a_hook_on_any_layer_turns_the_fused_body_off(kind):
    layers = _layers()
    hook = (
        layers[2].register_forward_hook(lambda m, i, o: None)
        if kind == "forward"
        else layers[2].register_forward_pre_hook(lambda m, i: None)
    )
    assert layers_hooked(layers)
    hook.remove()
    assert not layers_hooked(layers)


def test_the_hooked_layers_still_fire_when_called_as_modules():
    layers = _layers()
    seen = []
    layers[1].register_forward_hook(lambda m, i, o: seen.append(o.shape))
    x = torch.zeros(4, 2)
    for layer in layers:
        x = layer(x)
    assert seen == [torch.Size([4, 2])]
