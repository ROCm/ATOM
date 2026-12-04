# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A DSpark drafter taps Muse Spark's residual stream with forward hooks.

CPU-only. In the fused FlyDSL layer loop a decoder layer receives its normalized
input from the previous layer and returns ``(stream, next_input)``. The loop has
to call the layers as modules, and the layer has to name the residual stream in
that tuple, or the drafter reads the zeros its capture buffers start with.
"""

import torch
from conftest import gpu_stack_import
from torch import nn


def _fused_model(num_layers):
    muse = gpu_stack_import("atom.models.muse_spark")

    class Layer(muse.MuseSparkDecoderLayer):
        def __init__(self):
            nn.Module.__init__(self)
            self.input_layernorm = nn.Identity()

        def forward_flydsl(self, positions, stream, attn_in, next_norm):
            return stream + 1, None if next_norm is None else attn_in

    model = muse.MuseSparkTextModel.__new__(muse.MuseSparkTextModel)
    nn.Module.__init__(model)
    model.use_muse_flydsl = True
    model.layers = nn.ModuleList(Layer() for _ in range(num_layers))
    model.start_layer, model.end_layer = 0, num_layers
    model.norm = nn.Identity()
    return muse, model


def test_fused_layer_loop_fires_the_drafter_taps():
    extract = gpu_stack_import(
        "atom.spec_decode.dspark_proposer"
    ).DSparkProposer._extract_layer_hidden
    muse, model = _fused_model(num_layers=3)
    taps = {}
    for index in (0, 2):
        model.layers[index].register_forward_hook(
            lambda layer, _inputs, output, index=index: taps.__setitem__(
                index, extract(output, layer)
            )
        )
    hidden = torch.randn(5, 8, dtype=torch.bfloat16)
    out = muse.MuseSparkTextModel.forward(
        model, None, torch.arange(5), inputs_embeds=hidden
    )
    # Layer 2 is the last one: its fused return carries no next input.
    assert torch.equal(taps[0], hidden.float() + 1)
    assert torch.equal(taps[2], hidden.float() + 3)
    assert torch.equal(out, (hidden.float() + 3).to(torch.bfloat16))


def test_unfused_layer_return_is_the_residual_stream():
    muse = gpu_stack_import("atom.models.muse_spark")
    stream = torch.randn(2, 8)
    assert muse.MuseSparkDecoderLayer.aux_hidden_state(stream) is stream
