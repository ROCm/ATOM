# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``atom.models.kimi_k3.mono.layouts`` against the AITER functions it inverts.

A round trip is the whole claim: these two inverses exist so the K3 mono bind
can dequantize the latent MoE projections ATOM stores shuffled, and an inverse
that is subtly wrong produces a weight that is uncorrelated noise rather than an
error. The layouts' refusals and the bind's handling of unshuffled planes are
in tests/models/test_kimi_k3_mono_layouts.py.
"""

import pytest
import torch
from kimi_k3_mono_mxfp4_planes import (
    GATE_COLS,
    GATE_ROWS,
    dequant_reference,
    mxfp4_module,
)

from atom.models.kimi_k3.mono.layouts import unshuffle_scale, unshuffle_weight

# (rows, packed columns) of the planes K3's bind actually undoes, and two small
# shapes that exercise the tiling on its own
WEIGHT_SHAPES = [(32, 64), (16, 32), (896, 1792), (3584, 3584)]
# (rows, E8M0 groups): the latent up- and down-projections, then a padded one
SCALE_SHAPES = [(896, 112), (3584, 224), (64, 12), (32, 8)]


@pytest.mark.parametrize(("rows", "cols"), WEIGHT_SHAPES)
def test_unshuffle_weight_round_trips(rows, cols):
    from aiter.ops import shuffle

    w = torch.randint(0, 256, (rows, cols), dtype=torch.uint8)
    shuffled = shuffle.shuffle_weight(w, layout=(16, 16))
    assert not torch.equal(shuffled.view(torch.uint8), w), "shuffle was a no-op"
    back = unshuffle_weight(shuffled.view(torch.uint8))
    assert torch.equal(back, w)


@pytest.mark.parametrize(("rows", "groups"), SCALE_SHAPES)
def test_unshuffle_scale_round_trips(rows, groups):
    from aiter.utility import fp4_utils

    s = torch.randint(0, 256, (rows, groups), dtype=torch.uint8)
    shuffled = fp4_utils.e8m0_shuffle(s)
    back = unshuffle_scale(shuffled, rows, groups)
    assert back.shape == (rows, groups)
    assert torch.equal(back, s)


def test_shuffled_scale_is_still_inverse_permuted():
    """The gate must not cost the default path: a preshuffled weight still has
    both layouts undone."""
    from aiter.ops import shuffle
    from aiter.utility import fp4_utils

    from atom.models.kimi_k3.mono.weights import _mxfp4_to_bf16

    torch.manual_seed(0)
    groups = GATE_COLS // 32
    packed = torch.randint(0, 256, (GATE_ROWS, GATE_COLS // 2), dtype=torch.uint8)
    scale = torch.randint(120, 136, (GATE_ROWS, groups), dtype=torch.uint8)

    module = mxfp4_module(
        shuffle.shuffle_weight(packed, layout=(16, 16)).view(torch.uint8),
        fp4_utils.e8m0_shuffle(scale),
        shuffled=True,
    )
    got = _mxfp4_to_bf16(module, "w_up", (GATE_ROWS, GATE_COLS))
    assert torch.equal(got, dequant_reference(packed, scale))
