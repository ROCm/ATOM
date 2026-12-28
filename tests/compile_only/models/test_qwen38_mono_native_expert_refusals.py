# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Qwen3.8-Flash-Next mono's expert layout refusals: ``moe.Experts`` and ``moe_line.LineMoE`` refuse every expert
layout their device addressing does not read (ATOM's own MXFP4 tensors, aiter's ``GateMode.SEPARATED``; Mono's own
``GateMode.INTERLEAVE`` copy; block-FP8; any other ``GateMode``), each with its own error. Needs FlyDSL
(``blocks.moe`` imports it); no GPU.
"""

import pytest
from aiter.ops.flydsl.moe_common import GateMode

from atom.models.qwen38.mono.kernels.blocks import moe_line
from atom.models.qwen38.mono.kernels.blocks.moe import FP8BLK, MXFP4, Experts
from atom.models.qwen38.mono.kernels.geometry import G


def _experts(**kw):
    """A valid MXFP4 gate_up slot (2 x 640 rows, K 256), with ``kw`` overriding its fields."""
    args = {
        "w": "w",
        "s": "s",
        "slots": 4,
        "n": 1280,
        "k": 256,
        "n_stored": 1280,
        "k_stored": 256,
        "gate_up": True,
        "fmt": MXFP4,
        "gate_mode": GateMode.SEPARATED,
    }
    return Experts(**{**args, **kw})


_DOWN = {"gate_up": False, "n": 256, "n_stored": 256, "gate_mode": None}


def test_valid_expert_layouts_build():
    # the refusals below each break one field of a layout that builds
    _experts()  # ATOM's own GateMode.SEPARATED tensors
    _experts(gate_mode=GateMode.INTERLEAVE)  # Mono's own copy
    _experts(**{**_DOWN, "k": 640, "k_stored": 640})  # ATOM's down, K % 128
    _experts(fmt=FP8BLK)  # block-FP8


def test_separated_k_not_multiple_of_256_carries_k_weights():
    # the bind-time check relaxes K to a multiple of 128 on ``k_weights`` alone (``weights.source``): a
    # GateMode.SEPARATED slot whose K is not a multiple of 256 has its scale codes' K padded past the weights, so its
    # specs carry it
    for spec in _experts(k=384, k_stored=384).weight_specs():
        params = dict(spec.params)
        assert params["k_weights"] == 384


def test_block_fp8_refuses_interleave():
    with pytest.raises(ValueError, match="block-FP8 experts are unpadded"):
        _experts(fmt=FP8BLK, gate_mode=GateMode.INTERLEAVE)


def test_mxfp4_refuses_k_stored_not_multiple_of_128():
    with pytest.raises(ValueError, match=r"k_stored % 128 must be 0"):
        _experts(**{**_DOWN, "k": 128, "k_stored": 192})


def test_interleave_slot_refuses_k_stored_not_multiple_of_256():
    with pytest.raises(
        ValueError, match=r"a GateMode.INTERLEAVE slot needs k_stored % 256 == 0"
    ):
        _experts(k=384, k_stored=384, gate_mode=GateMode.INTERLEAVE)


def test_gate_mode_only_on_gate_up():
    with pytest.raises(ValueError, match="gate_up takes a gate_mode, down none"):
        _experts(gate_up=False, n=256, n_stored=256)
    with pytest.raises(ValueError, match="gate_up takes a gate_mode, down none"):
        _experts(gate_mode=None)


def test_separated_refuses_n_stored_not_multiple_of_64():
    with pytest.raises(
        ValueError, match=r"GateMode.SEPARATED halves need n_stored % 64 == 0"
    ):
        _experts(n=1248, n_stored=1248)


@pytest.mark.parametrize(
    "fmt, gate_mode",
    [
        (MXFP4, GateMode.GATE_ONLY),
        (MXFP4, GateMode.MOCK_GATE_ONLY),
        (FP8BLK, GateMode.GATE_ONLY),
    ],
)
def test_gate_up_refuses_gate_modes_the_addressing_does_not_read(fmt, gate_mode):
    with pytest.raises(
        ValueError, match="gate_up takes GateMode.INTERLEAVE or SEPARATED"
    ):
        _experts(fmt=fmt, gate_mode=gate_mode)


def test_line_moe_refuses_unknown_expert_format():
    with pytest.raises(ValueError, match="unknown expert format 'mxfp4_bogus'"):
        moe_line.LineMoE(
            "moe",
            G.moe,
            None,
            None,
            None,
            None,
            wfmt="mxfp4_bogus",
            gate_mode=GateMode.INTERLEAVE,
        )
