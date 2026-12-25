# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Qwen3.8-Flash-Next mono's expert layout refusals: ``moe.Experts`` and ``moe_line.LineMoE`` refuse every expert
layout their device addressing does not read (ATOM's own MXFP4 tensors, aiter's ``GateMode.SEPARATED``; Mono's own
``GateMode.INTERLEAVE`` copy; block-FP8), each with its own error. Needs FlyDSL (``blocks.moe`` imports it); no GPU.
"""

import pytest
from aiter.ops.flydsl.moe_common import GateMode

from atom.models.qwen38.mono.kernels.blocks import moe_line
from atom.models.qwen38.mono.kernels.blocks.moe import FP8BLK, MXFP4, Experts
from atom.models.qwen38.mono.kernels.geometry import G
from atom.models.qwen38.mono.kernels.weights import aiter_moe
from atom.mono.device import mx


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


def test_line_moe_refuses_unknown_expert_format():
    with pytest.raises(ValueError, match="unknown expert format 'mxfp4_bogus'"):
        moe_line.LineMoE("moe", G.moe, None, None, None, None, wfmt="mxfp4_bogus")


@pytest.mark.parametrize("gate_mode", [GateMode.INTERLEAVE, GateMode.SEPARATED, None])
def test_expert_address_scale_is_mono_scale_index(gate_mode):
    """``aiter_moe.expert_address``'s scale (dword, byte) of every lane is the shared mono helper's byte of aiter's
    ``shuffle_scale`` layout (``atom.mono.device.mx.scale_index``) at the stored row and K group it names: the same
    layout, computed per (row group, K step) for lane 0, as ``LineMoE`` issues it."""
    n_stored, k_stored = 1280, 640
    cols = aiter_moe.scale_k_stored(k_stored) // 32
    for rg in range(n_stored // 16):
        prg = (
            aiter_moe.separated_row_group(rg, n_stored // 2)
            if gate_mode == GateMode.SEPARATED
            else rg
        )
        for st in range(k_stored // 128):
            _, dword, byte = aiter_moe.expert_address(
                rg, st, n_stored, k_stored, gate_mode
            )
            for lane in range(64):
                at = mx.scale_index(16 * prg + lane % 16, 4 * st + lane // 16, cols)
                assert at == 4 * (dword + lane) + byte, (rg, st, lane)
