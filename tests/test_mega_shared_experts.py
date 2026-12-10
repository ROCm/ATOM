# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_M3_MEGA_FUSED_SHARED's load-time layout and per-call hand-off (CPU, stand-in shuffles)."""

import pytest
import torch

from atom.model_ops.fused_moe import mega_shared_experts as msh

H, INTER = 64, 32


def _fp8(rows, cols, start=0):
    # distinct per row: row r holds r + start (as a small float) in every column
    v = (torch.arange(rows, dtype=torch.float32) + start).repeat_interleave(cols)
    return (v.view(rows, cols) / 64).to(torch.float8_e4m3fn)


def _scales(rows, cols, start=0):
    v = (torch.arange(rows, dtype=torch.int32) + start) % 250
    return v.repeat_interleave(cols).view(rows, cols).to(torch.uint8).view(torch.float8_e8m0fnu)


def test_interleave_is_a_gate_up_row_permutation():
    t = torch.arange(8).view(8, 1)
    assert msh.interleave_gate_up_rows(t).view(-1).tolist() == [0, 4, 1, 5, 2, 6, 3, 7]


def test_prepare_interleaves_rows_and_their_1x32_scales_together():
    w1, s1 = _fp8(2 * INTER, H), _scales(2 * INTER, H // 32)
    w2, s2 = _fp8(H, INTER, 100), _scales(H, INTER // 32, 7)
    calls = []

    def shuffle_weight(w):
        calls.append(("w", tuple(w.shape)))
        # any byte permutation stands in for the (16, 16) preshuffle
        return w.view(torch.uint8).flip(-1).view(w.dtype)

    def shuffle_scale(s):
        calls.append(("s", tuple(s.shape)))
        return s

    out = msh.prepare_shared_expert(
        w1, s1, w2, s2, shuffle_weight=shuffle_weight, shuffle_scale=shuffle_scale
    )
    assert {k: tuple(v.shape) for k, v in out.items()} == {
        "w1": (1, 2 * INTER, H),
        "w1_scale": (1, 2 * INTER, H // 32),
        "w2": (1, H, INTER),
        "w2_scale": (1, H, INTER // 32),
    }
    assert out["w1"].dtype == torch.float8_e4m3fn and out["w1_scale"].dtype == torch.uint8
    order = [g for i in range(INTER) for g in (i, INTER + i)]  # gate i, up i
    assert torch.equal(
        out["w1"][0].view(torch.uint8), w1.view(torch.uint8)[order].flip(-1)
    ), "w1 rows interleave, then shuffle"
    assert torch.equal(out["w1_scale"][0], s1.view(torch.uint8)[order])
    assert torch.equal(out["w2"][0].view(torch.uint8), w2.view(torch.uint8).flip(-1))
    assert torch.equal(out["w2_scale"][0], s2.view(torch.uint8))
    assert ("w", (2 * INTER, H)) in calls and ("s", (2 * INTER, H // 32)) in calls


def test_prepare_refuses_32x32_block_scales():
    w1, w2 = _fp8(2 * INTER, H), _fp8(H, INTER)
    s1, s2 = _scales(2 * INTER // 32, H // 32), _scales(H // 32, INTER // 32)
    with pytest.raises(msh.FusedSharedRefused, match="32x32"):
        msh.prepare_shared_expert(
            w1, s1, w2, s2, shuffle_weight=lambda w: w, shuffle_scale=lambda s: s
        )


def test_prepare_refuses_non_fp8_weights():
    w1 = torch.zeros(2 * INTER, H, dtype=torch.bfloat16)
    with pytest.raises(msh.FusedSharedRefused, match="E4M3"):
        msh.prepare_shared_expert(
            w1,
            _scales(2 * INTER, H // 32),
            _fp8(H, INTER),
            _scales(H, INTER // 32),
            shuffle_weight=lambda w: w,
            shuffle_scale=lambda s: s,
        )


def test_hand_off_is_taken_once_inside_its_scope():
    assert msh.take_mega_fused_shared() is None
    se = object()
    with msh.mega_fused_shared(se) as pending:
        assert not pending.consumed
        assert msh.take_mega_fused_shared() is se
        assert pending.consumed
        assert msh.take_mega_fused_shared() is None
    assert msh.take_mega_fused_shared() is None


def test_nested_hand_off_restores_the_outer_one():
    outer, inner = object(), object()
    with msh.mega_fused_shared(outer) as p_outer:
        with msh.mega_fused_shared(inner):
            assert msh.take_mega_fused_shared() is inner
        assert not p_outer.consumed
        assert msh.take_mega_fused_shared() is outer
