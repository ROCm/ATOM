# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU checks of the DP TP-sliced MoE's layout and weight cut
(``atom.models.kimi_k3.mono.dp_tpmoe``): which experts and slice a rank
serves, and that ``slice_planes`` cuts exactly a TP8 rank's raw planes, whose
eight slices put back together are the expert again."""

import pytest
import torch

from atom.models.kimi_k3.mono import dp_tpmoe
from atom.models.kimi_k3.mono.config import EXPERTS, LATENT, MOE_INTER


@pytest.mark.parametrize("ranks", [8, 16])
def test_layout_groups_and_slices(ranks):
    groups = ranks // 8
    seen = set()
    for rank in range(ranks):
        layout = dp_tpmoe.TpMoeLayout(ranks, rank)
        assert layout.groups == groups
        assert layout.slice == rank % 8
        first, count = layout.expert_range
        assert count == EXPERTS // groups
        assert first == (rank // 8) * count
        assert rank in layout.members(layout.group)
        seen.add((layout.group, layout.slice))
    assert len(seen) == ranks


@pytest.mark.parametrize("ranks", [4, 12, 24])
def test_layout_refuses_other_rank_counts(ranks):
    with pytest.raises(dp_tpmoe.TpMoeUnsupported):
        dp_tpmoe.TpMoeLayout(ranks, 0)


def _raw_planes(experts, seed=0):
    g = torch.Generator().manual_seed(seed)

    def plane(*shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, generator=g)

    return (
        plane(experts, 2 * MOE_INTER, LATENT // 2),
        plane(experts, 2 * MOE_INTER, LATENT // 32),
        plane(experts, LATENT, MOE_INTER // 2),
        plane(experts, LATENT, MOE_INTER // 32),
    )


def test_slice_is_a_tp8_ranks_raw_planes():
    w13, s13, w2, s2 = _raw_planes(2)
    slice_rows = dp_tpmoe.SLICE
    for part in (0, 3, 7):
        rows = dp_tpmoe.slice_planes(w13, s13, w2, s2, part)
        assert rows.shape == (2, dp_tpmoe.SLICE_BYTES)
        gate_up, gate_up_scale, down, down_scale = dp_tpmoe.unslice_planes(rows)
        gate = slice(slice_rows * part, slice_rows * (part + 1))
        up = slice(MOE_INTER + slice_rows * part, MOE_INTER + slice_rows * (part + 1))
        # w1 (gate) rows then w3 (up) rows, as FusedMoE's TP loader lays a shard
        assert torch.equal(gate_up[:, :slice_rows], w13[:, gate])
        assert torch.equal(gate_up[:, slice_rows:], w13[:, up])
        assert torch.equal(gate_up_scale[:, :slice_rows], s13[:, gate])
        assert torch.equal(gate_up_scale[:, slice_rows:], s13[:, up])
        # down's input columns: FP4 bytes and their E8M0 blocks
        cols = slice(slice_rows // 2 * part, slice_rows // 2 * (part + 1))
        blocks = slice(slice_rows // 32 * part, slice_rows // 32 * (part + 1))
        assert torch.equal(down, w2[:, :, cols])
        assert torch.equal(down_scale, s2[:, :, blocks])


def test_eight_slices_rebuild_the_expert():
    w13, s13, w2, s2 = _raw_planes(1, seed=1)
    parts = [
        dp_tpmoe.unslice_planes(dp_tpmoe.slice_planes(w13, s13, w2, s2, p))
        for p in range(dp_tpmoe.TP_SLICE_RANKS)
    ]
    half = dp_tpmoe.SLICE
    gates = torch.cat([p[0][:, :half] for p in parts], 1)
    ups = torch.cat([p[0][:, half:] for p in parts], 1)
    assert torch.equal(torch.cat([gates, ups], 1), w13)
    assert torch.equal(torch.cat([p[2] for p in parts], 2), w2)
    assert torch.equal(torch.cat([p[3] for p in parts], 2), s2)


def test_group_order_after_the_all_to_all():
    """The all-to-all's received blocks (source s's experts' slice) are the
    group's experts in order: source s of a group of 8 holds experts
    ``s * local ..`` of it."""
    ranks, local = 16, EXPERTS // 16
    for rank in (0, 9):
        layout = dp_tpmoe.TpMoeLayout(ranks, rank)
        received = [
            list(range(source * local, (source + 1) * local))
            for source in layout.members(layout.group)
        ]
        flat = [e for block in received for e in block]
        first, count = layout.expert_range
        assert flat == list(range(first, first + count))


@pytest.mark.parametrize(
    ("prefix", "index"),
    [
        ("model.layers.7.block_sparse_moe", 7),
        ("language_model.model.layers.92.block_sparse_moe", 92),
        ("model.mtp.block_sparse_moe", None),
    ],
)
def test_layer_index(prefix, index):
    assert dp_tpmoe._layer_index(prefix) == index


def test_layer_stride_parts(monkeypatch):
    from atom.utils import envs

    monkeypatch.setenv("ATOM_KIMI_MONO_DP", "1")
    for parts, stride in (("k2,gate", None), ("k2,tpmoe", 1), ("tpmoe:2,gate", 2)):
        monkeypatch.setenv("ATOM_KIMI_MONO_DP_PARTS", parts)
        assert dp_tpmoe.layer_stride() == stride, parts
    monkeypatch.setenv("ATOM_KIMI_MONO_DP", "0")
    monkeypatch.setenv("ATOM_KIMI_MONO_DP_PARTS", "tpmoe")
    assert dp_tpmoe.layer_stride() is None
    _ = envs


@pytest.mark.parametrize(
    "limit, tokens, expected",
    [
        (0, 112, 0),
        (224, 112, 16),
        (224, 224, 16),
        (224, 336, 0),
        (336, 336, 16),
        (336, 448, 0),
    ],
)
def test_the_dp_section_asks_for_direct_down_stores_up_to_its_switch(
    limit, tokens, expected, monkeypatch
):
    monkeypatch.setenv("ATOM_KIMI_MONO_DP_MOE_DIRECT_TOKENS", str(limit))
    assert dp_tpmoe.moe_down_direct(tokens) == expected
