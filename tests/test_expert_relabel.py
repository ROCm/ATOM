# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Static expert placement ($ATOM_EXPERT_PLACEMENT): a layer whose experts are
relabelled at load gives the checkpoint's output, with each expert on the EP
rank that owns its new id."""

import numpy as np
import pytest
import torch
from torch import nn

from atom.model_ops.fused_moe.expert_layout import (
    determine_expert_map,
    load_expert_relabel,
    relabel_rows_on_load,
)


def _import_fused_moe():
    """AITER's Triton helpers read the GPU arch at import and the probe fails
    with no device; nothing here launches a kernel, so lend an arch for the
    import (as tests/test_gdn_num_accepted_tokens.py does)."""
    arch_info = pytest.importorskip("aiter.ops.triton.utils._triton.arch_info")
    lent = arch_info._CACHED_ARCH is None
    if lent:
        arch_info._CACHED_ARCH = "gfx950"
    try:
        return pytest.importorskip("atom.model_ops.moe").FusedMoE
    finally:
        if lent:
            arch_info._CACHED_ARCH = None


FusedMoE = _import_fused_moe()
E, EP, H, TOPK = 64, 8, 16, 4
EPR = E // EP


class _Experts:
    """One EP rank's FusedMoE expert-id mapping (the production method)."""

    _map_global_expert_id_to_local_expert_id = (
        FusedMoE._map_global_expert_id_to_local_expert_id
    )
    global_num_experts = E
    num_redundant_experts = 0
    num_fused_shared_experts = 0

    def __init__(self, relabel, ep_rank):
        self.expert_relabel = relabel
        self.expert_map = determine_expert_map(EP, ep_rank, E)[1]


def _moe(x, w, b, experts):
    """K3's router (sigmoid, picked with the bias, weighted without it,
    renormalised) over `experts` [E, H, H] indexed by the router's ids."""
    s = torch.sigmoid(x @ w.T)
    ids = torch.topk(s + b, TOPK, dim=-1).indices
    wts = s.gather(1, ids)
    wts = wts / wts.sum(-1, keepdim=True)
    return torch.einsum(
        "tk,tkj->tj", wts, torch.einsum("th,tkhj->tkj", x, experts[ids])
    )


def test_relabelled_layer_matches_checkpoint():
    g = torch.Generator().manual_seed(0)
    w, b = torch.randn(E, H, generator=g), torch.randn(E, generator=g)
    experts = torch.randn(E, H, H, generator=g)
    x = torch.randn(32, H, generator=g)
    relabel = torch.randperm(E, generator=g)

    gate = nn.Parameter(torch.empty(E, H), requires_grad=False)
    gate.weight_loader = lambda p, t: p.data.copy_(t)  # ReplicatedLinear's own
    bias = nn.Parameter(torch.empty(E), requires_grad=False)  # no loader of its own
    for p, t in ((gate, w), (bias, b)):
        relabel_rows_on_load(p, relabel)
        p.weight_loader(p, t)

    slots = torch.full((EP, EPR, H, H), float("nan"))
    for r in range(EP):
        rank = _Experts(relabel, r)
        for e in range(E):
            local = rank._map_global_expert_id_to_local_expert_id(e)
            if local != -1:
                assert r == relabel[e] // EPR
                slots[r, local] = experts[e]
    assert not slots.isnan().any()  # every slot loaded once

    got = _moe(x, gate.data, bias.data, slots.reshape(E, H, H))
    torch.testing.assert_close(got, _moe(x, w, b, experts))


def test_relabel_skips_ids_past_the_routed_experts():
    relabel = torch.randperm(E)
    rank = _Experts(relabel, 0)
    rank.expert_map = None  # EP 1: the slot is the id
    assert [rank._map_global_expert_id_to_local_expert_id(e) for e in range(E)] == (
        relabel.tolist()
    )
    assert (
        rank._map_global_expert_id_to_local_expert_id(E) == E
    )  # a fused shared expert


def test_load_expert_relabel(tmp_path):
    rows = np.stack([np.random.default_rng(i).permutation(E) for i in range(2)])
    path = str(tmp_path / "placement.npz")
    np.savez(path, layers=np.array([1, 5]), relabel=rows)
    with torch.device("meta"):  # models are built under a device context (cuda)
        got = load_expert_relabel(path, "model.layers.5.block_sparse_moe", E)
    assert got.tolist() == rows[1].tolist()
    assert load_expert_relabel(path, "model.layers.3.block_sparse_moe", E) is None
    assert load_expert_relabel(None, "model.layers.5.block_sparse_moe", E) is None

    bad = str(tmp_path / "bad.npz")
    rows[0, 0] = rows[0, 1]
    np.savez(bad, layers=np.array([1]), relabel=rows[:1])
    with pytest.raises(ValueError, match="layer 1 is not a permutation"):
        load_expert_relabel(bad, "model.layers.1.block_sparse_moe", E)
