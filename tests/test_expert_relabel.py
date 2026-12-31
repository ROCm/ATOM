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


# ---- MiniMax-M3: the same placement in MiniMaxM3MoE ----

M3_E, M3_EP, M3_SCALE = 128, 8, 2.0


def _m3_route(x, w, b):
    """M3's router: sigmoid scores, picked with the routing bias, weighted
    without it, renormalised; ids in descending score order."""
    s = torch.sigmoid(x @ w.T)
    ids = torch.topk(s + b, TOPK, dim=-1).indices
    wts = s.gather(1, ids)
    return ids, wts / wts.sum(-1, keepdim=True)


def _m3_moe(x, w, b, experts, shared):
    """The routed experts, scaled by routed_scaling_factor, plus the shared one
    (M3's MoE output)."""
    ids, wts = _m3_route(x, w, b)
    routed = torch.einsum(
        "tk,tkj->tj", wts, torch.einsum("th,tkhj->tkj", x, experts[ids])
    )
    return routed * M3_SCALE + x @ shared, ids


def _m3_load(relabel, w, b, experts, move_bias=True):
    """Load the router, the bias and the experts as MiniMaxM3MoE does under
    $ATOM_EXPERT_PLACEMENT: rows through relabel_rows_on_load, experts through
    FusedMoE's expert-id mapping on each of M3_EP ranks."""
    gate = nn.Parameter(torch.empty(M3_E, H), requires_grad=False)
    gate.weight_loader = lambda p, t: p.data.copy_(t)
    bias = nn.Parameter(torch.empty(M3_E), requires_grad=False)
    relabel_rows_on_load(gate, relabel)
    if move_bias:
        relabel_rows_on_load(bias, relabel)
    for p, t in ((gate, w), (bias, b)):
        (getattr(p, "weight_loader", None) or (lambda q, v: q.data.copy_(v)))(p, t)
    epr = M3_E // M3_EP
    slots = torch.full((M3_EP, epr, H, H), float("nan"))
    for r in range(M3_EP):
        rank = _Experts(relabel, r)
        rank.global_num_experts = M3_E
        rank.expert_map = determine_expert_map(M3_EP, r, M3_E)[1]
        for e in range(M3_E):
            local = rank._map_global_expert_id_to_local_expert_id(e)
            if local != -1:
                slots[r, local] = experts[e]
    assert not slots.isnan().any()
    return gate.data, bias.data, slots.reshape(M3_E, H, H)


def _m3_case(seed):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(M3_E, H, generator=g)
    b = 0.5 * torch.randn(M3_E, generator=g)  # big enough to change some picks
    experts = torch.randn(M3_E, H, H, generator=g)
    shared = torch.randn(H, H, generator=g)
    x = torch.randn(64, H, generator=g)
    return g, w, b, experts, shared, x


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_m3_relabelled_layer_is_bit_identical(seed):
    g, w, b, experts, shared, x = _m3_case(seed)
    relabel = torch.randperm(M3_E, generator=g)
    want, ids = _m3_moe(x, w, b, experts, shared)
    got, got_ids = _m3_moe(x, *_m3_load(relabel, w, b, experts), shared)
    # The same experts, under their new ids, in the same order: the same sums.
    assert torch.equal(got_ids, relabel[ids])
    assert torch.equal(got, want)


def test_m3_relabel_that_misses_the_bias_is_caught():
    g, w, b, experts, shared, x = _m3_case(0)
    relabel = torch.randperm(M3_E, generator=g)
    want, ids = _m3_moe(x, w, b, experts, shared)
    got, got_ids = _m3_moe(
        x, *_m3_load(relabel, w, b, experts, move_bias=False), shared
    )
    assert not torch.equal(got_ids, relabel[ids])  # other experts are picked
    assert not torch.equal(got, want)


def test_weight_cache_key_follows_the_placement_file(tmp_path, monkeypatch):
    from atom.model_loader.weight_cache.key import expert_placement_identity

    monkeypatch.delenv("ATOM_EXPERT_PLACEMENT", raising=False)
    assert expert_placement_identity() is None
    path = tmp_path / "placement.npz"
    np.savez(path, layers=np.array([3]), relabel=np.arange(M3_E)[None])
    monkeypatch.setenv("ATOM_EXPERT_PLACEMENT", str(path))
    first = expert_placement_identity()
    np.savez(path, layers=np.array([3]), relabel=np.arange(M3_E)[::-1][None].copy())
    assert (
        first is not None and expert_placement_identity() != first
    )  # same path, new placement


def test_m3_fused_shared_expert_keeps_its_slot():
    """A fused shared expert follows the routed ones (id M3_E): every EP rank
    maps it to the same slot with the placement as without it."""
    relabel = torch.randperm(M3_E)
    for r in range(M3_EP):
        placed, plain = _Experts(relabel, r), _Experts(None, r)
        for rank in (placed, plain):
            rank.global_num_experts = M3_E + 1
            rank.num_fused_shared_experts = 1
            rank.expert_map = determine_expert_map(M3_EP, r, M3_E + 1)[1]
        assert placed._map_global_expert_id_to_local_expert_id(
            M3_E
        ) == plain._map_global_expert_id_to_local_expert_id(M3_E)
