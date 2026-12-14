# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A MegaMoE owner (DEP4, `--moe-backend mega`) in a parallel switch: its
expert weights live in the layer's parameters, so in the weight arena, and a
PP4 guest whose FlyDSL prep interleaves gate / up (``ATOM_MOE_GU_ITLV=1``)
holds the same bytes a whole stage: the switch is a plain concat of the EP
shards. The shuffles are aiter's (`aiter/ops/shuffle.py`, gfx950), copied
below in torch: they run on CPU tensors alike."""

import sys
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter
from torch import nn

from atom.parallel_switch.pairing import PTensor, joint_layout, pair, simulate_switch
from atom.parallel_switch.reshard import find_block_map

R, E = 4, 8  # EP ranks, routed experts (2 a rank)
INTER, HIDDEN = 128, 512


def shuffle_weight(x, gu_itlv, gate_up, layout=(16, 16)):
    """aiter ``shuffle_weight`` on a uint8 (packed fp4) ``[E, N, K/2]``."""
    if gu_itlv:
        e, n, k_pk = x.shape
        n = n // 2 if gate_up else n
        n_lane, k_pack = layout
        k_lane = 64 // n_lane
        n0, k0 = n // n_lane, k_pk // (k_lane * k_pack)
        if gate_up:
            y = x.view(e, 2, n0, n_lane, k0, k_lane, k_pack)
            y = y.permute(0, 2, 1, 4, 5, 3, 6)
        else:
            y = x.view(e, n0, n_lane, k0, k_lane, k_pack).permute(0, 1, 3, 4, 2, 5)
        return y.contiguous().view(x.shape)
    bn, bk, k = layout[0], layout[1] * 2, 16
    y = x.view(-1, x.shape[-2] // bn, bn, x.shape[-1] // bk, bk // k, k)
    return y.permute(0, 1, 3, 4, 2, 5).contiguous().view(x.shape)


def shuffle_scale(src, experts, gu_itlv, gate_up):
    """aiter ``shuffle_scale`` on a 2-D e8m0 (uint8) ``[E * N, K/32]``."""
    if not gu_itlv:
        m, n = src.shape
        pad = torch.full(((m + 255) // 256 * 256, (n + 7) // 8 * 8), 0x7F)
        pad = pad.to(src.dtype)
        pad[:m, :n] = src
        sm, sn = pad.shape
        s = pad.view(sm // 32, 2, 16, sn // 8, 2, 4).permute(0, 3, 5, 2, 4, 1)
        return s.contiguous().view(sm, sn)
    rows, k = src.shape
    if k % 8:
        pad = torch.full((rows, (k + 7) // 8 * 8), 0x7F, dtype=src.dtype)
        pad[:, :k] = src
        src, k = pad, pad.shape[1]
    n = rows // experts
    k1, n1 = k // 2 // 4, n // 16 // 2
    if gate_up:
        s = src.view(experts, 2, n1, 16, k1, 2, 4).permute(0, 2, 4, 6, 3, 5, 1)
    else:
        s = src.view(experts, n1, 2, 16, k1, 2, 4).permute(0, 1, 4, 6, 3, 5, 2)
    return s.contiguous().view(src.shape)


def _raw(seed=0):
    """A layer's raw MXFP4 experts (packed fp4, e8m0 scales), every expert."""
    g = torch.Generator().manual_seed(seed)

    def u8(*s):
        return torch.randint(0, 256, s, dtype=torch.uint8, generator=g)

    return {
        "w13_weight": u8(E, 2 * INTER, HIDDEN // 2),
        "w13_weight_scale": u8(E, 2 * INTER, HIDDEN // 32),
        "w2_weight": u8(E, HIDDEN, INTER // 2),
        "w2_weight_scale": u8(E, HIDDEN, INTER // 32),
    }


def guest_prep(raw, gu_itlv):
    """The guest's FlyDSL prep (`Mxfp4MoEMethod` branch C, no EP) on gfx950."""
    out = {}
    for name, gate_up in (("w13", True), ("w2", False)):
        w, s = raw[f"{name}_weight"], raw[f"{name}_weight_scale"]
        out[f"{name}_weight"] = shuffle_weight(w, gu_itlv, gate_up)
        out[f"{name}_weight_scale"] = shuffle_scale(
            s.reshape(-1, s.shape[-1]), E, gu_itlv, gate_up
        )
    return out


@pytest.fixture(scope="module")
def moe_mod():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.moe")


@pytest.fixture
def mega_layers(moe_mod, monkeypatch):
    """Each EP rank's experts module after the Mega method's prep, built by
    `build_mega_weights` over aiter's shuffles."""
    shuffle = sys.modules["aiter.ops.shuffle"]
    monkeypatch.setattr(
        shuffle,
        "shuffle_weight_a16w4",
        lambda w, n_lane, gate_up: shuffle_weight(w, True, gate_up, (n_lane, 16)),
        raising=False,
    )
    monkeypatch.setattr(
        shuffle,
        "shuffle_scale_a16w4",
        lambda s, experts, gate_up: shuffle_scale(s, experts, True, gate_up),
        raising=False,
    )
    raw = _raw()
    method = object.__new__(moe_mod.MegaMxfp4MoEMethod)
    layers = []
    for r in range(R):
        layer = nn.Module()
        for name, t in raw.items():
            shard = t.chunk(R, 0)[r].contiguous()  # EP: contiguous experts
            setattr(layer, name, nn.Parameter(shard, requires_grad=False))
        layer.local_num_experts = E // R
        method._process_weight_layout_after_loading(layer)
        layers.append(layer)
    return raw, method, layers


def test_mega_weights_are_the_parameters(mega_layers):
    raw, _method, layers = mega_layers
    for r, layer in enumerate(layers):
        for mega, name in (("_mega_w1", "w13_weight"), ("_mega_w2", "w2_weight")):
            param = getattr(layer, name)
            assert param.data_ptr() == getattr(layer, mega).data_ptr()
            assert param.numel() == raw[name].numel() // R  # not released


def test_a_guest_with_interleaved_gate_up_holds_the_owners_bytes(mega_layers):
    raw, _method, layers = mega_layers
    same = guest_prep(raw, gu_itlv=True)
    sep = guest_prep(raw, gu_itlv=False)
    for name, full in same.items():
        shards = [getattr(layer, name).data for layer in layers]
        assert torch.equal(torch.cat([s.reshape(-1) for s in shards]), full.view(-1))
        # the separated (default) layout: the weights are 16 B tiles moved, a
        # block map; gate / up scales are bytes moved one by one, none (the
        # guest keeps its own)
        bmap = find_block_map(sep[name], shards)
        if name.endswith("weight"):
            assert bmap is not None, name
        elif name == "w13_weight_scale":
            assert bmap is None


def test_mega_owner_guest_round_trip_with_the_experts_in_the_arena(
    mega_layers, moe_mod, monkeypatch
):
    from atom.parallel_switch.arena import adopt
    from atom.parallel_switch.runtime import _p_specs, storage_specs

    raw, method, layers = mega_layers
    guest = guest_prep(raw, gu_itlv=True)
    t_specs, arenas, t_off = [], {}, {}
    for r, layer in enumerate(layers):
        sizes, _ = storage_specs(layer, torch.device("cpu"))
        assert set(sizes) == set(raw)  # every Mega weight, by parameter name
        t_specs.append({"sizes": sizes})
    stage = {p: {} for p in range(R)}
    stage[1] = {n: t.numel() for n, t in guest.items()}  # the layer's stage
    specs, own = _p_specs(t_specs, [{"sizes": stage[p]} for p in range(R)])
    assert own == [] and {sp.kind for sp in specs} == {"split"}
    t_pos, p_off, arena_bytes = joint_layout(
        specs, {r: t["sizes"] for r, t in enumerate(t_specs)}
    )
    # the owner's weights move into its arena; Mega binds to them again (the
    # `init_prepare_finalize` a parallel switch's attach reruns)
    monkeypatch.setattr(moe_mod.envs, "ATOM_MEGA_MOE_QUANT", "a8w4")
    method.act_quant = None
    method.hidden_size, method.intermediate_size = HIDDEN, INTER
    method.moe = SimpleNamespace(max_num_tokens=64)
    for r, layer in enumerate(layers):
        before = {n: getattr(layer, n).data.clone() for n in raw}
        arenas[r], _ = adopt(
            layer, arena_bytes=arena_bytes, offsets=t_pos[r], device="cpu"
        )
        layer.w13_bias = layer.w2_bias = None
        method.init_prepare_finalize(layer)
        lo = arenas[r].data_ptr()
        for mega, name in (
            ("_mega_w1", "w13_weight"),
            ("_mega_w1_scale", "w13_weight_scale"),
            ("_mega_w2", "w2_weight"),
            ("_mega_w2_scale", "w2_weight_scale"),
        ):
            t = getattr(layer, mega)
            assert lo <= t.data_ptr() < lo + arena_bytes, mega
            assert torch.equal(t, before[name])
        t_off[r] = {n: (t_pos[r][n], t_specs[r]["sizes"][n]) for n in raw}
    p_tensors = [
        PTensor(
            sp.rank,
            sp.name,
            sp.nbytes,
            "split",
            [(s, t_pos[s][sp.name], n) for s, n in sp.sources],
        )
        for sp in specs
    ]
    plan = pair(t_off, p_tensors, p_off, arena_bytes, chunk_bytes=4096)
    owner = {r: a.clone() for r, a in arenas.items()}
    simulate_switch(plan, arenas, "p")
    for name, t in guest.items():
        o = p_off[1][name]
        assert torch.equal(arenas[1][o : o + t.numel()], t.view(-1)), name
    simulate_switch(plan, arenas, "t")
    for r in range(R):
        for name, (o, n) in t_off[r].items():
            assert torch.equal(arenas[r][o : o + n], owner[r][o : o + n])
