# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""End to end on CPU: a toy model's TP4 weights (each rank's shards, tile
shuffled after sharding) and PP4 weights (whole layers, shuffled whole) in one
arena a rank; pair the layouts, switch TP4 -> PP4 -> TP4 and compare bytes."""

import pytest

torch = pytest.importorskip("torch")

from atom.parallel_switch.pairing import (
    PSpec,
    PTensor,
    joint_layout,
    pair,
    simulate_switch,
)
from atom.parallel_switch.reshard import find_block_map, find_runs

R, LAYERS = 4, 8
E, I, H = 2, 64, 64


def _shuffle(w):
    """16x16-byte tiles over the last two dims, stored tile by tile."""
    *_lead, n, k = w.shape
    t = w.reshape(-1, n // 16, 16, k // 16, 16).permute(0, 1, 3, 2, 4)
    return t.contiguous().view(w.shape)


def _layer(seed):
    g = torch.Generator().manual_seed(seed)

    def w(*s):
        return torch.randint(-128, 128, s, dtype=torch.int8, generator=g)

    q, k, v = w(4 * 32, H), w(32, H), w(32, H)
    return {
        "qkv": (torch.cat([q, k, v]), [q, k, v], 0),  # merged column split
        # q split, k and v whole on every rank (KV heads fewer than ranks)
        "qkvd": (torch.cat([q, k, v]), ("dup", q, k, v), 0),
        "o": (w(H, 4 * 32), None, 1),  # row split
        "w13": (torch.cat([w(E, I, H), w(E, I, H)], 1), "gate_up", 1),
        "w2": (w(E, H, I), None, 2),  # inner-dim split
        "norm": (w(H), None, None),  # replicated
    }


def _shard(full, parts, dim, s):
    if dim is None:
        return full
    if isinstance(parts, tuple) and parts[0] == "dup":
        _, q, k, v = parts
        return torch.cat([q.chunk(R, 0)[s], k, v])
    if parts == "gate_up":
        g, u = full.chunk(2, 1)
        return torch.cat([g.chunk(R, 1)[s], u.chunk(R, 1)[s]], 1)
    if parts:
        return torch.cat([p.chunk(R, dim)[s] for p in parts], dim)
    return full.chunk(R, dim)[s]


def _proc(t):
    return _shuffle(t.contiguous()) if t.dim() >= 2 else t.contiguous()


def _model():
    tp = {s: {} for s in range(R)}
    pp = {p: {} for p in range(R)}
    for l in range(LAYERS):
        for name, (full, parts, dim) in _layer(l).items():
            key = f"layers.{l}.{name}"
            pp[l // (LAYERS // R)][key] = _proc(full)
            for s in range(R):
                tp[s][key] = _proc(_shard(full, parts, dim, s))
    return tp, pp


def _bytes(t):
    return t.contiguous().view(-1).view(torch.uint8)


# the owner's planner options (`runtime._make_plan`): per-peer budget, many
# cycles staged a round, contiguous chunks merged
FAST = {
    "max_sends": 3 * 4,
    "max_recvs": 3 * 4,
    "peer_chunks": 4,
    "stage_all": True,
    "coalesce": True,
    "prefetch_slots": 4,
}


def build_switch(**plan_kw):
    tp, pp = _model()

    def replicated(name, p):
        return all(
            torch.equal(_bytes(tp[s][name]), _bytes(pp[p][name])) for s in range(R)
        )

    def kind(name, p):
        if replicated(name, p):
            return "replicated"
        if sum(tp[s][name].numel() for s in range(R)) > pp[p][name].numel():
            return "split_dup"
        return "split"

    specs = [
        PSpec(
            p,
            name,
            full.numel(),
            kind(name, p),
            tuple((s, tp[s][name].numel()) for s in range(R)),
        )
        for p in range(R)
        for name, full in pp[p].items()
    ]
    t_sizes = {s: {n: t.numel() for n, t in tp[s].items()} for s in range(R)}
    t_pos, p_off, arena = joint_layout(specs, t_sizes)
    t_off = {s: {n: (t_pos[s][n], t_sizes[s][n]) for n in t_sizes[s]} for s in range(R)}
    # the joint layout costs no more arena than the larger side packed: the
    # replicated tensors are the only bytes T holds beyond P
    t_total = max(sum(t_sizes[s].values()) for s in range(R))
    assert arena <= t_total + 256 * len(t_sizes[0])

    p_tensors = []
    for sp in specs:
        full = pp[sp.rank][sp.name]
        shards = [tp[s][sp.name] for s in range(R)]
        srcs = [(s, t_off[s][sp.name][0], shards[s].numel()) for s in range(R)]
        if sp.kind == "split_dup":
            runs = find_runs(full, shards)
            assert runs is not None, sp.name
            p_tensors.append(
                PTensor(sp.rank, sp.name, sp.nbytes, "runs", srcs, runs=runs)
            )
            continue
        bmap = None
        if sp.kind == "split":
            bmap = find_block_map(full, shards)
            assert bmap is not None, sp.name
        p_tensors.append(PTensor(sp.rank, sp.name, sp.nbytes, sp.kind, srcs, bmap))
    plan = pair(t_off, p_tensors, p_off, arena, chunk_bytes=512, **plan_kw)
    assert plan.t_uncovered == []
    # each rank keeps its own shard of its layers' split tensors in place
    own = sum(sp.sources[sp.rank][1] for sp in specs if sp.kind == "split")
    assert plan.to_p.kept_bytes >= own

    return tp, pp, t_off, plan, arena


@pytest.mark.parametrize("plan_kw", [{}, FAST], ids=["plain", "fast"])
def test_tp4_pp4_round_trip(plan_kw):
    tp, pp, t_off, plan, arena = build_switch(**plan_kw)
    arenas = {s: torch.zeros(arena, dtype=torch.uint8) for s in range(R)}
    for s in range(R):
        for name, t in tp[s].items():
            off, n = t_off[s][name]
            arenas[s][off : off + n] = _bytes(t)
    simulate_switch(plan, arenas, "p")
    for p in range(R):
        for name, full in pp[p].items():
            off = plan.p_offsets[p][name]
            got = arenas[p][off : off + full.numel()]
            assert torch.equal(got, _bytes(full)), (p, name)
    simulate_switch(plan, arenas, "t")
    for s in range(R):
        for name, t in tp[s].items():
            off, n = t_off[s][name]
            assert torch.equal(arenas[s][off : off + n], _bytes(t)), (s, name)


def test_the_fast_plan_takes_fewer_rounds_and_ops():
    plain = build_switch()[3]
    fast = build_switch(**FAST)[3]
    for a, b in ((plain.to_p, fast.to_p), (plain.to_t, fast.to_t)):
        assert b.moved_bytes == a.moved_bytes
        assert len(b.rounds) < len(a.rounds)
        assert sum(map(len, b.rounds)) < sum(map(len, a.rounds))


def test_t_only_tensor_survives_a_round_trip():
    # one P tensor split from 2 T shards, plus a T-only tensor on each rank
    t_sizes = {0: {"w": 512, "draft": 256}, 1: {"w": 512, "draft": 256}}
    specs = [PSpec(0, "w", 1024, "split", ((0, 512), (1, 512)))]
    t_pos, p_off, arena = joint_layout(specs, t_sizes)
    assert t_pos[0]["draft"] >= p_off[0]["w"] + 1024
    t_off = {r: {n: (t_pos[r][n], t_sizes[r][n]) for n in t_sizes[r]} for r in (0, 1)}
    pt = PTensor(
        0, "w", 1024, "split", [(0, t_pos[0]["w"], 512), (1, t_pos[1]["w"], 512)]
    )
    plan = pair(t_off, [pt], p_off, arena, chunk_bytes=128)
    assert sorted(plan.t_uncovered) == ["r0:draft", "r1:draft"]
    g = torch.Generator().manual_seed(1)
    init = {
        r: torch.randint(0, 256, (arena,), dtype=torch.uint8, generator=g)
        for r in (0, 1)
    }
    arenas = {r: a.clone() for r, a in init.items()}
    simulate_switch(plan, arenas, "p")
    simulate_switch(plan, arenas, "t")
    for r in (0, 1):
        for n in ("w", "draft"):
            o, k = t_off[r][n]
            assert torch.equal(arenas[r][o : o + k], init[r][o : o + k]), (r, n)


# -- a DEP4 owner (DP attention, expert parallel) <-> a PP4 guest --------------
#
# The owner runs one engine a GPU (TP 1): every non-expert tensor is whole on
# every rank (replicated x4) and each layer's fused [E, ...] expert tensors
# are split by EP into contiguous expert ranges (`determine_expert_map`). The
# guest's stage holds its layers whole. Classified by `runtime._p_specs` from
# sizes alone, as the runtime does.

DEP_E, DEP_LAYERS = 8, 8


def _dep_model():
    g = torch.Generator().manual_seed(7)

    def w(*s):
        return torch.randint(-128, 128, s, dtype=torch.int8, generator=g)

    full = {"embed": w(64, 64)}
    for l in range(DEP_LAYERS):
        full[f"layers.{l}.attn"] = _proc(w(96, 64))
        full[f"layers.{l}.norm"] = w(256)
        full[f"layers.{l}.shared"] = _proc(w(64, 64))
        # per expert processing (tile shuffle over each expert's 2 dims)
        full[f"layers.{l}.w13"] = _proc(w(DEP_E, 64, 32))
        full[f"layers.{l}.w2"] = _proc(w(DEP_E, 32, 64))
        full[f"layers.{l}.w13_scale"] = w(DEP_E, 64, 4)
    full["lm_head"] = w(64, 64)
    stage = DEP_LAYERS // R

    def stage_of(name):
        if name == "embed":
            return 0
        if name == "lm_head":
            return R - 1
        return int(name.split(".")[1]) // stage

    experts = ("w13", "w2", "w13_scale")
    dep = {r: {} for r in range(R)}
    for name, t in full.items():
        for r in range(R):
            if name.rsplit(".", 1)[-1] in experts:
                dep[r][name] = t.chunk(R, 0)[r].contiguous()  # EP: experts r*E/R..
            else:
                dep[r][name] = t
    for r in range(R):  # owner-only, per rank: never made into a guest tensor
        dep[r]["expert_map"] = torch.full((DEP_E,), r, dtype=torch.int32)
    pp = {p: {} for p in range(R)}
    for name, t in full.items():
        pp[stage_of(name)][name] = t
    return dep, pp


def _sizes(model):
    return {r: {n: _bytes(t).numel() for n, t in ts.items()} for r, ts in model.items()}


def test_dep4_pp4_round_trip_and_arena():
    from atom.parallel_switch.runtime import _p_specs

    dep, pp = _dep_model()
    t_sizes, p_sizes = _sizes(dep), _sizes(pp)
    specs, own = _p_specs(
        [{"sizes": t_sizes[r]} for r in range(R)],
        [{"sizes": p_sizes[p]} for p in range(R)],
    )
    assert own == []
    kinds = {sp.name: sp.kind for sp in specs}
    assert kinds["embed"] == kinds["layers.0.attn"] == "replicated"
    assert kinds["layers.5.w13"] == kinds["layers.5.w13_scale"] == "split"
    t_pos, p_off, arena = joint_layout(specs, t_sizes)
    t_off = {r: {n: (t_pos[r][n], t_sizes[r][n]) for n in t_sizes[r]} for r in range(R)}
    p_tensors = []
    for sp in specs:
        srcs = [(s, t_pos[s][sp.name], n) for s, n in sp.sources]
        bmap = None
        if sp.kind == "split":
            shards = [_bytes(dep[s][sp.name]) for s, _ in sp.sources]
            bmap = find_block_map(_bytes(pp[sp.rank][sp.name]), shards)
            # contiguous expert ranges: concat order is full order
            assert bmap is not None and bmap.identity, sp.name
        p_tensors.append(PTensor(sp.rank, sp.name, sp.nbytes, sp.kind, srcs, bmap))
    plan = pair(t_off, p_tensors, p_off, arena, chunk_bytes=512, **FAST)
    assert sorted(plan.t_uncovered) == [f"r{r}:expert_map" for r in range(R)]
    assert plan.permutes == []
    # the arena is the owner's own weights a GPU: the guest's stage lies
    # within them (its rank's replicated copies and expert shard in place,
    # the other ranks' shards where the owner keeps its other experts)
    assert arena == max(sum(_up256(n) for n in t_sizes[r].values()) for r in range(R))

    arenas = {r: torch.zeros(arena, dtype=torch.uint8) for r in range(R)}
    for r in range(R):
        for name, t in dep[r].items():
            off, n = t_off[r][name]
            arenas[r][off : off + n] = _bytes(t)
    simulate_switch(plan, arenas, "p")
    for p in range(R):
        for name, t in pp[p].items():
            off = plan.p_offsets[p][name]
            assert torch.equal(arenas[p][off : off + p_sizes[p][name]], _bytes(t))
    simulate_switch(plan, arenas, "t")
    for r in range(R):
        for name, t in dep[r].items():
            off, n = t_off[r][name]
            assert torch.equal(arenas[r][off : off + n], _bytes(t)), (r, name)


def _up256(n):
    return -(-n // 256) * 256


# -- the per-GPU arena at MiniMax-M3.1-Flash's sizes (no allocation) -----------

GIB = 1 << 30


def _flash_sizes():
    """Per-layer tensor bytes approximating MiniMax-M3.1-Flash (Quark MXFP4
    routed experts, 128 of them, 204.4 GiB; non-expert 16.5 GiB: attention
    6.78, shared experts 3.10 (MXFP8), embed 2.29, lm_head 2.29, dense MLP
    1.43, other 0.61), 60 layers, the first dense. ``{name: (bytes, kind)}``:
    kind "expert" (EP splits it by experts), else a TP-split weight."""
    layers, experts = 60, 128
    moe = layers - 1

    def per(total_gib, n, mult=256 * 4 * experts):
        return max(mult, int(total_gib * GIB / n) // mult * mult)

    out = {"embed": (per(2.29, 1), "w"), "lm_head": (per(2.29, 1), "w")}
    out["layers.0.mlp"] = (per(1.43, 1), "w")
    for l in range(layers):
        out[f"layers.{l}.attn"] = (per(6.78, layers), "w")
        out[f"layers.{l}.other"] = (per(0.61, layers, 1024), "w")
        if l == 0:
            continue
        out[f"layers.{l}.shared"] = (per(3.10, moe), "w")
        # MXFP4: a 1 B scale per 32 fp4 values (16 B)
        out[f"layers.{l}.w13"] = (per(204.4 * 2 / 3 * 16 / 17, moe), "expert")
        out[f"layers.{l}.w13_scale"] = (per(204.4 * 2 / 3 / 17, moe), "expert")
        out[f"layers.{l}.w2"] = (per(204.4 / 3 * 16 / 17, moe), "expert")
        out[f"layers.{l}.w2_scale"] = (per(204.4 / 3 / 17, moe), "expert")
    return out, layers


def _flash_arena(owner: str) -> int:
    """The per-GPU arena ``joint_layout`` gives a ``owner`` ("dep4" / "tp4")
    owner and a PP4 guest at Flash's sizes."""
    sizes, layers = _flash_sizes()

    def stage_of(name):
        if name in ("embed", "lm_head"):
            return 0 if name == "embed" else R - 1
        return int(name.split(".")[1]) // (layers // R)

    t_sizes = {r: {} for r in range(R)}
    specs = []
    for name, (n, kind) in sizes.items():
        replicated = owner == "dep4" and kind != "expert"
        shard = n if replicated else n // R
        for r in range(R):
            t_sizes[r][name] = shard
        specs.append(
            PSpec(
                stage_of(name),
                name,
                n,
                "replicated" if replicated else "split",
                tuple((r, shard) for r in range(R)),
            )
        )
    specs.sort(key=lambda sp: (sp.rank, sp.name))
    return joint_layout(specs, t_sizes)[2]


def test_flash_arena_per_gpu_dep4_vs_tp4(capsys):
    """Per-GPU arena for MiniMax-M3.1-Flash, PP4 guest: a DEP4 owner's is its
    own weights (16.5 GiB non-expert on every GPU + a quarter of the experts,
    67.6 GiB); a TP4 owner's is the largest guest stage's."""
    dep4, tp4 = _flash_arena("dep4"), _flash_arena("tp4")
    with capsys.disabled():
        print(
            f"\nparallel switch arena a GPU (Flash, PP4 guest): DEP4 owner "
            f"{dep4 / GIB:.2f} GiB, TP4 owner {tp4 / GIB:.2f} GiB"
        )
    sizes, _ = _flash_sizes()
    non_expert = sum(n for n, k in sizes.values() if k != "expert")
    experts = sum(n for n, k in sizes.values() if k == "expert")
    # the owner's weights a GPU, plus what smaller copies leave of the expert
    # holes of the one stage with a dense layer fewer (~25 MiB)
    own = non_expert + experts // R
    assert own <= dep4 < own + 32 * 2**20
    assert 67.0 * GIB < dep4 < 68.0 * GIB
    assert tp4 < dep4


# -- a DEP8 owner (one node) <-> two PP4 guests, one on each half -------------
#
# The guests' switch ranks are group * 4 + stage (``--parallel-switch-group``):
# the second guest's tensors are copies of the first's, made by the same moves
# (one read, written to both) and never read back.


def _dep8_two_guests():
    _, pp = _dep_model()
    g = torch.Generator().manual_seed(11)
    full = {}
    for p in range(R):
        full.update(pp[p])
    experts = ("w13", "w2", "w13_scale")
    owner = {r: {} for r in range(2 * R)}
    for name, t in full.items():
        for r in range(2 * R):
            if name.rsplit(".", 1)[-1] in experts:
                owner[r][name] = t.chunk(2 * R, 0)[r].contiguous()  # EP8
            else:
                owner[r][name] = t
    for r in range(2 * R):
        owner[r]["expert_map"] = torch.randint(0, 9, (DEP_E,), generator=g)
    guests = {group * R + p: dict(pp[p]) for group in range(2) for p in range(R)}
    return owner, guests


def test_dep8_owner_two_pp4_guests_round_trip():
    from atom.parallel_switch.runtime import _p_specs

    owner, guests = _dep8_two_guests()
    t_sizes, p_sizes = _sizes(owner), _sizes(guests)
    specs, own = _p_specs(
        [{"sizes": t_sizes[r]} for r in range(2 * R)],
        [{"sizes": p_sizes[p], "world": R} for p in range(2 * R)],
    )
    assert own == []
    assert {sp.rank for sp in specs if sp.copy} == set(range(R, 2 * R))
    assert sum(not sp.copy for sp in specs) == sum(sp.copy for sp in specs)
    t_pos, p_off, arena = joint_layout(specs, t_sizes)
    t_off = {r: {n: (t_pos[r][n], t_sizes[r][n]) for n in t_sizes[r]} for r in owner}
    p_tensors = [
        PTensor(
            sp.rank,
            sp.name,
            sp.nbytes,
            sp.kind,
            [(s, t_pos[s][sp.name], n) for s, n in sp.sources],
            copy=sp.copy,
        )
        for sp in specs
    ]
    plan = pair(t_off, p_tensors, p_off, arena, chunk_bytes=512, **FAST)
    arenas = {r: torch.zeros(arena, dtype=torch.uint8) for r in owner}
    for r, ts in owner.items():
        for name, t in ts.items():
            off, n = t_off[r][name]
            arenas[r][off : off + n] = _bytes(t)
    for _ in range(2):
        simulate_switch(plan, arenas, "p")
        for p, ts in guests.items():
            for name, t in ts.items():
                off = plan.p_offsets[p][name]
                got = arenas[p][off : off + p_sizes[p][name]]
                assert torch.equal(got, _bytes(t)), (p, name)
        simulate_switch(plan, arenas, "t")
        for r, ts in owner.items():
            for name, t in ts.items():
                off, n = t_off[r][name]
                assert torch.equal(arenas[r][off : off + n], _bytes(t)), (r, name)


def test_flash_arena_per_gpu_dep8_two_pp4_guests(capsys):
    """MiniMax-M3.1-Flash, a DEP8 owner and two PP4 guests: each GPU's arena
    is its guest stage (a quarter of the experts and its layers' rest, 56.89
    GiB on the last) with the owner's other bytes (42 GiB) in its holes, but
    for the owner's copies of the other stages' embedding and dense MLP,
    larger than any hole (an eighth of an expert tensor): 60.61 GiB."""
    sizes, layers = _flash_sizes()

    def stage_of(name):
        if name in ("embed", "lm_head"):
            return 0 if name == "embed" else R - 1
        return int(name.split(".")[1]) // (layers // R)

    owner = 2 * R
    t_sizes = {r: {} for r in range(owner)}
    specs = []
    for group in range(2):
        for name, (n, kind) in sorted(sizes.items(), key=lambda x: stage_of(x[0])):
            shard = n // owner if kind == "expert" else n
            for r in range(owner):
                t_sizes[r][name] = shard
            specs.append(
                PSpec(
                    group * R + stage_of(name),
                    name,
                    n,
                    "split" if kind == "expert" else "replicated",
                    tuple((r, shard) for r in range(owner)),
                    copy=group > 0,
                )
            )
    specs.sort(key=lambda sp: (sp.rank, sp.name))
    arena = joint_layout(specs, t_sizes)[2]
    stage = max(sum(sp.nbytes for sp in specs if sp.rank == p) for p in range(owner))
    with capsys.disabled():
        print(
            f"\nparallel switch arena a GPU (Flash, DEP8 owner, two PP4 guests): "
            f"{arena / GIB:.2f} GiB (largest stage {stage / GIB:.2f} GiB)"
        )
    big = sizes["embed"][0] + sizes["layers.0.mlp"][0]
    assert stage <= arena < stage + big + GIB // 4
    assert 60 * GIB < arena < 61 * GIB


def test_flash_arena_per_gpu_dep4_and_tp4(capsys):
    """MiniMax-M3.1-Flash on 4 GPUs, a DEP4 server and a TP4 one with expert
    parallel (the experts EP-split alike: each stays in place): the arena is
    the DEP4 side's weights a GPU, 67.6 GiB with the TP4 side the owner,
    69.6 with the DEP4 side (holes too small for some copies). The TP4 side's
    non-expert shards are slices of the DEP4 side's copies: 4.1 GiB a GPU
    moved within the GPU to TP4, 12.4 GiB gathered from the others back."""
    from atom.parallel_switch.runtime import _p_specs

    sizes, _ = _flash_sizes()
    dep = {r: {} for r in range(R)}
    tp = {r: {} for r in range(R)}
    for name, (n, kind) in sizes.items():
        for r in range(R):
            dep[r][name] = n // R if kind == "expert" else n
            tp[r][name] = n // R
    got = {}
    for owner, guest, label in ((dep, tp, "dep4_owner"), (tp, dep, "tp4_owner")):
        specs, own = _p_specs(
            [{"sizes": owner[r]} for r in range(R)],
            [
                {"sizes": guest[r], "world": R if guest is tp else 1, "tp": R}
                for r in range(R)
            ],
        )
        assert own == []
        got[label] = joint_layout(specs, owner)[2]
        kinds = {sp.kind for sp in specs}
        assert kinds == (
            {"slice", "replicated"} if owner is dep else {"split", "replicated"}
        )
    with capsys.disabled():
        print(
            "\nparallel switch arena a GPU (Flash, DEP4 and TP4 with EP): "
            + ", ".join(f"{k} {v / GIB:.2f} GiB" for k, v in got.items())
        )
    dep_bytes = sum(dep[0].values())
    assert dep_bytes <= got["tp4_owner"] < dep_bytes + GIB // 8
    # the TP4 side's slices leave holes too small for the largest copies
    # (embed, lm_head, dense MLP): ~2 GiB of them unused
    assert dep_bytes <= got["dep4_owner"] < dep_bytes + 5 * GIB // 2


def test_flash_dep4_vs_pure_tp4_bytes_across_gpus(capsys):
    """MiniMax-M3.1-Flash, DEP4 vs TP4 with its experts TP-split: the
    experts' all-to-all (`reshard.reshard_moves`, here on 128 experts each a
    block a TP slice) sends 3/4 of each GPU's 51.1 GiB of experts to the
    others, both ways; the arena stays the DEP4 side's weights (each rank's
    expert part the same size on both sides, in place)."""
    from atom.parallel_switch.reshard import BlockMap, reshard_moves

    experts = 128
    # TP part p: block (e, p) of every expert; EP part r: experts 32r.. whole
    located = []
    for p in range(R):
        idx = torch.arange(experts) * R + p
        located.append(BlockMap(1, idx, torch.zeros(1, dtype=torch.int64), experts))
    moves, _, _ = reshard_moves(located, [experts * R // R] * R)
    cross = sum(n for p, mv in enumerate(moves) for r, _, _, n in mv if r != p)
    share = cross / (experts * R)
    assert share == 0.75
    sizes, _ = _flash_sizes()
    expert_gib = sum(n for n, k in sizes.values() if k == "expert") / R / GIB
    non_expert_gib = sum(n for n, k in sizes.values() if k != "expert") / GIB
    moved = share * expert_gib
    with capsys.disabled():
        print(
            f"\nparallel switch DEP4 <-> pure TP4 (Flash): {moved:.1f} GiB of "
            f"experts a GPU across GPUs each way, + {non_expert_gib * 3 / 4:.1f}"
            f" GiB of non-expert gathered on the way to DEP4; at ~110 GiB/s a "
            f"GPU: {moved / 110:.2f} s to TP4, "
            f"{(moved + non_expert_gib * 3 / 4) / 110:.2f} s to DEP4"
        )


@pytest.mark.parametrize("groups", [1, 2])
def test_slices_of_a_dp_owner_for_several_tp_guest_groups(groups):
    """A DP owner (a whole QKV a rank) and ``groups`` TP4 guests on its
    GPUs, each rank a part that is not contiguous in the whole (its q, k and
    v rows): the owner's copies are permuted to concat order once, not once
    a guest group, and both directions give back every byte."""
    import types

    from atom.parallel_switch.pairing import simulate_switch
    from atom.parallel_switch.reshard import locate
    from atom.parallel_switch.runtime import _p_specs, _slice_maps

    tp, n_owner = 4, 4 * groups
    g = torch.Generator().manual_seed(3)

    def w(*s):
        return torch.randint(-128, 128, s, dtype=torch.int8, generator=g)

    q, k, v = w(128, 64), w(64, 64), w(64, 64)
    whole = torch.cat([q, k, v])

    def b(t):
        return t.contiguous().view(-1).view(torch.uint8)

    owner = {
        r: {"qkv": whole, "pad": torch.zeros(4096, dtype=torch.int8)}
        for r in range(n_owner)
    }
    guests = {
        grp * tp + r: {"qkv": torch.cat([x.chunk(tp)[r] for x in (q, k, v)])}
        for grp in range(groups)
        for r in range(tp)
    }
    ts = {r: {n: b(t).numel() for n, t in d.items()} for r, d in owner.items()}
    ps = {r: {n: b(t).numel() for n, t in d.items()} for r, d in guests.items()}
    specs, _ = _p_specs(
        [{"sizes": ts[r]} for r in range(n_owner)],
        [{"sizes": ps[p], "world": tp, "tp": tp} for p in range(n_owner)],
    )
    assert {s.kind for s in specs} == {"slice"}
    t_pos, p_off, arena = joint_layout(specs, ts)
    arenas = {r: torch.zeros(arena, dtype=torch.uint8) for r in owner}
    for r, d in owner.items():
        for n, t in d.items():
            arenas[r][t_pos[r][n] : t_pos[r][n] + ts[r][n]] = b(t)
    pt = [
        PTensor(
            sp.rank,
            sp.name,
            sp.nbytes,
            sp.kind,
            [(s, t_pos[s][sp.name], n) for s, n in sp.sources],
            copy=sp.copy,
            located=locate(b(owner[sp.rank][sp.name]), b(guests[sp.rank][sp.name])),
        )
        for sp in specs
    ]
    state = types.SimpleNamespace(rank=0, arena=arenas[0])
    assert not _slice_maps(state, {"t_off": t_pos, "t_sizes": ts}, pt)
    t_off = {r: {n: (t_pos[r][n], ts[r][n]) for n in ts[r]} for r in owner}
    plan = pair(t_off, pt, p_off, arena, chunk_bytes=512)
    for r in owner:
        assert sum(p.t_side and p.rank == r for p in plan.permutes) == 1
    simulate_switch(plan, arenas, "p")
    for p, d in guests.items():
        for n, t in d.items():
            assert torch.equal(arenas[p][p_off[p][n] : p_off[p][n] + ps[p][n]], b(t))
    simulate_switch(plan, arenas, "t")
    for r, d in owner.items():
        for n, t in d.items():
            assert torch.equal(arenas[r][t_pos[r][n] : t_pos[r][n] + ts[r][n]], b(t))
