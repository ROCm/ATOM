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
