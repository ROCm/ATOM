# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU checks of TP re-sharding through a content-found block permutation, with
a tile shuffle standing in for post-load processing on both sides."""

import pytest

torch = pytest.importorskip("torch")

from atom.parallel_switch.reshard import find_block_map, to_concat, to_full

TP = 4


def _shuffle(w, rows=16, cols=16):
    """A preshuffle-like tiling of a [N, K] int8 weight: (N/16, K/16) tiles of
    16x16 bytes, stored tile by tile."""
    n, k = w.shape
    t = w.view(n // rows, rows, k // cols, cols).permute(0, 2, 1, 3)
    return t.contiguous().view(n, k)


def _w(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(-128, 128, shape, dtype=torch.int8, generator=g)


@pytest.mark.parametrize("dim", [0, 1])
def test_shuffled_split_round_trip(dim):
    w = _w(128, 256)
    full = _shuffle(w)
    shards = [_shuffle(s.contiguous()) for s in w.chunk(TP, dim)]
    bmap = find_block_map(full, shards)
    assert bmap is not None
    region = torch.cat([s.view(-1).view(torch.uint8) for s in shards])
    tmp = torch.empty_like(region)
    to_full(region, bmap, tmp)
    assert torch.equal(region, full.view(-1).view(torch.uint8))
    to_concat(region, bmap, tmp)
    assert torch.equal(
        region, torch.cat([s.view(-1).view(torch.uint8) for s in shards])
    )


def test_merged_gate_up_with_expert_dim():
    # [E, 2I, K]: the shard of each expert holds gate_s and up_s
    e, i, k = 3, 64, 64
    gate, up = _w(e, i, k, seed=1), _w(e, i, k, seed=2)
    full = torch.cat([gate, up], 1)
    shards = [
        torch.cat([g, u], 1).contiguous()
        for g, u in zip(gate.chunk(TP, 1), up.chunk(TP, 1))
    ]
    bmap = find_block_map(full, shards)
    assert bmap is not None and not bmap.identity


def test_column_split_unshuffled_is_identity():
    w = _w(64, 128)
    bmap = find_block_map(w, list(w.chunk(TP, 0)))
    assert bmap is not None and bmap.identity and bmap.block == 64


def test_padding_blocks_pair_in_order():
    w = torch.zeros(64, 64, dtype=torch.int8)
    w[::7] = _w(10, 64)
    bmap = find_block_map(w, [s.contiguous() for s in w.chunk(TP, 1)])
    assert bmap is not None
    region = torch.cat(
        [s.contiguous().view(-1).view(torch.uint8) for s in w.chunk(TP, 1)]
    )
    to_full(region, bmap, torch.empty_like(region))
    assert torch.equal(region, w.view(-1).view(torch.uint8))


def test_value_changing_processing_is_refused():
    w = _w(64, 64)
    shards = [s.contiguous() for s in w.chunk(TP, 0)]
    shards[1] = shards[1] ^ 1  # e.g. a scale recomputed per shard
    assert find_block_map(w, shards) is None


def test_expert_map_compresses_and_is_shared():
    from atom.parallel_switch.reshard import MapCache

    e = 8
    cache = MapCache()
    maps = []
    for seed in range(3):  # three layers, same shapes and processing
        w = torch.stack([_w(64, 128, seed=seed * 100 + x) for x in range(e)])
        full = _shuffle(w.view(-1, 128)).view(w.shape)
        shards = [
            torch.stack([_shuffle(x.contiguous()) for x in s.unbind(0)])
            for s in w.chunk(TP, 2)
        ]
        bmap = cache.find(full, shards)
        assert bmap is not None
        maps.append(bmap)
        region = torch.cat([s.view(-1).view(torch.uint8) for s in shards])
        to_full(region, bmap, torch.empty_like(region))
        assert torch.equal(region, full.view(-1).view(torch.uint8))
    assert maps[0] is maps[1] is maps[2]
    assert maps[0].stored_entries() < maps[0].nblocks // 4


def test_shards_with_a_replicated_part_move_as_runs():
    from atom.parallel_switch.reshard import find_runs

    # qkv-like: q split over the ranks, k and v whole on every rank; tiles
    # shuffled within 16 rows on both sides
    q, k, v = _w(256, 64, seed=3), _w(32, 64, seed=4), _w(32, 64, seed=5)
    full = _shuffle(torch.cat([q, k, v]))
    shards = [_shuffle(torch.cat([qs, k, v]).contiguous()) for qs in q.chunk(TP, 0)]
    runs = find_runs(full, shards)
    assert runs is not None
    fb = full.view(-1).view(torch.uint8)
    sb = [s.view(-1).view(torch.uint8) for s in shards]
    # to the full tensor: every byte once
    out = torch.zeros_like(fb)
    seen = torch.zeros_like(fb, dtype=torch.int32)
    for s, so, fo, n in runs.to_full:
        out[fo : fo + n] = sb[s][so : so + n]
        seen[fo : fo + n] += 1
    assert torch.equal(out, fb) and bool((seen == 1).all())
    # back to the shards: every shard byte
    back = [torch.zeros_like(x) for x in sb]
    for fo, n, dsts in runs.to_shards:
        for s, so in dsts:
            back[s][so : so + n] = fb[fo : fo + n]
    assert all(torch.equal(a, b) for a, b in zip(back, sb))


def test_runs_for_repetitive_scales():
    """MX scales take a few values: most blocks have many equal twins, and a
    block placed by its hash alone can take another's place."""
    from atom.parallel_switch.reshard import find_runs

    g = torch.Generator().manual_seed(7)

    def rows(n):  # mostly one value, a few others
        r = torch.full((n, 96), 127, dtype=torch.uint8)
        hit = torch.rand((n, 96), generator=g) < 0.01
        return torch.where(
            hit, torch.randint(120, 127, (n, 96), generator=g, dtype=torch.uint8), r
        )

    q, k, v = rows(512), rows(64), rows(64)
    full = torch.cat([q, k, v])
    shards = [torch.cat([qs, k, v]).contiguous() for qs in q.chunk(TP, 0)]
    runs = find_runs(full, shards)
    assert runs is not None
    fb = full.view(-1)
    out = torch.zeros_like(fb)
    seen = torch.zeros_like(fb, dtype=torch.int32)
    for s, so, fo, n in runs.to_full:
        out[fo : fo + n] = shards[s].view(-1)[so : so + n]
        seen[fo : fo + n] += 1
    assert torch.equal(out, fb) and bool((seen == 1).all())
    back = [torch.zeros_like(x.view(-1)) for x in shards]
    for fo, n, dsts in runs.to_shards:
        for s, so in dsts:
            back[s][so : so + n] = fb[fo : fo + n]
    assert all(torch.equal(a, b.view(-1)) for a, b in zip(back, shards))


def test_block_rows_take_the_widest_element_the_block_and_address_allow():
    from atom.parallel_switch.reshard import _block_rows

    buf = torch.zeros(256, dtype=torch.uint8)
    assert _block_rows(buf, 64).dtype == torch.int64
    assert _block_rows(buf, 64).shape == (4, 8)
    assert _block_rows(buf[:240], 12).dtype == torch.int32
    assert _block_rows(buf[:240], 6).dtype == torch.uint8
    assert _block_rows(buf[1:65], 64).dtype == torch.uint8  # unaligned


def test_the_device_inner_map_is_kept_once():
    from atom.parallel_switch.reshard import BlockMap, _device_inner

    bmap = BlockMap(8, torch.tensor([1, 0]), torch.tensor([0, 2]), 32)
    a = _device_inner(bmap, torch.device("cpu"))
    assert a.dtype == torch.int64 and a.tolist() == [1, 0]
    assert "cpu" in bmap._device_inner


# -- widening a map to the runs it moves ---------------------------------------


def _expand(bmap):
    """The map's full-order byte of every concat-order byte."""
    blocks = bmap.index()
    return (blocks[:, None] * bmap.block + torch.arange(bmap.block)[None, :]).view(-1)


@pytest.mark.parametrize("dim", [0, 1])
def test_widening_keeps_the_permutation_and_its_round_trip(dim):
    from atom.parallel_switch.reshard import widen

    w = _w(256, 512, seed=3)
    full = w  # no tile shuffle: a row split moves whole runs of rows
    shards = [s.contiguous() for s in w.chunk(TP, dim)]
    bmap = find_block_map(full, shards)
    wide = widen(bmap)
    assert wide.block >= bmap.block and wide.nbytes == bmap.nbytes
    assert torch.equal(_expand(wide), _expand(bmap))
    region = torch.cat([s.view(-1).view(torch.uint8) for s in shards])
    tmp = torch.empty_like(region)
    to_full(region, wide, tmp)
    assert torch.equal(region, full.view(-1).view(torch.uint8))
    to_concat(region, wide, tmp)
    assert torch.equal(
        region, torch.cat([s.view(-1).view(torch.uint8) for s in shards])
    )


def test_a_column_split_widens_to_its_shard_rows():
    from atom.parallel_switch.reshard import BlockMap, widen

    # 4 shards of 8 rows x 32 B, interleaved by row in full order, mapped at
    # 16 B blocks: each run is one shard row (2 blocks), so 32 B blocks
    j = 2
    outer = torch.tensor([(r * TP + s) * j for s in range(TP) for r in range(8)])
    bmap = BlockMap(16, torch.arange(j), outer, 16 * j * outer.numel())
    wide = widen(bmap)
    assert wide.block == 32 and wide.inner.tolist() == [0]
    assert torch.equal(_expand(wide), _expand(bmap))


def test_an_irregular_map_stays_as_it_is():
    from atom.parallel_switch.reshard import BlockMap, widen

    inner = torch.tensor([0, 2, 1, 3, 5, 4])
    bmap = BlockMap(16, inner, torch.zeros(1, dtype=torch.int64), 16 * 6)
    assert widen(bmap) is bmap


def test_parts_located_in_a_whole_copy_make_one_permutation():
    """A TP layout's row-split shards of a tensor another layout holds whole,
    with zero padding blocks every part has: each part located in the whole
    copy, the parts made one permutation of it."""
    from atom.parallel_switch.reshard import BlockMap, locate, merge_located, to_concat

    g = torch.Generator().manual_seed(3)
    full = torch.randint(0, 256, (64, 256), dtype=torch.uint8, generator=g)
    full[:, 64:96] = 0  # padding in every part
    parts = [p.contiguous() for p in full.chunk(4, 1)]
    located = [locate(full, p) for p in parts]
    assert all(isinstance(m, BlockMap) for m in located)
    bmap = merge_located(full, located)
    assert bmap is not None
    region = full.clone().view(-1)
    to_concat(region, bmap, torch.empty_like(region))
    assert torch.equal(region, torch.cat([p.view(-1) for p in parts]))
    # a part that is not in it
    assert locate(full, torch.full((64, 64), 7, dtype=torch.uint8)) is None


def _all_to_all(ep, tp, located):
    """Run `reshard_moves`' plan on the bytes: EP parts -> TP parts."""
    from atom.parallel_switch.reshard import reshard_moves

    moves, p_maps, t_maps = reshard_moves(located, [p.numel() for p in ep])
    sent = [p.clone() for p in ep]
    for r, m in enumerate(t_maps):
        to_concat(sent[r], m, torch.empty_like(sent[r]))
    for p, part in enumerate(tp):
        got = torch.empty_like(part)
        for r, t_at, p_at, n in moves[p]:
            got[p_at : p_at + n] = sent[r][t_at : t_at + n]
        to_full(got, p_maps[p], torch.empty_like(got))
        assert torch.equal(got, part)
    return moves, p_maps, t_maps


def test_an_all_to_all_reshard_with_equal_blocks_in_every_part():
    """Experts whole a rank (EP) vs every expert's slice a rank (TP), zero
    padding in every expert: the TP parts located among the EP parts, equal
    blocks keeping each part's runs, then the permuted EP parts moved a
    piece a pair of ranks and each TP part permuted back."""
    from atom.parallel_switch.reshard import locate_part, reshard_moves, tiles

    g = torch.Generator().manual_seed(4)
    full = torch.randint(0, 256, (8, 64, 128), dtype=torch.uint8, generator=g)
    full[:, :, 96:] = 0  # padding every expert has, in every TP slice
    ep = [p.contiguous().view(-1) for p in full.chunk(4, 0)]
    tp = [p.contiguous().view(-1) for p in full.chunk(4, 2)]
    whole = torch.cat(ep)
    located = [locate_part(whole, p) for p in tp]
    assert tiles(located, whole.numel())
    moves, _, _ = _all_to_all(ep, tp, located)
    assert all(len(m) == 4 for m in moves)  # one piece from each EP rank
    with pytest.raises(ValueError):
        reshard_moves(located[:3], [p.numel() for p in ep])


def test_parts_taking_the_same_equal_blocks_are_dealt():
    """Parts all of one value (a scale repeated over whole rows): every part
    finds its blocks at the first equal ones; `deal_parts` gives each its
    own, and the all-to-all is exact."""
    from atom.parallel_switch.reshard import deal_parts, locate_part, tiles

    g = torch.Generator().manual_seed(5)
    full = torch.full((8, 32, 128), 119, dtype=torch.uint8)
    full[:, :4] = torch.randint(0, 256, (8, 4, 128), dtype=torch.uint8, generator=g)
    ep = [p.contiguous().view(-1) for p in full.chunk(4, 0)]
    tp = [p.contiguous().view(-1) for p in full.chunk(4, 2)]
    whole = torch.cat(ep)
    located = [locate_part(whole, p) for p in tp]
    assert all(m is not None for m in located)
    assert not tiles(located, whole.numel())
    dealt = deal_parts(whole, located)
    assert dealt is not None and tiles(dealt, whole.numel())
    _all_to_all(ep, tp, dealt)
    # a part that is not the whole's: refused
    bad = [m for m in located]
    bad[1] = locate_part(whole, torch.full_like(tp[1], 119))
    assert deal_parts(whole, bad) is None


def _fp4(shape, g):
    """Nibbles drawn like MXFP4 codes (small magnitudes more often)."""
    p = torch.tensor([8, 7, 6, 4, 2, 1, 0.5, 0.25] * 2)
    n = 1
    for s in shape:
        n *= s
    c = torch.multinomial(p, n * 2, True, generator=g).view(-1, 2).to(torch.uint8)
    return (c[:, 0] | (c[:, 1] << 4)).view(shape)


def _scales(shape, g):
    """E8M0 scales: an exponent a row (its norm), a few others."""
    e, n, _ = shape
    base = torch.randint(117, 121, (e, n, 1), generator=g, dtype=torch.uint8)
    return (base + (torch.rand(shape, generator=g) < 0.02).to(torch.uint8)).contiguous()


def _shuffle_w(w):
    """aiter ``shuffle_weight`` (16, 16) of an [E, N, K/2] fp4 weight."""
    e, n, k = w.shape
    t = w.view(e, n // 16, 16, k // 32, 2, 16).permute(0, 1, 3, 4, 2, 5)
    return t.contiguous().view(-1)


def _shuffle_s(s):
    """aiter ``e8m0_shuffle`` of an [E, N, K/32] scale."""
    e, n, k = s.shape
    t = s.view(e, n // 32, 2, 16, k // 8, 2, 4).permute(0, 1, 4, 6, 3, 5, 2)
    return t.contiguous().view(-1)


def _flash_like_layer(experts, hidden, inter, seed):
    """One MoE layer's MXFP4 experts, preshuffled, as EP4 parts (experts
    whole) and TP4 parts (gate/up rows, down columns): {name: (ep, tp)}."""
    g = torch.Generator().manual_seed(seed)
    w13 = _fp4((experts, 2 * inter, hidden // 2), g)
    s13 = _scales((experts, 2 * inter, hidden // 32), g)
    w2 = _fp4((experts, hidden, inter // 2), g)
    s2 = _scales((experts, hidden, inter // 32), g)
    out = {}
    for name, t, sh, merged in (
        ("w13", w13, _shuffle_w, True),
        ("w13_scale", s13, _shuffle_s, True),
        ("w2", w2, _shuffle_w, False),
        ("w2_scale", s2, _shuffle_s, False),
    ):
        ep = [sh(x.contiguous()) for x in t.chunk(TP, 0)]
        if merged:
            gate, up = t.chunk(2, 1)
            tp = [
                sh(torch.cat([a, b], 1).contiguous())
                for a, b in zip(gate.chunk(TP, 1), up.chunk(TP, 1))
            ]
        else:
            tp = [sh(x.contiguous()) for x in t.chunk(TP, 2)]
        out[name] = (ep, tp)
    return out


def test_flash_like_expert_plan_is_small(capsys):
    """Preshuffled MXFP4 experts (a Flash layer scaled down: 16 experts,
    hidden 1536, intermediate 1024), DEP4 vs TP4, two layers: the guest's
    maps are runs, shared by the layers (one object), and what a guest rank
    writes for the owner (``made``) and what the owner plans stay a few KiB
    an expert tensor whatever the bytes; every part's all-to-all exact."""
    import io
    import time

    from atom.parallel_switch.reshard import (
        deal_parts,
        locate_part,
        placed,
        tiles,
    )

    def size(obj):
        buf = io.BytesIO()
        torch.save(obj, buf)
        return buf.tell()

    t0 = time.perf_counter()
    seen: dict = {}
    per_rank = [[] for _ in range(TP)]
    nbytes = 0
    for layer in range(2):
        for name, (ep, tp) in _flash_like_layer(16, 1536, 1024, layer).items():
            whole = torch.cat(ep)
            nbytes += whole.numel()
            located = []
            for p, part in enumerate(tp):
                key = (name, p)
                m = seen.get(key)
                if m is None or not placed(whole, part, m):
                    m = seen[key] = locate_part(whole, part)
                assert m is not None
                located.append(m)
            if not tiles(located, whole.numel()):
                located = deal_parts(whole, located)
                assert located is not None
            for p, m in enumerate(located):
                per_rank[p].append(m)
            _all_to_all(ep, tp, located)
    took = time.perf_counter() - t0
    made = max(size(m) for m in per_rank)
    with capsys.disabled():
        print(
            f"\nparallel switch reshard maps (Flash-like, scaled): "
            f"{nbytes / 2**20:.0f} MiB of experts, a guest rank's maps "
            f"{made / 2**10:.1f} KiB, {took:.1f} s"
        )
    # the old per-block maps and equal-block classes: tens of MiB here
    assert made < 256 << 10


# -- owner planning: one plan, the same in every process ------------------------


def _plan_dir(d):
    """A rendezvous directory as a DEP4 owner and a pure TP4 guest leave it
    for owner planning (``layout.pt``, ``made{i}.pt``): two Flash-like
    layers of experts, each rank's EP part in place of its TP part."""
    from atom.parallel_switch.pairing import PTensor
    from atom.parallel_switch.reshard import deal_parts, locate_part, placed, tiles

    dealt = {}
    t_off = {r: {} for r in range(TP)}
    t_sizes = {r: {} for r in range(TP)}
    made = {r: [] for r in range(TP)}
    at = [0] * TP
    seen = {}
    for layer in range(2):
        for name, (ep, tp) in _flash_like_layer(4, 512, 1024, layer).items():
            name = f"l{layer}.{name}"
            whole = torch.cat(ep)
            for r in range(TP):
                t_off[r][name], t_sizes[r][name] = at[r], ep[r].numel()
                at[r] += ep[r].numel()
            located = []
            for p, part in enumerate(tp):
                key = (name.split(".", 1)[1], p)
                m = seen.get(key)
                if m is None or not placed(whole, part, m):
                    m = seen[key] = locate_part(whole, part)
                located.append(m)
            if not tiles(located, whole.numel()):  # as the guest ranks do
                located = deal_parts(whole, located, dealt.setdefault(key[0], []))
            for p, (part, m) in enumerate(zip(tp, located)):
                srcs = [(s, t_off[s][name], ep[s].numel()) for s in range(TP)]
                made[p].append(
                    PTensor(p, name, part.numel(), "reshard", srcs, located=m)
                )
    layout = {
        "t_off": t_off,
        "t_sizes": t_sizes,
        "p_off": t_off,
        "arena_bytes": max(at),
        "specs": [],
        "own": [],
    }
    torch.save(layout, f"{d}/layout.pt")
    for r in range(TP):
        torch.save(
            {"made": made[r], "unswitchable": [], "own": [], "fp": {}},
            f"{d}/made{r}.pt",
        )


_PLAN_DIGEST = """
import sys, torch
from atom.parallel_switch import runtime as rt
st = rt.SwitchState("owner", 0, 4, sys.argv[1], torch.empty(0, dtype=torch.uint8))
# planning runs where the runner set a GPU as the default device: tensors
# made without a device must not land there (meta stands in for it)
with torch.device("meta"):
    got = rt._make_plan(st)
assert not got["unswitchable"], got["unswitchable"]
print(rt.plan_digest(got["plan"]), len(got["plan"].to_p.rounds))
"""


def test_owner_plan_is_the_same_in_every_process(tmp_path):
    """The owner's plan, built in separate processes with different string
    hash seeds and a non-CPU default device, comes out the same."""
    import os
    import subprocess
    import sys

    _plan_dir(tmp_path)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = []
    for seed in ("0", "1", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
        res = subprocess.run(
            [sys.executable, "-c", _PLAN_DIGEST, str(tmp_path)],
            check=False,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert res.returncode == 0, res.stderr[-2000:]
        out.append(res.stdout.split()[-2:])
    assert out[0] == out[1] == out[2]
    assert int(out[0][1]) > 0


def test_a_refused_plan_is_not_planned_again(tmp_path, monkeypatch):
    """Planning that failed at startup is kept: a switch raises it again on
    every rank, rank 0 does not re-plan (the others would read the earlier
    file and stay out of the switch)."""
    from atom.parallel_switch import runtime as rt

    calls = []

    def boom(state):
        calls.append(state.rank)
        raise RuntimeError("cuda vs cpu")

    monkeypatch.setattr(rt, "_make_plan", boom)
    states = [
        rt.SwitchState("owner", r, 2, str(tmp_path), torch.empty(0)) for r in (0, 1)
    ]
    for _ in range(2):
        for st in states:
            with pytest.raises(RuntimeError, match="planning failed"):
                rt.owner_plan(st)
    assert calls == [0]


def test_a_switch_waits_for_every_rank_and_the_same_plan(tmp_path):
    """Before the arena is touched, the owner ranks agree on the switch and
    the plan's digest through the directory: a missing rank or another
    digest is a clean error on every rank, not a collective left hanging."""
    import threading

    from atom.parallel_switch import runtime as rt

    def agree(states, to, timeout_s):
        """Each state's outcome of `_agree_on_plan`, run together."""
        out = {}

        def one(st):
            try:
                rt._agree_on_plan(st, to, timeout_s)
                out[st.rank] = "go"
            except RuntimeError as e:
                out[st.rank] = str(e)

        ts = [threading.Thread(target=one, args=(st,)) for st in states]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        return out

    def state(r, digest="x"):
        st = rt.SwitchState("owner", r, 2, str(tmp_path), torch.empty(0))
        st.plan_digest = digest
        return st

    a, b = state(0), state(1)
    assert agree([a, b], "guest", 10.0) == {0: "go", 1: "go"}
    # rank 1 turns the next move down before the switch: rank 0 gives up
    got = agree([a], "owner", 0.5)
    assert "not every owner rank" in got[0]
    # rank 1 then comes late to that move: it does not go alone past rank
    # 0's (stale) files, it waits for a partner that does not come
    got = agree([b], "owner", 0.5)
    assert got[1] != "go"
    # the retry: both meet at the same attempt and go together
    assert agree([a, b], "owner", 10.0) == {0: "go", 1: "go"}
    # rank 0 missing: rank 1 decides "abort"; rank 0 arriving after that
    # meets nobody and goes nowhere either
    assert agree([b], "guest", 0.5)[1] != "go"
    assert agree([a], "guest", 0.5)[0] != "go"
    assert agree([a, b], "guest", 10.0) == {0: "go", 1: "go"}
    # another plan on one rank: refused on both
    got = agree([a, state(1, "y")], "owner", 10.0)
    assert all("differ" in v for v in got.values())
