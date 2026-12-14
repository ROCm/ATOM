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


def test_an_all_to_all_reshard_with_equal_blocks_in_every_part():
    """Experts whole a rank (EP) vs every expert's slice a rank (TP), zero
    padding in every expert: the TP parts located among the EP parts, equal
    blocks dealt once each, then the permuted EP parts moved a piece a pair
    of ranks and each TP part permuted back."""
    from atom.parallel_switch.reshard import locate, reshard_moves

    g = torch.Generator().manual_seed(4)
    full = torch.randint(0, 256, (8, 64, 128), dtype=torch.uint8, generator=g)
    full[:, :, 96:] = 0  # padding every expert has, in every TP slice
    ep = [p.contiguous().view(-1) for p in full.chunk(4, 0)]
    tp = [p.contiguous().view(-1) for p in full.chunk(4, 2)]
    whole = torch.cat(ep)
    classes = {}
    located = [locate(whole, p, classes=classes) for p in tp]
    assert classes
    moves, p_maps, t_maps = reshard_moves(located, [p.numel() for p in ep], classes)
    sent = [p.clone() for p in ep]
    for r, m in enumerate(t_maps):
        to_concat(sent[r], m, torch.empty_like(sent[r]))
    for p, part in enumerate(tp):
        got = torch.empty_like(part)
        assert len(moves[p]) == 4  # one piece from each EP rank
        for r, t_at, p_at, n in moves[p]:
            got[p_at : p_at + n] = sent[r][t_at : t_at + n]
        to_full(got, p_maps[p], torch.empty_like(got))
        assert torch.equal(got, part)
    with pytest.raises(ValueError):
        reshard_moves(located[:3], [p.numel() for p in ep], classes)
