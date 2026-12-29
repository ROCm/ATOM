# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""One TP1 prefill (no PP) into a TP2 or TP4 decode over the fabric, and
ATOM_MORIIO_PLAN_ARRAYS, which plans such a push as array operations.

- The plan: `unit_batch_arrays` gives `unit_batch`'s segments, in its order, on
  the model's real region tables, and refuses what `unit_batch` refuses.
- Placement through `MoRIIOConnector._write_pages` with the switch off and on:
  every kind of cache (K, V, their scales, the index and its scales, the draft's
  pages), random bytes, each decode rank's own KV heads, every byte written once.
  Also from the two TP1 ranks of a DP prefill into one TP4 group.
- Completion on the real aggregator: a receive counts once every decode rank
  reported, whatever the order, and one failed rank fails it.

CPU only, on the aiter stand-ins, like `test_moriio_pp_fabric.py`.
"""

from __future__ import annotations

import itertools
import re
import types
from unittest import mock

import numpy as np
import pytest
import test_moriio_pp_fabric
import torch
from test_moriio_fabric import (
    M31_DRAFT_LAYERS,
    M31_INDEX_DIM,
    M31_KV_HEADS,
    M31_LAYERS,
    apply_batch,
    as_bytes,
    fabric_connector,
    handshake,
    post_whole,
)
from test_moriio_pp_fabric import (
    DST,
    SRC,
    engine,
    fill,
    rank_pools,
    register,
    stage_connector,
    target_views,
)

LAYERS = range(M31_LAYERS)
SWITCH = "ATOM_MORIIO_PLAN_ARRAYS"
stack = test_moriio_pp_fabric.stack  # its fixture


@pytest.fixture(autouse=True)
def _device():
    with mock.patch("torch.cuda.current_device", lambda: 0):
        yield


@pytest.fixture(scope="module")
def sides(stack):
    """Two TP1 prefills and the ranks of a TP2 and of a TP4 decode, random KV."""
    with mock.patch("torch.cuda.current_device", lambda: 0):
        prefills = [
            rank_pools(stack, LAYERS, 1, True, 7, "kv_producer") for _ in range(2)
        ]
        decodes = {
            tp: [
                rank_pools(stack, LAYERS, tp, True, 12, "kv_consumer")
                for _ in range(tp)
            ]
            for tp in (2, 4)
        }
    for seed, side in enumerate([*prefills, *decodes[2], *decodes[4]]):
        fill(side.pool, seed)
    return types.SimpleNamespace(prefills=prefills, decodes=decodes)


def connect(stack, conn, side, tp, rank):
    """What `conn` knows of decode rank `rank` after the handshake."""
    consumer = fabric_connector(stack, producer=False)
    consumer.tp_size, consumer.tp_rank = tp, rank
    handshake(stack, conn, register(stack, consumer, side))
    peers = conn.remote_moriio_metadata
    peers[engine(rank)] = peers.pop("decode")


def ask(tp, rank):
    return {"transfer_id": 9, "decode_tp_size": tp, "decode_tp_rank": rank}


# ---------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------


def tables(stack, side, tp, rank, blocks, draft=True):
    """The push tables of `side` into rank `rank` of a TP `tp` decode, both
    pools holding ``blocks`` blocks."""
    local, remote, cuts = [], [], []
    l_end = r_end = 0
    for page in side.tt.pages:
        if not draft and page.region.semantic_role.startswith("draft"):
            continue
        unit, runs = page.region.unit_bytes, page.head_major_runs
        r_unit = unit if runs is None else unit // tp
        cut = stack.conn.consumer_head_slices(
            unit,
            r_unit,
            runs,
            None if runs is None else (M31_KV_HEADS // tp, runs[1]),
            rank,
            tp,
            "region",
        )
        local.append((l_end, unit))
        remote.append((r_end, r_unit))
        cuts.append(cut)
        l_end += blocks * unit
        r_end += blocks * r_unit
    return local, remote, list(range(len(local))), cuts


def block_ids(count, runs, pool, rng):
    """``count`` source and destination blocks in ``runs`` runs of neighbours."""
    room = pool // runs
    lengths = np.ones(runs, int) + rng.multinomial(count - runs, np.ones(runs) / runs)
    assert lengths.max() < room

    def side():
        starts = rng.permutation(runs) * room
        return [int(s) + i for s, n in zip(starts, lengths) for i in range(n)]

    return side(), side()


@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("draft", [False, True])
@pytest.mark.parametrize(
    "count,runs", [(0, 0), (1, 1), (24, 16), (24, 1), (338, 211), (5120, 3174)]
)
def test_same_segments_as_unit_batch(stack, sides, tp, draft, count, runs):
    fabric, pool = stack.fabric, 60000
    ids = ([], [])
    if count:
        ids = block_ids(count, runs, pool, np.random.default_rng(count))
    table = tables(stack, sides.prefills[0], tp, tp - 1, pool, draft)
    ours = fabric.unit_batch_arrays(*table, *ids, pool, pool)
    with mock.patch.object(fabric, "unit_batch", side_effect=AssertionError):
        fabric.unit_batch_arrays(*table, *ids, pool, pool)  # not the fallback
    theirs = fabric.unit_batch(*table, *ids, pool, pool)
    for a, b in zip(ours, theirs, strict=True):
        assert a.dtype == b.dtype and np.array_equal(a, b)
    assert (len(ours[0]) > 0) == (count > 0)


def test_same_segments_with_the_regions_in_another_order(stack, sides):
    # The consumer lays its regions out its own way: the segments still come in
    # destination order, whole and cut regions in turn.
    fabric, pool = stack.fabric, 300
    local, remote, targets, cuts = tables(stack, sides.prefills[0], 4, 2, pool)
    order = np.random.default_rng(0).permutation(len(local)).tolist()
    shuffled, end = [None] * len(local), 0
    for i in order:
        shuffled[i] = (end, remote[i][1])
        end += pool * remote[i][1]
    ids = block_ids(40, 9, pool, np.random.default_rng(1))
    # and pairs them by target, not by position
    paired = [shuffled[i] for i in order]
    targets = [order.index(i) for i in range(len(local))]
    args = (local, paired, targets, cuts, *ids, pool, pool)
    ours, theirs = fabric.unit_batch_arrays(*args), fabric.unit_batch(*args)
    assert all(map(np.array_equal, ours, theirs))
    assert (np.diff(ours[1]) > 0).all()


def test_same_segments_where_a_cut_merges_with_the_next_block(stack):
    # The last row of a block ends where the first row of the next one starts.
    rows = np.array([[0, 0, 2], [5, 2, 3]], np.int64)
    args = ([(16, 8)], [(0, 5)], [0], [rows], [1, 2, 3, 6], [4, 5, 6, 7], 8, 8)
    ours, theirs = stack.fabric.unit_batch_arrays(*args), stack.fabric.unit_batch(*args)
    assert all(map(np.array_equal, ours, theirs))
    assert ours[2].tolist() == [2, 5, 5, 3, 2, 3]


@pytest.mark.parametrize("seed", range(40))
def test_same_answer_on_random_tables(stack, seed):
    """Small tables of made-up cuts, good and bad: the same segments
    (merging rows included), or the same refusal."""
    fabric, rng = stack.fabric, np.random.default_rng(seed)
    pool = 12
    n = int(rng.integers(1, 6))
    local, remote, cuts, l_end, r_end = [], [], [], 0, 0
    for _ in range(n):
        pieces = [int(x) for x in rng.integers(1, 5, rng.integers(1, 4))]
        gaps = [int(x) for x in rng.integers(0, 3, len(pieces) + 1)]
        at, src = gaps[0], []
        for piece, gap in zip(pieces, gaps[1:]):
            src.append(at)
            at += piece + gap
        to = np.cumsum(pieces) - pieces
        rows = np.stack([src, to, pieces], axis=1).astype(np.int64)
        local.append((l_end, at))
        remote.append((r_end, sum(pieces)))
        cuts.append(rows)
        l_end += pool * at
        r_end += pool * sum(pieces)
    targets = rng.permutation(n).tolist()
    remote = [remote[targets.index(c)] for c in range(n)]
    count = int(rng.integers(1, pool))
    src = rng.integers(0, pool, count) if seed % 2 else np.arange(count)
    dst = rng.permutation(pool)[:count] if seed % 3 else np.arange(count)
    if seed % 5 == 4:  # break where one row lands, or its length
        cuts[0] = cuts[0].copy()
        cuts[0][-1, rng.integers(1, 3)] += int(rng.choice([-9, 1, 9]))
    args = (local, remote, targets, cuts, src.tolist(), dst.tolist(), pool, pool)

    def answer(plan):
        try:
            return [column.tolist() for column in plan(*args)]
        except ValueError as e:
            return str(e)

    assert answer(fabric.unit_batch_arrays) == answer(fabric.unit_batch)
    if seed % 5 == 4:
        assert "do not fill remote region" in answer(fabric.unit_batch_arrays)


@pytest.mark.parametrize(
    "change,match",
    [
        (dict(src=[1, 2]), "2 source blocks for 3 destinations"),
        (dict(src=[1, 2, 40]), "source blocks .40. are outside"),
        (dict(dst=[1, 2, -1]), "destination blocks .-1. are outside"),
        (dict(dst=[1, 2, 1]), "appear more than once"),
        (dict(targets=[0, 0]), "land in one remote region"),
        (dict(targets=[0, 2]), "lands in remote region 2 of 2"),
        (dict(targets=[0]), "2 local PAGE regions, 1 targets"),
        (dict(cuts=[[[0, 0, 8]], [[4, 0, 8]]]), "do not fill"),  # too long
        # Fills the destination, from the next block's first bytes.
        (dict(cuts=[[[0, 0, 8]], [[6, 0, 4]]]), "do not fill"),
        (dict(cuts=[[[0, 0, 8]], [[4, 0, 2]]]), "do not fill"),  # short
        (dict(cuts=[[[0, 0, 8]], [[4, 4, 4]]]), "do not fill"),  # not from 0
        (dict(cuts=[[[0, 0, 8]], [[-1, 0, 4]]]), "do not fill"),
    ],
)
def test_the_same_refusals(stack, change, match):
    case = dict(
        local=[(0, 8), (320, 8)],
        remote=[(0, 8), (320, 4)],
        targets=[0, 1],
        cuts=[[[0, 0, 8]], [[4, 0, 4]]],
        src=[1, 2, 3],
        dst=[5, 6, 9],
    )
    for good in (True, False):
        case |= {} if good else change
        args = [*case.values(), 40, 40]
        args[3] = [np.array(c, np.int64) for c in case["cuts"]]
        if good:
            assert len(stack.fabric.unit_batch_arrays(*args)[0]) == 5
            continue
        for plan in (stack.fabric.unit_batch, stack.fabric.unit_batch_arrays):
            with pytest.raises(ValueError, match=match):
                plan(*args)


# ---------------------------------------------------------------------------
# Placement
# ---------------------------------------------------------------------------


def assert_holds_its_heads(stack, p, d, tp, rank, written):
    """Decode rank ``rank`` holds in DST its KV heads of what ``p`` has in SRC,
    through the views the model reads, and nothing else was written."""
    heads = M31_KV_HEADS // tp
    mine = slice(rank * heads, (rank + 1) * heads)
    payload, scale = stack.index_fp4.fp4_index_row_bytes(M31_INDEX_DIM)
    [p_kv] = p.runner.attn_metadata_builder.kv_pools.values()
    [d_kv] = d.runner.attn_metadata_builder.kv_pools.values()
    for layer in LAYERS:
        p_heads, p_index = target_views(p_kv, layer, payload, scale)
        d_heads, d_index = target_views(d_kv, layer, payload, scale)
        assert len(p_heads) == 4 and len(p_index) == 2  # K V + scales, index + scales
        for a, b in zip(p_heads, d_heads, strict=True):
            assert torch.equal(as_bytes(b[DST]), as_bytes(a[SRC][:, mine])), layer
        for a, b in zip(p_index, d_index, strict=True):
            assert torch.equal(as_bytes(b[DST]), as_bytes(a[SRC])), layer
    page16 = stack.sparse_attn.to_page16_shuffle
    src16, dst16 = ([b * 8 + j for b in ids for j in range(8)] for ids in (SRC, DST))
    p_draft, d_draft = (s.runner.draft_kv_builder.kv_pool for s in (p, d))
    for layer in range(M31_DRAFT_LAYERS):
        for a, b in zip(
            page16(*p_draft.kv_views(layer), *p_draft.scale_views(layer)),
            page16(*d_draft.kv_views(layer), *d_draft.scale_views(layer)),
            strict=True,
        ):
            assert torch.equal(as_bytes(b[dst16]), as_bytes(a[src16][:, mine])), layer
    expected = torch.zeros_like(written)
    base = d.pool.data_ptr()
    for region, block in itertools.product(d.tt.block_regions, DST):
        at = region.base_addr - base + block * region.unit_bytes
        expected[at : at + region.unit_bytes] = 1
    assert torch.equal(written, expected)


@pytest.mark.parametrize("switch", ["0", "1"])
@pytest.mark.parametrize("prefill,tp", [(0, 2), (0, 4), (1, 4)])
def test_each_decode_rank_gets_its_heads(
    stack, sides, monkeypatch, switch, prefill, tp
):
    """One TP1 prefill, and each of the two of a DP prefill, into a whole
    decode group: ``prefill`` 1 lands over what 0 left."""
    monkeypatch.setenv(SWITCH, switch)
    planner = "unit_batch_arrays" if switch == "1" else "unit_batch"
    p = sides.prefills[prefill]
    conn = stage_connector(stack, 0, p, (M31_LAYERS,))
    for rank, d in enumerate(sides.decodes[tp]):
        before = d.pool.clone()
        connect(stack, conn, d, tp, rank)
        conn.posted = []
        with mock.patch.object(
            stack.conn, planner, wraps=getattr(stack.fabric, planner)
        ) as plan:
            post_whole(conn, ask(tp, rank), engine(rank), SRC, DST)
        assert plan.call_count == 1
        written = apply_batch(conn.posted, p.pool, d.pool)
        assert_holds_its_heads(stack, p, d, tp, rank, written)
        assert torch.equal(d.pool[written == 0], before[written == 0])


def test_verify_makes_both_plans_and_refuses_another_one(stack, sides, monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    p, d = sides.prefills[0], sides.decodes[4][3]
    conn = stage_connector(stack, 0, p, (M31_LAYERS,))
    conn._verify_kv, conn._page_views = True, [x.view for x in p.tt.pages]
    connect(stack, conn, d, 4, 3)
    request = ask(4, 3)
    conn._write_pages(request, engine(3), SRC, DST)
    assert "page_digest" in request

    def off_by_one(*args):
        l_offs, r_offs, sizes = stack.fabric.unit_batch_arrays(*args)
        l_offs[5] += 1
        return l_offs, r_offs, sizes

    with (
        mock.patch.object(stack.conn, "unit_batch_arrays", off_by_one),
        pytest.raises(ValueError, match="plans other segments"),
    ):
        conn._write_pages(ask(4, 3), engine(3), SRC, DST)
    assert conn.posted == []


@pytest.mark.parametrize("switch", ["0", "1"])
def test_a_refused_push_posts_nothing(stack, sides, monkeypatch, switch):
    monkeypatch.setenv(SWITCH, switch)
    conn = stage_connector(stack, 0, sides.prefills[0], (M31_LAYERS,))
    connect(stack, conn, sides.decodes[4][1], 4, 1)
    refused = [
        (ask(4, 1), SRC, [3, 4, 9, 12], "destination blocks .12. are outside"),
        (ask(4, 1), [5, 6, 2, 7], DST, "source blocks .7. are outside"),
        (ask(4, 1), SRC, [3, 4, 9, 4], "appear more than once"),
        # The peer registered TP4 pools and asks as a TP2 rank.
        (ask(2, 1), SRC, DST, "do not cut into"),
    ]
    for request, src, dst, match in refused:
        with pytest.raises(ValueError, match=match):
            conn._write_pages(request, engine(1), src, dst)
        assert conn.posted == []


# ---------------------------------------------------------------------------
# ATOM_MORIIO_TRANSFER_STATS
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tp", [1, 4])
def test_the_stats_line_of_a_cut_push(stack, sides, caplog, tp):
    """A cut push adds its four fields at the end; a whole one adds nothing."""
    p = sides.prefills[0]
    conn = stage_connector(stack, 0, p, (M31_LAYERS,))
    connect(stack, conn, sides.prefills[1] if tp == 1 else sides.decodes[4][2], tp, 2)
    request = ask(tp, 2)
    clock = types.SimpleNamespace(
        monotonic=itertools.count(100.0, 0.25).__next__, time=lambda: 1.7e9
    )
    with (
        mock.patch.object(stack.conn, "time", clock),
        caplog.at_level("INFO", logger="atom"),
    ):
        conn._write_pages(request, engine(2), SRC, [3, 4, 6, 1])
        conn._log_transfer_stats(9, True, request)
    [line] = [m for m in caplog.messages if "transfer stats" in m]
    head = r"MoRIIO transfer stats: transfer=9 .* segments=\d+ tp=0"
    tail = " to_rank=2 to_tp=4 plan_ms=250.000 posted_at=1700000000.000"
    assert re.fullmatch(head + (re.escape(tail) if tp == 4 else ""), line), line


# ---------------------------------------------------------------------------
# Completion over the decode group
# ---------------------------------------------------------------------------


@pytest.fixture
def group(stack):
    from atom.kv_transfer.disaggregation.aggregator import KVOutputAggregator
    from atom.kv_transfer.disaggregation.types import KVConnectorOutput

    aggregator = KVOutputAggregator(world_size=4)

    def poll(done=(), failed=()):
        """One poll of the four ranks: the ranks that report ``d1`` landed or
        failed now."""
        out = aggregator.aggregate(
            [
                KVConnectorOutput(
                    finished_recving={"d1"} if r in done else set(),
                    failed_recving={"d1"} if r in failed else set(),
                )
                for r in range(4)
            ]
        )
        return set(out.finished_recving or ()), set(out.failed_recving or ())

    return poll


def test_a_receive_waits_for_the_last_rank(group):
    assert group(done=[2]) == (set(), set())
    assert group(done=[0, 3]) == (set(), set())
    for _ in range(5):  # rank 1 is late, or missing: nothing is told
        assert group() == (set(), set())
    assert group(done=[1]) == ({"d1"}, set())
    assert group() == (set(), set())


def test_one_failed_rank_fails_the_receive_after_the_others_ended(group):
    assert group(failed=[1]) == (set(), set())
    assert group(done=[0, 2]) == (set(), set())
    assert group(done=[3]) == (set(), {"d1"})
