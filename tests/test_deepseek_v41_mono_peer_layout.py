# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DeepSeek-V4.1 mono peer buffer (``kernels.peer_layout``), laid out once a
deployment (``PeerKey``): what a step zeroes covers every tagged region it
lands pairs in and never reaches the plain words, a region no rank of the
deployment writes takes no bytes, and each region's scope is its writers'."""

import sys
from itertools import pairwise
from types import SimpleNamespace

import pytest
from aiter_stub import _drop, atom_without_aiter

# (tp, ep, moe_tp): TP2 / TP4 / TP8, TP8 with expert parallel, DEP4 / DEP8
# expert parallel and with the MoE TP over the DP ranks
DEPLOYMENTS = [
    (2, 1, 1), (4, 1, 1), (8, 1, 1), (8, 8, 1),
    (1, 4, 1), (1, 8, 1), (1, 1, 4), (1, 1, 8),
]  # fmt: skip
ROWS = [1, 6, 24, 48]


@pytest.fixture(scope="module")
def pl():
    before = set(sys.modules)
    with atom_without_aiter() as load:
        yield load("atom.models.deepseek_v41.mono.kernels.peer_layout")
    for name in set(sys.modules) - before:
        if name.startswith("atom.models.deepseek_v41.mono"):
            _drop(name)


def _keys(pl):
    for tp, ep, moe_tp in DEPLOYMENTS:
        for rows in ROWS:
            yield pl.PeerKey.of(rows, tp, ep, moe_tp)


def _groups(pl):
    return SimpleNamespace(
        tagged=[g for g in pl.PeerGroup if g is not pl.PeerGroup.PLAIN],
        regions=lambda pk: [(g, name) for g, name, _, _ in pl._regions(pk)],
    )


def test_a_step_zeroes_every_tagged_region_it_lands(pl):
    G = _groups(pl)
    for pk in _keys(pl):
        layout = pl.peer_layout(pk)
        for last in G.tagged:
            groups = {g for g in G.tagged if g.value <= last.value}
            extent = pl.peer_extent(pk, groups)
            for group, name in G.regions(pk):
                if group in groups:
                    assert sum(layout[name]) <= extent, (pk, name)


def test_plain_words_lie_past_every_zeroed_range(pl):
    G = _groups(pl)
    for pk in _keys(pl):
        layout = pl.peer_layout(pk)
        widest = pl.peer_extent(pk, set(G.tagged))
        for group, name in G.regions(pk):
            if group is pl.PeerGroup.PLAIN and layout.bytes(name):
                assert layout.offset(name) >= widest, (pk, name)
        assert pl.peer_bytes(pk) >= widest
        with pytest.raises(AssertionError):
            pl.peer_extent(pk, {pl.PeerGroup.PLAIN})


def test_the_epoch_word_opens_every_layout(pl):
    # the step begin writes it at one offset, the kernels read it there
    assert pl.EPOCH_AT == 0
    for pk in _keys(pl):
        assert pl.peer_layout(pk).offset("epoch") == pl.EPOCH_AT, pk
        assert pl._regions(pk)[0][:2] == (pl.PeerGroup.STEP, "epoch")


def test_every_static_tag_fits_below_the_epoch(pl):
    bits = sys.modules["atom.mono.plan.layout"].STATIC_TAG_BITS
    assert pl.POST_TAG0 < pl.MOE_TAG0 < pl.HEAD_TAG < pl.TAP_TAG < 1 << bits


def test_a_wider_step_lays_every_region_no_earlier(pl):
    # one buffer serves every width: its narrower layouts lie inside it
    for tp, ep, moe_tp in DEPLOYMENTS:
        layouts = [pl.peer_layout(pl.PeerKey.of(r, tp, ep, moe_tp)) for r in ROWS]
        for narrow, wide in pairwise(layouts):
            for name, (off, nbytes) in narrow.items():
                assert off <= wide.offset(name) and nbytes <= wide.bytes(name)


def test_a_region_no_rank_writes_takes_no_bytes(pl):
    dpa_only = {"x8d", "x8r"}
    tp_only = {
        "epf", "eng", "ling", "lssqg", "pmixg", "pmixgf", "x8g", "cg",
        "qg", "qgs", "kg", "nbg", "iwg",
    }  # fmt: skip
    for pk in _keys(pl):
        layout = pl.peer_layout(pk)
        empty = tp_only if pk.dp_attention else dpa_only
        for name in empty:
            assert layout.bytes(name) == 0, (pk, name)
        split = not pk.dp_attention and pk.attn.tp in (4, 8)
        assert (layout.bytes("ixrdy") > 0) == split, pk


def test_only_a_race_head_layout_holds_the_race_records(pl):
    # the race regions take bytes only where the plan holds race builds (and
    # not under DP attention); every other region lies where it lies without
    # them, and MTOP / MRANK keep their two pairs a slot either way
    race_regions = {"mtopr", "mrankr"}
    for tp, ep, moe_tp in DEPLOYMENTS:
        for rows in ROWS:
            plain = pl.PeerKey.of(rows, tp, ep, moe_tp)
            race = pl.PeerKey.of(rows, tp, ep, moe_tp, has_race_head=True)
            lp, lr = pl.peer_layout(plain), pl.peer_layout(race)
            for name in race_regions:
                assert lp.bytes(name) == 0, (plain, name)
                assert (lr.bytes(name) > 0) == (not race.dp_attention), (race, name)
            for name, (off, nbytes) in lp.items():
                if name not in race_regions and nbytes:
                    assert lr[name] == (off, nbytes), (race, name)
            # the race records are the top-k's, written by the same ranks
            writers = {name: w for _, name, _, w in pl._regions(race)}
            assert writers["mtopr"] == writers["mtop"], race
            assert writers["mrankr"] == writers["mrank"], race
    # TP8, 6 rows: MTOP / MRANK at 2 pairs (8 B each) a slot, the race rest 4
    pk = pl.PeerKey.of(6, 8, 1, 1, has_race_head=True)
    layout = pl.peer_layout(pk)
    assert layout.bytes("mrank") == 8 * 6 * 2 * 8
    assert layout.bytes("mrankr") == 8 * 6 * pl.RACE_REST_PAIRS_PER_RECORD * 8
    assert layout.bytes("mtopr") == 2 * layout.bytes("mtop")


def test_every_region_starts_a_cache_line_of_its_own(pl):
    # at every width, odd ones included: no line holds two regions' pairs
    line = sys.modules["atom.mono.plan.layout"].CACHE_LINE
    for tp, ep, moe_tp in DEPLOYMENTS:
        for rows in range(1, 49):
            layout = pl.peer_layout(pl.PeerKey.of(rows, tp, ep, moe_tp))
            spans = sorted((o, o + n) for o, n in layout.values() if n)
            for (_, end), (start, _) in pairwise(spans):
                assert start % line == 0, (tp, ep, moe_tp, rows)
                assert -(-end // line) * line <= start, (tp, ep, moe_tp, rows)


def test_a_region_s_scope_is_its_writers(pl):
    W = pl.WriterGroup
    for pk in _keys(pl):
        layout = pl.peer_layout(pk)
        for _, name, _, writers in pl._regions(pk):
            assert layout.ranks(name) == pk.ranks(writers), (pk, name)
    dpa = pl.PeerKey.of(6, 1, 1, 8)
    assert dpa.ranks(W.ATTN) == 1 and dpa.ranks(W.MOE) == 8
    assert pl.peer_layout(dpa).ranks("attn") == 1
    assert pl.peer_layout(dpa).ranks("ffn") == 8
    assert dpa.tokens == 48
    tp = pl.PeerKey.of(6, 8, 8)
    assert tp.ranks(W.ATTN) == tp.ranks(W.MOE) == 8 and tp.tokens == 6
