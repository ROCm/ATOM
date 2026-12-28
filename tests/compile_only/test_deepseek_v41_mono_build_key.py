# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Every V4.1 mono build parameter reaches FlyDSL's JIT cache key: a build that
differs in any one field is compiled anew, not served another build's binary.
Compile-only for gfx950, no GPU launch; the kernels' modules import only where
the aiter / FlyDSL stack does."""

import dataclasses
import pathlib

import pytest

from atom.models.deepseek_v41.mono.kernels import attn_post as k2a
from atom.models.deepseek_v41.mono.kernels import attn_pre as k1
from atom.models.deepseek_v41.mono.kernels import col_gather as cg
from atom.models.deepseek_v41.mono.kernels import compress as cp
from atom.models.deepseek_v41.mono.kernels import draft_ctx as dc
from atom.models.deepseek_v41.mono.kernels import draft_head as dh
from atom.models.deepseek_v41.mono.kernels import engram as eg
from atom.models.deepseek_v41.mono.kernels import layer_post as k2
from atom.models.deepseek_v41.mono.kernels import moe as k2b
from atom.models.deepseek_v41.mono.kernels.dims import HIDDEN
from atom.models.deepseek_v41.mono.kernels.moe_shape import MoeBuild
from atom.mono.runtime.compile import compile_only

# a diag offset past every build's regions
DIAG = 1 << 24
# one region of a build in two copies, a dual area past every region (``numa_plan``)
NUMA = "%s:" + str(1 << 25) + ":0"
# per build: its builder, ABI, base key and one other value per field
BUILDS = {
    "k1": (
        k1.build_attn_pre,
        k1.ABI,
        k1.AttnPreBuild(tokens=12),
        {
            "tokens": 24,
            "fold": False,
            "feeds_index": True,
            "index_fp4": True,
            "aux": True,
            "tp": 2,
            "timeline": True,
            "diag_off": DIAG,
            "tok_par": True,
            "normed_out": True,
            "kv_fp8": True,
            "numa": NUMA % "lin",
            "shard": True,
            "embed_in": True,
            "tap_plane": 1,
        },
    ),
    "k2a": (
        k2a.build_attn_post,
        k2a.ABI,
        k2a.AttnPostBuild(tokens=12),
        {
            "tokens": 24,
            "index_bound_max": 65536,
            "index_fp4": True,
            "index_mfma": True,
            "tp": 2,
            "timeline": True,
            "diag_off": DIAG,
            "tok_par": True,
            "kv_fp8": True,
            "numa": NUMA % "as",
            "attn_sel": False,
            "block_rows": 5,
            "attn_mla_rowgroup": True,
            "ring_slots": 133,
        },
    ),
    "k2b": (
        k2b.build_moe,
        k2b.ABI,
        MoeBuild(tokens=6, tp=1),
        {
            "tokens": 12,
            "experts": 128,
            "topk": 3,
            "tp": 2,
            "timeline": True,
            "diag_off": DIAG,
            "ug_groups": 1,
            "ep": 2,
            "dp_attention": True,
            "numa": NUMA % "logit",
            "after_seam": True,
            "own_routes": True,
        },
    ),
    "k2": (
        k2.build_layer_post,
        k2.ABI,
        k2.LayerPostBuild(tokens=12, tp=1),
        {
            "tokens": 24,
            "index_bound_max": 65536,
            "index_fp4": True,
            "index_mfma": True,
            "experts": 128,
            "topk": 3,
            "tp": 2,
            "timeline": True,
            "diag_off": DIAG,
            "ug_groups": 1,
            "tok_par": True,
            "ep": 2,
            "moe_tp": 2,
            "kv_fp8": True,
            "numa": NUMA % "as",
            "shard": True,
            "attn_sel": False,
            "block_rows": 5,
            "experts_mega": True,
            "attn_mla_rowgroup": True,
            "collapse_out": True,
            "ring_slots": 133,
            "layout_index_bound": 1048576,
        },
    ),
    "cg": (
        cg.build_col_gather,
        cg.ABI,
        cg.ColGatherBuild(rows=6),
        {"rows": 12, "state": cg.State.SETTLE, "tp": 2, "taps": 2},
    ),
    "eg": (
        eg.build_engram,
        eg.ABI,
        eg.EngramBuild(rows=6, tp=4, eps=1e-20),
        {"rows": 12, "tp": 2, "eps": 1e-6, "split": False, "mode": 2, "ctas": 128},
    ),
    "cp": (
        cp.build_compress,
        cp.ABI,
        cp.CompressBuild(
            rows=6,
            ratio=2,
            eps=1e-6,
            k_eps=1e-6,
            page_rows=64,
            ring=7,
            table_cols=8192,
        ),
        {
            "rows": 12,
            "ratio": 1,
            "eps": 1e-5,
            "k_eps": 1e-5,
            "kv_fp8": True,
            "timeline": True,
            "quarters": 2,
            "page_rows": 128,
            "ring": 6,
            "table_cols": 4096,
        },
    ),
    "dh": (
        dh.build_draft_head,
        # a race build takes the race's arguments too (``dh.RACE_ABI``)
        dh.abi_for,
        dh.DraftHeadBuild(
            requests=1, positions=5, vocab_shard_size=2048, hidden=4096, rank_r=256
        ),
        {
            "requests": 2,
            "positions": 4,
            "vocab_shard_size": 1024,
            "hidden": 2048,
            "rank_r": 128,
            "tp": 2,
            "prefetch": 8,
            "from_state": True,
            "reuse_weight": False,
            "gather_cols": True,
            "layer_pushes": True,
            "eps": 1e-5,
            "confidence": True,
            "timeline": True,
            "ep": 2,
            "moe_tp": 2,
            "race": True,
            "greedy_eps": 1e-5,
        },
    ),
    "dc": (
        dc.build_draft_ctx,
        dc.ABI,
        dc.DraftCtxBuild(rows=6, tp=8, mnorm_eps=1e-20, kv_eps=1e-20),
        {
            "rows": 12,
            "tp": 4,
            "mnorm_eps": 1e-6,
            "kv_eps": 1e-6,
            "ep": 2,
            "moe_tp": 2,
            "taps_from_peers": True,
        },
    ),
}
CASES = [(b, f) for b, (_, _, _, other) in BUILDS.items() for f in sorted(other)]


def _compile(build: str, key) -> None:
    builder, abi = BUILDS[build][:2]
    if callable(abi):
        abi = abi(key)
    with compile_only():
        builder(key)(*abi.zeros())


def _entries(cache: pathlib.Path) -> set:
    return {p.relative_to(cache) for p in cache.rglob("*.pkl")}


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture(scope="module")
def base_entries(tmp_path_factory):
    """(build, key) -> the cache entries its compile writes into a cache of its
    own, each key compiled once a module: an entry is named by its key alone
    (relative to the cache), the same in every cache."""
    entries = {}

    def of(build, key):
        if (build, key) not in entries:
            own = tmp_path_factory.mktemp(f"base_{build}")
            with pytest.MonkeyPatch.context() as mp:
                mp.setenv("ARCH", "gfx950")
                mp.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(own))
                _compile(build, key)
            entries[build, key] = _entries(own)
            assert len(entries[build, key]) == 1, entries[build, key]
        return entries[build, key]

    return of


@pytest.mark.parametrize("build", sorted(BUILDS))
def test_every_field_is_listed(build):
    _, _, base, other = BUILDS[build]
    assert set(other) == {f.name for f in dataclasses.fields(base)}


@pytest.mark.parametrize("build", sorted(BUILDS))
def test_a_rebuild_hits_the_cache(cache, build):
    base = BUILDS[build][2]
    _compile(build, base)
    _compile(build, base)
    assert len(_entries(cache)) == 1


@pytest.mark.parametrize(("build", "name"), CASES)
def test_one_field_changed_is_a_new_binary(cache, base_entries, build, name):
    _, _, base, other = BUILDS[build]
    if (build, name) in (("dh", "eps"), ("dh", "confidence")):
        # the epsilon is code only in a build that makes its rows, and the
        # confidence head reads a row its CTA made
        base = dataclasses.replace(base, from_state=True)
    if (build, name) == ("dh", "gather_cols"):
        # the tail's rows gathered through CG, laid out at the model's width
        base = dataclasses.replace(base, from_state=True, hidden=HIDDEN)
    if (build, name) == ("dh", "layer_pushes"):
        # the last stage's pushes landed as gathered columns
        base = dataclasses.replace(
            base, from_state=True, hidden=HIDDEN, gather_cols=True
        )
    if name == "experts_mega":
        # MegaMoE is expert parallel (``LayerPostBuild.experts_mega``)
        base = dataclasses.replace(base, ep=8)
    if name == "collapse_out":
        # a sharded residual's own columns (``LayerPostBuild.collapse_out``)
        base = dataclasses.replace(base, tp=4, shard=True)
    if build in ("dh", "dc") and name in ("ep", "moe_tp"):
        # the MoE's ranks under DP attention: attention TP 1 (``PeerKey.of``)
        base = dataclasses.replace(base, tp=1)
    if (build, name) == ("k1", "tap_plane"):
        # a sharded tap layer pushes its tap (``AttnPreBuild.tap_plane``)
        base = dataclasses.replace(base, aux=True, shard=True)
    if (build, name) == ("cg", "taps"):
        # the taps landed alone (``ColGatherBuild.taps``)
        base = dataclasses.replace(base, state=cg.State.NONE, taps=3)
    if (build, name) == ("k1", "normed_out"):
        # an indexer layer's normed rows (``AttnPreBuild.normed_out``)
        base = dataclasses.replace(base, feeds_index=True)
    if (build, name) == ("dh", "greedy_eps"):
        # the greedy cut is the race's (`DraftHeadBuild.race`)
        base = dataclasses.replace(base, race=True)
    if (build, name) == ("k1", "embed_in"):
        # layer 0 reads the embedding: it owes no post to fold
        base = dataclasses.replace(base, fold=False)
    if name == "block_rows":
        pytest.skip(
            "a draft block's rows are code only in the layer kernel's attention "
            "(``kernels.layer``), whose builds this test does not compile"
        )
    _compile(build, dataclasses.replace(base, **{name: other[name]}))
    changed = _entries(cache)
    assert len(changed) == 1 and changed != base_entries(build, base)


@pytest.mark.parametrize("build", ["k1", "k2a", "k2"])
def test_fp8_attention_build_compiles(cache, build):
    """Exercise lane-dependent loads from separate FP8 data/scale planes."""
    key = dataclasses.replace(BUILDS[build][2], tokens=6, tp=4, kv_fp8=True)
    _compile(build, key)
    assert _entries(cache)


@pytest.mark.parametrize(
    "fields, tag",
    [
        ({"tp": 8}, {"tp": 8}),
        ({"tp": 8, "dp_attention": True}, {"dtp": 8}),
        ({"tp": 1, "ep": 8, "dp_attention": True}, {"dep": 8}),
        ({"tp": 8, "ep": 8}, {"tep": 8}),
    ],
)
def test_moe_symbol_names_its_parallel_program(fields, tag):
    """A standalone K2b's symbol tells apart the programs its key does: the MoE
    TP under DP attention (``dtp``) is not the TP attention's (``tp``)."""
    assert MoeBuild(tokens=6, **fields).parallel == tag


def test_a_head_task_is_one_race_tile():
    """One task of the race head (one block) is one `race_sample` tile, where
    the head draws `race_sample`'s ids bit for bit."""
    from atom.model_ops.dspark_markov_stage1 import BLOCK_V

    assert dh.RACE_TASK_ROWS == BLOCK_V


def test_a_race_head_build_is_refused_where_it_cannot_race():
    """A race build races one `race_sample` tile a task and sits outside DP
    attention's layout: a shard of two blocks a task (DSv4.1 at TP2) and a DP
    attention key are refused; the same keys without the race are not
    refused for it. A K split the plain head takes, the race build does not."""
    common = {"requests": 4, "positions": 5, "hidden": 4096, "rank_r": 256}
    two_blocks = dict(vocab_shard_size=64640, tp=2, **common)
    dp_attention = dict(vocab_shard_size=16160, tp=1, moe_tp=2, **common)
    race_tp8 = dh.DraftHeadBuild(vocab_shard_size=16160, tp=8, race=True, **common)
    assert race_tp8.blocks == 1 and race_tp8.refusal() is None
    key = dh.DraftHeadBuild(race=True, **two_blocks)
    assert key.blocks == 2
    tile = "race: a task one race tile (race_sample's BLOCK_V = WAVES RG ids)"
    assert key.refusal() == tile
    assert dh.DraftHeadBuild(**two_blocks).refusal() is None
    # DSv4.1 at TP8: its measured K split (``lm_head.tuning``) is the plain
    # head's; a race build keeps a wave a row group, a task one tile
    v41 = dict(two_blocks, vocab_shard_size=16160, tp=8, hidden=5120)
    assert dh.DraftHeadBuild(**v41).k_split == 2
    race_v41 = dh.DraftHeadBuild(race=True, **v41)
    assert (race_v41.k_split, race_v41.task_rows) == (1, dh.RACE_TASK_ROWS)
    assert race_v41.tasks == -(-16160 // dh.RACE_TASK_ROWS)
    assert race_v41.refusal() is None
    # ``race_reduce_rows`` publishes row r from CTA r: more rows than tasks (possible
    # without ``from_state``, which refuses it itself) is refused
    many_rows = dh.DraftHeadBuild(
        requests=4, positions=5, vocab_shard_size=1024, hidden=256, rank_r=32, tp=2
    )
    assert many_rows.num_tokens > many_rows.tasks and many_rows.refusal() is None
    assert (
        dataclasses.replace(many_rows, race=True).refusal()
        == "race: a row's record a CTA (``race_reduce_rows``)"
    )
    key = dh.DraftHeadBuild(race=True, **dp_attention)
    assert key.peer.dp_attention
    assert key.refusal() == "race: its records' rest past every tagged region, not DP's"
    assert dh.DraftHeadBuild(**dp_attention).refusal() is None


def test_a_race_head_holds_its_mailbox_contract():
    """A race build's puts and polls are what `draft_head_regions` declares,
    at DSv4.1's TP8 shard (the race's geometry: no K split)."""
    from atom.models.deepseek_v41.mono import contract

    key = dh.DraftHeadBuild(
        requests=4,
        positions=5,
        vocab_shard_size=16160,
        hidden=5120,
        rank_r=256,
        tp=8,
        race=True,
    )
    contract.check_draft_head((key, None))
