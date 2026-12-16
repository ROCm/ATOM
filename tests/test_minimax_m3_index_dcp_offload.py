# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3.1's DCP with an offload tier: a rank's scheduler-block entry (its KV
head's 128 x N tokens and the index rows of the one sub-block it owns) published as
PAGE regions, stored one shard per rank and loaded back into the same rank.

Pure CPU. The builder methods are the shipped ones, executed under a CPU fixture the
way `test_lmcache_mp_builder_views` does (the full backend needs a GPU AITER build);
the pools are real `MhaKvPool`s; the four ranks are simulated."""

import ast
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch

from atom.config import M3_V4G_INDEX_DTYPE
from atom.model_ops.attentions.mha_kv_pool import MhaKvPool
from atom.model_ops.attentions.pool_layout.entry_arena import EntryField

ROOT = Path(__file__).resolve().parent.parent
N = 4  # TP4 == DCP4
ENTRY = 128 * N
LAYERS = 60
DRAFT_LAYERS = 5


@pytest.fixture(scope="module")
def builder_methods():
    """`AiterAttentionMetadataBuilder`'s exporter and index-cache declaration."""
    if "atom.model_ops.minimax_m3.index_fp4" not in sys.modules:
        try:
            import atom.model_ops.minimax_m3.index_fp4  # noqa: F401
        except ImportError:  # its Triton kernels; the two names read here are plain
            stub = types.ModuleType("atom.model_ops.minimax_m3.index_fp4")
            stub.FP4_GROUP = 16
            stub.fp4_index_row_bytes = lambda dim: (dim // 2, dim // 16)
            sys.modules[stub.__name__] = stub
    source = ROOT / "atom/model_ops/attentions/aiter_attention.py"
    module = ast.parse(source.read_text(encoding="utf-8"))
    spec_cls = next(
        n
        for n in module.body
        if isinstance(n, ast.ClassDef) and n.name == "_IndexCacheSpec"
    )
    builder = next(
        n
        for n in module.body
        if isinstance(n, ast.ClassDef) and n.name == "AiterAttentionMetadataBuilder"
    )
    wanted = {"get_kv_transfer_tensors", "_index_cache_spec", "_index_cache_fields"}
    methods = [
        n for n in builder.body if isinstance(n, ast.FunctionDef) and n.name in wanted
    ]
    namespace = {
        "INDEX_ROWS": "index",
        "ASM_PAGE_SIZE": 16,
        "M3_V4G_INDEX_DTYPE": M3_V4G_INDEX_DTYPE,
        "EntryField": EntryField,
        "NamedTuple": NamedTuple,
        "torch": torch,
        "_is_indexed_sparse_attention": lambda module: True,
    }
    exec(  # noqa: S102 -- the shipped methods under the CPU fixture
        compile(
            ast.Module(body=[spec_cls, *methods], type_ignores=[]), str(source), "exec"
        ),
        namespace,
    )
    return namespace


def _rank_pool(methods, shards, entries, layers=LAYERS):
    """One rank's target pool as the builder declares it (`_declare_kv_pools`), and
    the builder namespace its exporter reads."""
    text = SimpleNamespace(sparse_attention_config={"sparse_index_dim": 128})
    builder = SimpleNamespace(
        _has_sparse_attention=True,
        _index_shards=shards,
        block_size=128,
        block_ratio=shards,
        model_runner=SimpleNamespace(
            config=SimpleNamespace(
                index_cache_dtype=M3_V4G_INDEX_DTYPE,
                hf_config=SimpleNamespace(text_config=text),
            )
        ),
    )
    builder.row_counts = lambda: {"index": layers}
    for name in ("_index_cache_spec", "_index_cache_fields"):
        setattr(builder, name, types.MethodType(methods[name], builder))
    pool = MhaKvPool(
        layers=layers,
        block_size=128,
        blocks_per_entry=shards,
        num_kv_heads=1,
        head_dim=128,
        kv_dtype=torch.float8_e4m3fn,
        extra_fields=builder._index_cache_fields(128 * shards),
        kv_format="nvfp4",
    )
    pool.allocate(entries, "cpu")
    mods = [type("Layer", (), {"layer_num": n})() for n in range(layers)]
    builder.kv_pools = {"gqa1": pool}
    builder.pool_rows = {
        "gqa1": dict(zip(mods, range(layers))),
        "index": dict(zip(mods, range(layers))),
    }
    return builder, pool


def _draft_pool(shards, entries):
    """The DSpark draft's own pool: FP8 SHUFFLE, its one KV head a rank, an entry
    of the target builder's pages (`DraftKvBuilder.kv_pool`)."""
    pool = MhaKvPool(
        layers=DRAFT_LAYERS,
        block_size=128,
        blocks_per_entry=shards,
        num_kv_heads=1,
        head_dim=128,
        kv_dtype=torch.float8_e4m3fn,
    )
    pool.allocate(entries, "cpu")
    return pool


# ---------------------------------------------------------------- layout bytes


@pytest.mark.parametrize("shards", [1, N])
def test_an_entry_is_the_ranks_shard_in_bytes(builder_methods, shards):
    """Per rank and token: 144 B of K/V a layer (one head), 72 / shards of index,
    1,320 of draft K/V -- 14,280 B unsharded, 11,040 sharded (a 512-token entry
    of 5,652,480 B, the DEP8 TP1 rank's block)."""
    entries = 3
    builder, pool = _rank_pool(builder_methods, shards, entries)
    transfer = builder_methods["get_kv_transfer_tensors"](builder)
    transfer.set_block_count(entries)
    units = {
        r.semantic_role.split(".")[2]: r.unit_bytes for r in transfer.block_regions
    }
    tokens = 128 * shards
    assert units == {
        "k": tokens * 64,
        "v": tokens * 64,
        "k_scale": tokens * 8,
        "v_scale": tokens * 8,
        # one sub-block's rows either way: all of a 128-token entry, or the owned
        # quarter of a 512-token one
        "index": 128 * 64,
        "index_scale": 128 * 8,
    }
    target = sum(r.unit_bytes for r in transfer.block_regions)
    assert target == pool.entry_bytes == LAYERS * (144 * tokens + 72 * 128)
    draft = _draft_pool(shards, entries)
    total = target + draft.entry_bytes
    assert total == tokens * (14_280 if shards == 1 else 11_040)
    if shards == N:
        assert total == 5_652_480
    assert transfer.tp_replication_factor == 1  # one shard per rank, never collapsed


# ---------------------------------------------------------------- readback


def _fill(pool, seed):
    g = torch.Generator().manual_seed(seed)
    for t in pool.region_tensors():
        buf = t[1].view(torch.uint8)
        buf.copy_(torch.randint(0, 256, buf.shape, dtype=torch.uint8, generator=g))


def _store(transfer, entry):
    """An offload object: every region's unit of one entry, in region order (what
    the PAGE codec stages, byte for byte)."""
    return [view[entry].clone() for view in transfer.block_tensor_views]


def _load(transfer, entry, obj):
    for view, unit in zip(transfer.block_tensor_views, obj):
        view[entry].copy_(unit)


def test_each_rank_loads_back_its_own_shard_bit_exact(builder_methods):
    """Rank r stores entry e (the K/V of its head for 512 tokens, the index rows of
    sub-block r) and loads it into another entry e2 of a fresh pool, as a tier hit
    after eviction does: every byte comes back, the page-128 K/V pages 4 e2 + j are
    4 e + j, and the index page the CP scorer reads for logical block 4 k + r
    (`index_block_table`: page // N = e2) holds the owner's rows."""
    entries, e, e2 = 5, 3, 1
    layers = 2
    for rank in range(N):
        src_b, src = _rank_pool(builder_methods, N, entries, layers)
        dst_b, dst = _rank_pool(builder_methods, N, entries, layers)
        _fill(src, seed=100 + rank)
        _fill(dst, seed=200 + rank)
        st = builder_methods["get_kv_transfer_tensors"](src_b)
        dt = builder_methods["get_kv_transfer_tensors"](dst_b)
        st.set_block_count(entries)
        dt.set_block_count(entries)
        obj = _store(st, e)
        assert sum(u.numel() for u in obj) == src.entry_bytes
        _load(dt, e2, obj)
        for sv, dv in zip(st.block_tensor_views, dt.block_tensor_views):
            assert torch.equal(sv[e], dv[e2])
        for layer in range(layers):
            sk, sv_ = src.kv_views(layer)
            dk, dv_ = dst.kv_views(layer)
            for j in range(N):
                assert torch.equal(sk[N * e + j], dk[N * e2 + j])
                assert torch.equal(sv_[N * e + j], dv_[N * e2 + j])
            spec = src_b._index_cache_spec(128 * N)
            s_idx = src.field_view("index", layer, spec.view_dtype, spec.view_shape)
            d_idx = dst.field_view("index", layer, spec.view_dtype, spec.view_shape)
            s_sc = src.field_view(
                "index_scale", layer, torch.uint8, spec.scale_view_shape
            )
            d_sc = dst.field_view(
                "index_scale", layer, torch.uint8, spec.scale_view_shape
            )
            assert s_idx.shape[0] == entries  # one 128-row index page an entry
            page = N * e2 + rank  # logical block owned by this rank, after the move
            assert torch.equal(d_idx[page // N], s_idx[e])
            assert torch.equal(d_sc[page // N], s_sc[e])
        # the load wrote entry e2 alone: the others still hold the fresh pool's bytes
        for k in set(range(entries)) - {e2}:
            assert not torch.equal(
                dt.block_tensor_views[0][k], st.block_tensor_views[0][e]
            )


def test_the_ranks_shards_differ_where_the_index_does(builder_methods):
    """Same entry, two ranks: different index bytes (each its own sub-block), so a
    tier must never hand one rank's object to another -- the objects are keyed per
    worker; the namespace below is the same on every rank."""
    a_b, a = _rank_pool(builder_methods, N, 2, 1)
    b_b, b = _rank_pool(builder_methods, N, 2, 1)
    _fill(a, 1)
    _fill(b, 2)
    ta = builder_methods["get_kv_transfer_tensors"](a_b)
    tb = builder_methods["get_kv_transfer_tensors"](b_b)
    assert [r.unit_bytes for r in ta.block_regions] == [
        r.unit_bytes for r in tb.block_regions
    ]
    assert [p.unit_spec for p in ta.pages] == [p.unit_spec for p in tb.pages]


# ---------------------------------------------------------------- startup


def _m31(**over):
    text = SimpleNamespace(
        architectures=["MiniMaxM3SparseForCausalLM"],
        model_type="minimax_m3",
        num_hidden_layers=60,
        num_key_value_heads=4,
        num_attention_heads=64,
        head_dim=128,
        hidden_size=6144,
        sparse_attention_config={
            "use_sparse_attention": True,
            "sparse_attention_freq": [1] * 60,
            "sparse_index_dim": 128,
            "sparse_block_size": 128,
        },
    )
    cfg = SimpleNamespace(
        hf_config=SimpleNamespace(text_config=text),
        decode_context_parallel_size=N,
        tensor_parallel_size=N,
        kv_cache_dtype="fp8",
        index_cache_dtype=M3_V4G_INDEX_DTYPE,
        kv_cache_block_size=128,
        dcp_config=SimpleNamespace(interleave_size=1),
        kv_transfer_config={},
        prefill_context_parallel_size=1,
        sequence_parallel_size=1,
        pipeline_parallel_size=1,
        enable_dp_attention=False,
        enable_tbo_decode=False,
        speculative_config=SimpleNamespace(method="dspark"),
    )
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


GATE = {"gfx": "gfx1250", "sparse_kv_nvfp4": True, "mono": False, "plugin": False}
LAZY = {"kv_connector": "lmcache_offload", "kv_role": "offload", "save_policy": "lazy"}
MP = {"kv_connector": "lmcache_mp", "kv_role": "offload"}


def _chunk(kvc, tokens):
    return {**kvc, "kv_connector_extra_config": {"lmcache.chunk_size": tokens}}


@pytest.mark.parametrize(
    "kvc",
    [_chunk(LAZY, ENTRY), _chunk(MP, ENTRY), _chunk(MP, 2 * ENTRY)],
    ids=["lazy-512", "mp-512", "mp-1024"],
)
def test_the_validated_offload_tiers_are_admitted(kvc):
    from atom.models.minimax_m3.config import index_dcp_refusal

    assert index_dcp_refusal(_m31(kv_transfer_config=kvc), **GATE) is None


@pytest.mark.parametrize(
    "kvc, words",
    [
        (_chunk({**LAZY, "save_policy": "eager"}, ENTRY), "save_policy lazy"),
        (
            _chunk({k: v for k, v in LAZY.items() if k != "save_policy"}, ENTRY),
            "'eager'",
        ),
        (_chunk(LAZY, 256), "must be 512"),
        (_chunk(LAZY, 2 * ENTRY), "must be 512"),
        (_chunk(MP, 768), "a multiple of 512"),
        (_chunk({**MP, "kv_role": "kv_producer"}, ENTRY), "kv_role offload"),
        (
            {"kv_connector": "mooncake_store", "kv_role": "offload"},
            "only an offload tier",
        ),
        (
            {"kv_connector": "mooncake", "kv_role": "kv_producer"},
            "only an offload tier",
        ),
        (
            {
                "kv_connector": "multi",
                "connectors": [
                    _chunk(LAZY, ENTRY),
                    {"kv_connector": "mooncake", "kv_role": "kv_producer"},
                ],
            },
            "only an offload tier",
        ),
    ],
)
def test_every_other_transfer_is_refused(kvc, words):
    from atom.models.minimax_m3.config import index_dcp_refusal

    why = index_dcp_refusal(_m31(kv_transfer_config=kvc), **GATE)
    assert why is not None and words in why, why


def test_the_chunk_env_is_read_when_no_extra_sets_it(monkeypatch):
    from atom.models.minimax_m3.config import index_dcp_refusal

    monkeypatch.setenv("LMCACHE_CHUNK_SIZE", str(ENTRY))
    assert index_dcp_refusal(_m31(kv_transfer_config=dict(LAZY)), **GATE) is None
    monkeypatch.setenv("LMCACHE_CHUNK_SIZE", "128")
    assert "must be 512" in index_dcp_refusal(
        _m31(kv_transfer_config=dict(LAZY)), **GATE
    )


# ---------------------------------------------------------------- keys


def _ns_config(block, shards):
    return SimpleNamespace(
        model="org/m31",
        model_tag="org/m31",
        kv_cache_dtype="fp8",
        index_cache_dtype=M3_V4G_INDEX_DTYPE,
        kv_cache_block_size=block,
        tensor_parallel_size=N,
        decode_context_parallel_size=1,
        index_cache_shards=shards,
        dcp_config=SimpleNamespace(interleave_size=1),
        speculative_config=SimpleNamespace(method="dspark", num_speculative_tokens=7),
        hf_config=SimpleNamespace(
            num_hidden_layers=60,
            num_attention_heads=64,
            num_key_value_heads=4,
            hidden_size=6144,
            head_dim=128,
        ),
    )


def test_the_key_namespace_is_one_on_every_rank_and_its_own_when_sharded(monkeypatch):
    """The LMCache key domain hashes the layout, never the rank: every rank looks a
    chunk up under the same name (the objects themselves are per worker). A sharded
    pool gets a domain of its own, apart from an unsharded one at the same 512-token
    block, whose entries carry all four sub-blocks' index rows."""
    from atom.kv_transfer.offload import config as offcfg

    monkeypatch.setenv("ATOM_M3_SPARSE_KV_NVFP4", "1")
    monkeypatch.setattr(offcfg, "select_offload_layout", lambda _: "m3")
    cfg = SimpleNamespace(chunk_size=ENTRY)
    sharded = {
        offcfg.build_page_namespace(_ns_config(ENTRY, N), cfg, N) for _ in range(N)
    }
    assert len(sharded) == 1
    unsharded_512 = offcfg.build_page_namespace(_ns_config(ENTRY, 1), cfg, N)
    unsharded_128 = offcfg.build_page_namespace(
        _ns_config(128, 1), SimpleNamespace(chunk_size=128), N
    )
    assert len(sharded | {unsharded_512, unsharded_128}) == 3


def test_the_chunk_grid_is_the_scheduler_block():
    """MP addresses a block of `kv_cache_block_size x decode_context_parallel_size`
    tokens; the fold leaves 512 x 1, so a 512-token chunk is one entry."""
    from atom.kv_transfer.offload.mp.deployment import _logical_block_size

    folded = SimpleNamespace(kv_cache_block_size=ENTRY, decode_context_parallel_size=1)
    assert _logical_block_size(folded) == ENTRY
