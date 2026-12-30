# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_DCP_LAZY_INDEX_GATHER: a DCP prefill's per-key places for the FP4 index's
gather, built when a layer first gathers, are those every step's preparation builds,
whatever the host mirrors hold by then, and nothing builds them where no layer asks."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

BLOCK, COLS = 64, 24
TABLES = {"dcp_indexer_fp4_stage_pages", "dcp_indexer_fp4_block_tables"}


@pytest.fixture(scope="module", autouse=True)
def _modules():
    global aiter_mla, indexer_forward
    with atom_without_aiter() as load:
        aiter_mla = load("atom.model_ops.attentions.aiter_mla")
        indexer_forward = load("atom.model_ops.indexer.indexer_forward")
        yield


def _builder(lengths, *, world=8, interleave=1, layout="mfma"):
    b = object.__new__(aiter_mla.AiterMLAMetadataBuilder)
    draw = np.random.default_rng(len(lengths) + world)
    b.model_runner = SimpleNamespace(
        block_size=BLOCK,
        config=SimpleNamespace(index_cache_layout=layout),
        forward_vars={
            "cu_seqlens_k": SimpleNamespace(
                np=np.r_[0, np.cumsum(lengths)].astype(np.int32)
            ),
            "block_tables": SimpleNamespace(
                np=draw.permutation((len(lengths) + 1) * COLS)
                .reshape(-1, COLS)
                .astype(np.int32)
            ),
        },
    )
    b.device, b.block_table_cols = "cpu", COLS
    b.dcp_rank, b.dcp_world_size = 1, world
    b.cp_kv_cache_interleave_size = interleave
    b._indexer_fp4, b._fp4_stage_rows = True, False
    return b


def _fields(meta):
    return {k: v for k, v in vars(meta).items() if k.startswith("dcp_indexer")}


@pytest.mark.parametrize("layout", ["mfma", "preshuffle"])
@pytest.mark.parametrize("world, interleave", [(2, 16), (8, 1), (8, 16)])
@pytest.mark.parametrize("lengths", [[1500, 700, 65], [1], [512, 0, 1024]])
def test_the_first_gather_finds_what_the_preparation_builds(
    lengths, world, interleave, layout
):
    b, n = (
        _builder(lengths, world=world, interleave=interleave, layout=layout),
        len(lengths),
    )
    eager, lazy = (SimpleNamespace(has_cached=True) for _ in range(2))
    b._build_dcp_indexer_prefill_meta(eager, n, "")
    b._defer_dcp_indexer_prefill_meta(lazy, n)
    build = _fields(lazy).pop("dcp_indexer_gather_unbuilt")
    assert set(_fields(lazy)) == TABLES | {"dcp_indexer_gather_unbuilt"}
    for mirror in b.model_runner.forward_vars.values():
        mirror.np[:] = -7  # the next step's staging
    build(lazy)
    want, got = _fields(eager), _fields(lazy)
    del got["dcp_indexer_gather_unbuilt"]
    assert want.keys() == got.keys()
    for name, value in want.items():
        if torch.is_tensor(value):
            assert value.dtype == got[name].dtype, name
            assert torch.equal(value, got[name]), name
        else:
            assert value == got[name], name


@pytest.mark.parametrize(
    "on, dummy, prefix, fp4, deferred",
    [
        (True, False, "", True, True),
        (False, False, "", True, False),
        (True, True, "", True, False),
        (True, False, "ubatch_", True, False),
        (True, False, "", False, False),
    ],
    ids=["live", "off", "dummy run", "another metadata set", "FP8 index"],
)
def test_which_steps_leave_it_to_the_layer(
    monkeypatch, on, dummy, prefix, fp4, deferred
):
    b, calls = _builder([80]), []
    b._indexer_fp4 = fp4
    b._dsa_row_parallel, b._dcp_sparse_prefill_mode = False, "kv"
    b.kv_shuffled, b.attn_prefill_chunk_size = False, 0
    b._sparse_prefill_staged = {
        prefix: SimpleNamespace(
            index_rows=SimpleNamespace(rows=1, passes=None),
            sparse_counts=[1],
            pcp_split=False,
            total_kv=80,
        )
    }
    for name in (
        "_build_dcp_indexer_prefill_meta",
        "_defer_dcp_indexer_prefill_meta",
        "_dcp_sparse_prefill_step",
        "_finish_prefill_index_rows",
    ):
        monkeypatch.setattr(
            b, name, lambda *a, _n=name, **k: calls.append(_n), raising=False
        )
    monkeypatch.setattr(b, "_prefill_reads_token_csr", lambda md: False, raising=False)
    monkeypatch.setattr(
        aiter_mla.CommonAttentionBuilder, "_finish_prefill_batch", lambda *a, **k: None
    )
    monkeypatch.setattr(aiter_mla, "LAZY_DCP_INDEX_GATHER", on)
    batch = SimpleNamespace(scheduled_bs=1, is_dummy_run=dummy)
    b._finish_prefill_batch(
        batch, SimpleNamespace(has_cached=False, run_sparse=True), prefix
    )
    how = "_defer" if deferred else "_build"
    assert calls[0] == f"{how}_dcp_indexer_prefill_meta"


def test_only_the_steps_first_gather_builds(monkeypatch):
    built, block = [], SimpleNamespace(kv_cache_block_size=BLOCK)
    monkeypatch.setattr(indexer_forward, "get_current_atom_config", lambda: block)
    monkeypatch.setattr(indexer_forward, "get_dcp_world_size", lambda: 8)
    monkeypatch.setattr(
        indexer_forward,
        "_dcp_stage_indexer_fp4_prefill",
        lambda codes, scales, meta, layout: (codes, meta.places),
    )
    indexer = SimpleNamespace(
        _indexer_fp4=True,
        _index_cache_layout="preshuffle",
        k_cache=SimpleNamespace(kv_cache_scale="scales"),
    )

    def build(meta):
        built.append(meta)
        meta.places = "built"

    meta = SimpleNamespace(dcp_indexer_gather_unbuilt=build)
    for _ in range(3):
        cache = indexer_forward._index_cache(indexer, "codes", meta, True)
        assert cache[:2] == ("codes", "built")
    assert built == [meta]
