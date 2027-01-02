# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_DCP_LAZY_INDEX_GATHER: the first layer that gathers a DCP prefill's FP4 index
keys builds what the gather reads, once, and records it for the next step to wait on."""

import weakref
from types import SimpleNamespace as NS

import numpy as np
import pytest
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module", autouse=True)
def _modules():
    global aiter_mla, indexer_forward, h2d
    with atom_without_aiter() as load:
        aiter_mla = load("atom.model_ops.attentions.aiter_mla")
        indexer_forward = load("atom.model_ops.indexer.indexer_forward")
        h2d = load("atom.utils.h2d")
        yield


def _prepared(
    monkeypatch, on=True, prefix="", dummy=False, fp4=True, owner=None, plan=lambda: 0
):
    """A sparse prefill's metadata out of `_finish_prefill_batch`, and the log of what
    was built for its gather and of its epoch's records."""
    monkeypatch.setenv("ATOM_DCP_LAZY_INDEX_GATHER", str(int(on)))
    log = []
    done = NS(synchronize=lambda: None, record=lambda _: log.append("record"))
    b = object.__new__(aiter_mla.AiterMLAMetadataBuilder)
    b.model_runner = NS(
        forward_vars={
            prefix + name: NS(np=np.arange(4))
            for name in ("block_tables", "cu_seqlens_q")
        },
        config=NS(index_cache_layout="mfma"),
        h2d_owner=owner or h2d.PublicationOwner("cpu", done),
    )
    b._indexer_fp4, b._dcp_sparse_prefill_mode = fp4, "kv"
    b.dcp_rank, b.dcp_world_size, b.cp_kv_cache_interleave_size = 0, 8, 1
    b.attn_prefill_chunk_size, b.kv_shuffled, b._dsa_row_parallel = 0, False, False
    b._dcp_sparse_prefill_step = b._finish_prefill_index_rows = lambda *a: None
    b._dcp_shard_lengths = lambda *a: (None, None, None, None)
    b._dcp_gathers = lambda *a: log.append("gather") or [(None,) * 3]
    b._build_dcp_indexer_fp4_prefill_meta = lambda *a, gather=True: log.append(
        plan() or "plan" if gather else "tables"
    )
    staged = NS(index_rows=NS(rows=1, passes=None), sparse_counts=[1], total_kv=0)
    staged.pcp_split = False
    b._sparse_prefill_staged = {prefix: staged}
    md = aiter_mla.AttentionMetaData()
    b.model_runner.h2d_owner.begin()
    b._finish_prefill_batch(NS(scheduled_bs=3, is_dummy_run=dummy), md, prefix)
    b.model_runner.h2d_owner.finish()
    return md, log


def test_the_first_layer_that_gathers_builds_it(monkeypatch):
    md, log = _prepared(monkeypatch)
    assert log == ["tables", "record"]  # the step's rows are planned over the tables
    monkeypatch.setattr(indexer_forward, "get_dcp_world_size", lambda: 8)
    config = NS(kv_cache_block_size=64)
    monkeypatch.setattr(indexer_forward, "get_current_atom_config", lambda: config)
    monkeypatch.setattr(
        indexer_forward, "_dcp_stage_indexer_fp4_prefill", lambda *a: (None, None)
    )
    k_cache = NS(kv_cache_scale=None)
    indexer = NS(_indexer_fp4=True, _index_cache_layout="mfma", k_cache=k_cache)
    for _ in range(2):
        indexer_forward._index_cache(indexer, None, md, True)
        assert log == ["tables", "record", "gather", "plan", "record"]


def test_a_build_that_fails_leaves_the_next_step_its_owner(monkeypatch):
    done = NS(synchronize=lambda: None, record=lambda _: None)
    owner = h2d.PublicationOwner("cpu", done)
    md, _ = _prepared(monkeypatch, owner=owner, plan=lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        md.dcp_indexer_gather_unbuilt(md)
    owner.begin()


@pytest.mark.parametrize(
    "step", [{"on": False}, {"dummy": True}, {"prefix": "ub0_"}, {"fp4": False}]
)
def test_any_other_step_builds_it_in_its_preparation(monkeypatch, step):
    md, log = _prepared(monkeypatch, **step)
    assert md.dcp_indexer_gather_unbuilt is None
    assert log[0] == "gather" and "tables" not in log


def test_a_step_no_layer_gathers_in_is_freed_without_the_collector(monkeypatch):
    md, _ = _prepared(monkeypatch)
    step = weakref.ref(md)
    del md
    assert step() is None
