# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The FP4 prefill indexer's rows split over TP gather back to the unsplit
layout.

Under the split, each TP rank scores `[first, end)` of a step's index rows
into its slot, and the slots are all-gathered in place. The selections then
equal the unsplit run's only if every row is scored by exactly one rank and
lands at its own row: the ranks' shares must tile the rows in order, each
rank's slot must start at its first row, and a run without the split must keep
the split it was handed. Each row is still scored on its own against the whole
replicated index cache, so that layout is the whole of what the split changes.
The gate is pinned too: only an FP4, non-pooled, DCP-1 indexer asks the run
for its split width (`tp_indexer_qsplit_world`, whose deployment cases
tests/model_ops/test_sparse_indexer_chunk.py pins). So is the wiring: the
builder's constructor takes that width and warms its all-gather only when it
splits, the FP4 prefill takes the split for its rows, and the top-k buffer
holds the gathered rows.

`_prefill_fp4_row_split` runs unbound on a stub, with the TP rank it reads
supplied per call. `aiter_mla` and `indexer_forward` are loaded against
AITER's stand-ins on a host without a GPU (the CPU job), and with the real
AITER on a GPU host.
"""

from __future__ import annotations

import inspect
import sys
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

with atom_without_aiter() as load:
    aiter_mla = load("atom.model_ops.attentions.aiter_mla")
    indexer_forward = load("atom.model_ops.indexer.indexer_forward")

split_of = aiter_mla.AiterMLAMetadataBuilder._prefill_fp4_row_split


class _Stop(Exception):
    pass


def _shares(monkeypatch, rows, world):
    out = []
    for rank in range(world):
        # The builder imports get_tp_group at call time; hand it this rank.
        monkeypatch.setitem(
            sys.modules,
            "aiter.dist.parallel_state",
            SimpleNamespace(
                get_tp_group=lambda rank=rank: SimpleNamespace(rank_in_group=rank)
            ),
        )
        builder = SimpleNamespace(_index_prefill_tp_world=world)
        out.append(split_of(builder, rows, dcp_split=None))
    return out


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("rows", [1, 7, 8, 9, 2047, 16384])
def test_tp_shares_tile_the_rows_in_place(monkeypatch, rows, world):
    shares = _shares(monkeypatch, rows, world)
    covered = []
    for rank, split in enumerate(shares):
        assert split.group == "tp" and split.world == world
        assert not split.stripe
        assert split.slot == rank * split.stride
        if split.end > split.first:
            # The gather puts this rank's slot at rank * stride: row i at row i.
            assert split.first == split.slot
        covered.extend(range(split.first, split.end))
    assert covered == list(range(rows))
    assert world * shares[0].stride >= rows


def test_no_split_keeps_the_split_it_was_handed():
    handed = object()
    builder = SimpleNamespace(_index_prefill_tp_world=1)
    assert split_of(builder, 16384, dcp_split=handed) is handed


def _gate(monkeypatch, *, fp4=True, kpool=1, dcp=1):
    """The builder's split width for one indexer, and what it asked the run
    (`tp_indexer_qsplit_world`, stood in as a TP-8 run that splits)."""
    asked = []

    def tp_world(config, **kwargs):
        asked.append((config, kwargs))
        return 8

    monkeypatch.setattr(aiter_mla, "tp_indexer_qsplit_world", tp_world)
    builder = SimpleNamespace(_indexer_fp4=fp4, index_kpool=kpool, dcp_world_size=dcp)
    config = object()
    world = aiter_mla.AiterMLAMetadataBuilder._prefill_indexer_tp_world(builder, config)
    return world, asked, config


def test_fp4_indexer_takes_the_run_s_split_width(monkeypatch):
    world, asked, config = _gate(monkeypatch)
    assert world == 8
    # Always on, its DCP width the builder's, and no gfx1250 OPUS carve-out:
    # `fp4_rows` bands this rank's rows on every layout.
    assert asked == [(config, {"dcp": 1, "enabled": True, "gfx1250_opus": False})]


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"fp4": False}, id="fp8-index"),
        pytest.param({"kpool": 4}, id="pooled-indexer"),
        pytest.param({"dcp": 2}, id="dcp"),
    ],
)
def test_no_split_outside_the_fp4_unpooled_dcp1_indexer(monkeypatch, kwargs):
    world, asked, _ = _gate(monkeypatch, **kwargs)
    assert world == 1
    assert asked == []


def _construct(monkeypatch, width):
    """Run `AiterMLAMetadataBuilder.__init__` for an FP4 indexer through the
    split's startup and stop on the line after it, the run's split width
    stood in. The base builder's __init__ pins host buffers, which a CPU
    runner cannot, and the decode width and launch storages are not this
    file's."""
    asked, warmed, group = [], [], object()

    def base_init(self, runner):
        self.model_runner = runner
        self.max_bs = runner.max_bs
        self.max_num_batched_tokens = 64
        self.num_attention_heads = 16
        self.device = "cpu"

    def tp_world(config, **kwargs):
        asked.append(config)
        return width

    def stop(*args, **kwargs):
        raise _Stop

    for name in (
        "ATOM_MLA_PAGE_SIZE",
        "ATOM_MLA_KV_SHUFFLED",
        "ATOM_USE_TRITON_MLA",
        "ATOM_USE_TRITON_MLA_SHUFFLE_KV",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(aiter_mla.CommonAttentionBuilder, "__init__", base_init)
    monkeypatch.setattr(aiter_mla, "mla_dense_min_query_heads", lambda *a: 16)
    monkeypatch.setattr(aiter_mla, "mla_kernel_num_heads", lambda heads, floor: 16)
    monkeypatch.setattr(aiter_mla, "sparse_indexer_fp4_enabled", lambda *a, **k: True)
    monkeypatch.setattr(aiter_mla, "Fp4LaunchStorages", lambda *a: None)
    monkeypatch.setattr(aiter_mla, "kv_cache_torch_dtype", lambda dtype: torch.uint8)
    monkeypatch.setattr(aiter_mla, "get_dcp_world_size", lambda: 1)
    monkeypatch.setattr(aiter_mla, "get_dcp_rank", lambda: 0)
    monkeypatch.setattr(aiter_mla, "tp_indexer_qsplit_world", tp_world)
    monkeypatch.setattr(
        aiter_mla, "warm_qsplit_gather", lambda *args: warmed.append(args)
    )
    # The builder imports get_tp_group at call time.
    monkeypatch.setitem(
        sys.modules,
        "aiter.dist.parallel_state",
        SimpleNamespace(get_tp_group=lambda: group),
    )
    # Read on the line after the split's startup: nothing past it is needed.
    monkeypatch.setattr(aiter_mla, "sparse_prefill_kv_granularity", stop)
    config = SimpleNamespace(
        hf_config=SimpleNamespace(index_topk=2048, index_kpool=1, index_n_heads=32),
        index_cache_dtype="fp4",
        kv_cache_dtype="fp8",
    )
    runner = SimpleNamespace(
        config=config,
        max_bs=4,
        block_size=64,
        kv_cache_dtype="fp8",
        has_mla_indexer=True,
    )
    builder = object.__new__(aiter_mla.AiterMLAMetadataBuilder)
    with pytest.raises(_Stop):
        builder.__init__(runner)
    assert asked == [config]
    return builder, warmed, group


@pytest.mark.parametrize("width", [1, 2, 8])
def test_the_builder_warms_the_split_s_gather_only_when_it_splits(monkeypatch, width):
    """The constructor takes the run's split width and, when it splits, warms
    the TP all-gather at that width before the memory profile, so RCCL's first
    all-gather allocation lands inside the KV budget. A run that does not
    split never gathers: the gather is a collective."""
    builder, warmed, group = _construct(monkeypatch, width)
    assert builder._index_prefill_tp_world == width
    assert warmed == ([(group, width, "cpu")] if width > 1 else [])


def test_fp4_prefill_rows_take_the_tp_split(monkeypatch):
    """`_finish_prefill_index_rows` hands the FP4 prefill the split
    `_prefill_fp4_row_split` returns for the step's rows."""
    rows, seen = 37, {}

    def row_split(n, dcp_split):
        seen["row_split"] = (n, dcp_split)
        return "tp split"

    def fp4_rows(ends, width, metadata, cu_seqlens_q, max_seqlen_q, split):
        seen["split"] = split
        return "index rows"

    builder = SimpleNamespace(
        index_kpool=1,
        _indexer_fp4=True,
        dcp_rank=0,
        dcp_world_size=1,
        model_runner=SimpleNamespace(
            forward_vars={"index_row_ends": SimpleNamespace(gpu=torch.arange(rows))}
        ),
        _prefill_fp4_row_split=row_split,
        _prefill_fp4_rows=fp4_rows,
    )
    metadata = SimpleNamespace(cu_seqlens_q=torch.arange(4), max_seqlen_q=rows)
    staged = SimpleNamespace(query_starts=None, rows=rows, width=128)
    aiter_mla.AiterMLAMetadataBuilder._finish_prefill_index_rows(
        builder,
        metadata,
        3,
        staged,
        total_kv=0,
        prefix="",
        split=aiter_mla.RowSplit.of(rows, 0, 1),
    )
    assert seen["row_split"] == (rows, aiter_mla.RowSplit.of(rows, 0, 1))
    assert seen["split"] == "tp split"
    assert metadata.index_rows == "index rows"


@pytest.mark.parametrize(
    "rows, out_rows",
    [
        pytest.param(1, 8, id="fewer-rows-than-tp"),
        pytest.param(9, 16, id="rows-not-a-multiple-of-tp"),
        pytest.param(16, 16, id="rows-a-multiple-of-tp"),
    ],
)
def test_topk_buffer_holds_the_gathered_rows(monkeypatch, rows, out_rows):
    """`sparse_attn_indexer` hands the scorer a top-k buffer of the rows the
    split's all-gather writes (`IndexRows.out_rows`, at TP 8 up to 7 past the
    step's rows); a buffer of the step's rows alone would hand the gather a
    short slice whenever the rows do not divide by TP. The allocation follows
    every scoring path; the FP8 one needs the fewest stand-ins."""
    f, seen, topk = indexer_forward, {}, 8

    def score_topk(*args, out, **kwargs):
        seen["out"] = out
        raise _Stop

    monkeypatch.setattr(f, "score_topk", score_topk)
    monkeypatch.setattr(f, "get_dcp_world_size", lambda: 1)
    monkeypatch.setattr(f, "pcp_is_enabled", lambda: False)
    monkeypatch.setattr(f, "indexer_k_quant_and_cache", lambda *a, **kw: None)
    monkeypatch.setattr(f, "_index_cache", lambda *a: None)
    indexer = SimpleNamespace(
        _indexer_fp4=False,
        use_nope_cache_fusion=False,
        _index_cache_layout=None,
        exchange_stream=None,
    )
    monkeypatch.setattr(
        f,
        "get_current_atom_config",
        lambda: SimpleNamespace(
            kv_cache_block_size=16,
            dcp_config=SimpleNamespace(interleave_size=1),
            compilation_config=SimpleNamespace(static_forward_context={"idx": indexer}),
        ),
    )
    metadata = SimpleNamespace(
        slot_mapping=None,
        run_sparse=True,
        index_rows=SimpleNamespace(out_rows=out_rows),
        dcp_sparse_prefill_kv=None,
    )
    monkeypatch.setattr(
        f,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata=metadata,
            context=SimpleNamespace(is_dummy_run=False, is_prefill=True),
            tr_graph=None,
        ),
    )
    args = dict.fromkeys(inspect.signature(f.sparse_attn_indexer).parameters)
    args.update(
        hidden_states=torch.zeros(rows, 8),
        k_cache_prefix="idx.k_cache",
        kv_cache=torch.zeros(1, 16, 4),
        topk_tokens=topk,
        use_qk_rope_cache_fusion=False,
    )
    with pytest.raises(_Stop):
        f.sparse_attn_indexer(**args)
    assert seen["out"].shape == (out_rows, topk)
