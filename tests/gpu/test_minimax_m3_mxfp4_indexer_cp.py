# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Indexer-only CP over MiniMax-M3's MXFP4 index cache.

Each CP rank scores every index head over its 1/P of the blocks with aiter's MXFP4
decode scorer (`indexer_context_scores_fp4`), keeps its shard's top-k, and the
rank owning head h merges every shard's head-h candidates. The wiring tests here
launch no kernel: which scorer the CP decode runs, the page geometry its merge
emits, and the builder's shard. The gfx950 test runs the four ranks in one process,
the exchange done by indexing, and pins the selection itself: the merged top-k,
sparse block table and context equal the native TP selector's for the same head,
bit for bit.

The wiring that needs no GPU (the shard's map, bound and workspace, what the scorer
is handed and refuses, and that the installed aiter's signatures take those calls)
is tests/compile_only/test_minimax_m3_mxfp4_indexer_cp.py; it imports `_config` and
the case constants from here.
"""

import types

import pytest
import torch

from atom.model_ops.minimax_m3.mxfp4_pages import PAGE_BYTES

gfx950 = pytest.mark.arch("gfx950")

WORLD, BOUND, PREFILL_ROWS = 4, 63, 40
TOPK, DIM = 16, 128
SM_SCALE = DIM**-0.5


def _config(max_model_len=BOUND * 128, max_num_batched_tokens=PREFILL_ROWS):
    return types.SimpleNamespace(
        max_model_len=max_model_len,
        max_num_batched_tokens=max_num_batched_tokens,
        index_cache_dtype="fp4",
        enable_tbo=False,
        enable_tbo_decode=False,
    )


# ─────────────────────────────────────────────────────────────── wiring ──


@pytest.mark.parametrize("mailbox", [False, True])
@pytest.mark.parametrize(
    "index_dtype,kv_dtype",
    [("fp4", "fp4"), ("fp4", "fp8"), ("fp8", "fp8"), ("nvfp4", "nvfp4")],
)
def test_the_cp_decode_runs_the_index_caches_scorer_and_the_kvs_geometry(
    monkeypatch, index_dtype, kv_dtype, mailbox
):
    """An FP4 index scores with the step's record, any other index cache with the
    Triton scorer; the merge emits the KV's page geometry, as the TP selector does
    (one page-128 page a block for the MXFP4 KV, the page-16 defaults otherwise, no
    sparse block table for the NVFP4 KV), and so does the fused mailbox kernel when
    a mailbox is open."""
    from atom.distributed import indexer_cp
    from atom.model_ops import attention_mha
    from atom.model_ops.minimax_m3 import indexer_candidate_exchange as exchange
    from atom.model_ops.minimax_m3 import indexer_context_parallel as icp

    calls = []

    def double(name, result):
        def fn(*args, **kwargs):
            calls.append((name, args, kwargs))
            return result

        return fn

    scores = types.SimpleNamespace(shape=(WORLD, 2, 3))
    monkeypatch.setattr(icp, "indexer_context_scores", double("triton", scores))
    monkeypatch.setattr(icp, "indexer_context_scores_fp4", double("mxfp4", scores))
    monkeypatch.setattr(exchange, "local_candidate_keys", double("local", "keys"))
    monkeypatch.setattr(indexer_cp, "exchange_candidates", double("exchange", "all"))
    monkeypatch.setattr(exchange, "merge_candidate_keys", double("merge", (1, 2, 3)))
    box = types.SimpleNamespace(fits=lambda *shape: True) if mailbox else None
    monkeypatch.setattr(indexer_cp, "candidate_mailbox", lambda: box)
    fused = double("fused", (1, 2, 3))
    monkeypatch.setattr(exchange, "select_exchanged_candidates", fused)

    impl = object.__new__(attention_mha.SparseMHAPagedAttentionImpl)
    impl.index_cache_dtype, impl.kv_cache_dtype = index_dtype, kv_dtype
    impl.index_cache, impl.scale = "cache", 0.5
    impl.indexer_cp_rank, impl.indexer_cp_world = 1, WORLD
    impl.topk, impl.init_blocks, impl.local_blocks = TOPK, 0, 1
    page_kw = (
        {"pages_per_block": 1, "block_page_stride": 1} if kv_dtype == "fp4" else {}
    )
    impl._select_page_kwargs = page_kw
    record = object()
    md = types.SimpleNamespace(index_scorer=record)
    table = torch.zeros(2, 9, dtype=torch.int32)

    got = impl._cp_index_topk_decode(
        "q", table, "seq", 1000, 2, index_scorer=impl._index_scorer(md)
    )
    assert got == (1, 2, 3)
    scorer = "mxfp4" if index_dtype in ("fp4", "nvfp4") else "triton"
    select_kw = {**page_kw, "emit_sparse_block_table": kv_dtype != "nvfp4"}
    if mailbox:
        assert [c[0] for c in calls] == [scorer, "fused"]
        assert calls[1][1][9] is box and calls[1][2] == select_kw
        return
    assert [c[0] for c in calls] == [scorer, "local", "exchange", "merge"]
    args = calls[0][1]
    if scorer == "mxfp4":
        assert args[:2] == ("q", "cache") and args[2] is table
        assert args[3:] == ("seq", 1000, 2, 0.5, record)
    else:
        assert args[3:] == ("seq", 1000, 1, WORLD, 2, 0.5)
    # the merge reads the exchanged keys with the KV's page geometry; the local
    # top-k knows the global block count, off the table
    assert calls[1][1] == (scores, "seq", TOPK, 1, WORLD, 2, 9, 0, 1)
    assert calls[3][1][0] == "all" and calls[3][2] == select_kw


@pytest.mark.parametrize("enabled", [False, True])
def test_the_builder_sizes_the_scorer_for_this_ranks_shard(monkeypatch, enabled):
    """The builder hands `allocate_index_scorers` this rank's indexer-CP shard,
    ``(1, 0)`` without CP."""
    from atom.distributed import indexer_cp
    from atom.model_ops.attentions import aiter_attention

    monkeypatch.setattr(indexer_cp, "indexer_cp_enabled", lambda: enabled)
    monkeypatch.setattr(indexer_cp, "get_indexer_cp_world_size", lambda: WORLD)
    monkeypatch.setattr(indexer_cp, "get_indexer_cp_rank", lambda: 2)
    shard = aiter_attention.AiterAttentionMetadataBuilder._index_cp_shard()
    assert shard == ((WORLD, 2) if enabled else (1, 0))


# ─────────────────────────────────────────────────────────── selection ──


def make_case(batch, S, seed, max_len, fp8_q):
    g = torch.Generator(device="cuda").manual_seed(seed)
    seq = torch.randint(S + 1, max_len, (batch,), device="cuda", generator=g)
    seq[0] = max_len  # one full-length request
    blocks = -(-max_len // 128)
    pages = batch * blocks + 3
    cache = torch.randint(
        0, 256, (pages, PAGE_BYTES), device="cuda", generator=g, dtype=torch.uint8
    )
    # e8m0 bytes within 2^-2..2^2 of unity, as a quantized activation's are
    d = cache.view(pages, 1, PAGE_BYTES)[:, :, 8192:]
    d.copy_(
        torch.randint(125, 130, d.shape, device="cuda", generator=g).to(torch.uint8)
    )
    table = torch.stack(
        [
            torch.randperm(pages, device="cuda", generator=g)[:blocks]
            for _ in range(batch)
        ]
    ).to(torch.int32)
    q = torch.randn(batch * S, WORLD, DIM, device="cuda", generator=g) * 0.7
    q = q.to(torch.float8_e4m3fn) if fp8_q else q.to(torch.bfloat16)
    return cache, table, seq.to(torch.int32), q


def _step_record(table, seq, S, cp):
    """This rank's builder record and the step's map built from it, as the builder
    and `make_sparse_decode_metadata` make them, the workspace filled with values no
    selection may depend on."""
    from atom.model_ops.minimax_m3.index_buffers import allocate_index_scorers
    from atom.model_ops.minimax_m3.sparse_attn import make_sparse_decode_metadata

    batch, blocks = table.shape
    record = allocate_index_scorers(
        _config(blocks * 128, 1),
        "cuda",
        max_bs=batch,
        max_qlen=S,
        num_idx_heads=1,
        cp=cp,
    )[""]
    flat = record.scores.logits(1, record.scores.capacity)
    junk = torch.tensor(
        [float("nan"), float("inf"), -float("inf"), 3e38], device="cuda"
    )
    flat.copy_(junk[torch.randint(0, 4, flat.shape, device="cuda")])
    return make_sparse_decode_metadata(
        seq_lens=seq,
        block_table=table,
        slot_mapping=torch.zeros(batch * S, dtype=torch.int64, device="cuda"),
        max_seq_len=blocks * 128,
        num_idx_heads=1,
        max_query_len=S,
        index_scorer=record,
    ).index_scorer


def native_head(cache, table, seq, q, S, head, forced, page_kw):
    from atom.model_ops.minimax_m3.index_topk import minimax_m3_index_topk_decode

    return minimax_m3_index_topk_decode(
        q[:, head : head + 1].contiguous(), cache, table, seq, int(seq.max()), TOPK,
        *forced, 1, SM_SCALE, emit_sparse_block_table=True, max_query_len=S,
        index_scorer=_step_record(table, seq, S, (1, 0)), **page_kw,
    )  # fmt: skip


def cp_shard_keys(cache, table, seq, q, S, rank, forced):
    from atom.model_ops.minimax_m3.indexer_candidate_exchange import (
        local_candidate_keys,
    )
    from atom.model_ops.minimax_m3.indexer_context_parallel import (
        indexer_context_scores_fp4,
    )

    record = _step_record(table, seq, S, (WORLD, rank))
    scores = indexer_context_scores_fp4(
        q, cache, table, seq, int(seq.max()), S, SM_SCALE, record
    )
    return local_candidate_keys(
        scores, seq, TOPK, rank, WORLD, S, table.shape[1], *forced
    )


@gfx950
# 16-pages a block: 1 for the MXFP4 KV, 8 for the page-16 SHUFFLE KV an index-only
# MXFP4 run keeps
@pytest.mark.parametrize("ppb", [1, 8])
@pytest.mark.parametrize("forced", [(0, 1), (1, 1)])
@pytest.mark.parametrize(
    "batch,S,max_len,fp8_q",
    [
        (1, 8, 128 * 70, True),
        (5, 8, 128 * 70, True),
        (17, 8, 128 * 300 + 77, True),  # 301 blocks: shards of 76, 75, 75, 75
        (6, 1, 128 * 41, False),
    ],
)
def test_cp_selection_equals_native(batch, S, max_len, fp8_q, forced, ppb):
    from atom.model_ops.minimax_m3.indexer_candidate_exchange import (
        merge_candidate_keys,
    )

    page_kw = {"pages_per_block": ppb, "block_page_stride": ppb}
    cache, table, seq, q = make_case(batch, S, batch * 100 + S, max_len, fp8_q)
    shard_keys = [
        cp_shard_keys(cache, table, seq, q, S, rank, forced) for rank in range(WORLD)
    ]
    for head in range(WORLD):
        want = native_head(cache, table, seq, q, S, head, forced, page_kw)
        got = merge_candidate_keys(
            torch.stack([keys[head] for keys in shard_keys]), table, seq, TOPK,
            *forced, S, **page_kw,
        )  # fmt: skip
        for name, g, w in zip(("top-k", "sparse block table", "ctx"), got, want):
            assert torch.equal(g, w), f"head {head} {name}"
