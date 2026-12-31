# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3 NVFP4 sparse K/V pool: what a prefill and a decode step hand the
selector and the paged decode. AITER, Triton and the selector are stand-ins."""

from types import SimpleNamespace

import pytest
import torch

from tests.aiter_stub import atom_without_aiter

HEADS, KV_HEADS, D, TOPK = 32, 2, 128, 16
SCALE = D**-0.5


@pytest.fixture(scope="module")
def mods():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            mha=load("atom.model_ops.attention_mha"),
            topk=load("atom.model_ops.minimax_m3.index_topk"),
            attn=load("atom.model_ops.minimax_m3.sparse_attn_nvfp4"),
        )


@pytest.fixture
def step(mods, monkeypatch):
    """Run one step of a pool layer; returns its output and what was called."""

    def run(mode, rows, bucket, quantized=False):
        impl = mods.mha.SparseMHAPagedAttentionImpl.__new__(
            mods.mha.SparseMHAPagedAttentionImpl
        )
        torch.nn.Module.__init__(impl)
        impl.__dict__.update(
            layer_num=3, scale=SCALE, topk=TOPK, init_blocks=0, local_blocks=1,
            num_heads=HEADS, num_kv_heads=KV_HEADS, head_dim=D,
            kv_cache_dtype="fp8", index_cache_dtype="fp8", kv_nvfp4=True,
            skip_index_topk=False, index_topk_cache_state=None,
            indexer_cp_group=None, index_cache=None, _select_page_kwargs={},
            _index_q=torch.zeros(bucket, KV_HEADS, D),
        )  # fmt: skip
        monkeypatch.setattr(impl, "_index_scorer", lambda _md: None, raising=False)
        ids = torch.zeros(KV_HEADS, rows, TOPK, dtype=torch.int32)
        table = torch.zeros(rows * KV_HEADS, TOPK, dtype=torch.int32)
        ctx = torch.ones(rows * KV_HEADS, dtype=torch.int32)
        seen = {}

        def select(*_args, **kwargs):
            seen["select"] = kwargs
            return ids, table, ctx

        def attend(*args):
            seen["attend"] = args
            return args[0] + 1

        monkeypatch.setattr(mods.topk, "minimax_m3_index_topk", select)
        monkeypatch.setattr(mods.topk, "minimax_m3_index_topk_decode", select)
        monkeypatch.setattr(mods.attn, "_flydsl_attention", attend)
        seq_lens = torch.full((rows,), 300, dtype=torch.int32)
        md = SimpleNamespace(
            block_table=torch.zeros(rows, 4, dtype=torch.int32), seq_lens=seq_lens,
            max_query_len=1, max_seq_len=300, context_lens=seq_lens - 1,
            cu_seqlens_q=torch.arange(rows + 1), qo_indptr=torch.arange(rows),
        )  # fmt: skip
        ctx_md = SimpleNamespace(
            attn_metadata=SimpleNamespace(
                sparse_attention_metadata=SimpleNamespace(
                    prefill=md, decode=md, max_seq_len=300, n_valid_column_per_row=None
                )
            )
        )
        q = torch.randn(bucket, HEADS, D, dtype=torch.bfloat16)
        caches = [torch.empty(0) for _ in range(4)]  # k, v, k_scale, v_scale
        out = None
        if quantized:
            out = (torch.zeros(bucket, HEADS * D), torch.zeros(bucket, 1))
        got = getattr(impl, f"_sparse_{mode}")(
            q, None, q, *caches, ctx_md, *(out or ())
        )
        return SimpleNamespace(
            q=q, got=got, caches=caches, table=table, ctx=ctx, md=md, out=out, **seen
        )

    return run


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_the_attention_reads_the_table_the_selector_emits(step, mode):
    r = step(mode, rows=6, bucket=6)
    assert r.select["emit_sparse_block_table"] is True
    assert r.select["pages_per_block"] == r.select["block_page_stride"] == 1
    q, k, k_scale, v, v_scale, table, ctx, scale, step_owner, cache_owner = r.attend[
        :10
    ]
    assert torch.equal(q, r.q) and scale == SCALE
    want_k, want_v, want_ks, want_vs = r.caches
    assert (k is want_k, v is want_v) == (True, True)
    assert (k_scale is want_ks, v_scale is want_vs) == (True, True)
    assert table is r.table and ctx is r.ctx
    # the tail block is forced: one plan refresh a step
    assert step_owner is r.md and cache_owner is (r.md if mode == "prefill" else None)
    # a prefill row is one task; a decode row keeps the split
    assert r.attend[12] is (mode == "prefill")
    assert torch.equal(r.got, r.q + 1)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_rows_past_the_step_are_zero(step, mode):
    r = step(mode, rows=6, bucket=8)
    assert r.attend[0].shape[0] == 6 and r.got.shape == r.q.shape
    assert torch.equal(r.got[:6], r.q[:6] + 1) and not r.got[6:].any()


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_an_fp8_output_takes_the_whole_bucket(step, mode):
    r = step(mode, rows=6, bucket=8, quantized=True)
    assert r.attend[10] is r.out[0] and r.attend[11] is r.out[1]
    assert r.got.data_ptr() == r.out[0].data_ptr()
