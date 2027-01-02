# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which requests the sparse decode runs, under the MXFP4 index cache and the others
(CPU; the scorer's buffers are in
tests/compile_only/test_minimax_m3_mxfp4_decode_batch.py, the caller-owned output
of the MXFP4 sparse decode in tests/gpu/test_minimax_m3_mxfp4_decode_batch.py, the
scorer itself in
tests/gpu/test_minimax_m3_mxfp4_index.py)."""

import types

import pytest
import torch
from aiter_stub import atom_without_aiter

HEADS = 2


@pytest.fixture
def load():
    with atom_without_aiter() as load:
        yield load


@pytest.fixture
def mod(load):
    return load("atom.model_ops.attentions.aiter_attention")


@pytest.mark.parametrize(
    "phase,indexer_cp", [("decode", False), ("decode", True), ("prefill", False)]
)
@pytest.mark.parametrize(
    "kv,index,fp8_out",
    [("fp4", "fp4", False), ("fp8", "fp4", False), ("fp8", "fp8", False)]
    + [("fp8", "fp4", True), ("fp8", "fp8", True)],
)
@pytest.mark.parametrize("q_rows", [6, 12])  # exactly the metadata's rows / padded
def test_the_sparse_attention_runs_only_the_rows_the_metadata_covers(
    load, monkeypatch, phase, indexer_cp, kv, index, fp8_out, q_rows
):
    """A decode (under indexer CP too) and a prefill, with any index cache, give the
    scorer, selector and attention the rows the metadata covers; the pad rows past them
    (a DP decode's, a prefill's token-graph bucket) are never read and the output is
    zero there. An FP8 output (an FP8 KV only) goes whole to its own PA, which writes
    its pad rows, and is what the impl returns."""
    attention_mha = load("atom.model_ops.attention_mha")
    index_topk = load("atom.model_ops.minimax_m3.index_topk")
    sparse_attn = load("atom.model_ops.minimax_m3.sparse_attn")

    batch, mq, heads = 3, 2, 1
    rows = batch * mq
    seen = {}

    def topk(idx_q, cache, block_table, *a, **kw):
        seq_lens = a[0] if phase == "decode" else a[1]
        seen["scorer"] = (idx_q.shape[0], seq_lens.shape[0], block_table.shape[0])
        n = idx_q.shape[0] * heads
        return (
            torch.zeros(heads, idx_q.shape[0], 2, dtype=torch.int32),
            torch.zeros(n, 2, dtype=torch.int32),
            torch.zeros(n, dtype=torch.int32),
        )

    def attend_fp4(q, k_cache, v_cache, sparse_bt, sparse_ctx, *a, **kw):
        seen["attend"] = q.shape[0]
        kw["out"].fill_(1)  # in place; the pad rows past it stay the caller's

    def attend_fp8(q, k_cache, v_cache, topk_idx, bt, *a, **kw):
        seen["attend"] = q.shape[0]
        (a[3] if phase == "decode" else a[5]).fill_(1)

    def attend_fp8_out(q, *a, **kw):
        seen["attend"], out_q = q.shape[0], a[8]
        seen["fp8 rows"] = out_q.shape[0]
        out_q[: q.shape[0]].fill_(1)  # q's rows, then the pad rows it zeroes
        out_q[q.shape[0] :].zero_()

    monkeypatch.setattr(
        index_topk, f"minimax_m3_index_topk{'_decode' * (phase == 'decode')}", topk
    )
    monkeypatch.setattr(sparse_attn, f"minimax_m3_sparse_attn_{phase}_asm", attend_fp8)
    monkeypatch.setattr(sparse_attn, "sparse_pa_fp8_per_row", attend_fp8_out)
    layer = object.__new__(attention_mha.SparseMHAPagedAttentionImpl)
    torch.nn.Module.__init__(layer)
    layer.kv_cache_dtype, layer.index_cache_dtype = kv, index
    layer._sparse_pa_mxfp4, layer._select_page_kwargs = attend_fp4, {}
    layer.skip_index_topk, layer.index_topk_cache_state = False, {}
    layer.indexer_cp_group = object() if indexer_cp else None
    layer._cp_index_topk_decode = lambda idx_q, bt, sl, *a, **kw: topk(idx_q, 0, bt, sl)
    layer.topk, layer.init_blocks, layer.local_blocks = 2, 1, 0
    layer.num_kv_heads, layer.scale = 1, 1.0
    layer.index_cache, layer.layer_num, layer.sparse_layer_ordinal = None, 0, 0
    layer._index_q, layer._index_q_cache_key_info = torch.zeros(q_rows, heads, 8), None

    seq = torch.zeros(batch, dtype=torch.int32)
    table = torch.zeros(batch, 4, dtype=torch.int32)
    cover = torch.arange(batch * mq, dtype=torch.int32)
    md = types.SimpleNamespace(
        max_seq_len=100,
        n_valid_column_per_row=None,
        index_scorer=object() if index == "fp4" else None,
        decode=types.SimpleNamespace(seq_lens=seq, block_table=table, max_query_len=mq),
        prefill=types.SimpleNamespace(
            cu_seqlens_q=torch.arange(batch + 1, dtype=torch.int32) * mq,
            seq_lens=seq, context_lens=seq, block_table=table, max_query_len=mq,
            max_seq_len=100, qo_indptr=cover,
        ),
    )  # fmt: skip
    ctx = types.SimpleNamespace(
        attn_metadata=types.SimpleNamespace(sparse_attention_metadata=md)
    )
    q = v = torch.zeros(q_rows, 4, 8)
    fp8 = {}
    if fp8_out:
        # a sentinel, so the zero pad rows below are the PA's own writes
        fp8 = {"quantized_output": torch.full_like(q, 7), "output_scale": q[:, 0, :1]}
    out = getattr(layer, f"_sparse_{phase}")(
        q, None, v, None, None, None, None, ctx, **fp8
    )
    assert out.shape == q.shape
    if fp8_out:
        assert out.data_ptr() == fp8["quantized_output"].data_ptr()
        assert seen["fp8 rows"] == q_rows
    assert seen["scorer"] == (rows, batch, batch) and seen["attend"] == rows
    assert (out[:rows] == 1).all() and (out[rows:] == 0).all()


@pytest.mark.parametrize(
    "mxfp4, scheduled, rows, q, ubatches, want",
    [
        (True, 3, 24, 8, None, 3),  # a DP step padded past its requests: rows decide
        (False, 3, 24, 8, None, 3),  # with any index cache
        (False, 8, 16, 2, None, 8),  # a unified step keeps the whole batch
        (True, 9, 24, 8, None, ValueError),  # fewer rows than scheduled: refused
        (False, 9, 24, 8, None, ValueError),  # with any index cache
        (True, 8, 8, 1, [1, 2], "split"),  # a split decode builds no whole-batch scorer
    ],
)
def test_the_decode_row_rule_and_the_mxfp4_split_step(
    mod, monkeypatch, mxfp4, scheduled, rows, q, ubatches, want
):
    running_bs = 8
    seen = []
    monkeypatch.setattr(
        mod, "make_sparse_decode_metadata", lambda **kw: seen.append(kw)
    )
    monkeypatch.setattr(mod, "kv_indices_generate_triton", lambda *a: None)
    base = mod.AiterAttentionMetadataBuilder.__mro__[1]
    monkeypatch.setattr(base, "finish_decode", lambda self, *a: None)
    b = object.__new__(mod.AiterAttentionMetadataBuilder)
    record = object()
    b._index_scorers = {"": record} if mxfp4 else {}
    b._num_idx_heads, b.block_size, b.block_ratio = HEADS, 128, 1
    b.refresh_flydsl_plan = lambda *_a, **_k: None
    b._get_sparse_attention_block_tables = lambda bt, sl, bs: bt
    b._n_valid_column_per_row_buffer = lambda: None
    b._has_sparse_attention, b.device, b.max_bs = True, "cpu", 16
    b._dense_metadata_read = True
    b.max_num_blocks_per_seq = b.block_table_cols = 4
    b.model_runner = types.SimpleNamespace(
        forward_vars={}, config=types.SimpleNamespace()
    )
    attn = types.SimpleNamespace(
        max_seqlen_k=8,
        block_tables=torch.zeros(running_bs, 4),
        context_lens=torch.zeros(running_bs),
        slot_mapping=torch.zeros(running_bs),
        kv_indices=None,
        kv_indptr=None,
        ubatches=ubatches,
    )
    batch = types.SimpleNamespace(total_seqs_num_decode=scheduled)
    if want is ValueError:
        with pytest.raises(ValueError, match="do not cover"):
            b.finish_decode(batch, attn, running_bs, rows, q)
        return
    b.finish_decode(batch, attn, running_bs, rows, q)
    if want == "split":  # each micro-batch has its own map; the whole batch's is unread
        assert seen[0]["index_scorer"] is None
    else:
        assert seen[0]["seq_lens"].shape[0] == want
        assert seen[0]["block_table"].shape[0] == want


@pytest.mark.parametrize(
    "model,drafter,read",
    [
        (False, None, False),  # no layer reads them, no drafter
        (False, False, False),  # a drafter that builds its own (DSpark)
        (False, True, True),  # a drafter that reads the target's (EAGLE)
        (True, None, True),
        (None, None, True),  # a model that does not say reads them
    ],
)
def test_dense_metadata_has_a_reader(mod, model, drafter, read):
    ns = types.SimpleNamespace
    model = ns() if model is None else ns(reads_dense_metadata=model)
    drafter = None if drafter is None else ns(reads_dense_metadata=drafter)
    assert mod._dense_metadata_read(ns(model=model, drafter=drafter)) is read


@pytest.mark.parametrize("read", [True, False, None])  # None: left at the default
def test_steps_skip_the_unread_dense_metadata(mod, monkeypatch, read):
    calls = []
    monkeypatch.setattr(
        mod, "kv_indices_generate_triton", lambda *a: calls.append("kv_indices")
    )
    base = mod.AiterAttentionMetadataBuilder.__mro__[1]
    monkeypatch.setattr(base, "finish_decode", lambda self, *a: None)
    monkeypatch.setattr(base, "finish_ubatch", lambda self, *a: calls.append("ub"))
    b = object.__new__(mod.AiterAttentionMetadataBuilder)
    b.block_size, b.block_ratio, b._has_sparse_attention = 128, 1, False
    if read is not None:
        b._dense_metadata_read = read
    b.refresh_flydsl_plan = lambda *a: calls.append("plan")
    attn = types.SimpleNamespace(
        max_seqlen_k=8,
        block_tables=None,
        kv_indices=None,
        kv_indptr=None,
        context_lens=None,
    )
    b.finish_decode(None, attn, 8, 8, 1)
    b.finish_ubatch(0, types.SimpleNamespace(running_bs=4), attn, 1)
    assert calls == ([] if read is False else ["kv_indices", "plan", "ub"])
    attn.context_lens = torch.tensor([3, 2, 0], dtype=torch.int32)
    for cached in (True, False):
        attn.has_cached, attn.total_kv, attn.batch_id_per_k_token = cached, 5, None
        b._finish_prefill_batch(None, attn)
        ids = attn.batch_id_per_k_token
        want = [0, 0, 0, 1, 1] if cached and read is not False else None
        assert (None if ids is None else ids.tolist()) == want


@pytest.mark.parametrize(
    "cls,freq,reads",
    [
        ("MiniMaxM3SparseForConditionalGenerationTextOnly", [1, 1, 1], False),  # M3.1
        ("MiniMaxM3SparseForCausalLM", [0, 1, 1], True),  # M3: a dense layer
    ],
)
def test_a_dense_m3_layer_reads_dense_metadata(load, monkeypatch, cls, freq, reads):
    m3, ns = load("atom.models.minimax_m3.model"), types.SimpleNamespace
    part = ns(make_empty_intermediate_tensors=None)
    monkeypatch.setattr(m3, "MiniMaxM3Model", lambda **kw: part)
    monkeypatch.setattr(m3, "MonoDecode", lambda *a: None)
    monkeypatch.setattr(m3, "get_pp_group", lambda: ns(is_last_rank=False))  # no head
    sparse = {"use_sparse_attention": True, "sparse_attention_freq": freq}
    config = ns(num_hidden_layers=3, sparse_attention_config=sparse)
    assert getattr(m3, cls)(ns(hf_config=config)).reads_dense_metadata is reads


def test_which_drafts_read_dense_metadata(load):
    eagle = load("atom.spec_decode.eagle_proposer").EagleProposer
    dspark = load("atom.spec_decode.dspark_proposer").DSparkProposer
    assert eagle.reads_dense_metadata and not dspark.reads_dense_metadata
