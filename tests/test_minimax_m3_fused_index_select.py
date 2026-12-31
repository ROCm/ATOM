# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``SparseMHAPagedAttentionImpl._fused_index_select``: when a decode step lets the NVFP4
attention select its own top-16 and when it keeps scorer + selector.
"""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter
from region_graph_stub import replayed_in_place


@pytest.fixture(scope="module")
def m():
    """The modules under test; on a host without a usable AITER (the CPU job)
    against its stand-ins, kept for the module's tests."""
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            attention_mha=load("atom.model_ops.attention_mha"),
            base=load("atom.model_ops.base_attention"),
            index_topk=load("atom.model_ops.minimax_m3.index_topk"),
            region_graph=load("atom.utils.region_graph"),
        )


def _impl(**kw):
    base = {
        # aiter's decode_select_supported enforces topk == 16 and the row window
        "_decode_select_supported": lambda rows, topk=16: topk == 16
        and 1 <= rows <= 256,
        "kv_cache_dtype": "nvfp4",
        "indexer_cp_group": None,
        "index_cache_dtype": "nvfp4",
        "topk": 16,
    }
    base.update(kw)
    return SimpleNamespace(**base)


def _md(nvfp4=True, scorer=True, max_seq_len=1000):
    return SimpleNamespace(
        index_scorer=SimpleNamespace(nvfp4=nvfp4) if scorer else None,
        max_seq_len=max_seq_len,
    )


@pytest.fixture
def aiter_with_select(monkeypatch, m):
    monkeypatch.setattr(m.attention_mha, "FP4_CACHE_DTYPES", ("fp4", "nvfp4"))


def _call(m, impl, rows, md):
    return m.attention_mha.SparseMHAPagedAttentionImpl._fused_index_select(
        impl, rows, md
    )


def test_taken(aiter_with_select, m):
    assert _call(m, _impl(), 64, _md())


@pytest.mark.parametrize(
    "impl_kw, md_kw, rows",
    [
        ({"kv_cache_dtype": "fp4"}, {}, 64),
        ({"indexer_cp_group": object()}, {}, 64),
        ({"index_cache_dtype": "bf16"}, {}, 64),
        ({"topk": 8}, {}, 64),
        ({}, {"nvfp4": False}, 64),
        ({}, {"scorer": False}, 64),
        ({}, {"max_seq_len": 0}, 64),  # an idle DP rank's eager decode
        ({}, {}, 512),
    ],
)
def test_refused(aiter_with_select, m, impl_kw, md_kw, rows):
    assert not _call(m, _impl(**impl_kw), rows, _md(**md_kw))


def _sparse_decode_layer(m, *, skip_index_topk):
    """A minimal ``SparseMHAPagedAttentionImpl`` for ``_sparse_decode``, NVFP4 / fused
    index select configured, no GPU op bound beyond what each test monkeypatches."""
    layer = object.__new__(m.attention_mha.SparseMHAPagedAttentionImpl)
    torch.nn.Module.__init__(layer)
    layer.kv_cache_dtype = layer.index_cache_dtype = "nvfp4"
    layer.indexer_cp_group = None
    # distinct pins, so a swapped or dropped one is caught
    layer.topk, layer.init_blocks, layer.local_blocks = 16, 1, 2
    layer.num_kv_heads, layer.scale = 1, 1.0
    layer.index_cache, layer.layer_num, layer.sparse_layer_ordinal = None, 0, 0
    layer.nvfp4_k_scale = layer.nvfp4_v_scale = None
    layer._decode_select_supported = lambda rows, topk=16: True
    layer.skip_index_topk = skip_index_topk
    layer.index_topk_cache_state = {}
    return layer


def _sparse_decode_ctx(rows):
    seq_lens = torch.zeros(rows, dtype=torch.int32)
    block_table = torch.zeros(rows, 4, dtype=torch.int32)
    md = SimpleNamespace(
        max_seq_len=100,
        n_valid_column_per_row=None,
        index_scorer=SimpleNamespace(nvfp4=True),
        decode=SimpleNamespace(
            seq_lens=seq_lens, block_table=block_table, max_query_len=1
        ),
    )
    return SimpleNamespace(attn_metadata=SimpleNamespace(sparse_attention_metadata=md))


def test_fused_decode_select_reaches_attention_and_is_replayed_by_a_skip_layer(
    monkeypatch, m
):
    """``_sparse_decode`` end to end with fusion taken: the Triton/aiter selector
    (``minimax_m3_index_topk_decode``) never runs, the scorer's output reaches
    attention as ``index_score``, and attention's own written-back indices are what a
    later skip-index layer (same step, ``skip_index_topk=True``) replays without
    rescoring -- the gap Copilot found (no test ran the fused branch end to end,
    github.com/ROCm/ATOM/pull/3785#discussion_r4703422658)."""
    rows, heads = 4, 1
    calls = {"score": 0, "select": 0, "attend": [], "kw": []}

    def score_decode(
        index_q, cache, block_table, seq_lens, max_seq_len, nkv, scale, mql, scorer
    ):
        calls["score"] += 1
        assert index_q.shape == (rows, heads, 8)
        return torch.full((nkv, rows), 3.0)

    def select_decode(*a, **kw):
        calls["select"] += 1
        raise AssertionError("the selector must not run when fusion is taken")

    def attend(q, k_cache, topk_idx, block_table, seq_lens, scale, *, out, **kw):
        calls["attend"].append(kw.get("index_score"))
        calls["kw"].append(kw)
        topk_idx.fill_(5)  # the kernel's own selection, written back for skip layers
        out.fill_(1)

    monkeypatch.setattr(m.index_topk, "minimax_m3_index_score_decode", score_decode)
    monkeypatch.setattr(m.index_topk, "minimax_m3_index_topk_decode", select_decode)
    # aiter's fused four-GPU top-16 declines the step: the scorer + in-attention
    # selection below (its taken case: the test after this one)
    monkeypatch.setattr(
        m.index_topk, "minimax_m3_index_split4_topk_decode", lambda *a, **kw: False
    )

    ctx = _sparse_decode_ctx(rows)
    q = torch.zeros(rows, heads, 8)

    producer = _sparse_decode_layer(m, skip_index_topk=False)
    producer._sparse_pa_nvfp4_decode = attend
    producer._index_q = torch.zeros(rows, heads, 8)
    # _sparse_decode clears `_index_q` to None at the end (the producer's own cue that
    # the index is consumed), so the shape/dtype/device a skip layer needs has to be
    # read off before the call, not after.
    producer_index_q_shape = tuple(producer._index_q.shape)
    producer_index_q_dtype = producer._index_q.dtype
    producer_index_q_device = producer._index_q.device
    producer._index_q_cache_key_info = None
    out1 = producer._sparse_decode(q, None, None, None, None, None, None, ctx)

    assert calls["score"] == 1 and calls["select"] == 0
    assert calls["attend"][0] is not None and bool((calls["attend"][0] == 3.0).all())
    assert bool((out1 == 1).all())
    # what the fused route forwards beside the scores: the step's context bound and
    # the layer's own pins (the harness's values, max_seq_len=100, pins 1 / 2)
    fused_kw = calls["kw"][0]
    assert fused_kw["index_max_seq_len"] == 100
    assert fused_kw["init_blocks"] == 1
    assert fused_kw["local_blocks"] == 2
    state = ctx.attn_metadata.sparse_attention_metadata._index_topk_cache_state
    cached_topk_idx = state["topk"]["value"][0]
    assert bool((cached_topk_idx == 5).all())  # attention's write-back, not garbage

    consumer = _sparse_decode_layer(m, skip_index_topk=True)

    def attend_consumer(
        q, k_cache, topk_idx, block_table, seq_lens, scale, *, out, **kw
    ):
        calls["attend"].append(kw.get("index_score"))
        calls["kw"].append(kw)
        assert (
            topk_idx.data_ptr() == cached_topk_idx.data_ptr()
        )  # replayed, not rebuilt
        out.fill_(1)

    consumer._sparse_pa_nvfp4_decode = attend_consumer
    consumer._index_q = None
    consumer._index_q_cache_key_info = (
        producer_index_q_shape,
        producer_index_q_dtype,
        producer_index_q_device,
    )
    out2 = consumer._sparse_decode(q, None, None, None, None, None, None, ctx)

    # no rescoring and no selector call on the replay
    assert calls["score"] == 1 and calls["select"] == 0
    assert calls["attend"][1] is None  # a plain replay: no index_score kwarg this time
    assert not {"index_max_seq_len", "init_blocks", "local_blocks"} & set(
        calls["kw"][1]
    )
    assert bool((out2 == 1).all())


def test_a_replayed_decode_writes_the_next_segments_buffer(monkeypatch, m):
    """The attention region over ``_sparse_decode``, recorded and replayed with
    ATOM_TOKEN_GRAPH_DIRECT_OUTPUT: the decode writes its output into the next
    segment's buffer, zeros in the pad rows."""
    rows, pads = 4, 2
    monkeypatch.setattr(
        m.index_topk, "minimax_m3_index_split4_topk_decode", lambda *a, **kw: True
    )
    layer = _sparse_decode_layer(m, skip_index_topk=False)
    layer._sparse_pa_nvfp4_decode = lambda *args, out, **kw: out.fill_(1)
    layer._index_q_cache_key_info = None

    def forward(query, **kw):  # the layer's, its cache write leaving the index query
        layer._index_q = torch.zeros(rows + pads, 1, 8)
        return layer._sparse_decode(query, *[None] * 6, _sparse_decode_ctx(rows))

    layers = {"0": SimpleNamespace(impl=SimpleNamespace(forward=forward))}
    config = SimpleNamespace(static_forward_context=layers)
    monkeypatch.setattr(
        m.base,
        "get_current_atom_config",
        lambda: SimpleNamespace(compilation_config=config),
    )
    q = torch.zeros(rows + pads, 1, 8)

    out = replayed_in_place(
        monkeypatch,
        m.region_graph,
        lambda: m.base._attention_region(q, *[None] * 4, "0", False, None),
    )

    assert bool((out[:rows] == 1).all()) and not out[rows:].any()


@pytest.mark.parametrize(
    "shape, num_kv_heads, max_query_len",
    [
        ((5, 1, 8), 1, 2),  # 5 rows are not a whole number of 2-token requests
        ((4, 2, 8), 1, 1),  # index heads != KV heads
    ],
)
def test_score_decode_checks_the_decode_rows(m, shape, num_kv_heads, max_query_len):
    """The scorer route (``minimax_m3_index_score_decode``, the fused path's only index
    call) keeps the uniform-segment and head-count preconditions of the unfused one."""
    with pytest.raises(AssertionError):
        m.index_topk.minimax_m3_index_score_decode(
            torch.zeros(shape),
            None,
            None,
            None,
            1000,
            num_kv_heads,
            1.0,
            max_query_len,
            None,
        )


def test_fused_split4_top16_ids_reach_attention_and_are_replayed(monkeypatch, m):
    """aiter's fused four-GPU scorer + top-16 takes the step: neither the scorer
    nor the selector runs, the attention reads the hook's ids (no ``index_score``),
    and a later skip-index layer replays those ids."""
    rows, heads = 4, 1
    calls = {"hook": [], "attend": []}

    def no_call(*a, **kw):
        raise AssertionError("the fused top-16 took the step")

    def hook(idx_q, cache, bt, seq_lens, max_seq, nkv, scale, mql, scorer, ids, i, l):
        calls["hook"].append((nkv, mql, i, l))
        ids.fill_(7)
        return True

    def attend(q, k_cache, topk_idx, block_table, seq_lens, scale, *, out, **kw):
        assert "index_score" not in kw
        calls["attend"].append(topk_idx)
        assert bool((topk_idx == 7).all())
        out.fill_(1)

    monkeypatch.setattr(m.index_topk, "minimax_m3_index_score_decode", no_call)
    monkeypatch.setattr(m.index_topk, "minimax_m3_index_topk_decode", no_call)
    monkeypatch.setattr(m.index_topk, "minimax_m3_index_split4_topk_decode", hook)

    ctx = _sparse_decode_ctx(rows)
    q = torch.zeros(rows, heads, 8)
    producer = _sparse_decode_layer(m, skip_index_topk=False)
    producer._sparse_pa_nvfp4_decode = attend
    producer._index_q = torch.zeros(rows, heads, 8)
    key = (
        tuple(producer._index_q.shape),
        producer._index_q.dtype,
        producer._index_q.device,
    )
    producer._index_q_cache_key_info = None
    out1 = producer._sparse_decode(q, None, None, None, None, None, None, ctx)
    assert calls["hook"] == [(1, 1, 1, 2)]  # one KV head, the layer's pins
    assert bool((out1 == 1).all())

    consumer = _sparse_decode_layer(m, skip_index_topk=True)
    consumer._sparse_pa_nvfp4_decode = attend
    consumer._index_q = None
    consumer._index_q_cache_key_info = key
    consumer._sparse_decode(q, None, None, None, None, None, None, ctx)
    assert len(calls["hook"]) == 1  # replayed, not rescored
    assert calls["attend"][1].data_ptr() == calls["attend"][0].data_ptr()
