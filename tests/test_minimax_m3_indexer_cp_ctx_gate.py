# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The MiniMax-M3 indexer-CP gate (``ATOM_M3_INDEXER_CP_MIN_CTX``): the per-step
rule (`index_local_step`) and the local graph set it replays
(`index_local_capture_sizes`), the config that turns it on or off, the decode
metadata, graph phase and top-k cache key that carry the mode, the sparse
layer's two indexer paths, and the TP agreement check. CPU only: the model code
runs against the AITER stand-ins, the agreement over a gloo group.
"""

import dataclasses
import multiprocessing as mp
import socket
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.config import CUDAGraphMode, DCPConfig, index_local_unsupported_reason
from atom.model_ops.minimax_m3.decode_score_policy import (
    INDEX_LOCAL_PHASE,
    index_local_capture_sizes,
    index_local_step,
)
from atom.utils import envs

T = 262144  # the experiments' starting MIN_CTX (TP4 gains measured up to 200K)
C8_LADDER = [16, 14, 12, 10, 8, 7, 6, 5, 4, 3, 2, 1]  # capture order, largest first
GATE_ENVS = (
    "ATOM_M3_INDEXER_CP",
    "ATOM_M3_INDEXER_CP_MIN_CTX",
    "ATOM_M3_INDEXER_CP_LOCAL_MAX_BS",
    "ATOM_M3_INDEXER_CP_AGREE_CHECK",
)


@pytest.fixture(autouse=True)
def _no_gate_env(monkeypatch):
    # a shell's (or container's) recipe values must not decide these tests
    for name in GATE_ENVS:
        monkeypatch.delenv(name, raising=False)


# ───────────────────────────────────────────────────────── the rule ──


def _step(**kw):
    args = {
        "min_ctx": T,
        "local_max_bs": 2,
        "is_prefill": False,
        "num_prefill": 0,
        "use_cudagraph": True,
        "running_bs": 1,
        "context_lens": np.array([T - 1], dtype=np.int32),
        "has_local_graph": lambda: True,
    }
    args.update(kw)
    return index_local_step(**args)


@pytest.mark.parametrize(
    "kw, want",
    [
        ({}, True),
        ({"context_lens": [T]}, False),  # the threshold is exclusive
        ({"context_lens": [T + 1]}, False),
        ({"context_lens": [1]}, True),
        ({"running_bs": 2, "context_lens": [5, T - 1]}, True),
        ({"running_bs": 2, "context_lens": [5, T]}, False),  # the longest decides
        ({"running_bs": 2, "context_lens": [1]}, True),  # a padded bucket
        ({"is_prefill": True}, False),
        ({"num_prefill": 1}, False),  # a mixed step
        ({"use_cudagraph": False}, False),  # an eager step
        ({"running_bs": 3, "context_lens": [1, 1, 1]}, False),  # above the cap
        ({"running_bs": 3, "local_max_bs": 4, "context_lens": [1, 1, 1]}, True),
        ({"running_bs": 0, "context_lens": []}, False),  # a dummy step
        ({"context_lens": []}, False),
        ({"has_local_graph": lambda: False}, False),  # no local recording
    ],
)
def test_rule_truth_table(kw, want):
    assert _step(**kw) is want


def test_min_ctx_zero_is_never_local():
    """0 is the default and the off switch: no input turns a step local."""
    for prefill in (False, True):
        for graph in (False, True):
            for bs in (1, 2, 16):
                for ctx in (0, 1, T, 1 << 20):
                    assert not _step(
                        min_ctx=0,
                        is_prefill=prefill,
                        use_cudagraph=graph,
                        running_bs=bs,
                        local_max_bs=16,
                        context_lens=[ctx] * bs,
                    )


@pytest.mark.parametrize(
    "kw",
    [
        {"min_ctx": 0},
        {"is_prefill": True},
        {"num_prefill": 2},
        {"use_cudagraph": False},
        {"running_bs": 3},
        {"context_lens": [T]},
    ],
)
def test_the_graph_set_is_asked_last(kw):
    def has_local_graph():
        raise AssertionError("asked on a step the cheaper inputs already refuse")

    assert not _step(has_local_graph=has_local_graph, **kw)


# ──────────────────────────────────────────────── the local graph set ──


@pytest.mark.parametrize(
    "cap, want",
    [
        (1, [1]),
        (2, [2, 1]),
        (4, [4, 3, 2, 1]),
        (8, [8, 7, 6, 5, 4, 3, 2, 1]),
        (16, C8_LADDER),
        (64, C8_LADDER),  # past max-num-seqs: the whole ladder again
    ],
)
def test_the_local_set_follows_the_cap(cap, want):
    assert index_local_capture_sizes(C8_LADDER, T, cap) == want


@pytest.mark.parametrize("cap", [1, 2, 4, 8, 16])
def test_the_gate_off_records_no_local_graph(cap):
    assert index_local_capture_sizes(C8_LADDER, 0, cap) == []


@pytest.mark.parametrize("cap", [2, 4, 8])
def test_a_step_goes_local_exactly_where_its_graph_was_recorded(cap):
    recorded = set(index_local_capture_sizes(C8_LADDER, T, cap))
    for bs in C8_LADDER:
        got = _step(
            local_max_bs=cap,
            running_bs=bs,
            context_lens=[100] * bs,
            has_local_graph=lambda bs=bs: bs in recorded,
        )
        assert got is (bs <= cap)


# ──────────────────────────────────────────────────────────── config ──


@pytest.mark.parametrize(
    "args, expected",
    [
        ((True, False, None, 1, "v4g_fp4"), None),
        ((True, False, CUDAGraphMode.FULL, 1, "v4g_fp4"), None),
        ((True, False, None, 1, "fp8"), None),
        ((False, False, None, 1, "v4g_fp4"), "indexer CP is off"),
        ((True, True, None, 1, "v4g_fp4"), "--enforce-eager"),
        ((True, False, CUDAGraphMode.TR_HYBRID, 1, "v4g_fp4"), "TR_HYBRID"),
        ((True, False, CUDAGraphMode.FULL_AND_TR_HYBRID, 1, "v4g_fp4"), "TR_HYBRID"),
        ((True, False, None, 2, "v4g_fp4"), "data_parallel_size 2"),
        ((True, False, None, 1, "fp4"), "fp4"),
        ((True, False, None, 1, "nvfp4"), "nvfp4"),
        # M3.1 DCP shards the index cache: a rank holds its own blocks only
        ((True, False, None, 1, "v4g_fp4", 1), None),
        ((True, False, None, 1, "v4g_fp4", 4), "sharded over 4 ranks"),
    ],
)
def test_where_the_gate_can_run(args, expected):
    reason = index_local_unsupported_reason(*args)
    if expected is None:
        assert reason is None
    else:
        assert reason is not None and expected in reason


def test_dcp_config_fields():
    cfg = DCPConfig()
    assert (cfg.indexer_cp_local_min_ctx, cfg.indexer_cp_local_max_bs) == (0, 2)
    cfg = DCPConfig.from_dict(
        {"indexer_cp_local_min_ctx": T, "indexer_cp_local_max_bs": 4}
    )
    assert (cfg.indexer_cp_local_min_ctx, cfg.indexer_cp_local_max_bs) == (T, 4)
    with pytest.raises(AssertionError):
        DCPConfig(indexer_cp_local_min_ctx=-1)
    with pytest.raises(AssertionError):
        DCPConfig(indexer_cp_local_max_bs=0)


@pytest.mark.parametrize(
    "name, raw, value",
    [
        ("ATOM_M3_INDEXER_CP_MIN_CTX", None, None),
        ("ATOM_M3_INDEXER_CP_MIN_CTX", "", None),
        ("ATOM_M3_INDEXER_CP_MIN_CTX", "0", 0),
        ("ATOM_M3_INDEXER_CP_MIN_CTX", "262144", T),
        ("ATOM_M3_INDEXER_CP_LOCAL_MAX_BS", None, None),
        ("ATOM_M3_INDEXER_CP_LOCAL_MAX_BS", "8", 8),
        ("ATOM_M3_INDEXER_CP_AGREE_CHECK", None, False),
        ("ATOM_M3_INDEXER_CP_AGREE_CHECK", "1", True),
    ],
)
def test_envs(monkeypatch, name, raw, value):
    if raw is not None:
        monkeypatch.setenv(name, raw)
    assert getattr(envs, name) == value


@pytest.mark.parametrize(
    "name, raw",
    [
        ("ATOM_M3_INDEXER_CP_MIN_CTX", "-1"),
        ("ATOM_M3_INDEXER_CP_MIN_CTX", "256K"),
        ("ATOM_M3_INDEXER_CP_LOCAL_MAX_BS", "0"),
    ],
)
def test_malformed_envs_name_the_variable(monkeypatch, name, raw):
    monkeypatch.setenv(name, raw)
    with pytest.raises(ValueError, match=name):
        getattr(envs, name)


def _m3_config(monkeypatch, **overrides):
    from tests.test_minimax_m3_mxfp4_cache import _m3, sparse_hf

    return _m3(
        monkeypatch,
        tensor_parallel_size=4,
        hf={**sparse_hf(), "num_key_value_heads": 4},
        **overrides,
    )


def test_config_takes_the_envs_with_indexer_cp(monkeypatch, caplog):
    monkeypatch.setenv("ATOM_M3_INDEXER_CP_MIN_CTX", str(T))
    monkeypatch.setenv("ATOM_M3_INDEXER_CP_LOCAL_MAX_BS", "4")
    with caplog.at_level("INFO", logger="atom"):
        config = _m3_config(monkeypatch, dcp_config=DCPConfig(indexer_dcp_only=True))
    dcp = config.dcp_config
    assert dcp.indexer_dcp_only is True
    assert (dcp.indexer_cp_local_min_ctx, dcp.indexer_cp_local_max_bs) == (T, 4)
    assert "indexer CP gate enabled" in caplog.text


def test_config_default_keeps_cp_on_every_step(monkeypatch, caplog):
    with caplog.at_level("INFO", logger="atom"):
        config = _m3_config(monkeypatch, dcp_config=DCPConfig(indexer_dcp_only=True))
    dcp = config.dcp_config
    assert (dcp.indexer_cp_local_min_ctx, dcp.indexer_cp_local_max_bs) == (0, 2)
    assert "indexer CP gate" not in caplog.text


@pytest.mark.parametrize(
    "cp, overrides, reason",
    [
        (False, {}, "indexer CP is off"),
        (True, {"enforce_eager": True}, "--enforce-eager"),
        # gfx950's MXFP4 index keeps CP, but its scorer record is the shard's
        (
            True,
            {"kv_cache_dtype": "bf16", "index_cache_dtype": "fp4"},
            "--index-cache-dtype fp4",
        ),
    ],
)
def test_config_forces_the_gate_off_with_a_warning(
    monkeypatch, caplog, cp, overrides, reason
):
    monkeypatch.setenv("ATOM_M3_INDEXER_CP_MIN_CTX", str(T))
    with caplog.at_level("INFO", logger="atom"):
        config = _m3_config(
            monkeypatch, dcp_config=DCPConfig(indexer_dcp_only=cp), **overrides
        )
    assert config.dcp_config.indexer_dcp_only is cp
    assert config.dcp_config.indexer_cp_local_min_ctx == 0
    assert "indexer CP gate (indexer_cp_local_min_ctx=262144) disabled" in caplog.text
    assert reason in caplog.text


# ────────────────────────────────────────── the stand-in model modules ──


@pytest.fixture(scope="module")
def m():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            attention_mha=load("atom.model_ops.attention_mha"),
            index_topk=load("atom.model_ops.minimax_m3.index_topk"),
            sparse_attn=load("atom.model_ops.minimax_m3.sparse_attn"),
            aiter_attention=load("atom.model_ops.attentions.aiter_attention"),
            runner=load("atom.model_engine.model_runner"),
            forward_context=load("atom.utils.forward_context"),
            region_graph=load("atom.utils.region_graph"),
            ubatching=load("atom.utils.tbo.ubatching"),
            indexer_cp=load("atom.distributed.indexer_cp"),
        )


# ─────────────────────────────────────────────────── decode metadata ──


def test_the_metadata_flag_defaults_off_and_decode_metadata_carries_it(monkeypatch, m):
    sa = m.sparse_attn
    md = sa.MiniMaxM3SparseMetadata(
        seq_lens=torch.ones(1),
        max_seq_len=1,
        slot_mapping=torch.zeros(1),
        num_prefills=1,
    )
    assert md.index_local is False  # prefill metadata never sets it
    monkeypatch.setattr(sa, "build_n_valid_column_per_row", lambda *a, **k: None)
    kw = {
        "seq_lens": torch.ones(2, dtype=torch.int32),
        "block_table": torch.zeros((2, 1), dtype=torch.int32),
        "slot_mapping": torch.zeros(2, dtype=torch.int64),
        "max_seq_len": 1,
        "num_idx_heads": 1,
    }
    assert sa.make_sparse_decode_metadata(**kw).index_local is False
    assert sa.make_sparse_decode_metadata(**kw, index_local=True).index_local is True


def _builder(m, monkeypatch, built):
    aa = m.aiter_attention
    monkeypatch.setattr(
        aa, "make_sparse_decode_metadata", lambda **kw: built.update(kw) or "md"
    )
    builder = object.__new__(aa.AiterAttentionMetadataBuilder)
    builder._has_sparse_attention = True
    builder._dense_decode_metadata_read = False
    builder.block_size = 128
    builder._num_idx_heads = 1
    builder._get_sparse_attention_block_tables = lambda *a: None
    builder._n_valid_column_per_row_buffer = lambda *a: None
    builder._index_scorers = {}
    return builder


@pytest.mark.parametrize("flag", [None, False, True])  # None: never set (gate off)
def test_finish_decode_carries_the_builders_mode(monkeypatch, m, flag):
    aa = m.aiter_attention
    built = {}
    builder = _builder(m, monkeypatch, built)
    if flag is not None:
        builder.index_local = flag
    for cls in type(builder).__mro__[1:]:
        if "finish_decode" in vars(cls):
            monkeypatch.setattr(cls, "finish_decode", lambda *a, **k: None)
            break
    attn = SimpleNamespace(
        max_seqlen_k=1000,
        block_tables=torch.zeros((2, 8), dtype=torch.int32),
        context_lens=torch.ones(2, dtype=torch.int32),
        slot_mapping=torch.zeros(16, dtype=torch.int64),
        ubatches=None,
    )
    batch = SimpleNamespace(total_seqs_num_decode=2)
    aa.AiterAttentionMetadataBuilder.finish_decode(builder, batch, attn, 2, 16, 8)
    assert attn.sparse_attention_metadata == "md"
    assert built["index_local"] is bool(flag)


class _Built(Exception):
    pass


@pytest.mark.parametrize("flag", [None, False, True])
def test_the_capture_build_carries_the_builders_mode(monkeypatch, m, flag):
    aa = m.aiter_attention
    built = {}
    builder = _builder(m, monkeypatch, built)

    def make(**kw):
        built.update(kw)
        raise _Built  # the rest of the build is not this test's

    monkeypatch.setattr(aa, "make_sparse_decode_metadata", make)
    if flag is not None:
        builder.index_local = flag
    gpu = lambda t: SimpleNamespace(gpu=t)
    bs, q = 2, 8
    builder.model_runner = SimpleNamespace(
        forward_vars={
            "max_qlen": q,
            "slot_mapping": gpu(torch.zeros(bs * q, dtype=torch.int64)),
            "context_lens": gpu(torch.ones(bs, dtype=torch.int32)),
            "block_tables": gpu(torch.zeros((bs, 8), dtype=torch.int32)),
            "cu_seqlens_q": gpu(torch.zeros(bs + 1, dtype=torch.int32)),
            "kv_indptr": gpu(torch.zeros(bs + 1, dtype=torch.int32)),
            "kv_indices": gpu(torch.zeros(16, dtype=torch.int32)),
            "batch_id_per_q_token": gpu(torch.zeros(bs * q, dtype=torch.int32)),
        },
        config=SimpleNamespace(max_model_len=1 << 20),
    )
    builder.publish_capture_layout = lambda *a: None
    with pytest.raises(_Built):
        builder.build_for_cudagraph_capture(bs)
    assert built["index_local"] is bool(flag)


# ─────────────────────────────────────────── the sparse layer's paths ──

RANK, HEADS, ROWS, D = 2, 4, 8, 16  # TP4 rank 2, one request of DSpark K=7


def _layer(m, *, skip_index_topk=False):
    """A ``SparseMHAPagedAttentionImpl`` of an indexer-CP deployment on the
    gfx1250 NVFP4 pool (`v4g_fp4` index), every kernel a stand-in."""
    layer = object.__new__(m.attention_mha.SparseMHAPagedAttentionImpl)
    torch.nn.Module.__init__(layer)
    layer.kv_cache_dtype, layer.index_cache_dtype = "fp8", "v4g_fp4"
    layer.kv_nvfp4 = True
    layer.indexer_cp_group, layer.indexer_cp_rank = object(), RANK
    layer.topk, layer.init_blocks, layer.local_blocks = 16, 1, 2
    layer.num_kv_heads, layer.scale = 1, 1.0
    layer.index_cache = layer.index_scale = None
    layer.layer_num = layer.sparse_layer_ordinal = 0
    layer.skip_index_topk = skip_index_topk
    layer.index_topk_cache_state = {}
    layer._index_q_cache_key_info = None
    layer._select_kwargs = lambda: {"emit_sparse_block_table": True}
    layer._nvfp4_attention = lambda q, *a, **kw: torch.ones_like(q)
    return layer


def _ctx(index_local):
    md = SimpleNamespace(
        max_seq_len=1000,
        n_valid_column_per_row=None,
        index_scorer=None,
        decode=SimpleNamespace(
            seq_lens=torch.full((1,), 1000, dtype=torch.int32),
            block_table=torch.zeros((1, 8), dtype=torch.int32),
            max_query_len=ROWS,
        ),
    )
    if index_local is not None:
        md.index_local = index_local
    return SimpleNamespace(attn_metadata=SimpleNamespace(sparse_attention_metadata=md))


def _selection():
    return (
        torch.full((1, ROWS, 16), 3, dtype=torch.int32),
        torch.zeros((ROWS, 16), dtype=torch.int32),
        torch.ones(ROWS, dtype=torch.int32),
    )


@pytest.fixture
def selectors(monkeypatch, m):
    calls = {"cp": [], "tp": []}

    def tp(index_q, *a, **kw):
        calls["tp"].append(index_q)
        return _selection()

    monkeypatch.setattr(m.index_topk, "minimax_m3_index_topk_decode", tp)
    return calls


def _run(layer, ctx, calls, index_q=None):
    def cp(index_q, *a, **kw):
        calls["cp"].append(index_q)
        return _selection()

    layer._cp_index_topk_decode = cp
    layer._index_q = index_q
    if index_q is not None:
        layer._index_q_cache_key_info = None
    q = torch.zeros(ROWS, 1, D)
    return layer._sparse_decode(q, None, None, None, None, None, None, ctx)


def _index_q():
    return torch.arange(ROWS * HEADS * D, dtype=torch.float32).view(ROWS, HEADS, D)


@pytest.mark.parametrize("index_local", [None, False])
def test_a_cp_step_keeps_the_cp_exchange(m, selectors, index_local):
    """No flag (the gate off) or False: today's call, every head to the CP
    top-k, the top-k cached under the "decode" key."""
    layer, ctx = _layer(m), _ctx(index_local)
    index_q = _index_q()
    _run(layer, ctx, selectors, index_q)
    assert selectors["tp"] == []
    (got,) = selectors["cp"]
    assert torch.equal(got, index_q)
    state = ctx.attn_metadata.sparse_attention_metadata._index_topk_cache_state
    assert state["topk"]["key"][0] == "decode"


def test_a_local_step_selects_on_its_own_head_without_the_exchange(m, selectors):
    layer, ctx = _layer(m), _ctx(True)
    index_q = _index_q()
    _run(layer, ctx, selectors, index_q)
    assert selectors["cp"] == []
    (got,) = selectors["tp"]
    assert got.shape == (ROWS, 1, D)
    assert torch.equal(got[:, 0], index_q[:, RANK])
    # the strided view of the chain's output, as prefill passes it: no copy
    assert got.data_ptr() == index_q[:, RANK].data_ptr()
    state = ctx.attn_metadata.sparse_attention_metadata._index_topk_cache_state
    key = state["topk"]["key"]
    assert key[0] == "decode_local" and key[1] == (ROWS, HEADS, D)


def test_without_indexer_cp_the_flag_is_not_read(m, selectors):
    """A TP deployment's layer (no CP group) keeps its path and its key."""
    layer, ctx = _layer(m), _ctx(True)
    layer.indexer_cp_group = None
    index_q = _index_q()[:, :1]
    _run(layer, ctx, selectors, index_q)
    (got,) = selectors["tp"]
    assert torch.equal(got, index_q)
    state = ctx.attn_metadata.sparse_attention_metadata._index_topk_cache_state
    assert state["topk"]["key"][0] == "decode"


def test_rule6_a_skip_layer_reuses_only_its_own_modes_top_k(m, selectors):
    """The top-k a skip-index layer replays is keyed by the mode: a local step's
    entry serves a local skip layer, never a CP one (and the reverse)."""
    ctx = _ctx(True)
    producer = _layer(m)
    index_q = _index_q()
    _run(producer, ctx, selectors, index_q)
    key_info = (tuple(index_q.shape), index_q.dtype, index_q.device)

    consumer = _layer(m, skip_index_topk=True)
    consumer._index_q_cache_key_info = key_info
    _run(consumer, ctx, selectors)  # replays: no selector runs again
    assert len(selectors["tp"]) == 1 and selectors["cp"] == []

    md = ctx.attn_metadata.sparse_attention_metadata
    md.index_local = False  # the same entry read as a CP step's
    consumer = _layer(m, skip_index_topk=True)
    consumer._index_q_cache_key_info = key_info
    with pytest.raises(RuntimeError, match="index cache miss"):
        _run(consumer, ctx, selectors)


# ──────────────────────────────────────────────── the graph phase ──


def test_rule6_a_request_bucket_has_one_recording_a_mode(monkeypatch, m):
    rg = m.region_graph
    monkeypatch.setattr(rg, "graph_pool", lambda: None)
    monkeypatch.setattr(rg, "drain_nccl_works", lambda: None)

    def record(forward, *args, pool=None, **kwargs):
        output = forward(*args, **kwargs)
        return SimpleNamespace(replay=lambda: output), output

    monkeypatch.setattr(rg.ReqGraph, "_record", staticmethod(record))
    request_bucket = m.forward_context.request_bucket
    graph = rg.ReqGraph()
    for bs in (2, 1):
        graph.record(lambda bs=bs: ("cp", bs), key=request_bucket(bs, 8))
    graph.record(
        lambda: ("local", 1), key=request_bucket(1, 8), phase=INDEX_LOCAL_PHASE
    )

    assert graph.has((1, 7)) and graph.has((1, 7), INDEX_LOCAL_PHASE)
    assert graph.has((2, 7)) and not graph.has((2, 7), INDEX_LOCAL_PHASE)
    assert graph.replay(key=(1, 7)) == ("cp", 1)
    assert graph.replay(key=(1, 7), phase=INDEX_LOCAL_PHASE) == ("local", 1)
    assert sorted(graph.keys()) == [(1, 7), (2, 7)]


# ─────────────────────────────────────────────────────── the runner ──


def _mode(m, *, bs=1, q=8, prefill=False, graph=True, index_local=False):
    return m.forward_context.ForwardMode(
        use_cudagraph=graph,
        is_prefill=prefill,
        scheduled_bs=bs,
        scheduled_tokens=bs * q,
        running_bs=bs,
        running_tokens=bs * q,
        running_tokens_are_unified=True,
        max_seqlen_q=q,
        tbo_collective_active=False,
        sync=m.ubatching.sync_dp_metadata(
            dp_group=None,
            dp_size=1,
            scheduled_tokens=bs * q,
            scheduled_bs=bs,
            is_prefill=prefill,
            tbo_on=False,
            running_tokens_per_dp_rank=np.zeros(1, dtype=np.int32),
        ),
        index_local=index_local,
    )


class _Graphs:
    """A `ReqGraph` stand-in holding the local recordings of ``sizes``."""

    def __init__(self, sizes=(), q=8):
        self.local = {(bs, q - 1) for bs in sizes}
        self.asked, self.replayed = [], []

    def has(self, key, phase=None):
        self.asked.append((key, phase))
        return phase == INDEX_LOCAL_PHASE and key in self.local

    def replay(self, key, phase=None):
        self.replayed.append((key, phase))


def _runner(m, gate=None, sizes=()):
    runner = m.runner.ModelRunner.__new__(m.runner.ModelRunner)
    runner._index_local_gate = gate
    runner.req_graph = _Graphs(sizes)
    runner.attn_metadata_builder = SimpleNamespace()
    return runner


def test_the_gate_off_leaves_the_step_and_the_builder_alone(m):
    """MIN_CTX 0 (no local graph recorded): the step's mode is today's object,
    the builder is never written, the graph set never asked."""
    runner = _runner(m)
    mode = _mode(m)
    batch = SimpleNamespace(total_seqs_num_prefill=0, context_lens=np.array([10]))
    assert runner._gate_index_local(mode, batch) is mode
    assert mode.index_local is False
    assert not hasattr(runner.attn_metadata_builder, "index_local")
    assert runner.req_graph.asked == []


@pytest.mark.parametrize("cap", [2, 4, 8])
def test_the_runner_takes_the_rule_for_every_bucket(m, cap):
    sizes = index_local_capture_sizes(C8_LADDER, T, cap)
    runner = _runner(m, gate=(T, cap, False), sizes=sizes)
    for bs in C8_LADDER:
        for ctx, short in ((T - 1, True), (T, False)):
            mode = _mode(m, bs=bs)
            batch = SimpleNamespace(
                total_seqs_num_prefill=0,
                context_lens=np.array([1] * (bs - 1) + [ctx], dtype=np.int32),
            )
            got = runner._gate_index_local(mode, batch)
            want = short and bs <= cap
            assert got.index_local is want
            assert runner.attn_metadata_builder.index_local is want
            # nothing else of the step moves
            if want:
                assert got == dataclasses.replace(mode, index_local=True)
            else:
                assert got is mode
    asked = {key for key, phase in runner.req_graph.asked}
    assert all(phase == INDEX_LOCAL_PHASE for _, phase in runner.req_graph.asked)
    assert asked == {(bs, 7) for bs in sizes}


def test_a_prefill_step_resets_the_builder(m):
    runner = _runner(m, gate=(T, 2, False), sizes=[2, 1])
    runner.attn_metadata_builder.index_local = True  # the previous step's
    mode = _mode(m, prefill=True, graph=False)
    batch = SimpleNamespace(total_seqs_num_prefill=1, context_lens=np.array([10]))
    assert runner._gate_index_local(mode, batch).index_local is False
    assert runner.attn_metadata_builder.index_local is False


@pytest.mark.parametrize("cap", [2, 8])
def test_the_agreement_check_runs_on_every_gated_step(monkeypatch, m, cap):
    checked = []
    monkeypatch.setattr(m.indexer_cp, "check_index_local_agrees", checked.append)
    runner = _runner(m, gate=(T, cap, True), sizes=range(1, cap + 1))
    steps = [
        (_mode(m, bs=1), [5], True),
        (_mode(m, bs=cap), [5] * cap, True),
        (_mode(m, bs=cap), [5] * (cap - 1) + [T], False),
        (_mode(m, prefill=True, graph=False), [5], False),
    ]
    for mode, lens, _ in steps:
        batch = SimpleNamespace(
            total_seqs_num_prefill=int(mode.is_prefill), context_lens=np.array(lens)
        )
        runner._gate_index_local(mode, batch)
    assert checked == [want for *_, want in steps]


@pytest.mark.parametrize("index_local", [False, True])
def test_the_replay_picks_the_steps_recording(monkeypatch, m, index_local):
    rm = m.runner
    runner = rm.ModelRunner.__new__(rm.ModelRunner)
    runner.config = SimpleNamespace(prefill_context_parallel_size=1)
    runner.sp_mega_moe = None
    runner._detailed_label_suffix = lambda batch: ""
    runner._tr_hybrid_active = lambda: False
    runner._step_override = None
    runner.req_graph = _Graphs()
    runner.forward_vars = {"outputs": torch.arange(8.0)}
    mode = _mode(m, index_local=index_local)
    ctx = SimpleNamespace(
        context=SimpleNamespace(
            scheduled_bs=1,
            running_bs=1,
            is_prefill=False,
            positions=torch.zeros(8, dtype=torch.int64),
            forward_mode=mode,
        ),
        attn_metadata=SimpleNamespace(
            max_seqlen_q=8,
            slot_mapping=torch.zeros(8),
            cu_seqlens_q=torch.zeros(2),
        ),
        ubatch_slices=None,
    )
    monkeypatch.setattr(rm, "get_forward_context", lambda: ctx)
    hidden = runner.run_model(torch.zeros(8, dtype=torch.int32))
    assert torch.equal(hidden, torch.arange(8.0))
    assert runner.req_graph.replayed == [
        ((1, 7), INDEX_LOCAL_PHASE if index_local else None)
    ]


# ───────────────────────────────────────────────── the TP agreement ──


@pytest.mark.parametrize(
    "flags, raises",
    [
        ([1, 1, 1, 1], False),
        ([0, 0, 0, 0], False),
        ([1, 0, 1, 1], True),
        ([0, 0, 0, 1], True),
    ],
)
def test_the_agreement_check_stand_in_group(monkeypatch, m, flags, raises):
    """`check_index_local_agrees` on every rank of a four-rank stand-in group,
    whose all-reduce MAX is taken over the ranks' contributions."""
    cp = m.indexer_cp

    def group_max_each(values, group):
        return (max(flags), max(-f for f in flags))

    monkeypatch.setattr(cp, "group_max_each", group_max_each)
    for rank, flag in enumerate(flags):
        group = SimpleNamespace(world_size=4, rank_in_group=rank, cpu_group=None)
        monkeypatch.setattr(cp, "get_indexer_cp_group", lambda g=group: g)
        if raises:
            with pytest.raises(RuntimeError, match="disagree"):
                cp.check_index_local_agrees(bool(flag))
        else:
            cp.check_index_local_agrees(bool(flag))


def test_one_rank_runs_no_collective(monkeypatch, m):
    cp = m.indexer_cp
    monkeypatch.setattr(
        cp,
        "get_indexer_cp_group",
        lambda: SimpleNamespace(world_size=1, rank_in_group=0, cpu_group=None),
    )
    monkeypatch.setattr(cp, "group_max_each", None)  # calling it would raise
    cp.check_index_local_agrees(True)


def _gloo_rank(rank, world, port, flags, out):
    """One rank of a gloo group: the agreement over the real collective."""
    import torch.distributed as dist

    from atom.distributed import indexer_cp

    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=60),
    )
    group = SimpleNamespace(
        world_size=world, rank_in_group=rank, cpu_group=dist.group.WORLD
    )
    indexer_cp.get_indexer_cp_group = lambda: group
    results = []
    for step in flags:  # several steps, one call a step on every rank
        try:
            indexer_cp.check_index_local_agrees(bool(step[rank]))
            results.append("ok")
        except RuntimeError:
            results.append("raised")
    out.put((rank, results))
    dist.destroy_process_group()


def test_the_agreement_check_raises_on_every_rank_of_a_real_group():
    """Four CPU processes over gloo: agreed steps pass, a split step raises on
    every rank (not only the odd one out) and none waits forever."""
    flags = [(1, 1, 1, 1), (0, 1, 0, 0), (0, 0, 0, 0), (1, 1, 0, 1)]
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    procs = [
        ctx.Process(target=_gloo_rank, args=(r, 4, port, flags, out)) for r in range(4)
    ]
    for p in procs:
        p.start()
    try:
        got = dict(out.get(timeout=120) for _ in procs)
    finally:
        for p in procs:
            p.join(timeout=30)
            if p.is_alive():
                p.kill()
                p.join(timeout=5)
    want = ["ok", "raised", "ok", "raised"]
    assert got == {r: want for r in range(4)}
