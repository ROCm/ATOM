# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Row-parallel DSA prefill (``ATOM_DSA_ROW_PARALLEL_PREFILL``,
``atom/model_ops/dsa_row_parallel.py``).

The wiring: with the switch off, or on a step it does not take, the builder,
the indexer and sparse MLA run exactly the calls they ran before it existed;
on a step it takes, each runs the row-parallel calls over this rank's rows.
The gathered KV and its index kernel are the "kv" transport's
(tests/test_dcp_sparse_prefill_kv.py).
"""

import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

rp = aiter_mla = attention_mla = indexer_forward = dcp_ops = None
PERSISTENT_WORK_BUFFERS = None


def _fake_mla_metadata_info_v1(tokens, max_seqlen_qo, heads, q_dtype, kv_dtype, **kw):
    rows = tokens // 8
    return [
        (2, torch.int32),
        (tokens + 1, torch.int32),
        ((rows, 8), torch.int32),
        (rows + 1, torch.int32),
        ((rows, 2), torch.int32),
        (rows, torch.int32),
    ]


@pytest.fixture(scope="module", autouse=True)
def _modules():
    global rp, aiter_mla, attention_mla, indexer_forward, dcp_ops
    global PERSISTENT_WORK_BUFFERS
    with atom_without_aiter() as load:
        rp = load("atom.model_ops.dsa_row_parallel")
        aiter_mla = load("atom.model_ops.attentions.aiter_mla")
        attention_mla = load("atom.model_ops.attention_mla")
        indexer_forward = load("atom.model_ops.indexer.indexer_forward")
        dcp_ops = load("atom.model_ops.dcp_ops")
        PERSISTENT_WORK_BUFFERS = load(
            "atom.model_ops.attentions.sparse_mla_head_groups"
        ).PERSISTENT_WORK_BUFFERS
        if isinstance(aiter_mla.get_mla_metadata_info_v1, MagicMock):
            aiter_mla.get_mla_metadata_info_v1 = _fake_mla_metadata_info_v1
        yield


class _Stop(Exception):
    pass


# ─────────────────────────────────────────────── the module ──


def test_own_rows_take_their_indptr_rebased():
    host = np.array([0, 3, 7, 7, 12, 20], dtype=np.int32)
    own, base = rp.own_kv_indptr(host, 2, 4)
    assert base == 7 and own.tolist() == [0, 0, 5] and own.dtype == np.int32


@pytest.mark.parametrize("tokens", [4096, 8193, 16384, 16383])
def test_the_rows_split_as_the_indexer_splits_them(tokens):
    from atom.model_ops.indexer import RowSplit

    world = 8
    covered = []
    for r in range(world):
        split = RowSplit.of(tokens, r, world)
        assert split.slot == split.first == min(r * split.stride, tokens)
        covered.extend(range(split.first, split.end))
    assert covered == list(range(tokens))


def test_rows_go_back_to_heads_in_row_order(monkeypatch):
    """Every rank's rows of all heads, all-to-all'd: each rank gets every row
    of its heads, rows past the step undefined and cut or padded away. The
    fake all-to-all hands rank r block r of what each rank itself sent."""
    world, h, v, tokens = 4, 2, 3, 10
    stride = -(-tokens // world)
    full = torch.arange(tokens * world * h * v, dtype=torch.float32).view(
        tokens, world * h, v
    )
    projected = []
    for r in range(world):
        first, end = min(r * stride, tokens), min((r + 1) * stride, tokens)
        p = torch.full((world * h, stride, v), -1.0)
        p[:, : end - first] = full[first:end].transpose(0, 1)
        projected.append(p)
    group = SimpleNamespace(world_size=world, device_group=None)
    # Each rank's send, as rows_to_heads hands it to the collective.
    sent = {}

    def record(r):
        def a2a(recv, send, group=None):
            sent[r] = send.clone()

        return a2a

    for r in range(world):
        monkeypatch.setattr(torch.distributed, "all_to_all_single", record(r))
        rp.rows_to_heads(projected[r], tokens, group)
    for r in range(world):

        def a2a(recv, send, group=None, r=r):
            assert torch.equal(send, sent[r])
            for s in range(world):
                recv[s] = sent[s][r]

        monkeypatch.setattr(torch.distributed, "all_to_all_single", a2a)
        mine = full[:, r * h : (r + 1) * h].reshape(tokens, h * v)
        for rows in (tokens, tokens + 5, tokens - 1):
            got = rp.rows_to_heads(projected[r], rows, group)
            assert got.shape == (rows, h * v)
            n = min(rows, tokens)
            assert torch.equal(got[:n], mine[:n])


_SCRATCH = {
    "local_heads": 96,
    "padded_heads": 96,
    "kv_lora_rank": 512,
    "rope_dim": 64,
    "v_head_dim": 128,
}


def test_the_scratch_is_the_gather_at_the_cap_and_the_rows_buffers():
    rows = 16384 // 8
    gather = ((1 << 20) + (1 << 17)) * 576
    per_rank = rows * 96 * 576 + rows * 96 * 512 * 2 + 2 * rows * 96 * 128 * 2
    heads = 16384 * 12 * 128 * 2
    got = rp.scratch_bytes(1 << 20, 8, 16384, **_SCRATCH)
    assert got == gather + per_rank + heads
    # A kernel width past the group's heads holds the padded query too.
    padded = rp.scratch_bytes(1 << 20, 8, 16384, **{**_SCRATCH, "padded_heads": 128})
    assert padded == got + rows * 128 * 576 + rows * 32 * 512 * 2


_OK = {
    "is_sparse": True,
    "dcp_world_size": 8,
    "kv_cache_dtype": "fp8",
    "mla_page_size": 1,
    "is_indexer_fp4": True,
    "index_kpool": 1,
    "has_persistent_plan": True,
}


@pytest.mark.parametrize(
    "change",
    [
        {"is_sparse": False},
        {"dcp_world_size": 1},
        {"kv_cache_dtype": "bf16"},
        {"mla_page_size": 64},
        {"is_indexer_fp4": False},
        {"index_kpool": 4},
        {"has_persistent_plan": False},
    ],
)
def test_a_builder_that_cannot_run_it_says_why(monkeypatch, change):
    monkeypatch.setattr("atom.plugin.is_plugin_mode", lambda: False)
    monkeypatch.setattr("atom.distributed.pcp_utils.pcp_is_enabled", lambda: False)
    assert rp.builder_blocker(**_OK) is None
    assert rp.builder_blocker(**{**_OK, **change})


@pytest.mark.parametrize("plugin,pcp", [(True, False), (False, True)])
def test_plugins_and_pcp_keep_the_default_path(monkeypatch, plugin, pcp):
    monkeypatch.setattr("atom.plugin.is_plugin_mode", lambda: plugin)
    monkeypatch.setattr("atom.distributed.pcp_utils.pcp_is_enabled", lambda: pcp)
    assert rp.builder_blocker(**_OK)


def test_the_switch_is_off_by_default(monkeypatch):
    from atom.utils import envs
    from atom.utils.forward_context import AttentionMetaData

    monkeypatch.delenv("ATOM_DSA_ROW_PARALLEL_PREFILL", raising=False)
    monkeypatch.delenv("ATOM_DSA_ROW_PARALLEL_PREFILL_FRONT", raising=False)
    assert envs.ATOM_DSA_ROW_PARALLEL_PREFILL is False
    assert envs.ATOM_DSA_ROW_PARALLEL_PREFILL_FRONT is False
    assert AttentionMetaData().dcp_sparse_prefill_kv is None
    assert aiter_mla.AiterMLAMetadataBuilder._dsa_row_parallel is False
    # The shared MLA class carries no row-parallel member.
    assert not [n for n in vars(attention_mla.MLAAttention) if "row_parallel" in n]
    assert (
        rp.is_on(attention_mla.MLAAttention.__new__(attention_mla.MLAAttention))
        is False
    )


# ───────────────────────────────────────────── the builder ──

WORLD, BLOCK, TOPK, HEADS = 8, 64, 2048, 96


def _requests(context_lens, seed=0):
    """Block tables over a shuffled pool, each request's local blocks."""
    rng = np.random.default_rng(seed)
    need = [-(-n // (WORLD * BLOCK)) for n in context_lens]
    pool = rng.permutation(sum(need) * 2)
    tables, at = [], 0
    for n in need:
        tables.append(pool[at : at + n].astype(np.int32).tolist())
        at += n
    return tables


def _batch(context_lens, seqlens_q, dummy=False):
    from atom.model_ops.attentions.token_layout.prefill import PrefillBatch

    return PrefillBatch(
        context_lens=np.asarray(context_lens, dtype=np.int32),
        seqlens_q=np.asarray(seqlens_q, dtype=np.int32),
        block_tables=_requests(context_lens),
        is_dummy_run=dummy,
    )


def _host_indptr(batch):
    counts = []
    for n, q in zip(batch.context_lens.tolist(), batch.seqlens_q.tolist()):
        counts.extend(min(TOPK, n - q + t + 1) for t in range(q))
    return np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)


def _builder(monkeypatch, *, on=True, rank=3, cap=1 << 20, mode="auto"):
    b = object.__new__(aiter_mla.AiterMLAMetadataBuilder)
    host = np.zeros(1 << 16, dtype=np.int32)
    b.model_runner = SimpleNamespace(
        forward_vars={"sparse_kv_indptr": SimpleNamespace(np=host)},
        block_size=BLOCK,
    )
    b.device = "cpu"
    b.kv_shuffled, b.attn_prefill_chunk_size = False, 0
    b.dcp_rank, b.dcp_world_size = rank, WORLD
    b.sparse_prefill_num_heads = HEADS
    b._sparse_prefill_staged = {}
    b._dcp_sparse_prefill_mode = mode
    b._dsa_row_parallel = on
    b._dsa_row_parallel_kv_max_rows = cap
    b._dsa_row_parallel_graph_rows = 0
    calls = []
    for name in (
        "_dcp_pass_gathers",
        "_build_dcp_indexer_prefill_meta",
        "_dcp_sparse_prefill_step",
        "_finish_prefill_index_rows",
        "_apply_pcp_reindex",
    ):
        monkeypatch.setattr(
            b, name, lambda *a, _n=name, **k: calls.append((_n, a, k)), raising=False
        )

    def work_plan(md, prefix, heads, last_page_lens, **kw):
        calls.append(("_sparse_prefill_work_plan", (md, prefix, heads), kw))
        for n in PERSISTENT_WORK_BUFFERS:
            setattr(md, f"sparse_prefill_{n}", n)

    monkeypatch.setattr(b, "_sparse_prefill_work_plan", work_plan, raising=False)
    monkeypatch.setattr(b, "_prefill_reads_token_csr", lambda md: False, raising=False)
    monkeypatch.setattr(
        aiter_mla.CommonAttentionBuilder, "_finish_prefill_batch", lambda *a, **k: None
    )
    return b, calls


def _staged(batch, pcp=False, extra_rows=0):
    tokens = int(batch.seqlens_q.sum())
    return aiter_mla.StagedSparsePrefill(
        sparse_counts=np.diff(_host_indptr(batch)),
        total_kv=int(batch.context_lens.sum()),
        pcp_split=pcp,
        index_rows=aiter_mla.StagedIndexRows(
            rows=tokens + extra_rows, width=1, passes=None
        ),
    )


def _metadata(tokens, ubatches=None):
    from atom.utils.forward_context import AttentionMetaData

    md = AttentionMetaData(
        has_cached=False,
        sparse_cu_seqlens_q=torch.arange(tokens + 1, dtype=torch.int32),
        sparse_kv_last_page_lens=torch.ones(tokens, dtype=torch.int32),
    )
    md.run_sparse, md.ubatches = True, ubatches
    return md


def _finish(b, batch, staged, md, prefix=""):
    b.model_runner.forward_vars["sparse_kv_indptr"].np[
        : len(staged.sparse_counts) + 1
    ] = _host_indptr(batch)
    b._sparse_prefill_staged[prefix] = staged
    b._finish_prefill_batch(batch, md, prefix)


def _names(calls):
    return [name for name, _, _ in calls]


def _rows(md):
    """Whether the step's DCP sparse prefill transport is row-parallel."""
    return isinstance(md.dcp_sparse_prefill_kv, rp.DsaRowParallel)


_DEFAULT = [
    "_build_dcp_indexer_prefill_meta",
    "_dcp_sparse_prefill_step",
    "_finish_prefill_index_rows",
]


@pytest.mark.parametrize(
    "on,batch,staged_kw,md_kw,cap",
    [
        (False, ([16384], [16384]), {}, {}, 1 << 20),  # switch off
        (True, ([4095], [4095]), {}, {}, 1 << 20),  # under the bound
        (True, ([16384], [16384], True), {}, {}, 1 << 20),  # a dummy run
        (True, ([16384], [16384]), {}, {"ubatches": [1]}, 1 << 20),  # TBO
        (True, ([16384], [16384]), {"pcp": True}, {}, 1 << 20),
        (True, ([16384 + 131072], [16384]), {}, {}, 1 << 17),  # over the cap
        # Index rows that are not one a token (the indexer scores those).
        (True, ([16384], [16384]), {"extra_rows": 1}, {}, 1 << 20),
    ],
)
def test_a_step_it_does_not_take_runs_the_default_calls(
    monkeypatch, on, batch, staged_kw, md_kw, cap
):
    b, calls = _builder(monkeypatch, on=on, cap=cap)
    batch = _batch(*batch)
    md = _metadata(int(batch.seqlens_q.sum()), **md_kw)
    _finish(b, batch, _staged(batch, **staged_kw), md)
    expected = list(_DEFAULT)
    if staged_kw.get("pcp"):
        expected.insert(2, "_apply_pcp_reindex")
    assert _names(calls) == expected
    assert not _rows(md)


def test_a_q_builder_keeps_its_plan(monkeypatch):
    b, calls = _builder(monkeypatch, on=False, mode="q")
    batch = _batch([16384], [16384])
    md = _metadata(16384)
    _finish(b, batch, _staged(batch), md)
    assert _names(calls) == [
        "_build_dcp_indexer_prefill_meta",
        "_sparse_prefill_work_plan",
        "_finish_prefill_index_rows",
    ]
    assert calls[1][1] == (md, "", HEADS)


@pytest.mark.parametrize("graph_rows,taken", [(3072, True), (16384, False)])
def test_a_step_a_token_graph_bucket_holds_keeps_the_default_path(
    monkeypatch, graph_rows, taken
):
    """The largest recorded bucket, stored when the builder decided; the
    variable is not read again on a step."""
    monkeypatch.setenv("ATOM_TOKEN_GRAPH_SIZES", "256,65536")
    b, calls = _builder(monkeypatch)
    b._dsa_row_parallel_graph_rows = graph_rows
    batch = _batch([16384], [16384])
    md = _metadata(16384)
    _finish(b, batch, _staged(batch), md)
    assert _rows(md) is taken
    if not taken:
        assert _names(calls) == _DEFAULT


def test_a_tbo_micro_batch_keeps_the_default_path(monkeypatch):
    b, calls = _builder(monkeypatch)
    batch = _batch([16384], [16384])
    md = _metadata(16384)
    _finish(b, batch, _staged(batch), md, prefix="ub0_")
    assert _names(calls) == _DEFAULT and not _rows(md)


@pytest.mark.parametrize("tokens,taken", [(4095, False), (4096, True), (6144, True)])
def test_steps_from_4096_new_tokens_run_row_parallel(monkeypatch, tokens, taken):
    b, calls = _builder(monkeypatch)
    batch = _batch([65536 + tokens], [tokens])
    md = _metadata(tokens)
    _finish(b, batch, _staged(batch), md)
    assert _rows(md) is taken
    if not taken:
        assert _names(calls) == _DEFAULT


def test_the_first_row_parallel_step_is_logged_once(monkeypatch):
    logged = []
    monkeypatch.setattr(
        aiter_mla.logger, "info", lambda msg, *args: logged.append(msg % args)
    )
    b, _calls = _builder(monkeypatch)
    for tokens in (4095, 16384, 16384):
        batch = _batch([tokens], [tokens])
        md = _metadata(tokens)
        _finish(b, batch, _staged(batch), md)
        assert _rows(md) is (tokens >= 4096)
    steps = [m for m in logged if "first row-parallel step" in m]
    assert len(steps) == 1 and "16384 new tokens" in steps[0]


@pytest.mark.parametrize("decided", [False, True])
def test_the_first_prefill_decides_once(monkeypatch, decided):
    """A builder decides at its first prefill, a dummy one with no sparse
    step included (the memory profile's, before its hold), and never again."""
    b, _calls = _builder(monkeypatch, on=None)
    asked = []
    monkeypatch.setattr(
        b, "_resolve_dsa_row_parallel", lambda: asked.append(1) or decided
    )
    dummy = _batch([16384], [16384], True)
    b._sparse_prefill_staged[""] = None
    b._finish_prefill_batch(dummy, _metadata(16384), "")
    assert asked == [1] and b._dsa_row_parallel is decided
    batch = _batch([16384], [16384])
    md = _metadata(16384)
    _finish(b, batch, _staged(batch), md)
    assert asked == [1] and _rows(md) is decided


@pytest.mark.parametrize("rank", [0, 3, 7])
@pytest.mark.parametrize("ctx,tokens", [(0, 16384), (114688, 16384), (0, 8195)])
def test_a_step_it_takes_plans_this_ranks_rows(monkeypatch, rank, ctx, tokens):
    b, calls = _builder(monkeypatch, rank=rank)
    batch = _batch([ctx + tokens], [tokens])
    md = _metadata(tokens)
    _finish(b, batch, _staged(batch), md)
    assert _names(calls) == [
        "_build_dcp_indexer_prefill_meta",
        "_sparse_prefill_work_plan",
        "_finish_prefill_index_rows",
    ]
    plan = md.dcp_sparse_prefill_kv
    assert isinstance(plan, rp.DsaRowParallel)
    stride = -(-tokens // WORLD)
    first, end = min(rank * stride, tokens), min((rank + 1) * stride, tokens)
    split = plan.split
    assert (plan.num_tokens, split.first, split.end, split.stride) == (
        tokens,
        first,
        end,
        stride,
    )
    # One split: the index rows are built on the plan's own.
    _name, args, _kw = calls[2]
    assert args[5] is split
    host = _host_indptr(batch)
    assert plan.kv_base == host[first]
    assert plan.kv_indptr.tolist() == (host[first : end + 1] - host[first]).tolist()
    assert plan.cu_seqlens_q.tolist() == list(range(end - first + 1))
    assert plan.last_page_lens.tolist() == [1] * (end - first)
    assert plan.no_slots.tolist() == [-1] * (end - first)
    # The "kv" transport's gather layout over the whole context.
    assert plan.kv.rows_pad == dcp_ops.dcp_sparse_prefill_kv_rows(
        [ctx + tokens], WORLD, BLOCK
    )
    assert not plan.front and plan.kv.new_meta is None
    # One plan of this rank's rows at the "q" plan's (group) width, into the
    # step's own buffers.
    _name, (rows, prefix, heads), kw = calls[1]
    assert rows.sparse_kv_indptr is plan.kv_indptr
    assert rows.sparse_cu_seqlens_q is plan.cu_seqlens_q
    assert (prefix, heads, kw) == ("", HEADS, {})
    assert dict(plan.work) == {n: n for n in PERSISTENT_WORK_BUFFERS}


@pytest.mark.parametrize("rank", [0, 3, 7])
@pytest.mark.parametrize(
    "ctxs,tokens", [([0], [16384]), ([114688], [16384]), ([0, 70000], [5000, 3195])]
)
def test_a_front_step_plans_its_new_rows(monkeypatch, rank, ctxs, tokens):
    """With the front, the gathered KV holds each request's cached rows, then
    every rank's ``stride`` new rows: token ``j`` at rank ``j // stride``'s
    block, row ``rows_pad + j % stride``; this rank's q tail writes its rows
    at ``new_slots``."""
    b, _calls = _builder(monkeypatch, rank=rank)
    b._dsa_row_parallel_front = True
    batch = _batch([c + t for c, t in zip(ctxs, tokens)], tokens)
    total = sum(tokens)
    md = _metadata(total)
    _finish(b, batch, _staged(batch), md)
    plan = md.dcp_sparse_prefill_kv
    stride = -(-total // WORLD)
    first, end = min(rank * stride, total), min((rank + 1) * stride, total)
    assert plan.front and (plan.split.first, plan.split.end) == (first, end)
    kv = plan.kv
    assert kv.rows_pad == dcp_ops.dcp_sparse_prefill_kv_rows(ctxs, WORLD, BLOCK)
    assert (kv.new_stride, kv.block_rows) == (stride, kv.rows_pad + stride)
    starts = np.concatenate([[0], np.cumsum(tokens)[:-1]])
    assert kv.new_meta.view(3, -1).tolist() == [ctxs, starts.tolist(), tokens]
    assert plan.new_slots.tolist() == list(
        range(kv.rows_pad, kv.rows_pad + end - first)
    )


@pytest.mark.parametrize("spare,taken", [(0, True), (-1, False)])
def test_the_front_s_new_rows_count_against_the_cap(monkeypatch, spare, taken):
    tokens, ctx = 16000, 114688
    cached = WORLD * dcp_ops.dcp_sparse_prefill_kv_rows([ctx], WORLD, BLOCK)
    b, _calls = _builder(monkeypatch, cap=cached + WORLD * 2000 + spare)
    b._dsa_row_parallel_front = True
    batch = _batch([ctx + tokens], [tokens])
    md = _metadata(tokens)
    _finish(b, batch, _staged(batch), md)
    assert _rows(md) is taken


def test_the_switch_off_resolves_nothing(monkeypatch):
    monkeypatch.setenv("ATOM_DSA_ROW_PARALLEL_PREFILL", "0")
    b = object.__new__(aiter_mla.AiterMLAMetadataBuilder)
    assert b._resolve_dsa_row_parallel() is False


def _resolvable(monkeypatch, mode="auto", layers=None, buckets=(), **kw):
    monkeypatch.setenv("ATOM_DSA_ROW_PARALLEL_PREFILL", "1")
    monkeypatch.setattr("atom.plugin.is_plugin_mode", lambda: False)
    monkeypatch.setattr("atom.distributed.pcp_utils.pcp_is_enabled", lambda: False)
    monkeypatch.setattr(
        dcp_ops,
        "warm_dcp_sparse_prefill_kv_index",
        lambda *a, **k: warmed.append((a, k)),
    )
    warmed = []
    b = object.__new__(aiter_mla.AiterMLAMetadataBuilder)
    b.is_sparse, b.dcp_world_size, b.block_size = True, WORLD, 1
    b._indexer_fp4, b.index_kpool = True, 1
    b.sparse_dcp_metadata_rebuild, b.dcp_sparse_prefill_nonps = True, False
    b._dcp_sparse_prefill_mode = mode
    b.cp_kv_cache_interleave_size, b.index_topk, b.device = 1, TOPK, "dev"
    if layers is None:
        layers = [_sparse_impl()]
    b.model_runner = SimpleNamespace(
        config=SimpleNamespace(
            kv_cache_dtype="fp8",
            hf_config=SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64),
        ),
        model=SimpleNamespace(modules=lambda: layers),
        prefill_token_buckets=lambda: list(buckets),
    )
    for k, v in kw.items():
        setattr(b, k, v)
    return b, warmed


@pytest.mark.parametrize(
    "mode,front,warmed",
    [("auto", "0", False), ("q", "0", True), ("auto", "1", True), ("q", "1", True)],
)
def test_the_switch_on_warms_the_index_kernel_once(monkeypatch, mode, front, warmed):
    """The "kv" transport warms the same index kernel unless it is off; the
    front warms its new-rows variant and `write_new_kv`."""
    monkeypatch.setenv("ATOM_DSA_ROW_PARALLEL_PREFILL_FRONT", front)
    writes = []
    monkeypatch.setattr(dcp_ops, "warm_write_new_kv", lambda *a: writes.append(a))
    b, warmed_calls = _resolvable(monkeypatch, mode)
    assert b._resolve_dsa_row_parallel() is True
    assert b._dsa_row_parallel_kv_max_rows == 1 << 20
    assert b._dsa_row_parallel_front is (front == "1")
    expected = [((WORLD, 1, TOPK, "dev"), {"new_rows": front == "1"})]
    assert warmed_calls == (expected if warmed else [])
    assert writes == ([(576, "dev")] if front == "1" else [])


def test_the_cap_is_the_kv_transports(monkeypatch):
    monkeypatch.setenv("ATOM_DCP_SPARSE_PREFILL_KV_MAX_TOKENS", "4096")
    b, _ = _resolvable(monkeypatch)
    assert b._resolve_dsa_row_parallel() is True
    assert b._dsa_row_parallel_kv_max_rows == 4096


@pytest.mark.parametrize(
    "graphs,buckets,rows",
    [(True, (3072, 256), 3072), (True, (), 0), (False, (3072, 256), 0)],
)
def test_the_largest_recorded_bucket_is_stored_once(monkeypatch, graphs, buckets, rows):
    """The runner's own buckets (`prefill_token_buckets`), not the variable:
    none for a builder that records no token graph."""
    monkeypatch.setenv("ATOM_TOKEN_GRAPH_SIZES", "65536")
    monkeypatch.setattr(
        aiter_mla.AiterMLAMetadataBuilder, "supports_token_graph", graphs
    )
    b, _ = _resolvable(monkeypatch, buckets=buckets)
    assert b._resolve_dsa_row_parallel() is True
    assert b._dsa_row_parallel_graph_rows == rows


def test_the_non_persistent_kernel_refuses_it(monkeypatch):
    """`ATOM_DCP_SPARSE_PREFILL_NONPS` builds no work plan for a step
    (`_dcp_sparse_prefill_step` returns early), and a row-parallel step reads
    one."""
    monkeypatch.setenv("ATOM_DCP_SPARSE_PREFILL_NONPS", "1")
    layer = _sparse_impl()
    b, _ = _resolvable(monkeypatch, layers=[layer], dcp_sparse_prefill_nonps=True)
    assert b._resolve_dsa_row_parallel() is False
    assert rp.is_on(layer) is False


def test_the_switch_on_where_it_cannot_run_warns(monkeypatch):
    warned = []
    monkeypatch.setattr(
        aiter_mla.logger, "warning", lambda msg, *a: warned.append(msg % a)
    )
    layer = _sparse_impl()
    b, _ = _resolvable(monkeypatch, layers=[layer], _indexer_fp4=False)
    assert b._resolve_dsa_row_parallel() is False
    assert warned and "non-FP4 indexer" in warned[0]
    assert rp.is_on(layer) is False


# ──────────────────────────────────────────────── the layers ──


def _impl(**kw):
    a = attention_mla.MLAAttention.__new__(attention_mla.MLAAttention)
    if kw.pop("opt_in", True):
        rp.opt_in(a)
    fields = {
        "layer_num": 4,
        "dcp_world_size": 8,
        "qrep_enabled": True,
        "pbm_enabled": True,
        "W_V_dcp_scale": None,
        "dcp_sparse_prefill_plan_native": True,
        "use_seg_mla": False,
        "kv_shuffled": False,
        "_fused_q_head_pad": False,
        "kv_cache_dtype": "fp8",
    }
    fields.update(kw)
    for k, v in fields.items():
        setattr(a, k, v)
    return a


def _sparse_impl(**kw):
    a = _impl(**kw)
    a.is_sparse_mla = True
    return a


@pytest.mark.parametrize(
    "change",
    [
        {"opt_in": False},
        {"dcp_world_size": 1},
        {"qrep_enabled": False},
        {"pbm_enabled": False},
        {"W_V_dcp_scale": torch.ones(1)},
        {"dcp_sparse_prefill_plan_native": False},
        {"use_seg_mla": True},
        {"kv_shuffled": True},
        {"_fused_q_head_pad": True},
        {"kv_format": object()},
        {"kv_cache_dtype": "bf16"},
    ],
)
def test_a_layer_that_cannot_run_it_says_why(change):
    assert rp.layer_blocker(_impl()) is None
    why = rp.layer_blocker(_impl(**change))
    assert why and why.startswith("layer 4: ")


def test_a_layer_opts_in_without_turning_on():
    a = attention_mla.MLAAttention.__new__(attention_mla.MLAAttention)
    a.layer_num = 4
    assert rp.layer_blocker(_impl(opt_in=False)).endswith("did not opt in")
    rp.opt_in(a)
    assert a in rp._opted_in and rp.is_on(a) is False
    rp.turn_on(a)
    assert rp.is_on(a) is True
    # The state stays in the module: the shared MLAAttention carries none.
    assert not {"dsa_row_parallel_opt_in", "dsa_row_parallel_on"} & vars(a).keys()


def _drafter(layer, block):
    return SimpleNamespace(
        is_block_drafter=block, model=SimpleNamespace(modules=lambda: [layer])
    )


@pytest.mark.parametrize(
    "target_change,drafter,ready",
    [
        ({}, None, True),
        ({"qrep_enabled": False}, None, False),
        # A drafter that runs as a prefill forwards under the same metadata.
        ({}, (False, {"opt_in": False}), False),
        ({}, (False, {}), True),
        # A block drafter (DSpark) plans its own block, as a decode.
        ({}, (True, {"opt_in": False}), True),
    ],
)
def test_every_sparse_layer_must_be_ready(monkeypatch, target_change, drafter, ready):
    warned = []
    monkeypatch.setattr(aiter_mla.logger, "warning", lambda *a: warned.append(a))
    good, other = _sparse_impl(), _sparse_impl(**target_change)
    dense = _impl(opt_in=False)
    dense.is_sparse_mla = False
    b, _ = _resolvable(monkeypatch, layers=[good, dense, other])
    sparse = [good, other]
    if drafter is not None:
        block, change = drafter
        draft = _sparse_impl(**change)
        b.model_runner.drafter = _drafter(draft, block)
        if not block:
            sparse.append(draft)
    assert b._resolve_dsa_row_parallel() is ready
    assert len(warned) == (0 if ready else 1)
    # The answer reaches every layer the builder checked, and no other.
    assert [rp.is_on(layer) for layer in sparse] == [ready] * len(sparse)
    assert rp.is_on(dense) is False


def test_a_model_without_a_sparse_layer_cannot_run_it(monkeypatch):
    warned = []
    monkeypatch.setattr(
        aiter_mla.logger, "warning", lambda msg, *a: warned.append(msg % a)
    )
    dense = _impl()
    dense.is_sparse_mla = False
    b, _ = _resolvable(monkeypatch, layers=[dense])
    assert b._resolve_dsa_row_parallel() is False
    assert "no sparse MLA layer" in warned[0]


# ─────────────────────────────────────────────── the indexer ──


def _plan(tokens=40, rank=1, world=4):
    """A row-parallel step's transport (the fields the indexer reads)."""
    from atom.model_ops.indexer import RowSplit

    split = RowSplit.of(tokens, rank, world)
    plan = rp.DsaRowParallel(
        tokens, split, object(), 0, None, None, None, None, work={}
    )
    return plan, split


def _indexer_call(
    monkeypatch, plan, split, tokens=40, topk=128, is_prefill=True, dcp=4
):
    f = indexer_forward
    called = []
    for name in (
        "triton_dcp_sparse_prefill_kv_index",
        "triton_filter_and_convert_dcp_index_prefill",
        "triton_convert_req_index_to_global_index",
        "_dcp_prefill_exchange",
    ):
        monkeypatch.setattr(
            f, name, lambda *a, _n=name, **kw: called.append((_n, a, kw))
        )
    monkeypatch.setattr(f, "get_dcp_world_size", lambda: dcp)
    monkeypatch.setattr(f, "get_dcp_rank", lambda: 1)
    monkeypatch.setattr(f, "pcp_is_enabled", lambda: False)
    monkeypatch.setattr(f, "indexer_k_quant_and_cache", lambda *a, **kw: None)
    cache = object()
    monkeypatch.setattr(f, "_index_cache", lambda *a: cache)
    scored = torch.arange(tokens * 2, dtype=torch.int32).view(tokens, 2)

    def score_topk(query, weights, index_cache, rows, **kw):
        called.append(("score_topk", (index_cache, rows), kw))
        return scored

    monkeypatch.setattr(f, "score_topk", score_topk)
    indexer = SimpleNamespace(
        _indexer_fp4=False,
        use_nope_cache_fusion=False,
        _index_cache_layout=None,
        exchange_stream=object(),
    )
    monkeypatch.setattr(f, "_exchange_stream", lambda s: s)
    monkeypatch.setattr(
        f,
        "get_current_atom_config",
        lambda: SimpleNamespace(
            kv_cache_block_size=16,
            dcp_config=SimpleNamespace(interleave_size=2),
            compilation_config=SimpleNamespace(static_forward_context={"idx": indexer}),
        ),
    )
    from atom.model_ops.indexer import IndexRows

    md = SimpleNamespace(
        slot_mapping=None,
        run_sparse=True,
        index_rows=MagicMock(spec=IndexRows, split=split, out_rows=tokens, passes=None),
        dcp_sparse_prefill_kv=plan,
        max_seqlen_q=1,
        cu_seqlens_q=None,
        kv_indptr=None,
        kv_indices=None,
        sparse_kv_indptr=torch.arange(tokens + 1, dtype=torch.int32),
        batch_id_per_q_token=torch.zeros(tokens, dtype=torch.int32),
        sparse_kv_indices=object(),
    )
    md.index_rows._replace = lambda **kw: ("rows", kw)
    monkeypatch.setattr(
        f,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata=md,
            context=SimpleNamespace(is_dummy_run=False, is_prefill=is_prefill),
            tr_graph=None,
        ),
    )
    args = dict.fromkeys(inspect.signature(f.sparse_attn_indexer).parameters)
    args.update(
        hidden_states=torch.zeros(tokens, 8),
        k_cache_prefix="idx.k_cache",
        kv_cache=torch.zeros(1, 16, 4),
        topk_tokens=topk,
        use_qk_rope_cache_fusion=False,
    )
    f.sparse_attn_indexer(**args)
    return called, md, scored, cache


def test_an_indexer_without_a_plan_runs_the_exchange(monkeypatch):
    split = _plan()[1]
    called, *_ = _indexer_call(monkeypatch, None, split)
    assert [c[0] for c in called] == ["_dcp_prefill_exchange"]


def test_an_indexer_without_a_transport_never_checks_it(monkeypatch):
    """A prefill with no DCP transport (every non-DCP one) skips the
    row-parallel isinstance check."""
    _count_checks(monkeypatch, indexer_forward)
    called, *_ = _indexer_call(monkeypatch, None, _plan()[1])
    assert [c[0] for c in called] == ["_dcp_prefill_exchange"]
    assert _CountedCheck.checks == 0


def test_a_decode_indexer_ignores_a_plan(monkeypatch):
    """Only a prefill reads the transport: a decode keeps its own path."""
    plan, split = _plan()
    called, *_ = _indexer_call(monkeypatch, plan, split, is_prefill=False, dcp=1)
    assert [c[0] for c in called] == [
        "score_topk",
        "triton_convert_req_index_to_global_index",
    ]


@pytest.mark.parametrize("indexer_rank", [1, 2])
def test_row_parallel_selection_scores_and_maps_only_its_rows(
    monkeypatch, indexer_rank
):
    """The plan's split is the one split: the indexer scores the plan's rows,
    whatever split its rows carry."""
    plan, _ = _plan(rank=1)
    _, split = _plan(rank=indexer_rank)
    called, md, scored, cache = _indexer_call(monkeypatch, plan, split)
    assert [c[0] for c in called] == [
        "score_topk",
        "triton_dcp_sparse_prefill_kv_index",
    ]
    (_, (index_cache, rows), _), (_, args, kw) = called
    # Its rows alone: a world of one, nothing gathered.
    assert index_cache is cache
    assert rows == ("rows", {"split": plan.split._replace(world=1)})
    first, end = plan.split.first, plan.split.end
    indptr, batch_ids, topk, kv, world = args
    assert torch.equal(indptr, md.sparse_kv_indptr[first : end + 1])
    assert torch.equal(batch_ids, md.batch_id_per_q_token[first:end])
    assert torch.equal(topk, scored[first:end])
    assert (kv, world) == (plan.kv, 4)
    assert kw == {
        "out": md.sparse_kv_indices,
        "NUM_TOPK_TOKENS": 128,
        "cp_kv_cache_interleave_size": 2,
    }


# ──────────────────────────────────────────────── sparse MLA ──


def _forward(monkeypatch, a, plan, *, is_prefill=True):
    md = SimpleNamespace(run_sparse=True, dcp_sparse_prefill_kv=plan)
    monkeypatch.setattr(
        attention_mla,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata=md,
            context=SimpleNamespace(is_dummy_run=False, is_prefill=is_prefill),
            kv_cache_data={"layer_4": SimpleNamespace(k_cache="cache")},
        ),
    )
    seen = []

    def row_parallel(*args):
        seen.append(("row_parallel", args))
        raise _Stop

    def default(name):
        def run(self, *args, **kw):
            seen.append((name, args))
            raise _Stop

        return run

    monkeypatch.setattr(attention_mla.dsa_row_parallel, "prefill", row_parallel)
    monkeypatch.setattr(
        attention_mla.MLAAttention, "_q_proj_and_k_up_proj", default("default")
    )
    monkeypatch.setattr(attention_mla.MLAAttention, "decode_q_out", default("decode"))
    q, k_nope, k_rope, pos = (torch.zeros(4, 8) for _ in range(4))
    with pytest.raises(_Stop):
        attention_mla.MLAAttention.forward_impl(a, q, k_nope, k_rope, pos)
    return seen, md, (q, k_nope, k_rope, pos)


def _layer(**kw):
    kw = {"qrep_enabled": True, **kw}
    a = _sparse_impl(**kw)
    a.use_seg_mla = False
    a.dcp_prefill_qrep = False
    a.kv_format = None
    return a


class _CountedCheck(type):
    """A stand-in `DsaRowParallel` that counts the isinstance checks."""

    checks = 0

    def __instancecheck__(cls, obj):
        _CountedCheck.checks += 1
        return False


def _count_checks(monkeypatch, module):
    monkeypatch.setattr(_CountedCheck, "checks", 0)
    monkeypatch.setattr(module, "DsaRowParallel", _CountedCheck("D", (), {}))


def test_a_sparse_prefill_without_a_plan_runs_the_default_path(monkeypatch):
    seen, *_ = _forward(monkeypatch, _layer(qrep_enabled=False), None)
    assert [s[0] for s in seen] == ["default"]


def test_a_layer_without_qrep_never_checks_the_transport(monkeypatch):
    """A non-QREP layer (every layer without DCP) skips the row-parallel
    check, even under DCP."""
    _count_checks(monkeypatch, rp)
    seen, *_ = _forward(monkeypatch, _layer(qrep_enabled=False), None)
    assert [s[0] for s in seen] == ["default"]
    assert _CountedCheck.checks == 0


def test_a_sparse_prefill_with_a_plan_runs_row_parallel(monkeypatch):
    plan, _ = _plan()
    a = _layer()
    seen, md, (q, k_nope, k_rope, pos) = _forward(monkeypatch, a, plan)
    ((name, args),) = seen
    assert name == "row_parallel"
    assert args == (a, q, k_nope, k_rope, pos, None, "cache", md)


@pytest.mark.parametrize(
    "layer_kw,is_prefill,path",
    [
        ({}, False, "decode"),  # only a prefill reads the transport
        ({"qrep_enabled": False}, True, "default"),  # only with QREP (DCP-only)
    ],
)
def test_a_plan_outside_a_dcp_sparse_prefill_is_not_read(
    monkeypatch, layer_kw, is_prefill, path
):
    plan, _ = _plan()
    seen, *_ = _forward(monkeypatch, _layer(**layer_kw), plan, is_prefill=is_prefill)
    assert [s[0] for s in seen] == [path]


def test_a_layer_the_builder_did_not_turn_on_refuses_the_step():
    plan, _ = _plan()
    md = SimpleNamespace(dcp_sparse_prefill_kv=plan)
    with pytest.raises(RuntimeError, match="did not turn it on"):
        rp.prefill(_layer(), None, None, None, None, None, None, md)


def _hold(monkeypatch, a, mode):
    monkeypatch.setenv("ATOM_DCP_SPARSE_PREFILL", mode)
    # The switch alone holds nothing: the builder's answer does.
    monkeypatch.setenv("ATOM_DSA_ROW_PARALLEL_PREFILL", "1")
    monkeypatch.setenv("ATOM_MLA_PAGE_SIZE", "1")
    monkeypatch.setattr("atom.plugin.is_plugin_mode", lambda: False)
    monkeypatch.setattr("atom.distributed.pcp_utils.pcp_is_enabled", lambda: False)
    monkeypatch.setattr(
        attention_mla,
        "get_current_atom_config",
        lambda: SimpleNamespace(
            max_num_seqs=256, max_num_batched_tokens=16, kv_cache_block_size=16
        ),
    )
    held, real = [], torch.empty

    def empty(*size, dtype=None, **kw):
        if dtype is torch.uint8:
            held.append(size[0])
            size = (0,)
        return real(*size, dtype=dtype, **kw)

    monkeypatch.setattr(torch, "empty", empty)
    a._hold_dcp_sparse_prefill_scratch(5, "cpu")
    return held


@pytest.mark.parametrize("mode", ["q", "auto"])
@pytest.mark.parametrize("on", [False, True])
@pytest.mark.parametrize("padded_heads", [96, 128])
def test_a_dummy_prefill_holds_the_gather_when_turned_on(
    monkeypatch, mode, on, padded_heads
):
    """A row-parallel step's buffers at the batch budget (the gather at the
    cap; a padded kernel width holds the padded query too), or the "kv"
    transport's hold if larger: a step takes one path. A layer its model
    opted in but the builder did not turn on holds none of it."""
    a = _impl(kv_lora_rank=512, qk_rope_head_dim=64)
    if on:
        rp.turn_on(a)
    a.num_heads, a.padded_num_heads = 12, 16
    a.qrep_num_heads, a.dcp_sparse_prefill_num_heads = 96, padded_heads
    a.v_head_dim = 128
    gather = rp.scratch_bytes(
        1 << 20, WORLD, 16, **{**_SCRATCH, "padded_heads": padded_heads}
    )
    kv = []
    if mode != "q":
        rows = dcp_ops.dcp_sparse_prefill_kv_profile_rows(
            mode, 16, 12, 256, 16, WORLD, 1 << 20
        )
        kv = [
            dcp_ops.dcp_sparse_prefill_kv_scratch_bytes(16, 12, 16, 512, 64, 1, 8, rows)
        ]
    want = [max([gather, *kv])] if on else kv
    assert _hold(monkeypatch, a, mode) == want


def _row_parallel_layer(monkeypatch, calls, *, absorb, padded_heads=8):
    a = _impl(kv_lora_rank=512, qk_rope_head_dim=64)
    rp.turn_on(a)
    a.num_heads, a.qrep_num_heads = 2, 8
    a.dcp_sparse_prefill_num_heads = padded_heads
    a.dtype = torch.bfloat16
    a.scale = 0.5
    a._q_scale, a._k_scale = torch.ones(1), torch.ones(1) * 2
    a.dcp_group = SimpleNamespace(world_size=4, device_group=None)
    a.W_V_dcp = torch.zeros(8, 3, 512)
    a.rotary_emb = SimpleNamespace(cos_cache="cos", sin_cache="sin", is_neox_style=True)
    a.o_proj = lambda x: ("o_proj", x)
    a._absorb_into_q_out = lambda kv_cache, dtype_q: absorb

    def q_proj(x, group=False, k_up_proj=True):
        calls.append(("q_proj", x, group, k_up_proj))
        return "q_nope", "q_rope"

    def write_q_out(*args, **kw):
        calls.append(("write_q_out", args, kw))
        return torch.zeros(3, 8, 576)

    a._q_proj_and_k_up_proj = q_proj
    a._write_q_out = write_q_out
    monkeypatch.setattr(
        attention_mla,
        "fused_qk_rope_concat_and_cache_mla",
        lambda *args, **kw: calls.append(("kv_write", args, kw)),
    )
    monkeypatch.setattr(
        dcp_ops,
        "dcp_gather_sparse_prefill_kv",
        lambda *args: calls.append(("gather", args)) or torch.zeros(40, 1, 576),
    )

    def mla(q, kv, o, cu, indptr, indices, lpl, max_q, **kw):
        calls.append(
            ("mla", (q.shape, kv.shape, o.shape, cu, indptr, indices, lpl), kw)
        )
        # Head h of every row holds h, so the head restore can be checked.
        o.copy_(torch.arange(o.shape[1], dtype=o.dtype)[None, :, None].expand_as(o))

    monkeypatch.setattr(attention_mla, "mla_decode_fwd", mla)

    def bmm(x, w, YQ):
        calls.append(("v_proj", x.clone(), w, YQ.shape))
        YQ.fill_(1.0)

    monkeypatch.setattr(attention_mla, "_aiter_triton_bf16_bmm", bmm)
    monkeypatch.setattr(
        rp,
        "rows_to_heads",
        lambda projected, rows, group: calls.append(("a2a", projected.shape, rows))
        or "heads",
    )
    return a


@pytest.mark.parametrize("padded_heads", [8, 16])
@pytest.mark.parametrize("absorb", [True, False])
def test_a_row_parallel_layer_runs_its_rows(monkeypatch, absorb, padded_heads):
    from atom.model_ops.indexer import RowSplit

    calls = []
    a = _row_parallel_layer(
        monkeypatch, calls, absorb=absorb, padded_heads=padded_heads
    )
    tokens = 10
    split = RowSplit.of(tokens, 1, 4)
    first, end, stride = split.first, split.end, split.stride
    assert (first, end, stride) == (3, 6, 3)
    plan = rp.DsaRowParallel(
        num_tokens=tokens,
        split=split,
        kv=object(),
        kv_base=7,
        kv_indptr=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        cu_seqlens_q=torch.arange(4, dtype=torch.int32),
        last_page_lens=torch.ones(3, dtype=torch.int32),
        no_slots=torch.full((3,), -1, dtype=torch.int64),
        work={n: n for n in PERSISTENT_WORK_BUFFERS},
    )
    md = SimpleNamespace(
        dtype_q=torch.float8_e4m3fn,
        slot_mapping=torch.arange(tokens),
        sparse_kv_indices=torch.arange(100, dtype=torch.int32),
        dcp_sparse_prefill_kv=plan,
    )
    q = torch.arange(tokens, dtype=torch.float32)[:, None].repeat(1, 4)
    k_nope = torch.zeros(tokens, 512, dtype=torch.bfloat16)
    k_rope = torch.zeros(tokens, 64, dtype=torch.bfloat16)
    pos = torch.arange(tokens)
    cache = torch.zeros(4, 16, 576, dtype=torch.float8_e4m3fn)
    out = rp.prefill(a, q, k_nope, k_rope, pos, None, cache, md)
    assert out == ("o_proj", "heads")
    names = [c[0] for c in calls]
    assert names == [
        "kv_write",
        "q_proj",
        "write_q_out",
        "gather",
        "mla",
        "v_proj",
        "a2a",
    ]
    # Every new token's KV at this rank's slots, a one-head query stand-in.
    _, args, kw = calls[0]
    assert args[2] is k_nope and args[3] is k_rope
    assert args[0].shape == (tokens, 1, 512) and args[5].shape == (tokens, 1, 576)
    assert args[6] is md.slot_mapping and args[9] is pos
    assert kw["compute_all_q_rope"] is False
    # This rank's rows: the group's heads, written with no KV slot.
    _, x, group, k_up = calls[1]
    assert torch.equal(x, q[first:end]) and group is True and k_up is (not absorb)
    _, args, kw = calls[2]
    assert args[:2] == ("q_nope", "q_rope")
    assert torch.equal(args[2], k_nope[first:end]) and torch.equal(
        args[4], pos[first:end]
    )
    assert args[7] is True and args[8] is plan.no_slots
    assert kw == {"absorb_into_q_out": absorb}
    assert calls[3][1] == (a.dcp_group, cache, plan.kv)
    # Its rows over their whole top-k at the kernel's width, no LSE, the
    # builder's whole-row plan.
    _, (qs, kvs, os_, cu, indptr, indices, lpl), kw = calls[4]
    assert qs == (3, padded_heads, 576) and kvs == (40, 1, 1, 576)
    assert os_ == (3, padded_heads, 512)
    assert cu is plan.cu_seqlens_q and indptr is plan.kv_indptr
    assert lpl is plan.last_page_lens and torch.equal(indices, md.sparse_kv_indices[7:])
    assert kw["return_lse"] is False and kw["has_partials"] is False
    assert {n: kw[n] for n in PERSISTENT_WORK_BUFFERS} == plan.work
    # V for its rows and the group's heads alone (a padded kernel's extra
    # heads dropped), head-major with the rank's stride.
    _, v_in, _w, yq = calls[5]
    heads = torch.arange(8, dtype=v_in.dtype)[:, None, None].expand(8, 3, 512)
    assert torch.equal(v_in, heads) and yq == (8, 3, 3)
    assert calls[6][1:] == ((8, 3, 3), tokens)


def test_a_row_parallel_layer_refuses_a_scaled_q(monkeypatch):
    a = _row_parallel_layer(monkeypatch, [], absorb=True)
    md = SimpleNamespace(dtype_q=torch.float8_e4m3fn, dcp_sparse_prefill_kv=None)
    cache = torch.zeros(4, 16, 576, dtype=torch.float8_e4m3fn)
    with pytest.raises(RuntimeError, match="BF16 q"):
        rp.prefill(a, None, None, None, None, torch.ones(1), cache, md)


# ──────────────────────────────────────────────── Kimi-K3.1 ──


class _Module(torch.nn.Module):
    def __init__(self, *args, **kw):
        super().__init__()


def _kimi_attention(monkeypatch, *, dsa_layer, fused_q_norm):
    """KimiFullAttention built on stand-ins for its sublayers: the real
    __init__ decides the opt-in."""
    from atom.utils import envs

    with atom_without_aiter() as load:
        kimi = load("atom.models.kimi_k3.model")
    attention = SimpleNamespace(impl=type("Impl", (), {})())
    for name in (
        "FusedIndexerProjection",
        "MergedReplicatedLinear",
        "RMSNorm",
        "ColumnParallelLinear",
        "RowParallelLinear",
        "NoPositionalRotaryEmbedding",
        "Indexer",
    ):
        monkeypatch.setattr(kimi, name, _Module)
    monkeypatch.setattr(kimi, "MLAModules", lambda **kw: None)
    monkeypatch.setattr(kimi, "Attention", lambda *a, **kw: attention)
    monkeypatch.setattr(kimi, "qrep_tp_override", lambda tp: {})
    monkeypatch.setattr(kimi, "indexer_projection_fusable", lambda *a: True)
    monkeypatch.setattr(kimi, "get_tensor_model_parallel_world_size", lambda: 8)
    monkeypatch.setattr(kimi, "is_plugin_mode", lambda: False)
    qtype = kimi.dtypes.fp8 if fused_q_norm else torch.bfloat16
    monkeypatch.setattr(
        kimi, "effective_layer_quant", lambda *a: (kimi.QuantType.No, qtype)
    )
    monkeypatch.setattr(kimi, "_is_e8m0_blockscale", lambda *a: False)
    config = SimpleNamespace(
        hidden_size=64,
        num_attention_heads=8,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        q_lora_rank=32,
        kv_lora_rank=512,
        dsa_layer_indices=(3,) if dsa_layer else (),
        index_head_dim=128,
        index_n_heads=32,
        index_topk=2048,
        max_position_embeddings=4096,
    )
    monkeypatch.setattr(kimi, "_text_config", lambda hf: config)
    atom_config = SimpleNamespace(
        hf_config=config, kv_cache_dtype="fp8", index_cache_dtype="fp4"
    )
    # The model reads no switch: the builder decides.
    monkeypatch.setattr(envs, "ATOM_DSA_ROW_PARALLEL_PREFILL", False, raising=False)
    kimi.KimiFullAttention(atom_config, None, prefix="model.layers.3.self_attn")
    return attention.impl


@pytest.mark.parametrize(
    "dsa_layer,fused_q_norm,opted_in",
    [(True, False, True), (True, True, False), (False, False, False)],
)
def test_kimi_opts_its_sparse_layers_in_when_q_is_unscaled(
    monkeypatch, dsa_layer, fused_q_norm, opted_in
):
    """KimiFullAttention opts its MLA impl in for a layer with a DSA indexer
    whose q is not quantized by the fused q-norm, without reading the
    switch."""
    impl = _kimi_attention(monkeypatch, dsa_layer=dsa_layer, fused_q_norm=fused_q_norm)
    assert (impl in rp._opted_in) is opted_in
