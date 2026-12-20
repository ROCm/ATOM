# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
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
    of its heads, rows past the step undefined and cut or padded away."""
    world, h, v, tokens = 4, 2, 3, 10
    stride = -(-tokens // world)
    full = torch.arange(tokens * world * h * v, dtype=torch.float32).view(
        tokens, world * h, v
    )
    sends = []
    for r in range(world):
        first, end = min(r * stride, tokens), min((r + 1) * stride, tokens)
        p = torch.full((world * h, stride, v), -1.0)
        p[:, : end - first] = full[first:end].transpose(0, 1)
        sends.append(p.view(world, h, stride, v))
    for r in range(world):

        def a2a(recv, send, group=None, r=r):
            for s in range(world):
                recv[s] = sends[s][r]

        monkeypatch.setattr(torch.distributed, "all_to_all_single", a2a)
        group = SimpleNamespace(world_size=world, device_group=None)
        mine = full[:, r * h : (r + 1) * h].reshape(tokens, h * v)
        for rows in (tokens, tokens + 5, tokens - 1):
            got = rp.rows_to_heads(sends[r].view(world * h, stride, v), rows, group)
            assert got.shape == (rows, h * v)
            n = min(rows, tokens)
            assert torch.equal(got[:n], mine[:n])


_SCRATCH = {
    "group_heads": 96,
    "kernel_heads": 96,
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
    padded = rp.scratch_bytes(1 << 20, 8, 16384, **{**_SCRATCH, "kernel_heads": 128})
    assert padded == got + rows * 128 * 576 + rows * 32 * 512 * 2


_OK = {
    "is_sparse": True,
    "dcp_world_size": 8,
    "kv_cache_dtype": "fp8",
    "mla_page_size": 1,
    "indexer_fp4": True,
    "index_kpool": 1,
    "persistent_plan": True,
}


@pytest.mark.parametrize(
    "change",
    [
        {"is_sparse": False},
        {"dcp_world_size": 1},
        {"kv_cache_dtype": "bf16"},
        {"mla_page_size": 64},
        {"indexer_fp4": False},
        {"index_kpool": 4},
        {"persistent_plan": False},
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
    assert AttentionMetaData().dsa_row_parallel is None
    assert aiter_mla.AiterMLAMetadataBuilder._dsa_row_parallel is False
    assert attention_mla.MLAAttention.dsa_row_parallel is False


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
    b._dsa_row_parallel_max_kv_rows = cap
    b._dsa_row_parallel_layers = True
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


def _staged(batch, passes=None, pcp=False):
    tokens = int(batch.seqlens_q.sum())
    return aiter_mla.StagedSparsePrefill(
        sparse_counts=np.diff(_host_indptr(batch)),
        total_kv=int(batch.context_lens.sum()),
        pcp_split=pcp,
        index_rows=aiter_mla.StagedIndexRows(rows=tokens, width=1, passes=passes),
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


def _finish(b, batch, staged, md):
    b.model_runner.forward_vars["sparse_kv_indptr"].np[
        : len(staged.sparse_counts) + 1
    ] = _host_indptr(batch)
    b._sparse_prefill_staged[""] = staged
    b._finish_prefill_batch(batch, md, "")


def _names(calls):
    return [name for name, _, _ in calls]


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
        (True, ([16384], [16384]), {"passes": (1,)}, {}, 1 << 20),  # FP8 passes
        (True, ([16384 + 131072], [16384]), {}, {}, 1 << 17),  # over the cap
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
    if staged_kw.get("passes"):
        expected[0] = "_dcp_pass_gathers"
    if staged_kw.get("pcp"):
        expected.insert(2, "_apply_pcp_reindex")
    assert _names(calls) == expected
    assert md.dsa_row_parallel is None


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


@pytest.mark.parametrize(
    "sizes,graphs,taken",
    [
        ((256, 3072), True, True),  # the buckets end below the step
        ((256, 16384), True, False),  # a bucket holds it
        ((256, 16384), False, True),  # a builder that records none
    ],
)
def test_a_step_a_token_graph_bucket_holds_keeps_the_default_path(
    monkeypatch, sizes, graphs, taken
):
    monkeypatch.setenv("ATOM_TOKEN_GRAPH_SIZES", ",".join(map(str, sizes)))
    monkeypatch.setattr(
        aiter_mla.AiterMLAMetadataBuilder, "supports_token_graph", graphs
    )
    b, calls = _builder(monkeypatch)
    batch = _batch([16384], [16384])
    md = _metadata(16384)
    _finish(b, batch, _staged(batch), md)
    assert (md.dsa_row_parallel is not None) is taken
    if not taken:
        assert _names(calls) == _DEFAULT


@pytest.mark.parametrize("tokens,taken", [(4095, False), (4096, True), (6144, True)])
def test_steps_from_4096_new_tokens_run_row_parallel(monkeypatch, tokens, taken):
    b, calls = _builder(monkeypatch)
    batch = _batch([65536 + tokens], [tokens])
    md = _metadata(tokens)
    _finish(b, batch, _staged(batch), md)
    assert (md.dsa_row_parallel is not None) is taken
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
        assert (md.dsa_row_parallel is not None) is (tokens >= 4096)
    steps = [m for m in logged if "first row-parallel step" in m]
    assert len(steps) == 1 and "16384 new tokens" in steps[0]


def test_layers_not_ready_keep_the_default_path(monkeypatch):
    b, calls = _builder(monkeypatch)
    b._dsa_row_parallel_layers = False
    batch = _batch([16384], [16384])
    md = _metadata(16384)
    _finish(b, batch, _staged(batch), md)
    assert _names(calls) == _DEFAULT and md.dsa_row_parallel is None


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
    plan = md.dsa_row_parallel
    assert md.dcp_sparse_prefill_kv is None
    stride = -(-tokens // WORLD)
    first, end = min(rank * stride, tokens), min((rank + 1) * stride, tokens)
    assert (plan.num_tokens, plan.first, plan.end, plan.stride) == (
        tokens,
        first,
        end,
        stride,
    )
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
    plan = md.dsa_row_parallel
    stride = -(-total // WORLD)
    first, end = min(rank * stride, total), min((rank + 1) * stride, total)
    assert plan.front and (plan.first, plan.end) == (first, end)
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
    assert (md.dsa_row_parallel is not None) is taken


def test_the_builder_resolves_the_switch_after_what_it_reads():
    """`AiterMLAMetadataBuilder.__init__` calls `_resolve_dsa_row_parallel`
    after it assigns every attribute of its own the resolver reads (the
    "q" transport's nonps choice among them): with the switch on, an earlier
    call fails at startup."""
    import ast
    from pathlib import Path

    src = Path(aiter_mla.__file__).read_text(encoding="utf-8")
    cls = next(
        n
        for n in ast.parse(src).body
        if isinstance(n, ast.ClassDef) and n.name == "AiterMLAMetadataBuilder"
    )
    fns = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}

    def self_attrs(fn, ctx):
        """Each ``self.<attr>`` ``fn`` reads (or writes) and its first line."""
        lines = {}
        for n in ast.walk(fn):
            if (
                isinstance(n, ast.Attribute)
                and isinstance(n.ctx, ctx)
                and isinstance(n.value, ast.Name)
                and n.value.id == "self"
            ):
                lines[n.attr] = min(lines.get(n.attr, n.lineno), n.lineno)
        return lines

    init = fns["__init__"]
    (call,) = [
        n.lineno
        for n in ast.walk(init)
        if isinstance(n, ast.Call)
        and getattr(n.func, "attr", None) == "_resolve_dsa_row_parallel"
    ]
    assigned = self_attrs(init, ast.Store)
    read = self_attrs(fns["_resolve_dsa_row_parallel"], ast.Load)
    assert "dcp_sparse_prefill_nonps" in read
    late = sorted(a for a in read if a in assigned and assigned[a] > call)
    assert late == [], f"read before __init__ assigns them: {late}"


def test_the_switch_off_resolves_nothing(monkeypatch):
    monkeypatch.setenv("ATOM_DSA_ROW_PARALLEL_PREFILL", "0")
    b = object.__new__(aiter_mla.AiterMLAMetadataBuilder)
    assert b._resolve_dsa_row_parallel(None) is False


def _resolvable(monkeypatch, mode="auto", **kw):
    monkeypatch.setenv("ATOM_DSA_ROW_PARALLEL_PREFILL", "1")
    monkeypatch.setattr("atom.plugin.is_plugin_mode", lambda: False)
    monkeypatch.setattr("atom.distributed.pcp_utils.pcp_is_enabled", lambda: False)
    b = object.__new__(aiter_mla.AiterMLAMetadataBuilder)
    b.is_sparse, b.dcp_world_size, b.block_size = True, WORLD, 1
    b._indexer_fp4, b.index_kpool = True, 1
    b.sparse_dcp_metadata_rebuild, b.dcp_sparse_prefill_nonps = True, False
    b._dcp_sparse_prefill_mode = mode
    b.cp_kv_cache_interleave_size, b.index_topk, b.device = 1, TOPK, "dev"
    for k, v in kw.items():
        setattr(b, k, v)
    hf_config = SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64)
    return b, SimpleNamespace(kv_cache_dtype="fp8", hf_config=hf_config)


@pytest.mark.parametrize(
    "mode,front,warmed",
    [("auto", "0", False), ("q", "0", True), ("auto", "1", True), ("q", "1", True)],
)
def test_the_switch_on_warms_the_index_kernel_once(monkeypatch, mode, front, warmed):
    """The "kv" transport warms the same index kernel unless it is off; the
    front warms its new-rows variant and `write_new_kv`."""
    monkeypatch.setenv("ATOM_DSA_ROW_PARALLEL_PREFILL_FRONT", front)
    warmed_calls, writes = [], []
    monkeypatch.setattr(
        dcp_ops,
        "warm_dcp_sparse_prefill_kv_index",
        lambda *a, **k: warmed_calls.append((a, k)),
    )
    monkeypatch.setattr(rp, "warm_write_new_kv", lambda *a: writes.append(a))
    b, config = _resolvable(monkeypatch, mode)
    assert b._resolve_dsa_row_parallel(config) is True
    assert b._dsa_row_parallel_layers is None
    assert b._dsa_row_parallel_max_kv_rows == 1 << 20
    assert b._dsa_row_parallel_front is (front == "1")
    expected = [((WORLD, 1, TOPK, "dev"), {"new_rows": front == "1"})]
    assert warmed_calls == (expected if warmed else [])
    assert writes == ([(576, "dev")] if front == "1" else [])


def test_the_cap_is_the_kv_transports(monkeypatch):
    monkeypatch.setenv("ATOM_DCP_SPARSE_PREFILL_KV_MAX_TOKENS", "4096")
    b, config = _resolvable(monkeypatch)
    assert b._resolve_dsa_row_parallel(config) is True
    assert b._dsa_row_parallel_max_kv_rows == 4096


def test_the_switch_on_where_it_cannot_run_warns(monkeypatch):
    warned = []
    monkeypatch.setattr(
        aiter_mla.logger, "warning", lambda msg, *a: warned.append(msg % a)
    )
    b, config = _resolvable(monkeypatch, _indexer_fp4=False)
    assert b._resolve_dsa_row_parallel(config) is False
    assert warned and "non-FP4 indexer" in warned[0]


# ──────────────────────────────────────────────── the layers ──


def _impl(**kw):
    a = attention_mla.MLAAttention.__new__(attention_mla.MLAAttention)
    fields = {
        "layer_num": 4,
        "dsa_row_parallel": True,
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


@pytest.mark.parametrize(
    "change",
    [
        {"dsa_row_parallel": False},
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
    assert _impl().dsa_row_parallel_blocker() is None
    why = _impl(**change).dsa_row_parallel_blocker()
    assert why and why.startswith("layer 4: ")


@pytest.mark.parametrize("change,ready", [({}, True), ({"qrep_enabled": False}, False)])
def test_every_sparse_layer_must_be_ready(monkeypatch, change, ready):
    warned = []
    monkeypatch.setattr(aiter_mla.logger, "warning", lambda *a: warned.append(a))
    b = object.__new__(aiter_mla.AiterMLAMetadataBuilder)
    good, other = _impl(), _impl(**change)
    for layer in (good, other):
        layer.is_sparse_mla = True
    dense = _impl(dsa_row_parallel=False)
    dense.is_sparse_mla = False
    model = SimpleNamespace(modules=lambda: [good, dense, other])
    b.model_runner = SimpleNamespace(model=model)
    b._dsa_row_parallel_layers = None
    assert b._dsa_row_parallel_layers_ready() is ready
    assert b._dsa_row_parallel_layers_ready() is ready  # decided once
    assert len(warned) == (0 if ready else 1)


# ─────────────────────────────────────────────── the indexer ──


def _plan(tokens=40, rank=1, world=4):
    from atom.model_ops.indexer import RowSplit

    split = RowSplit.of(tokens, rank, world)
    return SimpleNamespace(first=split.first, end=split.end, kv=object()), split


def _indexer_call(monkeypatch, plan, split, tokens=40, topk=128):
    f = indexer_forward
    called = []
    for name in (
        "triton_dcp_sparse_prefill_kv_index",
        "triton_filter_and_convert_dcp_index_prefill",
        "_dcp_prefill_exchange",
    ):
        monkeypatch.setattr(
            f, name, lambda *a, _n=name, **kw: called.append((_n, a, kw))
        )
    monkeypatch.setattr(f, "get_dcp_world_size", lambda: 4)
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
        dcp_sparse_prefill_kv=None,
        dsa_row_parallel=plan,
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
            context=SimpleNamespace(is_dummy_run=False, is_prefill=True),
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


def test_row_parallel_selection_scores_and_maps_only_its_rows(monkeypatch):
    plan, split = _plan()
    monkeypatch.setenv("ATOM_DSA_PREFILL_TOPK_SAMPLED", "1")
    called, md, scored, cache = _indexer_call(monkeypatch, plan, split)
    assert [c[0] for c in called] == [
        "score_topk",
        "triton_dcp_sparse_prefill_kv_index",
    ]
    (_, (index_cache, rows), score_kw), (_, args, kw) = called
    assert score_kw["sampled_topk"] is True
    # Its rows alone: a world of one, nothing gathered.
    assert index_cache is cache
    assert rows == ("rows", {"split": split._replace(world=1)})
    own = slice(plan.first, plan.end)
    indptr, batch_ids, topk, kv, world = args
    assert torch.equal(indptr, md.sparse_kv_indptr[plan.first : plan.end + 1])
    assert torch.equal(batch_ids, md.batch_id_per_q_token[own])
    assert torch.equal(topk, scored[own])
    assert (kv, world) == (plan.kv, 4)
    assert kw == {
        "out": md.sparse_kv_indices,
        "NUM_TOPK_TOKENS": 128,
        "cp_kv_cache_interleave_size": 2,
    }


def test_a_plan_of_other_rows_than_the_indexers_is_refused(monkeypatch):
    plan, _ = _plan(rank=1)
    _, split = _plan(rank=2)
    with pytest.raises(RuntimeError, match="row-parallel"):
        _indexer_call(monkeypatch, plan, split)


# ──────────────────────────────────────────────── sparse MLA ──


def _forward(monkeypatch, a, plan, *, dummy=False):
    md = SimpleNamespace(run_sparse=True, dsa_row_parallel=plan)
    monkeypatch.setattr(
        attention_mla,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata=md,
            context=SimpleNamespace(is_dummy_run=dummy, is_prefill=True),
            kv_cache_data={"layer_4": SimpleNamespace(k_cache="cache")},
        ),
    )
    seen = []

    def row_parallel(self, *args):
        seen.append(("row_parallel", args))
        raise _Stop

    def q_proj(self, *args, **kw):
        seen.append(("default", args))
        raise _Stop

    monkeypatch.setattr(
        attention_mla.MLAAttention, "_dsa_row_parallel_prefill", row_parallel
    )
    monkeypatch.setattr(attention_mla.MLAAttention, "_q_proj_and_k_up_proj", q_proj)
    q, k_nope, k_rope, pos = (torch.zeros(4, 8) for _ in range(4))
    with pytest.raises(_Stop):
        attention_mla.MLAAttention.forward_impl(a, q, k_nope, k_rope, pos)
    return seen, md, (q, k_nope, k_rope, pos)


def _layer():
    a = _impl()
    a.is_sparse_mla = True
    a.use_seg_mla = False
    a.qrep_enabled = False
    a.dcp_prefill_qrep = False
    a.kv_format = None
    return a


def test_a_sparse_prefill_without_a_plan_runs_the_default_path(monkeypatch):
    seen, *_ = _forward(monkeypatch, _layer(), None)
    assert [s[0] for s in seen] == ["default"]


def test_a_sparse_prefill_with_a_plan_runs_row_parallel(monkeypatch):
    plan = object()
    seen, md, (q, k_nope, k_rope, pos) = _forward(monkeypatch, _layer(), plan)
    ((name, args),) = seen
    assert name == "row_parallel"
    assert args == (q, k_nope, k_rope, pos, None, "cache", md, plan)


def test_a_layer_that_did_not_opt_in_refuses_the_step(monkeypatch):
    a = _layer()
    a.dsa_row_parallel = False
    md = SimpleNamespace(run_sparse=True, dsa_row_parallel=object())
    monkeypatch.setattr(
        attention_mla,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata=md,
            context=SimpleNamespace(is_dummy_run=False, is_prefill=True),
            kv_cache_data={"layer_4": SimpleNamespace(k_cache="cache")},
        ),
    )
    with pytest.raises(RuntimeError, match="did not opt in"):
        attention_mla.MLAAttention.forward_impl(a, torch.zeros(4, 8), None, None)


def _hold(monkeypatch, a, mode):
    monkeypatch.setenv("ATOM_DCP_SPARSE_PREFILL", mode)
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
@pytest.mark.parametrize("opted_in", [False, True])
def test_a_dummy_prefill_holds_the_gather_when_opted_in(monkeypatch, mode, opted_in):
    """A row-parallel step's buffers at the batch budget (the gather at the
    cap), or the "kv" transport's hold if larger: a step takes one path."""
    a = _impl(dsa_row_parallel=opted_in, kv_lora_rank=512, qk_rope_head_dim=64)
    a.num_heads, a.padded_num_heads = 12, 16
    a.qrep_num_heads, a.dcp_sparse_prefill_num_heads, a.v_head_dim = 96, 96, 128
    gather = rp.scratch_bytes(1 << 20, WORLD, 16, **_SCRATCH)
    kv = []
    if mode != "q":
        rows = dcp_ops.dcp_sparse_prefill_kv_profile_rows(
            mode, 16, 12, 256, 16, WORLD, 1 << 20
        )
        kv = [
            dcp_ops.dcp_sparse_prefill_kv_scratch_bytes(16, 12, 16, 512, 64, 1, 8, rows)
        ]
    want = [max([gather, *kv])] if opted_in else kv
    assert _hold(monkeypatch, a, mode) == want


def _row_parallel_layer(monkeypatch, calls, *, absorb):
    a = _impl(kv_lora_rank=512, qk_rope_head_dim=64)
    a.num_heads, a.qrep_num_heads, a.dcp_sparse_prefill_num_heads = 2, 8, 8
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

    monkeypatch.setattr(attention_mla, "mla_decode_fwd", mla)

    def bmm(x, w, YQ):
        calls.append(("v_proj", x.shape, w, YQ.shape))
        YQ.fill_(1.0)

    monkeypatch.setattr(attention_mla, "_aiter_triton_bf16_bmm", bmm)
    monkeypatch.setattr(
        rp,
        "rows_to_heads",
        lambda projected, rows, group: calls.append(("a2a", projected.shape, rows))
        or "heads",
    )
    return a


@pytest.mark.parametrize("absorb", [True, False])
def test_a_row_parallel_layer_runs_its_rows(monkeypatch, absorb):
    calls = []
    a = _row_parallel_layer(monkeypatch, calls, absorb=absorb)
    tokens, first, end, stride = 10, 3, 6, 3
    plan = rp.DsaRowParallel(
        num_tokens=tokens,
        first=first,
        end=end,
        stride=stride,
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
    )
    q = torch.arange(tokens, dtype=torch.float32)[:, None].repeat(1, 4)
    k_nope = torch.zeros(tokens, 512, dtype=torch.bfloat16)
    k_rope = torch.zeros(tokens, 64, dtype=torch.bfloat16)
    pos = torch.arange(tokens)
    cache = torch.zeros(4, 16, 576, dtype=torch.float8_e4m3fn)
    out = attention_mla.MLAAttention._dsa_row_parallel_prefill(
        a, q, k_nope, k_rope, pos, None, cache, md, plan
    )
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
    # Its rows over their whole top-k, no LSE, the builder's whole-row plan.
    _, (qs, kvs, os_, cu, indptr, indices, lpl), kw = calls[4]
    assert qs == (3, 8, 576) and kvs == (40, 1, 1, 576) and os_ == (3, 8, 512)
    assert cu is plan.cu_seqlens_q and indptr is plan.kv_indptr
    assert lpl is plan.last_page_lens and torch.equal(indices, md.sparse_kv_indices[7:])
    assert kw["return_lse"] is False and kw["has_partials"] is False
    assert {n: kw[n] for n in PERSISTENT_WORK_BUFFERS} == plan.work
    # V for its rows and all heads, head-major with the rank's stride.
    assert calls[5][1] == (8, 3, 512) and calls[5][3] == (8, 3, 3)
    assert calls[6][1:] == ((8, 3, 3), tokens)


def test_a_row_parallel_layer_refuses_a_scaled_q(monkeypatch):
    a = _row_parallel_layer(monkeypatch, [], absorb=True)
    md = SimpleNamespace(dtype_q=torch.float8_e4m3fn)
    cache = torch.zeros(4, 16, 576, dtype=torch.float8_e4m3fn)
    with pytest.raises(RuntimeError, match="BF16 q"):
        attention_mla.MLAAttention._dsa_row_parallel_prefill(
            a, None, None, None, None, torch.ones(1), cache, md, None
        )


# ──────────────────────────────────────────────── Kimi-K3.1 ──


def test_kimi_opts_its_sparse_layers_in_when_q_is_unscaled():
    """KimiFullAttention opts its MLA impl in under the switch, for a layer
    with a DSA indexer whose q is not quantized by the fused q-norm."""
    import ast
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "atom/models/kimi_k3/model.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "KimiFullAttention"
    )
    init = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    opt_ins = [
        n
        for n in ast.walk(init)
        if isinstance(n, ast.If)
        and any(
            isinstance(s, ast.Assign)
            and ast.unparse(s.targets[0]) == "self.attn.impl.dsa_row_parallel"
            and ast.unparse(s.value) == "True"
            for s in n.body
        )
    ]
    assert len(opt_ins) == 1
    test = ast.unparse(opt_ins[0].test)
    for term in (
        "envs.ATOM_DSA_ROW_PARALLEL_PREFILL",
        "self.indexer is not None",
        "not self.fuse_qknorm_quant",
    ):
        assert term in test
