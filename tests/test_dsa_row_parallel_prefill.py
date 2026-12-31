# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Row-parallel DSA prefill (``ATOM_DSA_ROW_PARALLEL_PREFILL``): the wiring.
The GPU test covers the layer's KV write."""

import functools
import itertools
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

rp = aiter_mla = attention_mla = dcp_ops = None
PERSISTENT_WORK_BUFFERS = None


@pytest.fixture(scope="module", autouse=True)
def _modules():
    global rp, aiter_mla, attention_mla, dcp_ops, PERSISTENT_WORK_BUFFERS
    with atom_without_aiter() as load:
        rp = load("atom.model_ops.dsa_row_parallel")
        aiter_mla = load("atom.model_ops.attentions.aiter_mla")
        attention_mla = load("atom.model_ops.attention_mla")
        dcp_ops = load("atom.model_ops.dcp_ops")
        PERSISTENT_WORK_BUFFERS = load(
            "atom.model_ops.attentions.sparse_mla_head_groups"
        ).PERSISTENT_WORK_BUFFERS
        yield


class _Stop(Exception):
    pass


def test_own_rows_take_their_indptr_rebased():
    host = np.array([0, 3, 7, 7, 12, 20], dtype=np.int32)
    own, base = rp.own_kv_indptr(host, 2, 4)
    assert base == 7 and own.tolist() == [0, 0, 5] and own.dtype == np.int32


@pytest.mark.parametrize("tokens", [4096, 8193, 16384, 16383])
def test_the_rows_split_as_the_indexer_splits_them(tokens):
    from atom.model_ops.indexer import RowSplit

    covered = []
    for r in range(8):
        split = RowSplit.of(tokens, r, 8)
        assert split.slot == split.first == min(r * split.stride, tokens)
        covered.extend(range(split.first, split.end))
    assert covered == list(range(tokens))


def test_rows_go_back_to_heads_in_row_order(monkeypatch):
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
    sent = {}
    for r in range(world):
        record = lambda recv, send, group=None, r=r: sent.update({r: send.clone()})
        monkeypatch.setattr(torch.distributed, "all_to_all_single", record)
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
            n = min(rows, tokens)
            assert got.shape == (rows, h * v) and torch.equal(got[:n], mine[:n])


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
    got = rp.scratch_bytes(1 << 20, 8, 16384, **_SCRATCH)
    assert got == gather + per_rank + 16384 * 12 * 128 * 2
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
    "change,plugin,pcp",
    [({"is_indexer_fp4": False}, False, False), ({}, True, False), ({}, False, True)],
)
def test_a_builder_that_cannot_run_it_says_why(monkeypatch, change, plugin, pcp):
    monkeypatch.setattr("atom.plugin.is_plugin_mode", lambda: False)
    monkeypatch.setattr("atom.distributed.pcp_utils.pcp_is_enabled", lambda: False)
    assert rp.builder_blocker(**_OK) is None
    monkeypatch.setattr("atom.plugin.is_plugin_mode", lambda: plugin)
    monkeypatch.setattr("atom.distributed.pcp_utils.pcp_is_enabled", lambda: pcp)
    assert rp.builder_blocker(**{**_OK, **change})


def test_the_switch_is_off_by_default(monkeypatch):
    from atom.utils import envs
    from atom.utils.forward_context import AttentionMetaData

    monkeypatch.delenv("ATOM_DSA_ROW_PARALLEL_PREFILL", raising=False)
    assert envs.ATOM_DSA_ROW_PARALLEL_PREFILL is False
    assert AttentionMetaData().dsa_row_parallel is None
    builder = object.__new__(aiter_mla.AiterMLAMetadataBuilder)
    assert builder._dsa_row_parallel is False
    mla = attention_mla.MLAAttention
    assert not [n for n in vars(mla) if "row_parallel" in n]
    assert rp.is_on(mla.__new__(mla)) is False


WORLD, BLOCK, TOPK, HEADS = 8, 64, 2048, 96


def _batch(context_lens, seqlens_q, dummy=False):
    from atom.model_ops.attentions.token_layout.prefill import PrefillBatch

    need = [-(-n // (WORLD * BLOCK)) for n in context_lens]
    pool = np.random.default_rng(0).permutation(sum(need) * 2).astype(np.int32)
    at = np.cumsum([0, *need])
    return PrefillBatch(
        context_lens=np.asarray(context_lens, dtype=np.int32),
        seqlens_q=np.asarray(seqlens_q, dtype=np.int32),
        block_tables=[pool[a:b].tolist() for a, b in itertools.pairwise(at)],
        is_dummy_run=dummy,
    )


def _host_indptr(batch):
    counts = []
    for n, q in zip(batch.context_lens.tolist(), batch.seqlens_q.tolist()):
        counts.extend(min(TOPK, n - q + t + 1) for t in range(q))
    return np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)


def _builder(monkeypatch, *, on=True, rank=3, cap=1 << 20):
    b = object.__new__(aiter_mla.AiterMLAMetadataBuilder)
    host = np.zeros(1 << 16, dtype=np.int32)
    b.model_runner = SimpleNamespace(
        forward_vars={"sparse_kv_indptr": SimpleNamespace(np=host)}, block_size=BLOCK
    )
    b.device, b.kv_shuffled, b.attn_prefill_chunk_size = "cpu", False, 0
    b.dcp_rank, b.dcp_world_size = rank, WORLD
    b.sparse_prefill_num_heads = HEADS
    b._sparse_prefill_staged, b._dcp_sparse_prefill_mode = {}, "auto"
    if on is not None:
        b._dsa_row_parallel = on
    b._dsa_row_parallel_kv_max_rows = cap
    monkeypatch.setattr(
        aiter_mla.TokenGraph, "captured_sizes", staticmethod(lambda phase=None: ())
    )
    calls = []
    for name in _DEFAULT:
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


def _step(b, batch, dummy_staged=False):
    from atom.utils.forward_context import AttentionMetaData

    tokens = int(batch.seqlens_q.sum())
    md = AttentionMetaData(
        has_cached=False,
        sparse_cu_seqlens_q=torch.arange(tokens + 1, dtype=torch.int32),
        sparse_kv_last_page_lens=torch.ones(tokens, dtype=torch.int32),
    )
    md.run_sparse, md.ubatches = True, None
    host = _host_indptr(batch)
    b.model_runner.forward_vars["sparse_kv_indptr"].np[: len(host)] = host
    b._sparse_prefill_staged[""] = (
        None
        if dummy_staged
        else aiter_mla.StagedSparsePrefill(
            sparse_counts=np.diff(host),
            total_kv=int(batch.context_lens.sum()),
            pcp_split=False,
            index_rows=aiter_mla.StagedIndexRows(rows=tokens, width=1, passes=None),
        )
    )
    b._finish_prefill_batch(batch, md, "")
    return md


_DEFAULT = [
    "_build_dcp_indexer_prefill_meta",
    "_dcp_sparse_prefill_step",
    "_finish_prefill_index_rows",
]


@pytest.mark.parametrize(
    "on,ctx,tokens,dummy,cap",
    [
        (False, 16384, 16384, False, 1 << 20),  # switch off
        (True, 16384, 16384, True, 1 << 20),  # a dummy run
        (True, 147456, 16384, False, 1 << 17),  # over the cap
        (True, 69631, 4095, False, 1 << 20),  # under 4096 new tokens
    ],
)
def test_a_step_it_does_not_take_runs_the_default_calls(
    monkeypatch, on, ctx, tokens, dummy, cap
):
    b, calls = _builder(monkeypatch, on=on, cap=cap)
    md = _step(b, _batch([ctx], [tokens], dummy))
    assert [c[0] for c in calls] == _DEFAULT and md.dsa_row_parallel is None


@pytest.mark.parametrize(
    "recorded,taken", [((256, 3072), True), ((16384,), False), ((256, 65536), False)]
)
def test_a_step_a_token_graph_bucket_holds_keeps_the_default_path(
    monkeypatch, recorded, taken
):
    monkeypatch.setenv("ATOM_TOKEN_GRAPH_SIZES", "256,65536")
    b, calls = _builder(monkeypatch)
    phases = []
    monkeypatch.setattr(
        aiter_mla.TokenGraph,
        "captured_sizes",
        staticmethod(lambda phase=None: phases.append(phase) or recorded),
    )
    md = _step(b, _batch([16384], [16384]))
    assert (md.dsa_row_parallel is not None) is taken and set(phases) == {"prefill"}
    if not taken:
        assert [c[0] for c in calls] == _DEFAULT


@pytest.mark.parametrize("decided", [False, True])
def test_the_first_prefill_decides_once(monkeypatch, decided):
    b, _calls = _builder(monkeypatch, on=None)
    asked = []
    decide = functools.cached_property(lambda self: asked.append(1) or decided)
    decide.__set_name__(type(b), "_dsa_row_parallel")
    monkeypatch.setattr(type(b), "_dsa_row_parallel", decide)
    _step(b, _batch([16384], [16384], True), dummy_staged=True)
    assert asked == [1] and b._dsa_row_parallel is decided
    md = _step(b, _batch([16384], [16384]))
    assert asked == [1] and (md.dsa_row_parallel is not None) is decided


@pytest.mark.parametrize(
    "rank,ctx,tokens", [(0, 65536, 4096), (3, 114688, 16384), (7, 0, 8195)]
)
def test_a_step_it_takes_plans_this_ranks_rows(monkeypatch, rank, ctx, tokens):
    b, calls = _builder(monkeypatch, rank=rank)
    batch = _batch([ctx + tokens], [tokens])
    md = _step(b, batch)
    names = [_DEFAULT[0], "_sparse_prefill_work_plan", _DEFAULT[2]]
    assert [c[0] for c in calls] == names
    plan, split = md.dsa_row_parallel, md.dsa_row_parallel.split
    assert md.dcp_sparse_prefill_kv is None and plan.num_tokens == tokens
    stride = -(-tokens // WORLD)
    first, end = min(rank * stride, tokens), min((rank + 1) * stride, tokens)
    assert (split.first, split.end, split.stride) == (first, end, stride)
    assert calls[2][1][5] is split
    host = _host_indptr(batch)
    assert plan.kv_base == host[first]
    assert plan.kv_indptr.tolist() == (host[first : end + 1] - host[first]).tolist()
    _name, (rows, prefix, heads), kw = calls[1]
    assert rows.sparse_kv_indptr is plan.kv_indptr
    assert (prefix, heads, kw) == ("", HEADS, {})
    assert dict(plan.work) == {n: n for n in PERSISTENT_WORK_BUFFERS}


def _resolvable(monkeypatch, mode="auto", layers=None, **kw):
    monkeypatch.setenv("ATOM_DSA_ROW_PARALLEL_PREFILL", "1")
    monkeypatch.setattr("atom.plugin.is_plugin_mode", lambda: False)
    monkeypatch.setattr("atom.distributed.pcp_utils.pcp_is_enabled", lambda: False)
    warmed = []
    monkeypatch.setattr(
        dcp_ops, "warm_dcp_sparse_prefill_kv_index", lambda *a: warmed.append(a)
    )
    b = object.__new__(aiter_mla.AiterMLAMetadataBuilder)
    b.is_sparse, b.dcp_world_size, b.block_size = True, WORLD, 1
    b._indexer_fp4, b.index_kpool = True, 1
    b.sparse_dcp_metadata_rebuild, b.dcp_sparse_prefill_nonps = True, False
    b._dcp_sparse_prefill_mode = mode
    b.cp_kv_cache_interleave_size, b.index_topk, b.device = 1, TOPK, "dev"
    layers = [_sparse_impl()] if layers is None else layers
    b.model_runner = SimpleNamespace(
        config=SimpleNamespace(kv_cache_dtype="fp8"),
        model=SimpleNamespace(modules=lambda: layers),
    )
    for k, v in kw.items():
        setattr(b, k, v)
    return b, warmed


@pytest.mark.parametrize("mode,warmed", [("auto", False), ("q", True)])
def test_the_switch_on_warms_the_index_kernel_once(monkeypatch, mode, warmed):
    monkeypatch.setenv("ATOM_DCP_SPARSE_PREFILL_KV_MAX_TOKENS", "4096")
    b, warmed_calls = _resolvable(monkeypatch, mode)
    assert b._dsa_row_parallel is True
    assert b._dsa_row_parallel_kv_max_rows == 4096
    assert warmed_calls == ([(WORLD, 1, TOPK, "dev")] if warmed else [])


@pytest.mark.parametrize(
    "sparse,kw,why",
    [
        (True, {"dcp_sparse_prefill_nonps": True}, "no persistent DCP sparse"),
        (False, {}, "no sparse MLA layer"),
    ],
)
def test_the_switch_on_where_it_cannot_run_warns(monkeypatch, sparse, kw, why):
    warned = []
    monkeypatch.setattr(
        aiter_mla.logger, "warning", lambda msg, *a: warned.append(msg % a)
    )
    layer = _impl()
    layer.is_sparse_mla = sparse
    b, _ = _resolvable(monkeypatch, layers=[layer], **kw)
    assert b._dsa_row_parallel is False and why in warned[0]
    assert rp.is_on(layer) is False


def _impl(**kw):
    a = attention_mla.MLAAttention.__new__(attention_mla.MLAAttention)
    if kw.pop("opt_in", True):
        rp.opt_in(a)
    a.__dict__.update(
        layer_num=4, dcp_world_size=8, qrep_enabled=True, pbm_enabled=True
    )
    a.__dict__.update(W_V_dcp_scale=None, dcp_sparse_prefill_plan_native=True)
    a.__dict__.update(use_seg_mla=False, kv_shuffled=False, _fused_q_head_pad=False)
    a.__dict__.update({"kv_cache_dtype": "fp8", **kw})
    return a


def _sparse_impl(**kw):
    a = _impl(**kw)
    a.is_sparse_mla = True
    return a


@pytest.mark.parametrize(
    "change",
    [{"qrep_enabled": False}, {"use_seg_mla": True}, {"kv_cache_dtype": "bf16"}],
)
def test_a_layer_that_cannot_run_it_says_why(change):
    assert rp.layer_blocker(_impl()) is None
    why = rp.layer_blocker(_impl(**change))
    assert why and why.startswith("layer 4: ")


@pytest.mark.parametrize(
    "target_change,drafter,ready",
    [
        ({}, None, True),
        ({"qrep_enabled": False}, None, False),
        ({}, (False, {"opt_in": False}), False),
        ({}, (False, {}), True),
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
        b.model_runner.drafter = SimpleNamespace(
            is_block_drafter=block, model=SimpleNamespace(modules=lambda: [draft])
        )
        if not block:
            sparse.append(draft)
    assert b._dsa_row_parallel is ready
    assert len(warned) == (0 if ready else 1)
    assert [rp.is_on(layer) for layer in sparse] == [ready] * len(sparse)
    assert rp.is_on(dense) is False


def _plan():
    from atom.model_ops.indexer import RowSplit

    split = RowSplit.of(40, 1, 4)
    return rp.DsaRowParallel(40, split, object(), 0, None, None, None, None, {})


@pytest.mark.parametrize(
    "qrep,is_prefill,path",
    [
        (True, True, "row_parallel"),
        (True, False, "decode"),  # only a prefill reads the plan
        (False, True, "default"),  # only with QREP (DCP-only)
    ],
)
def test_only_a_dcp_sparse_prefill_reads_the_plan(monkeypatch, qrep, is_prefill, path):
    a = _sparse_impl(qrep_enabled=qrep, dcp_prefill_qrep=False)
    md = SimpleNamespace(
        run_sparse=True, dcp_sparse_prefill_kv=None, dsa_row_parallel=_plan()
    )
    monkeypatch.setattr(
        attention_mla,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata=md,
            context=SimpleNamespace(is_dummy_run=False, is_prefill=is_prefill),
            kv_cache_data={"layer_4": SimpleNamespace(k_cache="cache")},
        ),
    )
    mla, runs = attention_mla.MLAAttention, {}
    for owner, name, path_name in (
        (attention_mla.dsa_row_parallel, "prefill", "row_parallel"),
        (mla, "_q_proj_and_k_up_proj", "default"),
        (mla, "decode_q_out", "decode"),
    ):
        runs[path_name] = MagicMock(side_effect=_Stop)
        monkeypatch.setattr(owner, name, runs[path_name])
    q, k_nope, k_rope, pos = (torch.zeros(4, 8) for _ in range(4))
    with pytest.raises(_Stop):
        mla.forward_impl(a, q, k_nope, k_rope, pos)
    assert [n for n, run in runs.items() if run.called] == [path]
    if path == "row_parallel":
        args = (a, q, k_nope, k_rope, pos, None, "cache", md)
        assert runs[path].call_args.args == args


@pytest.mark.parametrize(
    "on,q_scale,match",
    [(False, None, "did not turn it on"), (True, torch.ones(1), "BF16 q")],
)
def test_a_row_parallel_step_refuses_a_layer_it_cannot_run(on, q_scale, match):
    a = _sparse_impl(dcp_prefill_qrep=False)
    if on:
        rp.turn_on(a)
    md = SimpleNamespace(dtype_q=torch.float8_e4m3fn, dsa_row_parallel=_plan())
    cache = torch.zeros(4, 16, 576, dtype=torch.float8_e4m3fn)
    with pytest.raises(RuntimeError, match=match):
        rp.prefill(a, None, None, None, None, q_scale, cache, md)


@pytest.mark.parametrize(
    "mode,on,padded_heads", [("q", True, 128), ("auto", True, 96), ("auto", False, 96)]
)
def test_a_dummy_prefill_holds_the_gather_when_turned_on(
    monkeypatch, mode, on, padded_heads
):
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
    monkeypatch.setenv("ATOM_DCP_SPARSE_PREFILL", mode)
    monkeypatch.setenv("ATOM_DSA_ROW_PARALLEL_PREFILL", "1")
    monkeypatch.setenv("ATOM_MLA_PAGE_SIZE", "1")
    monkeypatch.setattr("atom.plugin.is_plugin_mode", lambda: False)
    monkeypatch.setattr("atom.distributed.pcp_utils.pcp_is_enabled", lambda: False)
    config = SimpleNamespace(
        max_num_seqs=256, max_num_batched_tokens=16, kv_cache_block_size=16
    )
    monkeypatch.setattr(attention_mla, "get_current_atom_config", lambda: config)
    held, real = [], torch.empty

    def empty(*size, dtype=None, **kw):
        if dtype is torch.uint8:
            held.append(size[0])
            size = (0,)
        return real(*size, dtype=dtype, **kw)

    monkeypatch.setattr(torch, "empty", empty)
    a._hold_dcp_sparse_prefill_scratch(5, "cpu")
    assert held == ([max([gather, *kv])] if on else kv)
