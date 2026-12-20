# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Packed FP8 prefill rows, keys gathered in passes: the builder's plan through
the real kernels against dense scoring of every key."""

import functools
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter import cp_gather_indexer_k_quant_cache, indexer_k_quant_and_cache
from aiter.ops import topk as aiter_topk

import atom.model_ops.attentions.aiter_mla as mla
from atom.model_ops.dcp_ops import dcp_local_index, dcp_owner_rank
from atom.model_ops.indexer import score
from atom.model_ops.indexer.rows import IndexCache
from atom.model_ops.indexer.workspace import ConcatKeyWorkspace, dense_band_rows
from atom.model_ops.sparse_indexer_chunk import LogitsWorkspace

BLOCK, HEADS, DIM, FP8 = 64, 32, 128, score.dtypes.fp8
LENGTHS, CU_Q = [513, 769], np.array([0, 4, 7], np.int32)
CU_K = np.array([0, 513, 1282], np.int32)
VISIBLE = np.array([510, 511, 512, 513, 767, 768, 769], np.int32)


def _write(cache, keys, table, request, positions, local):
    """Request `request`'s keys at `positions` into `cache` at `local` places."""
    slots = table[request, local // BLOCK].long() * BLOCK + local % BLOCK
    rows = keys[CU_K[request] + positions]
    indexer_k_quant_and_cache(rows, cache, slots, 128, "ue8m0", preshuffle=True)


def _expected(q, w, keys, table, starts, visible, topk, stable, local):
    """Dense scores and top-k over every key, gathered off a whole cache."""
    cache = torch.zeros(table.numel(), BLOCK, 144, dtype=torch.uint8, device="cuda")
    for r, n in enumerate(LENGTHS):
        span = torch.arange(n, device="cuda")
        _write(cache, keys, table, r, span, span)
    cu = torch.tensor(CU_K, device="cuda")
    k = torch.empty(1282, DIM, dtype=FP8, device="cuda")
    s = torch.empty(1282, 1, dtype=torch.float32, device="cuda")
    cp_gather_indexer_k_quant_cache(cache, k, s.view(FP8), table, cu, preshuffle=True)
    dense = score.fp8_mqa_logits(q, k, s, w, starts, starts + visible)
    out = torch.empty(q.shape[0], topk, dtype=torch.int32, device="cuda")
    bounds = (starts, starts + visible, out, None, q.shape[0], dense.stride(0), 1)
    score.top_k_per_row_prefill(dense, *bounds, k=topk, stable=stable)
    if local:
        out = torch.where(out < 0, out, out - starts[:, None])
    return cache, dense, out


def _builder(rank, world, prefix, plane, keys):
    var = {
        prefix + name: SimpleNamespace(np=np.zeros(16, np.int32), gpu=None)
        for name in ("index_row_ends", "index_logits_offsets")
    }
    var[prefix + "cu_seqlens_q"] = SimpleNamespace(np=CU_Q)
    var[prefix + "cu_seqlens_k"] = SimpleNamespace(np=CU_K)
    builder = mla.AiterMLAMetadataBuilder.__new__(mla.AiterMLAMetadataBuilder)
    builder.model_runner = SimpleNamespace(forward_vars=var)
    builder.is_sparse, builder._indexer_fp4, builder.index_kpool = True, False, 1
    builder.dcp_rank, builder.dcp_world_size = rank, world
    builder.cp_kv_cache_interleave_size, builder.device = 1, torch.device("cuda")
    builder.index_logits_workspace, builder.index_prefill_key_workspace = plane, keys
    return builder, var


def _rows(builder, var, table, starts, pcp, prefix, dcp=False):
    counts = {}
    staged = builder._stage_prefill_index_rows(
        2, 2, VISIBLE, pcp, True, SimpleNamespace(set_counts=counts.update), prefix
    )
    for name in counts:
        var[name].gpu = torch.tensor(var[name].np, device="cuda")
    gathers = None
    if dcp:
        gathers = builder._dcp_pass_gathers(
            SimpleNamespace(has_cached=True), 2, prefix, staged.passes
        )
    meta = SimpleNamespace(
        has_cached=True,
        block_tables=table,
        cu_seqlens_q=torch.tensor(CU_Q, device="cuda"),
        cu_seqlens_k=torch.tensor(CU_K, device="cuda"),
        cu_seqlen_ks=starts,
    )
    builder._finish_prefill_index_rows(meta, 2, staged, 1282, prefix, gathers)
    return meta.index_rows


@pytest.mark.parametrize("world,local", [(1, False), (1, True), (2, True), (16, True)])
@pytest.mark.parametrize("mode", ["plain", "pcp", "ubatch"])
@pytest.mark.parametrize("stable", [False, True])
def test_builder_passes_match_dense(monkeypatch, world, local, mode, stable):
    """Two requests past an 800-key workspace: two passes, rows in bands of a
    1536-element plane, every DCP rank its share of each pass."""
    torch.manual_seed(3043)
    topk, prefix, pcp = 64, "ubatch_0_" if mode == "ubatch" else "", mode == "pcp"
    visible, starts = VISIBLE, [0] * 4 + [513] * 3
    if pcp:  # rank 1 of 2 owns rows 1, 3, 5 and a padding row
        monkeypatch.setattr(mla, "get_pcp_world_size", lambda: 2)
        monkeypatch.setattr(mla, "get_pcp_rank", lambda: 1)
        visible, starts = np.array([511, 513, 768, 0], np.int32), [0, 0, 513, 0]
    count = len(visible)
    q = torch.randn(count, HEADS, DIM, device="cuda", dtype=torch.float32).to(FP8)
    w = torch.rand(count, HEADS, device="cuda", dtype=torch.float32)
    keys = torch.randn(1282, DIM, device="cuda", dtype=torch.bfloat16)
    table = torch.randperm(2 * 13, device="cuda").to(torch.int32).view(2, 13)
    starts = torch.tensor(starts, device="cuda", dtype=torch.int32)
    vis = torch.tensor(visible, device="cuda", dtype=torch.int32)
    cache, dense, expected = _expected(
        q, w, keys, table, starts, vis, topk, stable, local
    )
    plane = LogitsWorkspace(1536, "cuda")
    storage = torch.full((plane.capacity + 34,), float("nan"), device="cuda")
    plane._logits = storage[17:-17]  # guards past both ends of the plane
    key_ws = ConcatKeyWorkspace(800, DIM, FP8, "cuda")
    monkeypatch.setattr(score, "_all_gather_slot", lambda *a: None)  # one `actual`
    monkeypatch.setattr(score, "get_dcp_group", lambda: None)
    actual = torch.full((count + world, topk), -99, dtype=torch.int32, device="cuda")
    run = {"topk": topk, "stable": stable, "out": actual, "request_local": local}
    for rank in range(world):
        builder, var = _builder(rank, world, prefix, plane, key_ws)
        rows = _rows(builder, var, table, starts, pcp, prefix)
        assert len(rows.passes) == 2 and rows.width == max(visible)
        score.score_topk(q, w, IndexCache(cache, None, BLOCK), rows, **run)
    actual = actual[:count]
    assert torch.isnan(storage[:17]).all() and torch.isnan(storage[-17:]).all()
    if stable:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        return
    base = starts[:, None] if local else 0

    def picked(ids):  # unstable ties may pick other keys of the same score
        values = dense.gather(1, (ids + base).clamp_min(0).long())
        return values.masked_fill(ids < 0, -float("inf")).sort(1).values

    assert torch.equal((actual >= 0).sum(1), vis.clamp_max(topk).long())
    torch.testing.assert_close(picked(actual), picked(expected), rtol=0, atol=0)


def _assert_dense_kernels(sampled=False):
    """On gfx950 the dense path's aiter kernels are there: a stack that lost
    them fails here rather than skipping."""
    assert score.dense_hip_supported(HEADS, DIM), "aiter's HIP fp8_mqa_logits"
    if sampled:
        assert score._should_use_sampled_prefill is not None, "aiter's sampled door"


@pytest.mark.arch("gfx950")
@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("prefix", ["", "ubatch_0_"])
@pytest.mark.parametrize(
    "min_keys,key_capacity",
    [
        (0, 800),
        (600, 800),  # dense step: Triton for the 513-key pass, HIP for 769
        (600, 1300),  # the same in one pass
        (1 << 30, 800),  # no request wide enough: the step stays packed
    ],
)
@pytest.mark.parametrize("topk", [64, 512])
def test_dense_hip_passes_match_dense(
    monkeypatch, local, prefix, min_keys, key_capacity, topk
):
    """ATOM_DSA_PREFILL_DENSE_HIP: the same two requests as above, in one or two
    passes. A step whose widest request reaches the key threshold scores each
    request's rows densely -- HIP or Triton logits, picked per request by the
    key threshold, then the per-row top-k (these rows are too narrow for the
    sampled one; `test_dense_hip_wide_band_sampled_top_k` covers it) -- and a
    narrower step packed; both select what dense scoring of every key selects,
    in request-local ids or the gathered run's."""
    _assert_dense_kernels()
    monkeypatch.setenv("ATOM_DSA_PREFILL_DENSE_HIP", "1")
    monkeypatch.setenv("ATOM_DSA_PREFILL_DENSE_HIP_MIN_KEYS", str(min_keys))
    torch.manual_seed(3043)
    count = len(VISIBLE)
    q = torch.randn(count, HEADS, DIM, device="cuda", dtype=torch.float32).to(FP8)
    w = torch.rand(count, HEADS, device="cuda", dtype=torch.float32)
    keys = torch.randn(1282, DIM, device="cuda", dtype=torch.bfloat16)
    table = torch.randperm(2 * 13, device="cuda").to(torch.int32).view(2, 13)
    starts = torch.tensor([0] * 4 + [513] * 3, device="cuda", dtype=torch.int32)
    vis = torch.tensor(VISIBLE, device="cuda", dtype=torch.int32)
    cache, dense, expected = _expected(
        q, w, keys, table, starts, vis, topk, False, local
    )
    plane = LogitsWorkspace(1536, "cuda")  # 2 rows of 769 keys a band: 2+ bands
    storage = torch.full((plane.capacity + 34,), float("nan"), device="cuda")
    plane._logits = storage[17:-17]
    key_ws = ConcatKeyWorkspace(key_capacity, DIM, FP8, "cuda")
    builder, var = _builder(0, 1, prefix, plane, key_ws)
    builder.index_n_heads = HEADS
    builder.model_runner.config = SimpleNamespace(
        hf_config=SimpleNamespace(index_head_dim=DIM)
    )
    rows = _rows(builder, var, table, starts, False, prefix)
    step_dense = 769 >= min_keys  # the step's widest request
    if key_capacity < 1282:  # a pass a request
        planned = [((0, 4, 0, 513),), ((4, 7, 0, 769),)] if step_dense else [(), ()]
    else:
        planned = [((0, 4, 0, 513), (4, 7, 513, 1282))] if step_dense else [()]
    assert [p.requests for p in rows.passes] == planned
    actual = torch.full((count, topk), -99, dtype=torch.int32, device="cuda")
    calls = []
    real = score._score_concat_passes

    def record(*a):
        calls.append(a)
        real(*a)

    monkeypatch.setattr(score, "_score_concat_passes", record)
    score.score_topk(
        q,
        w,
        IndexCache(cache, None, BLOCK),
        rows,
        topk=topk,
        stable=False,
        out=actual,
        request_local=local,
    )
    assert bool(calls) != step_dense  # the packed path ran only on a packed step
    assert torch.isnan(storage[:17]).all() and torch.isnan(storage[-17:]).all()
    base = starts[:, None] if local else 0

    def picked(ids):  # HIP and Triton logits may differ in the last bit
        values = dense.gather(1, (ids + base).clamp_min(0).long())
        return values.masked_fill(ids < 0, -float("inf")).sort(1).values

    assert torch.equal((actual >= 0).sum(1), vis.clamp_max(topk).long())
    torch.testing.assert_close(picked(actual), picked(expected), rtol=1e-5, atol=1e-6)
    # Stable top-k keeps the packed path (the dense one is not stable).
    monkeypatch.setattr(score, "_score_concat_passes", real)
    stable = torch.full((count, topk), -99, dtype=torch.int32, device="cuda")
    score.score_topk(
        q,
        w,
        IndexCache(cache, None, BLOCK),
        rows,
        topk=topk,
        stable=True,
        out=stable,
        request_local=local,
    )
    _, _, expected_stable = _expected(q, w, keys, table, starts, vis, topk, True, local)
    torch.testing.assert_close(stable, expected_stable, rtol=0, atol=0)


@pytest.mark.arch("gfx950")
def test_dense_hip_check_logs_full_recall(monkeypatch, caplog):
    """ATOM_DSA_PREFILL_DENSE_HIP_CHECK rescores on the packed path and logs the
    dense selection's recall of it; the dense result is what is returned."""
    _assert_dense_kernels()
    for name, value in (("", "1"), ("_MIN_KEYS", "0"), ("_CHECK", "1")):
        monkeypatch.setenv("ATOM_DSA_PREFILL_DENSE_HIP" + name, value)
    torch.manual_seed(7)
    q = torch.randn(7, HEADS, DIM, device="cuda", dtype=torch.float32).to(FP8)
    w = torch.rand(7, HEADS, device="cuda", dtype=torch.float32)
    keys = torch.randn(1282, DIM, device="cuda", dtype=torch.bfloat16)
    table = torch.randperm(26, device="cuda").to(torch.int32).view(2, 13)
    starts = torch.tensor([0] * 4 + [513] * 3, device="cuda", dtype=torch.int32)
    vis = torch.tensor(VISIBLE, device="cuda", dtype=torch.int32)
    cache, _, _ = _expected(q, w, keys, table, starts, vis, 64, True, True)
    plane = LogitsWorkspace(1536, "cuda")
    builder, var = _builder(0, 1, "", plane, ConcatKeyWorkspace(800, DIM, FP8, "cuda"))
    builder.index_n_heads = HEADS
    builder.model_runner.config = SimpleNamespace(
        hf_config=SimpleNamespace(index_head_dim=DIM)
    )
    rows = _rows(builder, var, table, starts, False, "")
    out = torch.full((7, 64), -99, dtype=torch.int32, device="cuda")
    with caplog.at_level("INFO", logger="atom"):
        score.score_topk(q, w, IndexCache(cache, None, BLOCK), rows, topk=64, out=out)
    line = [
        r.getMessage() for r in caplog.records if "DSA dense check" in r.getMessage()
    ]
    assert len(line) == 1 and "rows=7" in line[0] and "counts_equal=True" in line[0]
    assert "min=1.000000" in line[0]  # random keys: no near ties at k=64


def _one_request_rows(builder, var, table, new, keys):
    """The builder's rows for one request: its last `new` rows of `keys`."""
    cu_q, cu_k = np.array([0, new], np.int32), np.array([0, keys], np.int32)
    var["cu_seqlens_q"], var["cu_seqlens_k"] = (
        SimpleNamespace(np=cu_q),
        SimpleNamespace(np=cu_k),
    )
    for name in ("index_row_ends", "index_logits_offsets"):
        var[name] = SimpleNamespace(np=np.zeros(new, np.int32), gpu=None)
    ends = np.arange(keys - new, keys, dtype=np.int32) + 1
    counts = {}
    staged = builder._stage_prefill_index_rows(
        1, 1, ends, False, True, SimpleNamespace(set_counts=counts.update), ""
    )
    for name in counts:
        var[name].gpu = torch.tensor(var[name].np, device="cuda")
    meta = SimpleNamespace(
        has_cached=True,
        block_tables=table,
        cu_seqlens_q=torch.tensor(cu_q, device="cuda"),
        cu_seqlens_k=torch.tensor(cu_k, device="cuda"),
        cu_seqlen_ks=torch.zeros(new, dtype=torch.int32, device="cuda"),
    )
    builder._finish_prefill_index_rows(meta, 1, staged, keys, "", None)
    return meta.index_rows, torch.tensor(ends, device="cuda")


def _wide_step(new, keys, plane_elems):
    """One request's last `new` rows of `keys` random keys, through the
    builder, scored into a plane of `plane_elems`."""
    torch.manual_seed(11)
    blocks = keys // BLOCK
    q = torch.randn(new, HEADS, DIM, device="cuda", dtype=torch.float32).to(FP8)
    w = torch.rand(new, HEADS, device="cuda", dtype=torch.float32)
    table = torch.randperm(blocks, device="cuda").to(torch.int32).view(1, blocks)
    cache = torch.zeros(blocks, BLOCK, 144, dtype=torch.uint8, device="cuda")
    pos = torch.arange(keys, device="cuda")
    slots = table[0, pos // BLOCK].long() * BLOCK + pos % BLOCK
    kv = torch.randn(keys, DIM, device="cuda", dtype=torch.bfloat16)
    indexer_k_quant_and_cache(kv, cache, slots, 128, "ue8m0", preshuffle=True)
    plane = LogitsWorkspace(plane_elems, "cuda")
    builder, var = _builder(0, 1, "", plane, ConcatKeyWorkspace(keys, DIM, FP8, "cuda"))
    builder.index_n_heads = HEADS
    builder.model_runner.config = SimpleNamespace(
        hf_config=SimpleNamespace(index_head_dim=DIM)
    )
    rows, vis = _one_request_rows(builder, var, table, new, keys)
    assert [p.requests for p in rows.passes] == [((0, new, 0, keys),)]
    return SimpleNamespace(
        q=q, w=w, table=table, cache=cache, plane=plane, rows=rows, vis=vis
    )


def _score_wide(monkeypatch, step, topk):
    """Score `step`; the args of every launch of aiter's sampled kernel, and
    whether the packed path ran."""
    launched, packed = [], []
    real_sampled, real_packed = (
        aiter_topk._top_k_per_row_prefill_sampled,
        score._score_concat_passes,
    )

    def sampled(*a, **kw):
        launched.append(a)
        return real_sampled(*a, **kw)

    def packed_path(*a):
        packed.append(a)
        return real_packed(*a)

    monkeypatch.setattr(aiter_topk, "_top_k_per_row_prefill_sampled", sampled)
    monkeypatch.setattr(score, "_score_concat_passes", packed_path)
    out = torch.full((step.q.shape[0], topk), -99, dtype=torch.int32, device="cuda")
    score.score_topk(
        step.q,
        step.w,
        IndexCache(step.cache, None, BLOCK),
        step.rows,
        topk=topk,
        stable=False,
        out=out,
        request_local=True,
    )
    return out, launched, bool(packed)


def _assert_exact_top_k(step, keys, out, topk):
    """`out` picks the exact top-k of every key's (Triton) score in each row."""
    k = torch.empty(keys, DIM, dtype=FP8, device="cuda")
    s = torch.empty(keys, 1, dtype=torch.float32, device="cuda")
    cu = torch.tensor([0, keys], dtype=torch.int32, device="cuda")
    cp_gather_indexer_k_quant_cache(
        step.cache, k, s.view(FP8), step.table, cu, preshuffle=True
    )
    vis, pos = step.vis, torch.arange(keys, device="cuda")
    dense = score.fp8_mqa_logits(step.q, k, s, step.w, torch.zeros_like(vis), vis)
    dense = dense.masked_fill(pos[None, :] >= vis[:, None], -float("inf"))
    want = dense.topk(topk, dim=1).values.sort(1).values
    have = dense.gather(1, out.clamp_min(0).long())
    have = have.masked_fill(out < 0, -float("inf")).sort(1).values
    assert torch.equal((out >= 0).sum(1), vis.clamp_max(topk).long())
    torch.testing.assert_close(have, want, rtol=1e-5, atol=1e-6)


@pytest.mark.arch("gfx950")
@pytest.mark.parametrize("new,keys", [(96, 131072), (1024, 131072), (256, 262144)])
@pytest.mark.parametrize("disabled", [False, True])
def test_dense_hip_wide_band_sampled_top_k(monkeypatch, new, keys, disabled):
    """The default wide path, k=2048: a plane of exactly the request's logits,
    so the sampled top-k's scratch takes plane room and the bands shrink to
    whole tiles below it (past aiter's 64-row door cap from 256 rows). Each
    band's scratch lies in the plane, and the selection is the exact top-k of
    every key. AITER_DISABLE_TOPK_SAMPLED=1 keeps every band off the sampled
    kernel."""
    _assert_dense_kernels(sampled=True)
    monkeypatch.setenv("ATOM_DSA_PREFILL_DENSE_HIP", "1")
    if disabled:
        monkeypatch.setenv("AITER_DISABLE_TOPK_SAMPLED", "1")
    else:
        monkeypatch.delenv("AITER_DISABLE_TOPK_SAMPLED", raising=False)
    topk = 2048
    step = _wide_step(new, keys, new * keys)
    out, launched, packed = _score_wide(monkeypatch, step, topk)
    assert not packed
    if disabled:
        assert not launched
    else:
        scratch_of = functools.partial(score._sampled_scratch, keys=keys, k=topk)
        band = dense_band_rows(new, keys, new * keys, scratch_of)
        assert 0 < band < new and (new < 256 or band > 64)
        bands = [min(band, new - a) for a in range(0, new, band)]
        assert [a[5] for a in launched] == bands  # rows of each sampled launch
        base = step.plane._logits.data_ptr()
        for a in launched:  # the scratch (a[9]) is plane room past the band
            scratch = a[9]
            assert scratch is not None and scratch.data_ptr() % 256 == 0
            assert base + a[5] * keys * 4 <= scratch.data_ptr()
            assert scratch.data_ptr() + scratch.numel() <= base + new * keys * 4
    _assert_exact_top_k(step, keys, out, topk)


@pytest.mark.arch("gfx950")
def test_dense_hip_step_packed_when_sampled_scratch_cannot_fit(monkeypatch):
    """Sampling enabled, one query row at 131072 keys, a plane of its logits and
    256 bytes: aiter's door takes the band to `sampled`, whose scratch cannot
    fit, and `top_k_per_row_prefill` would route the band there all the same
    and allocate it. The step is scored packed instead, and the sampled kernel
    never runs."""
    _assert_dense_kernels(sampled=True)
    monkeypatch.setenv("ATOM_DSA_PREFILL_DENSE_HIP", "1")
    monkeypatch.delenv("AITER_DISABLE_TOPK_SAMPLED", raising=False)
    keys, topk = 131072, 2048
    assert score._sampled_takes(1, keys, topk, 0)
    step = _wide_step(1, keys, keys + 64)
    out, launched, packed = _score_wide(monkeypatch, step, topk)
    assert packed and not launched
    _assert_exact_top_k(step, keys, out, topk)


def test_dense_hip_flag_off_plans_packed(monkeypatch):
    """Off (the default) the plan carries no requests: the packed path runs."""
    monkeypatch.delenv("ATOM_DSA_PREFILL_DENSE_HIP", raising=False)
    plane = LogitsWorkspace(1536, "cuda")
    key_ws = ConcatKeyWorkspace(800, DIM, FP8, "cuda")
    builder, var = _builder(0, 1, "", plane, key_ws)
    table = torch.arange(26, device="cuda", dtype=torch.int32).view(2, 13)
    starts = torch.tensor([0] * 4 + [513] * 3, device="cuda", dtype=torch.int32)
    rows = _rows(builder, var, table, starts, False, "")
    assert all(p.requests == () for p in rows.passes)


@pytest.mark.multi_gpu(2)
@pytest.mark.parametrize("topk", [64, 2048])
def test_dcp_passes_gather_shards_and_selections(topk):
    """Each rank holds its round-robin key shard: passes gather every shard in
    place, and the ranks' selections come back in row order on both. Two ranks,
    each its own process on its own GPU (``_dcp_rank``)."""
    from aiter.dist.utils import get_open_port

    init_method = f"tcp://127.0.0.1:{get_open_port()}"
    torch.multiprocessing.spawn(_dcp_rank, args=(init_method, topk), nprocs=2)


def _dcp_rank(rank, init_method, topk):
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=init_method,
        rank=rank,
        world_size=2,
        device_id=torch.device("cuda", rank),
    )
    try:
        _check_dcp_passes(rank, topk)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _check_dcp_passes(rank, topk):
    # This rank's process alone: the DCP group it reads is set for good.
    group = SimpleNamespace(rank_in_group=rank, world_size=2, device_group=None)
    score.get_dcp_group = lambda: group
    torch.manual_seed(3043)  # the same inputs on both ranks
    q = torch.randn(7, HEADS, DIM, device="cuda", dtype=torch.float32).to(FP8)
    w = torch.rand(7, HEADS, device="cuda", dtype=torch.float32)
    keys = torch.randn(1282, DIM, device="cuda", dtype=torch.bfloat16)
    table = torch.randperm(2 * 13, device="cuda").to(torch.int32).view(2, 13)
    starts = torch.tensor([0] * 4 + [513] * 3, device="cuda", dtype=torch.int32)
    vis = torch.tensor(VISIBLE, device="cuda", dtype=torch.int32)
    _, _, expected = _expected(q, w, keys, table, starts, vis, topk, True, True)
    shard = torch.zeros(table.numel(), BLOCK, 144, dtype=torch.uint8, device="cuda")
    for r, n in enumerate(LENGTHS):
        pos = np.arange(n)
        mine = torch.from_numpy(pos[dcp_owner_rank(pos, 2, 1) == rank]).cuda()
        local = torch.from_numpy(dcp_local_index(mine.cpu().numpy(), 2, 1)).cuda()
        _write(shard, keys, table, r, mine, local)
    plane = LogitsWorkspace(8192, "cuda")
    key_ws = ConcatKeyWorkspace.for_config(700, 100, 2, DIM, FP8, "cuda", 2, 1)
    builder, var = _builder(rank, 2, "", plane, key_ws)
    rows = _rows(builder, var, table, starts, False, "", dcp=True)
    assert [p.key_base for p in rows.passes] == [0, 513]  # one request each
    out = torch.full((rows.out_rows, topk), -99, dtype=torch.int32, device="cuda")
    score.score_topk(
        q, w, IndexCache(shard, None, BLOCK), rows, topk=topk, stable=True, out=out
    )
    torch.testing.assert_close(out[:7], expected, rtol=0, atol=0)
