# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DCP sparse prefill, "kv" transport, on the device: the Triton index kernel
and the memory profile of a dummy prefill. The plan, the builder's wiring and
the attention's kernel arguments are checked in
tests/test_dcp_sparse_prefill_kv.py, which also holds the shared helpers
(`_plan`, `_dummy_attention`) and the module fixture that binds them.

The end-to-end check simulates the DCP group on one device: each rank's cache
is filled where the WRITE side puts its tokens (``dcp_prefill_slot_mapping``,
checked against decode's ``_dcp_round_robin_slot``), the gather concatenates
every rank's plan rows rank-major as the all-gather does, and every candidate
the index kernel emits must read back the KV of the position the top-k named.
A wrong owner, local index or shard base reads another token's row.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import test_dcp_sparse_prefill_kv as shared
import torch
from test_dcp_sparse_prefill_kv import (
    DEV,
    TOPK,
    D,
    _dummy_attention,
    _plan,
)

# The shared module's fixture that binds the helpers: pytest finds a fixture by
# this module's names, and `_bound_modules` requests it by name.
_modules = shared._modules
dcp_ops = aiter_mla = attention_mla = None


@pytest.fixture(scope="module", autouse=True)
def _bound_modules(request):
    """The modules `_modules` bound in the shared test module: bound at setup,
    as there, since they need a GPU at import."""
    global dcp_ops, aiter_mla, attention_mla
    request.getfixturevalue("_modules")
    dcp_ops, aiter_mla = shared.dcp_ops, shared.aiter_mla
    attention_mla = shared.attention_mla


def decode_writer_slot(block_table_row, pos, rank, world, page, interleave):
    """Where decode writes global position ``pos`` on ``rank``; -1 if another
    rank owns it."""
    stub = SimpleNamespace(
        dcp_world_size=world,
        dcp_rank=rank,
        cp_kv_cache_interleave_size=interleave,
        model_runner=SimpleNamespace(block_size=page),
    )
    return int(
        aiter_mla.AiterMLAMetadataBuilder._dcp_round_robin_slot(
            stub, block_table_row, pos
        )
    )


def _case(context_lens, q_lens, world, page, interleave, seed=0):
    rng = np.random.default_rng(seed)
    vbs = page * world
    tables, next_block = [], 0
    for n in context_lens:
        blocks = -(-n // vbs) + 1  # one spare local block, as a real table may have
        tables.append(list(range(next_block, next_block + blocks)))
        next_block += blocks
    num_slots = next_block * page
    kv = [torch.randn(n, D, device=DEV).to(torch.float8_e4m3fn) for n in context_lens]
    flat_kv = torch.cat(kv)
    caches = []
    for r in range(world):
        slots = dcp_ops.dcp_prefill_slot_mapping(
            tables, [0] * len(context_lens), context_lens, page, world, r, interleave
        )
        # Prefill and decode write a position to the same slot.
        p = 0
        for i, n in enumerate(context_lens):
            for pos in range(n):
                want = decode_writer_slot(tables[i], pos, r, world, page, interleave)
                assert slots[p] == want, (r, i, pos)
                p += 1
        slots = torch.tensor(slots, device=DEV)
        mine = slots >= 0
        cache = torch.zeros(num_slots, 1, D, device=DEV, dtype=torch.float8_e4m3fn)
        cache[slots[mine], 0] = flat_kv[mine]
        caches.append(cache)
    # Query tokens: the last q_lens[i] positions of each request, each with a
    # causal top-k of its visible positions (-1 past them).
    batch_id, topk, counts = [], [], []
    for i, (n, q) in enumerate(zip(context_lens, q_lens)):
        for pos in range(n - q, n):
            visible = rng.permutation(pos + 1)[:TOPK]
            row = np.full(TOPK, -1, dtype=np.int32)
            row[: len(visible)] = visible
            batch_id.append(i)
            topk.append(row)
            counts.append(len(visible))
    indptr = np.zeros(len(counts) + 1, dtype=np.int32)
    np.cumsum(counts, out=indptr[1:])
    return SimpleNamespace(
        tables=tables,
        kv=kv,
        caches=caches,
        batch_id=torch.tensor(batch_id, dtype=torch.int32, device=DEV),
        topk=torch.from_numpy(np.stack(topk)).to(DEV),
        indptr=torch.from_numpy(indptr).to(DEV),
        counts=counts,
    )


def _index(c, plan, world, interleave, topk=None):
    out = torch.full((int(c.indptr[-1]),), -7, dtype=torch.int32, device=DEV)
    dcp_ops.triton_dcp_sparse_prefill_kv_index(
        c.indptr,
        c.batch_id,
        c.topk if topk is None else topk,
        plan,
        world,
        out=out,
        NUM_TOPK_TOKENS=TOPK,
        cp_kv_cache_interleave_size=interleave,
    )
    return out


def _compiled(kernel):
    return sum(len(c[0]) for c in kernel.device_caches.values())


def test_the_warmup_compiles_what_a_live_kv_step_runs():
    """A "kv" step launches the index kernel that the builder warmed: its
    sizes vary per step but key no new compile."""
    kernel = dcp_ops._dcp_sparse_prefill_kv_index_kernel
    dcp_ops.warm_dcp_sparse_prefill_kv_index(4, 1, TOPK, torch.device(DEV))
    warmed = _compiled(kernel)
    for tokens, reqs, rows_pad, out_rows in [(1, 1, 1, 7), (17, 3, 17, 333)]:
        topk = torch.randint(
            0, 1 << 16, (tokens + 8, TOPK), dtype=torch.int32, device=DEV
        )
        indptr = torch.zeros(tokens + 1, dtype=torch.int32, device=DEV)
        indptr[1:] = torch.randint(0, TOPK, (tokens,), device=DEV).cumsum(0)
        base = torch.arange(reqs + 1, dtype=torch.int32, device=DEV) * rows_pad
        dcp_ops.triton_dcp_sparse_prefill_kv_index(
            indptr,
            torch.randint(0, reqs, (tokens,), dtype=torch.int32, device=DEV),
            topk[:tokens],
            dcp_ops.DcpSparsePrefillKV(base[:0], base, rows_pad),
            4,
            torch.empty(out_rows + 13, dtype=torch.int32, device=DEV)[:out_rows],
            NUM_TOPK_TOKENS=TOPK,
        )
    assert _compiled(kernel) == warmed


@pytest.mark.parametrize(
    "world,page,interleave",
    [(4, 16, 1), (8, 16, 1), (4, 16, 4), (2, 1, 1)],
)
def test_every_candidate_reads_the_kv_of_its_position(world, page, interleave):
    context_lens = [300, 37, 129]
    q_lens = [40, 37, 9]
    c = _case(context_lens, q_lens, world, page, interleave)
    plan = _plan(context_lens, c.tables, world, page)
    assert plan is not None
    # The all-gather: every rank's plan rows, rank-major.
    workspace = torch.cat(
        [dcp_ops.dcp_gather_compressed_kv(cache, plan.slot_ids) for cache in c.caches]
    )
    assert workspace.shape[0] == world * plan.rows_pad
    rows = _index(c, plan, world, interleave).long()
    got = workspace[rows].view(torch.uint8)
    starts = c.indptr.tolist()
    for t, n in enumerate(c.counts):
        req = int(c.batch_id[t])
        pos = c.topk[t, :n].long()
        want = c.kv[req][pos].view(torch.uint8)
        assert torch.equal(got[starts[t] : starts[t] + n], want), f"token {t}"


def test_a_position_past_the_request_reads_row_zero():
    """A position past the request's padded rows would land in the next
    request's shard; it is written as the dcp=1 kernel writes an invalid one."""
    context_lens, q_lens = [37, 64], [1, 1]
    c = _case(context_lens, q_lens, 4, 16, 1)
    plan = _plan(context_lens, c.tables, 4, 16)
    topk = c.topk.clone()
    topk[0, 0] = 64  # request 0 has 16 rows a rank: local index 16 is past them
    rows = _index(c, plan, 4, 1, topk=topk)
    assert int(rows[0]) == 0


@pytest.mark.parametrize(
    "world,page,interleave,context_lens,q_lens",
    [
        (8, 16, 1, [300, 37, 129], [40, 37, 9]),  # a fresh request among cached
        (4, 16, 4, [300, 37, 129], [40, 37, 9]),
        (8, 1, 1, [77, 50], [77, 50]),  # every row new: no shard rows
    ],
)
def test_a_front_step_moves_each_new_row_from_its_own_rank(
    world, page, interleave, context_lens, q_lens
):
    """Row-parallel front (`dsa_row_parallel.with_new_rows`): a rank's cache
    holds the cached prefix only, its rows' new KV goes after its shard of the
    gathered KV, `write_new_kv` copies each rank's owned new slots out of the
    gathered rows, and the index kernel maps a new position to its row. The
    caches end as the replicated path writes them, byte for byte, and every
    candidate reads the KV of its position."""
    from atom.model_ops import dsa_row_parallel as rp

    c = _case(context_lens, q_lens, world, page, interleave)
    cached = [n - q for n, q in zip(context_lens, q_lens)]
    tokens = sum(q_lens)
    stride = -(-tokens // world)
    new_kv = torch.cat([kv[n:] for kv, n in zip(c.kv, cached)])
    slots, caches, plans = [], [], []
    for r in range(world):
        s = dcp_ops.dcp_prefill_slot_mapping(
            c.tables, cached, context_lens, page, world, r, interleave
        )
        s = torch.tensor(s, dtype=torch.int64, device=DEV)
        cache = c.caches[r].clone()
        cache.view(torch.uint8)[s[s >= 0]] = 0  # the step's new KV is not written yet
        plan = _plan(cached, c.tables, world, page, allow_empty=True)
        plans.append(rp.with_new_rows(plan, cached, q_lens, stride, DEV))
        slots.append(s)
        caches.append(cache)
    plan = plans[0]
    assert all(p.rows_pad == plan.rows_pad for p in plans)
    # Each rank's block: its shard, then its rows' new KV (the q tail's write).
    blocks = []
    for r in range(world):
        local = rp.local_kv(caches[r], plans[r])
        first, end = min(r * stride, tokens), min((r + 1) * stride, tokens)
        local[plan.rows_pad : plan.rows_pad + end - first] = new_kv[first:end]
        blocks.append(local)
    gathered = torch.cat(blocks).unsqueeze(1)
    assert gathered.shape[0] == world * plan.block_rows
    for r in range(world):
        rp.write_new_kv(gathered, caches[r], slots[r], plans[r])
        assert torch.equal(caches[r].view(torch.uint8), c.caches[r].view(torch.uint8))
    rows = _index(c, plan, world, interleave).long()
    got = gathered[rows, 0].view(torch.uint8)
    starts = c.indptr.tolist()
    for t, n in enumerate(c.counts):
        req = int(c.batch_id[t])
        want = c.kv[req][c.topk[t, :n].long()].view(torch.uint8)
        assert torch.equal(got[starts[t] : starts[t] + n], want), f"token {t}"


def test_the_front_warmup_compiles_what_a_front_step_runs():
    from atom.model_ops import dsa_row_parallel as rp

    kernel = dcp_ops._dcp_sparse_prefill_kv_index_kernel
    dcp_ops.warm_dcp_sparse_prefill_kv_index(
        8, 1, TOPK, torch.device(DEV), new_rows=True
    )
    rp.warm_write_new_kv(D, torch.device(DEV))
    warmed = _compiled(kernel), _compiled(rp._write_new_kv_kernel)
    test_a_front_step_moves_each_new_row_from_its_own_rank(
        8, 16, 1, [300, 37, 129], [40, 37, 9]
    )
    assert (_compiled(kernel), _compiled(rp._write_new_kv_kernel)) == warmed


def _profiled_peak(a, num_tokens):
    """Peak allocation a dummy forward adds, as the memory profile sees it."""
    q = torch.zeros(num_tokens, 16, 576, device=DEV)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    attention_mla.MLAAttention.forward_impl(a, q, None, None)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - before


@pytest.mark.parametrize(
    "env,dtype,held",
    [
        ("auto", "fp8", True),
        ("kv", "fp8", True),
        ("q", "fp8", False),
        ("auto", "bf16", False),
    ],
)
def test_a_dummy_prefill_profiles_the_kv_scratch(monkeypatch, env, dtype, held):
    """The memory profile's peak includes the gathered KV at the cap exactly
    when a step can take "kv"."""
    cap = 1 << 16
    a = _dummy_attention(monkeypatch, env, dtype, is_prefill=True, cap=cap)
    kv = dcp_ops.dcp_sparse_prefill_kv_scratch_bytes(5, 16, 16, 512, 64, 1, 4, cap)
    assert (_profiled_peak(a, 5) >= kv) == held


def test_a_dummy_prefill_under_auto_holds_less_than_the_cap(monkeypatch):
    """A 5-token profile under "auto" can gather ~200K rows, not 2^20."""
    cap = 1 << 20
    a = _dummy_attention(monkeypatch, "auto", "fp8", is_prefill=True, cap=cap)
    rows = dcp_ops.dcp_sparse_prefill_kv_profile_rows("auto", 5, 16, 256, 16, 4, cap)
    held = dcp_ops.dcp_sparse_prefill_kv_scratch_bytes(5, 16, 16, 512, 64, 1, 4, rows)
    at_cap = dcp_ops.dcp_sparse_prefill_kv_scratch_bytes(5, 16, 16, 512, 64, 1, 4, cap)
    assert held <= _profiled_peak(a, 5) < at_cap


def test_a_short_dummy_prefill_holds_the_rows_of_a_full_batch(monkeypatch):
    """A dummy prefill shorter than the batch budget still holds what a step
    at the budget adds: its gathered rows and its per-token scratch."""
    cap, budget = 1 << 20, 8192
    a = _dummy_attention(
        monkeypatch, "auto", "fp8", is_prefill=True, cap=cap, batch_tokens=budget
    )
    rows = dcp_ops.dcp_sparse_prefill_kv_profile_rows(
        "auto", budget, 16, 256, 16, 4, cap
    )
    held = dcp_ops.dcp_sparse_prefill_kv_scratch_bytes(
        budget, 16, 16, 512, 64, 1, 4, rows
    )
    assert _profiled_peak(a, 5) >= held


def test_a_dummy_decode_profiles_no_kv_scratch(monkeypatch):
    cap = 1 << 16
    a = _dummy_attention(monkeypatch, "auto", "fp8", is_prefill=False, cap=cap)
    kv = dcp_ops.dcp_sparse_prefill_kv_scratch_bytes(5, 16, 16, 512, 64, 1, 4, cap)
    assert _profiled_peak(a, 5) < kv
