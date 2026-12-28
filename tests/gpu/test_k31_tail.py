# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_K31_TAIL's kernels against the launches they replace, at the released Kimi-K3.1
DSpark draft's TP1 shapes: the picks, the Markov block, the block's staging and the ring
writes bit for bit (a norm's q within one step of BF16), the window read by its error
against float64 beside aiter's."""

from __future__ import annotations

import importlib
import types

import aiter
import pytest
import torch
from aiter import topk_select
from aiter.rotary_embedding import get_rope

DEV = torch.device("cuda")
NQ, NKV, HD, L = 96, 16, 64, 5
SLOTS, R, E, W, T, V = 20, 2176, 64, 2048, 6, 163840
FP8, BF16 = torch.float8_e4m3fn, torch.bfloat16
EMPTY = -(2**63)


@pytest.fixture(autouse=True)
def one_rank(monkeypatch):
    state = importlib.import_module("aiter.dist.parallel_state")
    group = types.SimpleNamespace(world_size=1, rank_in_group=0, rank=0)
    monkeypatch.setattr(state, "_TP", group)
    torch.manual_seed(0)


def _norms():
    from atom.model_ops.layernorm import RMSNorm

    norms = [RMSNorm(HD, 1e-5).to(DEV, BF16) for _ in range(L)]
    for n in norms:
        n.weight.data.copy_((torch.rand(HD) * 2 + 0.2).to(BF16))
    return norms


def _rope():
    rope = get_rope(
        HD,
        rotary_dim=HD,
        max_position=1048576,
        base=10000,
        rope_scaling=None,
        is_neox_style=True,
    )
    return rope.to(DEV, BF16)


def _ring():
    return torch.zeros(2 * L, SLOTS, R, NKV, HD, dtype=FP8, device=DEV)


def _bindings(ring):
    one = torch.ones(1, device=DEV)
    page = (SLOTS * R // E, E, NKV, HD)
    return [
        types.SimpleNamespace(
            k_cache=ring[2 * i].view(page),
            v_cache=ring[2 * i + 1].view(page),
            k_scale=one,
            v_scale=one,
        )
        for i in range(L)
    ]


def _write(binding, k, v, slots):
    from atom.spec_decode.dspark_fused_prep import saturate_kv, saturate_kv_block

    k, v = saturate_kv(k, v, torch.finfo(FP8).max, saturate_kv_block(NKV * HD))
    aiter.reshape_and_cache_flash(
        k.view(-1, NKV, HD),
        v.view(-1, NKV, HD),
        binding.k_cache,
        binding.v_cache,
        slots,
        "fp8",
        binding.k_scale,
        binding.v_scale,
    )


@pytest.mark.parametrize("rows", [6, 54, 63, 98])
def test_block_glue(rows):
    from atom.model_ops.k31_tail.glue import block_glue, planes_of
    from atom.model_ops.layernorm import DualRMSNorm

    q_norm, k_norm = _norms()[0], _norms()[1]
    rope = _rope()
    qkv = (torch.randn(rows, (NQ + 2 * NKV) * HD, device=DEV) * 3).to(BF16)
    qkv[1, (NQ + NKV) * HD + 5] = 900.0  # past the fp8 range
    pos = torch.randint(0, 900000, (rows,), device=DEV)
    slots = torch.randperm(SLOTS * R, device=DEV)[:rows]
    slots[rows // 2] = -1
    today, fused = _ring(), _ring()
    q, k, v = qkv.split([NQ * HD, NKV * HD, NKV * HD], -1)
    q, k = DualRMSNorm(q_norm, k_norm, NQ, NKV, HD, "x")(q, k)
    q, k = rope(pos, q, k)
    _write(_bindings(today)[2], k, v, slots)
    planes, why = planes_of([_bindings(fused)[2]], NKV, HD)
    assert planes is not None, why
    got = block_glue(
        qkv, pos, slots, q_norm.weight, k_norm.weight, 1e-5, rope, planes, NQ, NKV, HD
    )
    assert torch.equal(today.view(torch.uint8), fused.view(torch.uint8))
    moved = got != q.view(rows, -1)
    assert moved.float().mean() < 1e-4
    assert (got - q.view(rows, -1)).abs().max() <= 0.016


@pytest.mark.parametrize("rows", [7, 63, 98])
def test_context_store(rows):
    from atom.model_ops.k31_tail.glue import context_store, planes_of
    from atom.spec_decode.dspark_fused_prep import write_ring_tags

    norms, rope = _norms(), _rope()
    kv = (torch.randn(rows, L * 2 * NKV * HD, device=DEV) * 3).to(BF16)
    pos = torch.randint(0, 900000, (rows,), device=DEV)
    pos[2] = 1048580  # past the rope table: the write clamps, the tag does not
    slots = torch.randperm(SLOTS * R, device=DEV)[:rows]
    slots[rows // 2] = -1
    today, fused = _ring(), _ring()
    tags = [
        torch.full((SLOTS * R + 1,), -1, dtype=torch.int32, device=DEV) for _ in "ab"
    ]
    for i, norm in enumerate(norms):
        k, v = kv.view(rows, L, 2, NKV * HD)[:, i].unbind(1)
        k = norm(k.contiguous().view(-1, HD)).view(rows, -1)
        k = rope(pos.clamp(max=1048575), k)
        _write(_bindings(today)[i], k, v, slots)
    write_ring_tags(tags[0], slots, pos)
    planes, why = planes_of(_bindings(fused), NKV, HD)
    assert planes is not None, why
    weights = torch.stack([n.weight for n in norms])
    context_store(kv, pos, slots, tags[1], weights, 1e-5, rope, planes, NKV, HD)
    assert torch.equal(today.view(torch.uint8), fused.view(torch.uint8))
    assert torch.equal(*tags)


@pytest.mark.parametrize("bs", [1, 9, 14])
@pytest.mark.parametrize("case", ["random", "ties", "accept", "forced", "constant"])
def test_picks(bs, case):
    from atom.model_ops.k31_tail.picks import Picks
    from atom.model_ops.rejection_sampler import (
        _get_synthetic_cond_rates,
        _synthetic_uniform,
        acceptance_length_to_rates,
        rejection_sample,
    )

    picks, rows = Picks(1024, DEV), bs * (T + 1)
    logits = (torch.randn(rows + 7, V, device=DEV) * 4).to(BF16)  # 7 rows of padding
    if case == "ties":
        logits = logits.clamp(max=8)
    if case == "constant":
        logits.fill_(1.5)
    ids = torch.randint(0, V, (rows + 7,), device=DEV)
    best = topk_select(logits, 1, tie="low")[1].view(-1)
    if case in ("accept", "ties"):
        keep = torch.rand(best.shape, device=DEV)[:-1] < 0.8
        ids[1:][keep] = best[:-1][keep].long()
    r = torch.arange(rows, device=DEV).view(bs, T + 1)
    md = types.SimpleNamespace(
        target_logits_indices=r[:, :T].reshape(-1),
        bonus_logits_indices=r[:, T].contiguous(),
        cu_num_draft_tokens=(torch.arange(1, bs + 1, device=DEV) * T).int(),
        input_ids=ids.int(),
        num_spec_steps=T,
    )
    rates = tuple(acceptance_length_to_rates(3.831, T)) if case == "forced" else None
    want = rejection_sample(
        md.input_ids,
        md.target_logits_indices,
        T,
        md.cu_num_draft_tokens,
        logits[md.target_logits_indices],
        best[md.bonus_logits_indices],
        md.bonus_logits_indices,
        synthetic_acceptance_rates=rates,
        synthetic_step=5,
    )
    assert picks.serves(md, logits)
    for _ in range(2):  # the words are empty again
        got = picks.verify(
            md,
            logits,
            _synthetic_uniform(bs * T, 5, DEV) if rates else None,
            _get_synthetic_cond_rates(rates, DEV) if rates else None,
        )
        assert torch.equal(want[0], got[0]) and torch.equal(want[1], got[1])
        last = want[0].gather(1, want[1][0].long().view(-1, 1)).view(-1)
        assert torch.equal(last, got[2])
        assert (picks.words == EMPTY).all()


@pytest.mark.parametrize("bs", [1, 2, 9, 14, 20])
@pytest.mark.parametrize("ties", [False, True])
def test_markov_block(bs, ties):
    from atom.model_ops.dspark_markov_argmax import dspark_markov_argmax
    from atom.model_ops.k31_tail.markov import MarkovBlock

    w1, w2 = ((torch.randn(V, 512, device=DEV) * 0.3).to(BF16) for _ in "ab")
    block = MarkovBlock(w1, w2, T, 20)
    logits = (torch.randn(bs, T, V, device=DEV) * 4).to(BF16)
    if ties:
        logits = logits.clamp(max=6)
    anchors = torch.randint(0, V, (bs,), dtype=torch.int32, device=DEV)
    ids = anchors.new_empty(bs, T + 1)
    ids[:, 0] = anchors
    for i in range(T):
        dspark_markov_argmax(logits[:, i], ids[:, i], w1, w2, ids[:, i + 1])
    assert block.serves(logits, anchors)
    for _ in range(2):
        assert torch.equal(block.sample(logits, anchors), ids[:, 1:])
        assert (block.words == EMPTY).all()


@pytest.mark.parametrize(("bs", "scheduled"), [(1, 1), (9, 9), (9, 7), (14, 14)])
def test_staging(bs, scheduled):
    from atom.model_ops.k31_tail.draft import staged_ring_block
    from atom.spec_decode.dspark_fused_prep import ring_block_launch, ring_block_meta
    from atom.spec_decode.dspark_proposer import _stage_anchors_kernel

    tags0 = torch.full((SLOTS * R + 1,), -1, dtype=torch.int32, device=DEV)
    row_slots = torch.randperm(SLOTS, device=DEV)[:bs].int()
    anchors = torch.randint(0, 900000, (bs,), device=DEV)
    anchors[0] = 1500
    for b in range(bs):
        p = torch.arange(max(0, int(anchors[b]) - R + 14), int(anchors[b]) + 1)
        if b % 3 == 0:  # a ring with holes
            p = p[torch.rand(p.shape) < 0.9999]
        p = p.to(DEV)
        tags0[int(row_slots[b]) * R + p % R] = p.int()
    if bs > 2:
        row_slots[2] = -1
    rows = (torch.arange(bs, device=DEV) * 7 + 3).int()
    positions = torch.randint(0, 10**6, (bs * 7,), device=DEV)
    positions[rows.long()] = anchors
    tokens = torch.randint(-1, V, (scheduled,), dtype=torch.int32, device=DEV)
    results = []
    for fused in (False, True):
        i32, i64 = {"dtype": torch.int32, "device": DEV}, {"device": DEV}
        tags, ids = tags0.clone(), torch.zeros(bs, **i32)
        at = torch.zeros(bs, dtype=torch.int64, **i64)
        pos = torch.zeros(bs, T, dtype=torch.int64, **i64)
        lens, slots = torch.zeros(bs, **i32), torch.zeros_like(pos)
        tables, counts = torch.zeros(bs * T, 33, **i32), torch.ones(bs * T, **i32)
        launch = ring_block_launch(
            T, tags[:-1].view(SLOTS, R), tags, W, E, tables, counts
        )
        if fused:
            staged_ring_block(
                (tokens, positions, rows[:scheduled], ids),
                V - 1,
                row_slots,
                at,
                pos,
                lens,
                slots,
                scheduled,
                tags,
                tables,
                counts,
                launch,
            )
        else:
            _stage_anchors_kernel[(bs,)](
                ids,
                at,
                tokens,
                positions,
                rows[:scheduled],
                scheduled,
                V - 1,
                num_warps=1,
            )
            torch.add(at.view(bs, 1), torch.arange(1, T + 1, device=DEV), out=pos)
            lens.copy_(at + (1 + T))
            ring_block_meta(
                row_slots, at, pos, slots, scheduled, tags, tables, counts, launch
            )
        results.append((ids, at, pos, lens, slots, tables, counts, tags))
    assert all(torch.equal(a, b) for a, b in zip(*results, strict=True))


@pytest.mark.parametrize("bs", [2, 9, 14])
@pytest.mark.parametrize("kind", ["full", "short", "holes", "leaving"])
def test_window_read(bs, kind):
    """No further from float64 than aiter's read. ``leaving``: a hole of the ring is behind
    some of a request's rows and still ahead of the others, whose tables start a page later.
    """
    from atom.model_ops.attentions.dspark_block_attn import (
        DSparkGQAWindowBlockAttention,
    )
    from atom.model_ops.k31_tail import window_read

    g = torch.Generator().manual_seed(bs)
    kv = torch.randn(2, SLOTS, R, NKV, HD, device=DEV)
    kv = (kv * torch.rand(1, 1, 1, NKV, 1, device=DEV) * 3).to(FP8)
    k, v = (x.view(SLOTS * R // E, E, NKV, HD) for x in kv)
    one = torch.ones(1, device=DEV)
    today = DSparkGQAWindowBlockAttention(DEV, SLOTS, NKV, T, HD, E, FP8, HD**-0.5, W)
    read = window_read(
        k,
        v,
        num_heads=NQ,
        num_kv_heads=NKV,
        head_size=HD,
        block_rows=T,
        window=W,
        page_tokens=E,
        ring_tokens=R,
        kv_dtype=FP8,
        softmax_scale=HD**-0.5,
    )
    if read is None:
        pytest.skip("needs a gfx950 with 256 CUs")
    pages, keys = R // E, []
    slots = torch.randperm(SLOTS, generator=g)[:bs].tolist()
    high = 2500 if kind == "short" else 900000
    for b, slot in enumerate(slots):
        anchor = int(
            torch.randint(0 if kind == "short" else 8000, high, (), generator=g)
        )
        avail = max(0, anchor - 700 * b) if kind == "holes" else 0
        if kind == "leaving":
            avail = anchor + 3 - W + b % (T - 1)
        for i in range(T):
            p = anchor + 1 + i
            first = max(p - W + 1, 0)
            base = -(-avail // E) if avail > first else first // E
            base = min(base, p // E)
            table = [slot * pages + (base + c) % pages for c in range(33)]
            row = b * T + i
            today._row_tables[row] = torch.tensor(table, dtype=torch.int32)
            today._row_lens[row] = p - base * E + 1
            keys.append((slot, max(first, base * E), p))
    q = (torch.randn(bs * T, NQ, HD, device=DEV) * 1.5).to(BF16)
    exact = torch.empty(q.shape, dtype=torch.float64, device=DEV)
    for row, (slot, lo, hi) in enumerate(keys):
        at = torch.arange(lo, hi + 1, device=DEV) % R
        ks, vs = (x[slot].float()[at].double().transpose(0, 1) for x in kv)
        qs = q[row].double().view(NKV, NQ // NKV, HD)
        w = torch.softmax(qs @ ks.transpose(1, 2) * HD**-0.5, -1)
        exact[row] = (w @ vs).reshape(NQ, HD)
    error = [
        (o.double() - exact).abs().mean()
        for o in (
            today(q, k, v, one, one),
            read(q, k, v, one, one, today._row_tables, today._row_lens),
        )
    ]
    assert error[1] < error[0] * 1.05
