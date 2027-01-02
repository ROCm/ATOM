# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU coverage for the draft-slot prefill filtering and prefill prologue_store routing."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter
from muse_cpu_stack import empty_kv_caches

DIM = 64
Q_HEADS, KV_HEADS = 32, 4
PROLOGUE_WIDTH = (Q_HEADS + 2 * KV_HEADS) * DIM
PAGE, LANES = 64, 16


@pytest.fixture(scope="module")
def mods():
    with atom_without_aiter() as load:
        yield {
            "proposer": load("atom.spec_decode.dspark_proposer"),
            "sp_prefill": load("atom.models.muse_spark.sp_prefill"),
            "fixed_fp8": load("atom.models.muse_spark.fixed_fp8"),
            "k1_store": load("atom.models.muse_spark.k1_store"),
            "model": load("atom.models.muse_spark.model"),
        }


def _proposer(mods, ring_np, model, **overrides):
    obj = object.__new__(mods["proposer"].DSparkProposer)
    cfg = {
        "enable_dp_attention": False,
        "parallel_config": SimpleNamespace(data_parallel_size=1),
        "pipeline_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "enable_tbo": False,
        "enable_tbo_decode": False,
    }
    cfg.update(overrides)
    obj.config = SimpleNamespace(**cfg)
    ring = SimpleNamespace(
        np=np.asarray(ring_np, dtype=np.int64).copy(),
        gpu=torch.as_tensor(ring_np, dtype=torch.int64).clone(),
    )
    obj.runner = SimpleNamespace(forward_vars={"draft_ring_slots": ring})
    obj.model = model
    return obj


def _ctx(prefill=True, running_tokens=64):
    return SimpleNamespace(
        context=SimpleNamespace(
            is_prefill=prefill,
            is_draft=False,
            is_dummy_run=False,
            scheduled_bs=2,
            running_tokens=running_tokens,
        ),
        in_hipgraph=False,
        tr_graph=None,
        attn_metadata=SimpleNamespace(is_mixed=False),
    )


class _Rec:
    def __init__(self):
        self.calls = []

    def write_context_kv(self, *a, **kw):
        self.calls.append((*a, kw))


def _taps(rows, seed=0, width=8):
    gen = torch.Generator().manual_seed(seed)
    return [
        (torch.randn(rows, width, generator=gen) * 2).to(torch.bfloat16)
        for _ in range(3)
    ]


@pytest.mark.parametrize(
    "change",
    [
        lambda fc, cfg: setattr(fc, "context", None),
        lambda fc, cfg: setattr(fc.context, "is_prefill", False),
        lambda fc, cfg: setattr(fc.context, "is_draft", True),
        lambda fc, cfg: setattr(fc.context, "is_dummy_run", True),
        lambda fc, cfg: setattr(fc, "in_hipgraph", True),
        lambda fc, cfg: setattr(fc, "tr_graph", object()),
        lambda fc, cfg: setattr(fc, "attn_metadata", None),
        lambda fc, cfg: setattr(fc, "attn_metadata", {}),
        lambda fc, cfg: setattr(fc.attn_metadata, "is_mixed", True),
        lambda fc, cfg: setattr(cfg, "enable_dp_attention", True),
        lambda fc, cfg: setattr(cfg.parallel_config, "data_parallel_size", 2),
        lambda fc, cfg: setattr(cfg, "pipeline_parallel_size", 2),
        lambda fc, cfg: setattr(cfg, "prefill_context_parallel_size", 2),
        lambda fc, cfg: setattr(cfg, "decode_context_parallel_size", 2),
        lambda fc, cfg: setattr(cfg, "enable_tbo", True),
        lambda fc, cfg: setattr(cfg, "enable_tbo_decode", True),
    ],
)
def test_prefill_ring_filter_rejects_each_gate(change):
    from atom.spec_decode.draft_window import prefill_ring_filter_ok

    fc = _ctx()
    cfg = SimpleNamespace(
        enable_dp_attention=False,
        parallel_config=SimpleNamespace(data_parallel_size=1),
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_tbo=False,
        enable_tbo_decode=False,
    )
    assert prefill_ring_filter_ok(fc, cfg)
    change(fc, cfg)
    assert not prefill_ring_filter_ok(fc, cfg)


def test_p0_all_minus_one_skips_launch_and_mixed_compacts(mods):
    rows = 64
    quiet = _Rec()
    obj = _proposer(mods, np.full(rows, -1, dtype=np.int64), quiet)
    taps, pos = _taps(rows, 1), torch.arange(rows, dtype=torch.int64)
    obj._write_window_state_context(taps, pos, {}, _ctx(running_tokens=rows), rows)
    assert quiet.calls == []

    mask = np.zeros(rows, dtype=bool)
    mask[12:16] = mask[58:64] = True
    ring = np.where(mask, np.arange(rows) + 100, -1)
    ring[mask] = np.arange(int(mask.sum()))
    rec = _Rec()
    obj = _proposer(mods, ring, rec)
    positions = torch.arange(1000, 1000 + rows, dtype=torch.int64)
    obj._write_window_state_context(
        taps, positions, {}, _ctx(running_tokens=rows), rows
    )
    assert len(rec.calls) == 1
    got_taps, got_pos, got_slots, kw = rec.calls[0]
    valid = torch.as_tensor(np.flatnonzero(mask))
    assert kw == {}
    assert all(torch.equal(a, b[valid]) for a, b in zip(got_taps, taps))
    assert torch.equal(got_pos, positions[valid])
    assert torch.equal(got_slots, torch.as_tensor(ring[mask], dtype=torch.int64))


def test_window_write_skips_the_filter_past_running_tokens(mods):
    rows = 4
    ring = np.asarray([0, -1, 1, -1], dtype=np.int64)
    rec = _Rec()
    obj = _proposer(mods, ring, rec)
    taps, pos = _taps(rows, 2), torch.arange(10, 10 + rows, dtype=torch.int64)
    obj._write_window_state_context(taps, pos, {}, _ctx(running_tokens=rows - 1), rows)
    [got_taps, got_pos, got_slots, kw] = rec.calls[0]
    assert kw == {} and all(torch.equal(a, b) for a, b in zip(got_taps, taps))
    assert torch.equal(got_pos, pos)
    assert torch.equal(got_slots, torch.as_tensor(ring, dtype=torch.int64))


def test_bind_draft_window_aux_stores_ring_slots_on_text_model(mods):
    model_mod = mods["model"]
    ring_buf = SimpleNamespace(
        np=np.asarray([3, -1, 7, -1], dtype=np.int64),
        gpu=torch.as_tensor([3, -1, 7, -1], dtype=torch.int64),
    )
    text_model = object.__new__(model_mod.MuseSparkTextModel)
    text_model.bind_draft_window_aux(ring_buf)
    assert text_model._sp_draft_window_aux is ring_buf
    # the wrapper delegates to the text model
    language_model = object.__new__(model_mod.MuseSparkTextModel)
    cond = object.__new__(model_mod.MuseSparkForConditionalGeneration)
    cond.model = SimpleNamespace(language_model=language_model)
    cond.bind_draft_window_aux(ring_buf)
    assert language_model._sp_draft_window_aux is ring_buf
    # the proposer's declared-hook binding hands the model its runner buffer
    target_model = object.__new__(model_mod.MuseSparkTextModel)
    obj = object.__new__(mods["proposer"].DSparkProposer)
    obj.runner = SimpleNamespace(
        model=target_model,
        forward_vars={"draft_ring_slots": ring_buf},
    )
    obj._bind_aux_window_source(None)
    assert target_model._sp_draft_window_aux is ring_buf


def test_prefill_aux_plan_reads_declared_fields_and_running_tokens(mods, monkeypatch):
    sp = mods["sp_prefill"]
    from atom.utils import forward_context

    cfg = SimpleNamespace(
        enable_dp_attention=False,
        parallel_config=SimpleNamespace(data_parallel_size=1),
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_tbo=False,
        enable_tbo_decode=False,
    )
    ring = np.asarray([5, -1, 6, -1], dtype=np.int64)
    model = SimpleNamespace(_sp_draft_window_aux=None, atom_config=cfg)
    shard = sp.SeqShard(num_tokens=4, rows=4, world=1, rank=0)
    assert sp._prefill_aux_plan(model, shard, torch.device("cpu")) is None
    model._sp_draft_window_aux = SimpleNamespace(np=ring)

    def set_fc(running_tokens, is_prefill=True):
        fc = SimpleNamespace(
            context=SimpleNamespace(
                is_prefill=is_prefill,
                is_draft=False,
                is_dummy_run=False,
                running_tokens=running_tokens,
            ),
            in_hipgraph=False,
            tr_graph=None,
            attn_metadata=SimpleNamespace(is_mixed=False),
        )
        monkeypatch.setattr(forward_context, "_forward_context", fc)

    set_fc(running_tokens=4)
    plan = sp._prefill_aux_plan(model, shard, torch.device("cpu"))
    assert plan is not None and not plan.skip
    assert plan.local_idx.tolist() == [0, 2] and plan.max_rows == 2
    set_fc(running_tokens=3)  # running_tokens below the step's rows: full gather
    assert sp._prefill_aux_plan(model, shard, torch.device("cpu")) is None
    set_fc(running_tokens=4, is_prefill=False)
    assert sp._prefill_aux_plan(model, shard, torch.device("cpu")) is None


def test_aux_row_plan_keeps_ring_slot_zero_and_src_stride(mods):
    sp = mods["sp_prefill"]
    dev = torch.device("cpu")
    shard = sp.SeqShard(num_tokens=13, rows=4, world=4, rank=1)
    # slot 0 is inside the window (mask is >= 0, not > 0)
    zero_only = np.asarray([0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1])
    plan = sp._make_aux_row_plan(zero_only, shard, dev)
    assert plan is not None and not plan.skip
    assert plan.max_rows == 1 and plan.count == 0
    assert plan.local_idx.tolist() == []
    assert plan.src_idx.tolist() == [0]
    assert plan.dst_idx.tolist() == [0]
    # all outside the window skips the plan entirely
    assert sp._make_aux_row_plan(np.full(13, -1), shard, dev).skip is True
    # all inside the window keeps the original full gather
    assert sp._make_aux_row_plan(np.arange(13), shard, dev) is None

    # per-rank counts differ: src is rank * max_rows + local slot (max_rows stride)
    ring = np.asarray([0, 1, -1, -1, 2, -1, -1, -1, 3, 4, -1, -1, 5])
    plan = sp._make_aux_row_plan(ring, shard, dev)
    assert plan.max_rows == 2 and plan.count == 1
    assert plan.local_idx.tolist() == [0]  # rank 1's valid row (global 4)
    assert plan.src_idx.tolist() == [0, 1, 2, 4, 5, 6]
    assert plan.dst_idx.tolist() == [0, 1, 4, 8, 9, 12]
    assert plan.src_idx.numel() == int((ring >= 0).sum())


def _impl(mods, rotary):
    impl = object.__new__(mods["fixed_fp8"].MuseFixedFp8Attention)
    impl.__dict__.update(
        layer_num=0,
        swa_hybrid=False,
        sliding_window=2048,
        rotary_emb=rotary,
        fused_prologue=True,
        uses_flydsl_prologue_store=True,
        _prologue_store_key=None,
        _prologue_store_plan=None,
        muse_q_scale=0.125,
        muse_norm_eps=1e-6,
        _pa_decode_bf16_asm_scale=torch.ones(1),
        scale=0.125,
        sinks=None,
        attn_backend="legacy",
        _flydsl_entry=None,
        _gate=None,
        _gate_done=False,
    )
    return impl


def _cache_ctx(rows, slots):
    k_cache, v_cache, _, _ = empty_kv_caches(8, KV_HEADS, DIM, PAGE)
    rotary = SimpleNamespace(
        cos_cache=torch.zeros((64, 32), dtype=torch.bfloat16),
        sin_cache=torch.zeros((64, 32), dtype=torch.bfloat16),
    )
    ctx = SimpleNamespace(
        context=SimpleNamespace(is_prefill=True, scheduled_bs=1),
        kv_cache_data={
            "layer_0": SimpleNamespace(
                k_cache=k_cache, v_cache=v_cache, k_scale=None, v_scale=None
            )
        },
        attn_metadata=SimpleNamespace(
            slot_mapping=slots, max_seqlen_q=rows, is_mixed=False
        ),
    )
    return ctx, rotary, k_cache, v_cache


@pytest.mark.parametrize("rows,strided", [(6, False), (24, True)])
def test_prefill_routes_page64_projection_to_the_bound_prologue_store(
    mods, monkeypatch, rows, strided
):
    ks = mods["k1_store"]
    width = 4608 if strided else PROLOGUE_WIDTH
    qkv = torch.zeros((rows, width), dtype=torch.bfloat16)[:, :PROLOGUE_WIDTH]
    q = torch.zeros((rows, Q_HEADS, DIM), dtype=torch.bfloat16)
    k = torch.zeros((rows, KV_HEADS, DIM), dtype=torch.bfloat16)
    v = torch.zeros((rows, KV_HEADS, DIM), dtype=torch.bfloat16)
    slots = (torch.arange(rows, dtype=torch.int64) * 3 + 1) % (8 * PAGE)
    positions = torch.arange(rows, dtype=torch.int64)
    ctx, rotary, k_cache, v_cache = _cache_ctx(rows, slots)
    impl = _impl(mods, rotary)
    binds, launches = [], []

    real_bind = ks.bind_prologue_store

    def counting_bind(k_cache_arg, v_cache_arg, rope, k1, qkv_arg, cos_arg, sin_arg):
        binds.append((k_cache_arg, v_cache_arg, rope, k1))
        return real_bind(k_cache_arg, v_cache_arg, rope, k1, qkv_arg, cos_arg, sin_arg)

    def fake_flydsl(
        k_cache_arg,
        v_cache_arg,
        qkv_arg,
        pos_arg,
        cos_arg,
        sin_arg,
        scale,
        eps,
        slots_arg,
        q8,
    ):
        launches.append(
            (
                k_cache_arg,
                v_cache_arg,
                qkv_arg,
                pos_arg,
                cos_arg,
                sin_arg,
                scale,
                eps,
                slots_arg,
            )
        )
        q8.zero_()

    monkeypatch.setattr(ks, "bind_prologue_store", counting_bind)
    monkeypatch.setattr(ks, "_prologue_store_flydsl", fake_flydsl)

    def boom(*a, **kw):
        raise AssertionError("prefill must not take the 5-kernel chain")

    monkeypatch.setattr(
        torch.ops, "muse_k1", SimpleNamespace(attn_prologue=boom), raising=False
    )
    q_out, k_out, v_out, kc, vc, sk, sv = impl.rope_cache(q, k, v, qkv, positions, ctx)
    assert len(launches) == 1
    c_k, c_v, c_qkv, c_pos, c_cos, c_sin, c_scale, c_eps, c_slots = launches[0]
    assert c_qkv is qkv and c_pos is positions and c_slots is slots
    assert c_cos.shape == c_sin.shape == (64, 32)
    assert (c_scale, c_eps) == (0.125, 1e-6) and c_k is k_cache and c_v is v_cache
    assert q_out.dtype == torch.float8_e4m3fn and q_out.shape == (rows, Q_HEADS, DIM)
    assert k_out is k and v_out is v
    assert (
        kc is k_cache and vc is v_cache and sk is sv is impl._pa_decode_bf16_asm_scale
    )
    assert impl._cache_format == "SHUFFLE"
    # the static layout and FlyDSL decision were made once at cache bind
    assert binds == [(k_cache, v_cache, True, True)]
    assert impl.rope_cache(q, k, v, qkv, positions, ctx)[0].shape == (
        rows,
        Q_HEADS,
        DIM,
    )
    assert len(binds) == 1 and len(launches) == 2
    applies = mods["fixed_fp8"].fp8_projection_applies
    assert all(not applies(r, is_prefill=True) for r in (64, 512, 2048, 24576))
    assert applies(33, is_prefill=False) and applies(512, is_prefill=False)
    assert not applies(513, is_prefill=False)
