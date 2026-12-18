# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""GPU checks of the opus flat-row MLA decode (``ATOM_OPUS_MLA``) as ATOM runs it.

The kernel, through ``OpusMla.plan`` and ``opus_mla.decode``, against
``mla_decode_fwd`` and an fp32 reference at the shapes ATOM sends it: 96
gathered heads under round-robin DCP8 (one rank's KV share) and a rank's own 12
or 16 heads without CP, eager and as a CUDA graph replayed with later steps'
plans.

Then the wiring: a real ``AiterMLAMetadataBuilder`` (``prepare_decode``,
``build_for_cudagraph_capture``) publishes the plan, and a real
``MLAAttention._forward_decode`` runs it off the builder's metadata.

The opus flat-row kernel is gfx950-only.
"""

from __future__ import annotations

import logging
import math
from types import SimpleNamespace

import aiter
import numpy as np
import pytest
import torch
from aiter import dtypes
from aiter.ops.opus import mla_flat
from opus_mla_helpers import _layer

from atom.model_ops import attention_mla, opus_mla
from atom.utils.tbo import cut_decode_ubatches
from tests.gpu.test_h2d_attention_publication import (
    decode_batch,
    finish,
    make_runner,
    publish_query_prefix,
    start_decode,
)

pytestmark = pytest.mark.arch("gfx950")

DEV = torch.device("cuda", 0)
DIM, DV = mla_flat.KV_DIM, 512
W, RANK = 8, 3
SCALE = 192**-0.5
# aiter's own bounds for the kernel, which feeds P to the PV MFMA as fp8: O max
# error as a fraction of the reference's max, LSE max absolute error.
O_TOL, LSE_TOL = 5e-2, 1e-2
_META = (
    "work_meta_data",
    "work_indptr",
    "work_info_set",
    "reduce_indptr",
    "reduce_final_map",
    "reduce_partial_map",
)


def _indptr(lens) -> np.ndarray:
    out = np.zeros(len(lens) + 1, dtype=np.int32)
    out[1:] = np.cumsum(lens)
    return out


def _contexts(bs: int, seed: int) -> list[int]:
    """Global context lengths (new tokens included), lognormal around 16k."""
    rng = np.random.default_rng(seed)
    return [
        int(min(max(16000 * math.exp(0.6 * rng.standard_normal()), 200), 100000))
        for _ in range(bs)
    ]


def _local_tokens(ctxs: list[int], world: int = W, rank: int = RANK) -> int:
    return sum((c - rank + world - 1) // world for c in ctxs)


def _reference(q, kv, kv_indptr, kv_indices, ctxs, q_len, world, rank, scale):
    """fp32 attention of the first ``len(ctxs)`` requests under the round-robin
    causal mask: local key j sits at global position j * world + rank (j
    without CP) and query token t at ctx - q_len + t. Returns O, LSE and which
    rows see a key at all."""
    bs, heads = len(ctxs), q.shape[1]
    q = q[: bs * q_len].float().view(bs, q_len, heads, DIM)
    kv = kv.reshape(-1, DIM)
    o = torch.zeros((bs, q_len, heads, DV), device=q.device)
    lse = torch.full((bs, q_len, heads), -math.inf, device=q.device)
    sees = torch.zeros((bs, q_len), dtype=torch.bool, device=q.device)
    for b, ctx in enumerate(ctxs):
        start, end = int(kv_indptr[b]), int(kv_indptr[b + 1])
        keys = kv[kv_indices[start:end].long()].float()
        pos = torch.arange(end - start, device=q.device) * world + rank
        qpos = ctx - q_len + torch.arange(q_len, device=q.device)
        hidden = pos[None, :] > qpos[:, None]
        sees[b] = ~hidden.all(-1)
        s = torch.einsum("thd,kd->thk", q[b], keys) * scale
        s.masked_fill_(hidden[:, None, :], -math.inf)
        lse[b] = torch.logsumexp(s, -1)
        p = torch.softmax(s, -1).nan_to_num_(0.0)
        o[b] = torch.einsum("thk,kd->thd", p, keys[:, :DV])
    rows = bs * q_len
    return o.view(rows, heads, DV), lse.view(rows, heads), sees.view(rows)


class _Step:
    """One rank's decode inputs, in fixed buffers sized for ``max_tokens``:
    round-robin DCP (``world`` > 1, ``heads`` gathered) or DCP1 (``world`` 1,
    rank 0, the rank's own ``heads``)."""

    def __init__(self, bs, q_len, max_tokens, heads=96, world=W, rank=RANK):
        self.bs, self.q_len = bs, q_len
        self.heads, self.world, self.rank = heads, world, rank
        i32 = {"dtype": torch.int32, "device": DEV}
        self.q = torch.empty((bs * q_len, heads, DIM), dtype=dtypes.fp8, device=DEV)
        self.kv = torch.empty((max_tokens, 1, 1, DIM), dtype=dtypes.fp8, device=DEV)
        self.qo_indptr = torch.arange(0, (bs + 1) * q_len, q_len, **i32)
        self.kv_indptr = torch.zeros(bs + 1, **i32)
        self.g_kv_indptr = torch.zeros(bs + 1, **i32)
        self.kv_indices = torch.zeros(max_tokens, **i32)
        self.last = torch.ones(bs, **i32)
        self.one = torch.ones(1, dtype=torch.float32, device=DEV)
        self.o = torch.empty((bs * q_len, heads, DV), dtype=torch.bfloat16, device=DEV)
        self.opus = opus_mla.OpusMla(
            num_heads=heads,
            cp_world_size=world,
            max_bs=max(bs, 4),
            max_q_len=q_len,
            device=DEV,
        )

    def fill(self, ctxs: list[int], seed: int) -> None:
        """Rewrite the buffers in place for a step with these contexts."""
        self.ctxs = ctxs
        self.lens = [(c - self.rank + self.world - 1) // self.world for c in ctxs]
        self.kv_indptr_np = _indptr(self.lens)
        total = int(self.kv_indptr_np[-1])
        assert total <= self.kv.shape[0]
        g = torch.Generator(device=DEV).manual_seed(seed)
        self.q.copy_(torch.randn(self.q.shape, generator=g, device=DEV))
        self.kv.copy_(torch.randn(self.kv.shape, generator=g, device=DEV))
        self.kv_indptr.copy_(torch.from_numpy(self.kv_indptr_np))
        self.g_kv_indptr.copy_(torch.from_numpy(_indptr(ctxs)))
        perm = torch.randperm(self.kv.shape[0], generator=g, device=DEV)[:total]
        self.kv_indices[:total].copy_(perm.to(torch.int32))

    def plan(self) -> opus_mla.OpusMlaPlan:
        """What ``finish_decode`` publishes for this step."""
        assert self.opus.takes(self.bs, self.q_len)
        lens = np.full(self.bs, self.q_len, dtype=np.int32)
        plan = self.opus.plan(self.kv_indptr_np, lens, self.q_len)
        assert plan.serves(self.q, self.kv, self.q_len, True)
        return plan

    def decode(self, plan) -> torch.Tensor:
        """``_forward_decode``'s call."""
        return opus_mla.decode(
            plan,
            self.q,
            self.kv,
            self.o,
            self.qo_indptr,
            self.kv_indptr,
            self.kv_indices,
            sm_scale=SCALE,
            q_scale=self.one,
            kv_scale=self.one,
            # ATOM passes no global indptr without CP
            g_kv_indptr=self.g_kv_indptr if self.world > 1 else None,
            cp_world_size=self.world,
            cp_rank=self.rank,
        )

    def default_decode(self):
        """``mla_decode_fwd`` on the same step, as the default path runs it."""
        info = aiter.get_mla_metadata_info_v1(
            self.bs,
            self.q_len,
            self.heads,
            dtypes.fp8,
            dtypes.fp8,
            is_sparse=False,
            fast_mode=True,
        )
        meta = {
            n: torch.zeros(s, dtype=t, device=DEV) for n, (s, t) in zip(_META, info)
        }
        aiter.get_mla_metadata_v1(
            self.qo_indptr,
            self.kv_indptr,
            self.last,
            self.heads,
            1,
            True,
            meta["work_meta_data"],
            meta["work_info_set"],
            meta["work_indptr"],
            meta["reduce_indptr"],
            meta["reduce_final_map"],
            meta["reduce_partial_map"],
            page_size=1,
            kv_granularity=16,
            max_seqlen_qo=self.q_len,
            uni_seqlen_qo=self.q_len,
            fast_mode=True,
            max_split_per_batch=-1,
            dtype_q=dtypes.fp8,
            dtype_kv=dtypes.fp8,
            is_cp_round_robin=self.world > 1,
        )
        o = torch.empty_like(self.o)
        _, lse = aiter.mla.mla_decode_fwd(
            self.q,
            self.kv,
            o,
            self.qo_indptr,
            self.kv_indptr,
            self.kv_indices,
            self.last,
            self.q_len,
            page_size=1,
            num_kv_splits=16,
            sm_scale=SCALE,
            q_scale=self.one,
            kv_scale=self.one,
            return_lse=True,
            g_kv_indptr=self.g_kv_indptr if self.world > 1 else None,
            cp_world_size=self.world,
            cp_rank=self.rank,
            causal=True,
            **meta,
        )
        return o, lse

    def reference(self):
        return _reference(
            self.q,
            self.kv,
            self.kv_indptr_np,
            self.kv_indices,
            self.ctxs,
            self.q_len,
            self.world,
            self.rank,
            SCALE,
        )


def _err(x, ref) -> float:
    return float((x.float() - ref).abs().max() / ref.abs().max())


def _rms_err(x, ref) -> float:
    return float((x.float() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())


# ---- the kernel under round-robin DCP8: 96 gathered heads


@pytest.mark.parametrize("q_len", [2, 4, 6])
@pytest.mark.parametrize("bs", [1, 4, 11, 32, 128])
def test_matches_default_decode_and_reference(bs, q_len):
    ctxs = _contexts(bs, seed=bs * 10 + q_len)
    step = _Step(bs, q_len, max_tokens=_local_tokens(ctxs))
    step.fill(ctxs, seed=bs + q_len)
    ref_o, ref_lse, _ = step.reference()
    o_def, lse_def = step.default_decode()

    lse = step.decode(step.plan())
    torch.cuda.synchronize()

    assert not step.o.isnan().any()
    assert _err(o_def, ref_o) < O_TOL
    assert _err(step.o, ref_o) < O_TOL
    torch.testing.assert_close(lse, ref_lse, atol=LSE_TOL, rtol=0)
    torch.testing.assert_close(lse, lse_def, atol=LSE_TOL, rtol=0)


def _replay_later_plans(step, contexts, check):
    """ATOM's use: record once on the capture plan, then every step rewrites
    the inputs in place and publishes its plan before the replay."""
    lse_out = torch.empty(step.o.shape[:2], dtype=torch.float32, device=DEV)
    step.fill(contexts[0], seed=1)
    plan = step.opus.capture_plan(step.q_len)

    def fwd():
        lse_out.copy_(step.decode(plan))

    fwd()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fwd()

    for seed, ctxs in enumerate(contexts[1:], 2):
        step.fill(ctxs, seed=seed)
        step.plan()
        graph.replay()
        torch.cuda.synchronize()
        ref_o, ref_lse, _ = step.reference()
        check(step.o, ref_o)
        torch.testing.assert_close(lse_out, ref_lse, atol=LSE_TOL, rtol=0)


def test_graph_replays_with_a_later_plan():
    bs, q_len = 32, 6
    contexts = [_contexts(bs, seed=seed) for seed in (1, 2, 3)]
    step = _Step(bs, q_len, max_tokens=max(map(_local_tokens, contexts)))

    def check(o, ref_o):
        assert _err(o, ref_o) < O_TOL

    _replay_later_plans(step, contexts, check)


# ---- DCP1: one rank's own heads over its whole KV, no CP

# The largest single-element error is the tail of the fp8 P the kernel feeds
# to PV: over 36 seeded cases each it reaches 0.0496 at DCP8 (96 heads) and
# 0.041 at DCP1, against O_TOL 0.05. DCP1 checks the RMS error tightly
# (0.009 to 0.014 at DCP1, 0.017 to 0.022 at DCP8) and the max element loosely.
DCP1_RMS_TOL, DCP1_MAX_TOL = 2e-2, 1e-1
DCP1_SHAPES = [(16, 2), (16, 4), (16, 6), (16, 8), (12, 6), (48, 2), (48, 6), (96, 6)]


def _check_dcp1(o, ref_o):
    assert _rms_err(o, ref_o) < DCP1_RMS_TOL
    assert _err(o, ref_o) < DCP1_MAX_TOL


@pytest.mark.parametrize(
    "heads,q_len", DCP1_SHAPES, ids=[f"h{h}-q{q}" for h, q in DCP1_SHAPES]
)
@pytest.mark.parametrize("bs", ["smallest", 11, 32])
def test_dcp1_matches_default_decode_and_reference(bs, heads, q_len):
    if bs == "smallest":
        bs = mla_flat.min_batch(heads, q_len)
    ctxs = _contexts(bs, seed=bs * 10 + q_len + heads)
    step = _Step(bs, q_len, _local_tokens(ctxs, 1, 0), heads=heads, world=1, rank=0)
    step.fill(ctxs, seed=bs + q_len + heads)
    ref_o, ref_lse, _ = step.reference()

    # the default path's LSE, where aiter's asm decode has a kernel for the
    # shape (not 16 heads at query length 2). Its O is not compared: at some
    # no-CP shapes (16 heads, query length 4) it is itself off the reference.
    try:
        _, lse_def = step.default_decode()
    except RuntimeError as exc:
        if "cannot get heuristic kernel" not in str(exc):
            raise
        lse_def = None

    lse = step.decode(step.plan())
    torch.cuda.synchronize()

    assert not step.o.isnan().any()
    _check_dcp1(step.o, ref_o)
    torch.testing.assert_close(lse, ref_lse, atol=LSE_TOL, rtol=0)
    if lse_def is not None:
        torch.testing.assert_close(lse, lse_def, atol=LSE_TOL, rtol=0)


def test_dcp1_graph_replays_with_a_later_plan():
    bs, q_len, heads = 16, 6, 16
    contexts = [_contexts(bs, seed=seed) for seed in (1, 2, 3)]
    tokens = max(_local_tokens(c, 1, 0) for c in contexts)
    step = _Step(bs, q_len, tokens, heads=heads, world=1, rank=0)
    _replay_later_plans(step, contexts, _check_dcp1)


# ---- what a step can hand the planner


@pytest.mark.parametrize(
    "heads, world, q_len", [(96, 8, 6), (96, 8, 2), (16, 1, 6), (12, 1, 8)]
)
def test_the_decoder_holds_any_step_of_its_buckets(heads, world, q_len):
    """``OpusMla`` sizes the decoder's work items from ``max_bs`` alone; a
    plan past them raises."""
    opus = opus_mla.OpusMla(
        num_heads=heads, cp_world_size=world, max_bs=256, max_q_len=q_len, device=DEV
    )
    rng = np.random.default_rng(heads + world + q_len)
    draws = {
        "short": lambda bs: rng.integers(q_len + world, 200, bs),
        "long": lambda bs: rng.integers(100_000, 131_072, bs),
        "mixed": lambda bs: np.exp(rng.uniform(math.log(64), math.log(131_072), bs)),
    }
    for bs in (1, 4, 7, 64, 255, 256):
        if not opus.takes(bs, q_len):
            continue
        for draw in draws.values():
            # the last rank's share of each context
            local = draw(bs).astype(np.int64) // world
            lens = np.full(bs, q_len, dtype=np.int32)
            opus.plan(_indptr(local), lens, q_len)
            # a padded batch: fewer scheduled requests, down to none
            opus.plan(_indptr(local[: bs // 2]), lens[: bs // 2], q_len)


def test_dcp1_contexts_as_short_as_the_query():
    """A request's first decode: its context is the query tokens alone."""
    bs, q_len = 8, 4
    step = _Step(bs, q_len, 64, heads=16, world=1, rank=0)
    step.fill([q_len + i for i in range(bs)], seed=0)
    ref_o, ref_lse, sees = step.reference()

    lse = step.decode(step.plan())
    torch.cuda.synchronize()

    assert bool(sees.all()) and not step.o.isnan().any()
    assert _rms_err(step.o, ref_o) < 5e-2
    torch.testing.assert_close(lse, ref_lse, atol=LSE_TOL, rtol=0)


SHORT_BS, SHORT_Q, SHORT_HEADS = 8, 4, 96


def _short_inputs(world):
    """A few tokens into each request: from ``world`` tokens (and at least the
    query's), so every rank holds a key of every request. The same on every
    rank."""
    ctxs = [max(world, SHORT_Q) + i for i in range(SHORT_BS)]
    g_indptr = _indptr(ctxs)
    g = torch.Generator().manual_seed(0)
    q = torch.randn((SHORT_BS * SHORT_Q, SHORT_HEADS, DIM), generator=g)
    kv = torch.randn((int(g_indptr[-1]), DIM), generator=g)
    return ctxs, g_indptr, q.to(DEV).to(dtypes.fp8), kv.to(DEV).to(dtypes.fp8)


def _short_rank_step(world, rank, ctxs, g_indptr, q, kv):
    """Rank ``rank``'s decode of the group's step: its share of the keys, at
    the slots its CSR names. Returns the step and which rows see a key."""
    step = _Step(SHORT_BS, SHORT_Q, 64, heads=SHORT_HEADS, world=world, rank=rank)
    step.fill(ctxs, seed=rank)
    step.q.copy_(q)
    local = step.kv.view(-1, DIM).view(torch.uint8)
    for b, n in enumerate(step.lens):
        start = int(step.kv_indptr_np[b])
        slots = step.kv_indices[start : start + n].long()
        local[slots] = kv[g_indptr[b] + rank : g_indptr[b + 1] : world].view(
            torch.uint8
        )
    _, _, sees = step.reference()
    return step, sees


def test_short_contexts_merge_across_the_dcp_group():
    """Each rank's partials, merged by ATOM's combine, are the whole-context
    attention -- also a few tokens into a request, where a rank holds keys none
    of which a query row may see yet. ``mla_decode_fwd`` reports such a row as
    O = 0 at LSE -inf; this kernel leaves O NaN at an LSE of -3e38, which the
    merge has to weigh at zero all the same. The mailbox merge is
    test_short_contexts_merge_through_the_mailbox_in_a_graph."""
    import triton

    from atom.model_ops.dcp_ops import _dcp_a2a_combine_kernel

    rows, heads, q_len = SHORT_BS * SHORT_Q, SHORT_HEADS, SHORT_Q
    ctxs, g_indptr, q, kv = _short_inputs(W)
    outs = torch.empty((W, rows, heads, DV), dtype=torch.bfloat16, device=DEV)
    lses = torch.empty((W, rows, heads), dtype=torch.float32, device=DEV)
    unseen = 0
    for rank in range(W):
        step, sees = _short_rank_step(W, rank, ctxs, g_indptr, q, kv)
        lses[rank] = step.decode(step.plan())
        outs[rank] = step.o
        assert not outs[rank][sees].isnan().any()
        assert bool((lses[rank][~sees] < -1e38).all())
        unseen += int((~sees).sum())
    assert unseen

    merged = torch.empty((rows, heads, DV), dtype=torch.bfloat16, device=DEV)
    merged_lse = torch.empty((rows, heads), dtype=torch.float32, device=DEV)
    _dcp_a2a_combine_kernel[(rows, heads)](
        outs,
        lses,
        merged,
        merged_lse,
        *outs.stride()[:3],
        *lses.stride(),
        *merged.stride()[:2],
        *merged_lse.stride(),
        W,
        HEAD_DIM=DV,
        LSE_PACK=1,
        N_ROUNDED=triton.next_power_of_2(W),
        WRITE_LSE=True,
    )
    torch.cuda.synchronize()

    indices = torch.arange(kv.shape[0], device=DEV)
    ref_o, ref_lse, sees = _reference(
        q, kv, g_indptr, indices, ctxs, q_len, 1, 0, SCALE
    )
    assert bool(sees.all()) and not merged.isnan().any()
    assert _rms_err(merged, ref_o) < 5e-2
    torch.testing.assert_close(merged_lse, ref_lse, atol=LSE_TOL, rtol=0)


def _mailbox_worker(rank, world, init, results):
    import torch.distributed as dist

    from atom.model_ops import dcp_ops

    global DEV
    DEV = torch.device("cuda", rank)
    torch.cuda.set_device(DEV)
    dist.init_process_group("nccl", init_method=init, rank=rank, world_size=world)
    group = SimpleNamespace(
        world_size=world,
        rank_in_group=rank,
        cpu_group=dist.new_group(backend="gloo"),
        device_group=dist.group.WORLD,
    )
    rows, own = SHORT_BS * SHORT_Q, SHORT_HEADS // world
    assert dcp_ops.prepare_dcp_mailbox(group, own, DV, max_tokens=rows)
    ctxs, g_indptr, q, kv = _short_inputs(world)
    step, sees = _short_rank_step(world, rank, ctxs, g_indptr, q, kv)
    plan = step.plan()
    step.decode(plan)
    # as decode is captured: the kernel and the merge in one graph
    graph, side = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side), torch.cuda.graph(graph, stream=side):
        lse = step.decode(plan)
        merged = dcp_ops.dcp_lse_merge(step.o, lse, group, "mailbox")
    torch.cuda.current_stream().wait_stream(side)
    assert sum(dcp_ops._MAILBOX_LAUNCHES.values()) == 1
    step.o.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()

    assert bool((lse[~sees] < -1e38).all())
    ref_o, _, ref_sees = _reference(
        q,
        kv,
        g_indptr,
        torch.arange(kv.shape[0], device=DEV),
        ctxs,
        SHORT_Q,
        1,
        0,
        SCALE,
    )
    assert bool(ref_sees.all())
    assert merged.shape == (rows, own, DV) and not merged.isnan().any()
    assert _rms_err(merged, ref_o[:, rank * own : (rank + 1) * own]) < 5e-2
    dist.barrier()
    results[rank] = int((~sees).sum())
    dist.destroy_process_group()


@pytest.mark.multi_gpu(2)
def test_short_contexts_merge_through_the_mailbox_in_a_graph():
    """Under DCP on gfx950 a graph-captured decode merges through aiter's
    mailbox combine (``comm_backend`` auto): the rows a rank's opus partial
    leaves NaN at LSE -3e38 weigh nothing there either. Over every visible GPU,
    up to DCP8."""
    import os
    import tempfile

    import torch.multiprocessing as mp

    world = min(torch.cuda.device_count(), W)
    with tempfile.TemporaryDirectory() as tmp:
        results = mp.Manager().dict()
        mp.spawn(
            _mailbox_worker,
            args=(world, f"file://{os.path.join(tmp, 'init')}", results),
            nprocs=world,
            join=True,
        )
    assert sorted(results) == list(range(world))
    assert sum(results.values())


# ---- the wiring: a real builder publishes the plan, a real layer runs it


def _builder(
    monkeypatch, *, q, dcp, tbo=False, kv_dtype="fp8", on=True, kv_layer_bytes=1 << 30
):
    """The H2D suite's runner and ``AiterMLAMetadataBuilder`` (4 requests, 16
    heads), as an fp8 model with 576-wide KV rows whose pool can give a layer
    at most ``kv_layer_bytes``."""
    from atom.model_ops.attentions import aiter_mla

    if on is None:
        monkeypatch.delenv("ATOM_OPUS_MLA", raising=False)
    else:
        monkeypatch.setenv("ATOM_OPUS_MLA", "1" if on else "0")

    class Builder(aiter_mla.AiterMLAMetadataBuilder):
        def __init__(self, model_runner):
            model_runner.kv_cache_dtype = kv_dtype
            model_runner.config.kv_cache_dtype = kv_dtype
            hf_config = model_runner.config.hf_config
            hf_config.kv_lora_rank, hf_config.qk_rope_head_dim = DV, DIM - DV
            super().__init__(model_runner=model_runner)

        def _kv_layer_bytes_bound(self):
            return kv_layer_bytes

    return make_runner(monkeypatch, "mla", q=q, dcp=dcp, tbo=tbo, base=Builder)


def _record_plans(opus) -> list:
    """Every ``plan`` / ``clear`` the builder asks of the decoder, in order."""
    seen = []
    plan, clear = opus.decoder.plan, opus.decoder.clear

    def record_plan(kv_indptr, q_len, num_heads, cp_world_size=1):
        lens = q_len if isinstance(q_len, int) else np.asarray(q_len).tolist()
        seen.append(
            ("plan", np.asarray(kv_indptr).tolist(), lens, num_heads, cp_world_size)
        )
        return plan(kv_indptr, q_len, num_heads, cp_world_size)

    def record_clear():
        seen.append(("clear",))
        return clear()

    opus.decoder.plan, opus.decoder.clear = record_plan, record_clear
    return seen


@pytest.fixture
def layer_of(monkeypatch):
    """A target layer's decode portion for a builder, on the GPU. The builder
    under test plans no ``mla_decode_fwd`` work, so that path fails loudly."""

    def no_plan(*args, **kwargs):
        raise AssertionError("the layer did not run the step's opus plan")

    monkeypatch.setattr(attention_mla, "mla_decode_fwd", no_plan)
    monkeypatch.setattr(
        attention_mla, "get_dp_group", lambda: SimpleNamespace(world_size=1)
    )
    monkeypatch.setattr(
        attention_mla, "should_use_persistent_mode", lambda **kwargs: True
    )

    def make(builder):
        layer = _layer(
            attention_mla.MLAAttention,
            builder.dcp_world_size,
            builder.persistent_num_heads,
            DEV,
        )
        layer.dcp_rank = builder.dcp_rank
        return layer

    return make


class _Inputs:
    """A layer's query and this rank's KV cache, at fixed addresses."""

    def __init__(self, heads, q):
        self.q = torch.empty((4 * q, heads, DIM), dtype=dtypes.fp8, device=DEV)
        self.kv = torch.empty((64 * 16, DIM), dtype=dtypes.fp8, device=DEV)

    def fill(self, seed):
        g = torch.Generator(device=DEV).manual_seed(seed)
        self.q.copy_(torch.randn(self.q.shape, generator=g, device=DEV))
        self.kv.copy_(torch.randn(self.kv.shape, generator=g, device=DEV))


def _local_lens(builder, batch) -> list[int]:
    world = builder.dcp_world_size
    lens = (batch.context_lens + world - 1 - builder.dcp_rank) // world
    return lens.tolist()


def _check_step(builder, layer, inputs, md, batch, q, o, lse):
    count = batch.total_seqs_num_decode
    ref_o, ref_lse, sees = _reference(
        inputs.q,
        inputs.kv,
        md.kv_indptr.cpu().numpy(),
        md.kv_indices,
        batch.context_lens.tolist(),
        q,
        builder.dcp_world_size,
        builder.dcp_rank,
        layer.scale,
    )
    assert bool(sees.all())
    rows = count * q
    # a handful of keys a request: the fp8 P's error does not average out
    assert _rms_err(o[:rows], ref_o) < 5e-2
    torch.testing.assert_close(lse[:rows], ref_lse, atol=LSE_TOL, rtol=0)


WIRING = [(8, 2), (8, 6), (1, 2), (1, 6)]


@pytest.mark.parametrize("dcp, q", WIRING)
def test_builder_plans_each_decode_step_and_the_layer_runs_it(
    monkeypatch, layer_of, dcp, q
):
    runner, builder = _builder(monkeypatch, q=q, dcp=dcp)
    opus = builder.opus_decode
    assert opus is not None and opus.takes(4, q)
    assert (opus.num_heads, opus.cp_world_size) == (builder.persistent_num_heads, dcp)
    assert opus.decoder.max_batch == runner.max_bs
    seen = _record_plans(opus)
    layer, inputs = layer_of(builder), _Inputs(opus.num_heads, q)

    # 4 running requests a step; fewer scheduled is a padded batch
    for step, count in enumerate((3, 1, 4, 2)):
        batch = decode_batch(count, q, step)
        start_decode(runner, builder, batch, q)
        md, _ = builder.prepare_decode(batch, 4, 4 * q, q)
        assert seen.pop() == (
            "plan",
            _indptr(_local_lens(builder, batch)).tolist(),
            [q] * count,
            opus.num_heads,
            dcp,
        )
        assert not seen
        assert md.opus_plan.decoder is opus.decoder
        inputs.fill(step)
        o, lse = layer._forward_decode(inputs.q, inputs.kv, md, return_lse=True)
        finish(runner)
        torch.cuda.synchronize()
        _check_step(builder, layer, inputs, md, batch, q, o, lse)


@pytest.mark.parametrize("dcp, q", [(8, 6), (1, 6)])
def test_a_graph_recorded_at_capture_replays_each_steps_plan(
    monkeypatch, layer_of, dcp, q
):
    runner, builder = _builder(monkeypatch, q=q, dcp=dcp)
    opus = builder.opus_decode
    seen = _record_plans(opus)
    layer, inputs = layer_of(builder), _Inputs(opus.num_heads, q)
    inputs.fill(0)
    o = torch.empty((4 * q, opus.num_heads, DV), dtype=torch.bfloat16, device=DEV)
    lse = torch.empty((4 * q, opus.num_heads), dtype=torch.float32, device=DEV)

    runner._advance_forward_vars()
    runner._gate_staging_reuse()
    builder.publish_query_metadata(np.full(4, q, dtype=np.int32), 4, 4 * q)
    captured, _ = builder.build_for_cudagraph_capture(4)
    assert seen == [("clear",)]
    assert captured.opus_plan.decoder is opus.decoder

    def fwd():
        out = layer._forward_decode(inputs.q, inputs.kv, captured, return_lse=True)
        o.copy_(out[0])
        lse.copy_(out[1])

    fwd()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fwd()
    finish(runner)

    for step, count in enumerate((4, 2, 3), 1):
        batch = decode_batch(count, q, step)
        start_decode(runner, builder, batch, q)
        md, _ = builder.prepare_decode(batch, 4, 4 * q, q)
        # the step's metadata is the buffers the graph recorded
        for name in ("cu_seqlens_q", "kv_indptr", "kv_indices"):
            assert getattr(md, name).data_ptr() == getattr(captured, name).data_ptr()
        inputs.fill(step)
        graph.replay()
        finish(runner)
        torch.cuda.synchronize()
        _check_step(builder, layer, inputs, md, batch, q, o, lse)


@pytest.mark.parametrize("dcp, q", [(8, 6), (1, 6)])
def test_drafter_step_0_runs_the_targets_plan_over_its_own_kv(
    monkeypatch, layer_of, dcp, q
):
    """An MTP drafter's step 0 decodes on the target's metadata as it is, over
    its own layer of the pool (`OpusMlaPlan.serves`)."""
    runner, builder = _builder(monkeypatch, q=q, dcp=dcp)
    opus = builder.opus_decode
    target, drafter = layer_of(builder), layer_of(builder)
    inputs = [_Inputs(opus.num_heads, q) for _ in range(2)]
    batch = decode_batch(3, q)
    start_decode(runner, builder, batch, q)
    md, _ = builder.prepare_decode(batch, 4, 4 * q, q)
    outs = []
    for seed, (layer, layer_in) in enumerate(zip((target, drafter), inputs)):
        layer_in.fill(seed)
        o, lse = layer._forward_decode(layer_in.q, layer_in.kv, md, return_lse=True)
        outs.append((o.clone(), lse.clone()))
    finish(runner)
    torch.cuda.synchronize()
    for layer_in, (o, lse) in zip(inputs, outs):
        _check_step(builder, target, layer_in, md, batch, q, o, lse)


@pytest.mark.parametrize("dcp", [8, 1])
def test_a_split_decode_keeps_mla_decode_fwd(monkeypatch, dcp):
    """TBO runs each micro-batch on metadata of its own."""
    q = 2
    runner, builder = _builder(monkeypatch, q=q, dcp=dcp, tbo=True)
    assert builder.opus_decode is not None
    seen = _record_plans(builder.opus_decode)

    runner._advance_forward_vars()
    runner._gate_staging_reuse()
    lens = np.full(4, q, dtype=np.int32)
    slices = cut_decode_ubatches(4, 4 * q, lens)
    builder.publish_query_metadata(lens, 4, 4 * q, slices)
    md, _ = builder.build_for_cudagraph_capture(4, decode_ubatch_slices=slices)
    assert md.opus_plan is None and md.ubatches
    assert all(ub.opus_plan is None for ub in md.ubatches)
    finish(runner)

    batch = decode_batch(4, q)
    start_decode(runner, builder, batch, q)
    slices = cut_decode_ubatches(4, 4 * q, np.full(4, q))
    md, _ = builder.prepare_decode(batch, 4, 4 * q, q, slices)
    assert md.opus_plan is None and md.ubatches
    assert all(ub.opus_plan is None for ub in md.ubatches)
    finish(runner)
    assert seen == []


def test_a_bucket_below_aiters_batch_keeps_mla_decode_fwd(monkeypatch):
    """16 heads without CP run the kernel from batch 4."""
    q = 2
    runner, builder = _builder(monkeypatch, q=q, dcp=1)
    seen = _record_plans(builder.opus_decode)
    batch = decode_batch(2, q)
    runner._advance_forward_vars()
    runner._gate_staging_reuse()
    publish_query_prefix(builder, batch, 2, 2 * q)
    md, _ = builder.prepare_decode(batch, 2, 2 * q, q)
    finish(runner)
    assert md.opus_plan is None and seen == []


@pytest.mark.parametrize(
    "kwargs, why",
    [
        ({"q": 2, "dcp": 8, "on": False}, None),
        ({"q": 2, "dcp": 8, "kv_dtype": "bf16"}, "KV dtype torch.bfloat16"),
        ({"q": 1, "dcp": 8}, "no speculative decoding"),
        ({"q": 2, "dcp": 8, "kv_layer_bytes": 5 << 30}, "5.00 GiB"),
        # off by default, and silent
        ({"q": 2, "dcp": 8, "on": None}, None),
    ],
    ids=["switch off", "bf16 KV", "no MTP", "KV pool past 4 GiB", "default"],
)
def test_builder_without_a_decoder_says_why(monkeypatch, caplog, kwargs, why):
    with caplog.at_level(logging.INFO, logger="atom"):
        runner, builder = _builder(monkeypatch, **kwargs)
    assert builder.opus_decode is None
    said = [r.getMessage() for r in caplog.records if "ATOM_OPUS_MLA" in r.getMessage()]
    assert (said == []) if why is None else (len(said) == 1 and why in said[0])

    q = kwargs["q"]
    batch = decode_batch(3, q)
    start_decode(runner, builder, batch, q)
    md, _ = builder.prepare_decode(batch, 4, 4 * q, q)
    finish(runner)
    assert md.opus_plan is None


def test_a_kv_cache_past_4_gib_keeps_mla_decode_fwd(monkeypatch, caplog):
    """The kernel addresses a layer's KV cache through one 32-bit descriptor;
    the pool is sized after the builder, so the first decode bucket checks."""
    q = 2
    runner, builder = _builder(monkeypatch, q=q, dcp=8)
    assert builder.opus_decode is not None
    rows = (1 << 32) // DIM + 1
    layer_kv = SimpleNamespace(
        dtype=dtypes.fp8,
        shape=(rows, 1, DIM),
        numel=lambda: rows * DIM,
        element_size=lambda: 1,
    )
    builder.kv_pool = SimpleNamespace(cache=object(), layer=lambda name, row: layer_kv)

    batch = decode_batch(3, q)
    start_decode(runner, builder, batch, q)
    with caplog.at_level(logging.INFO, logger="atom"):
        md, _ = builder.prepare_decode(batch, 4, 4 * q, q)
    finish(runner)
    assert md.opus_plan is None and builder.opus_decode is None
    assert "GiB" in caplog.text
