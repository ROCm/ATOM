# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Muse Spark's FP8 KV (PS11 layout) on AITER's head-major paged attention
(`muse_spark_ps11`).

GPU-only, gfx1250. Against AITER's own writer, Muse's math in torch and an
FP64 attention:

* the pool's view of a PS11 entry is a cache AITER's writer fills byte for byte
  like its own allocation, handed out once (an empty V view);
* the prefill gather returns exactly the bytes the writer stored;
* the GPU-built decode plans (block-table mode) survive in-place updates over
  every length;
* the fused writer (norms, q scale, RoPE / NoPE, FP8 Q, K / V into the pages)
  matches Muse math in torch and AITER cache bytes up to rare FP8 rounding;
* one layer through the impl -- the fused writer on a [q | k | v | gate]
  projection, then decode or prefill, bound to the full pool or to the window
  pool -- returns ``head_rms(o) * sigmoid(gate)`` of the FP64 attention over the
  bytes in the cache: decode (``pa_decode_bf16(kv_layout="head_major")``:
  persistent kernels, or the window kernels for a window verify, block tables as
  they are, the gate in the kernel's epilogue) within the FP8-P bound AITER's test
  applies, padded requests' rows zero; prefill (AITER's paged
  ``fmha_fwd_mxfp8_asm`` on the pages in place, or gather + FlyDSL a8w8) at
  the FP8-P error level of each, the paged kernel never reading a sliding
  layer's out-of-window pages;
* the impl's write + decode captured in a CUDA graph replays other steps.
"""

from types import SimpleNamespace

import aiter
import numpy as np
import pytest
import torch

from atom.model_ops.attentions import mha_kv_pool
from atom.models import muse_spark_ps11 as ps11

pytestmark = pytest.mark.arch("gfx1250")

HKV, GQA, D = 4, 8, 64
HQ = HKV * GQA
SCALE = 0.125
Q_SCALE = 5.473
EPS = 1e-5
FP8 = ps11.FP8
DEV = "cuda"
BF16 = torch.bfloat16
MAX_POS = 40000


def _unit_rms(n, h, scale=1.0):
    x = torch.randn(n, h, D, device=DEV)
    return x / x.pow(2).mean(-1, keepdim=True).sqrt() * scale


def _fp8(x):
    return x.clamp(-448, 448).to(FP8)


class _Rope(torch.nn.Module):
    """get_rope's tables as Muse's sliding layers have them: BF16 half-width."""

    def __init__(self, base=10000.0):
        super().__init__()
        inv = 1.0 / base ** (torch.arange(0, D, 2, dtype=torch.float32) / D)
        f = torch.arange(MAX_POS, dtype=torch.float32)[:, None] * inv[None]
        self.register_buffer("cos_cache", f.cos().to(BF16).to(DEV))
        self.register_buffer("sin_cache", f.sin().to(BF16).to(DEV))


def _qkvg(n, hkv=HKV):
    """A projection's rows ``[q | k | v | gate]``, raw (before the norms)."""
    hq = hkv * GQA
    x = torch.randn(n, 2 * hq + 2 * hkv, D, device=DEV)
    x[:, :hq] *= 3
    x[:, hq + hkv : hq + 2 * hkv] *= 4  # V
    return x.reshape(n, -1).to(BF16)


def _ref_qkv(qkvg, positions, rope, hkv=HKV):
    """Muse's q / k / v as AITER's BF16 fused writer computes them: BF16."""
    hq = hkv * GQA
    n = qkvg.shape[0]
    x = qkvg[:, : (hq + 2 * hkv) * D].float().view(n, hq + 2 * hkv, D)
    qk = x[:, : hq + hkv]
    y = (qk * torch.rsqrt(qk.pow(2).mean(-1, keepdim=True) + EPS)).to(BF16)
    y = torch.cat([(y[:, :hq].float() * Q_SCALE).to(BF16), y[:, hq:]], 1)
    if rope is not None:
        c = rope.cos_cache.float()[positions].repeat(1, 2)[:, None]
        s = rope.sin_cache.float()[positions].repeat(1, 2)[:, None]
        rot = torch.cat([-y[..., D // 2 :], y[..., : D // 2]], -1)
        y = (y.float() * c + rot.float() * s).to(BF16)
    return y[:, :hq], y[:, hq:], x[:, hq + hkv :].to(BF16)


def _assert_fp8_close(a, b, max_frac=1e-3):
    """Equal bytes but for a rare last-bit rounding (the fp32 sum order of the
    norm and the RoPE's FMA contraction differ from torch's)."""
    differ = a.view(torch.uint8) != b.view(torch.uint8)
    assert differ.float().mean().item() <= max_frac
    af, bf = a.float(), b.float()
    ulp = 0.125 * torch.maximum(af.abs(), bf.abs()) + 2.0**-9
    assert bool(((af - bf).abs() <= ulp).all())


class _Cache:
    """Requests' K / V, written through a shuffled page table; page 0 unused.

    ``window`` also gives every request a second, disjoint set of pages (a
    window pool's), with the K / V written there instead: `table` then names
    pages that hold zeros and `window_table` the ones that hold the data.
    """

    def __init__(self, lens, *, window=False, extra_pages=7, cols=None):
        self.lens = lens
        n_pages = [(L + 255) // 256 for L in lens]
        total = 2 * sum(n_pages) + extra_pages
        perm = torch.randperm(total - 1) + 1
        self.kv = aiter.pa_decode_bf16_kv_cache(total, HKV, DEV, fill=0)
        cols = cols or max(n_pages)
        self.table = torch.zeros(len(lens), cols, dtype=torch.int32)
        self.window_table = torch.zeros(len(lens), cols, dtype=torch.int32)
        self.k, self.v = [], []
        at = 0
        for b, L in enumerate(lens):
            self.table[b, : n_pages[b]] = perm[at : at + n_pages[b]]
            at += n_pages[b]
            self.window_table[b, : n_pages[b]] = perm[at : at + n_pages[b]]
            at += n_pages[b]
            self.k.append(_unit_rms(L, HKV))
            self.v.append(torch.randn(L, HKV, D, device=DEV) * 4)
        self.table = self.table.to(DEV)
        self.window_table = self.window_table.to(DEV)
        self.window = window

    @property
    def read_table(self):
        return self.window_table if self.window else self.table

    def slots(self, b, lo, hi):
        """The slots of positions [lo, hi) of request b, in the pages written to."""
        positions = torch.arange(lo, hi, device=DEV)
        return self.read_table[b, positions // 256].long() * 256 + positions % 256

    def write(self, b, lo, hi):
        """Write positions [lo, hi) of request b with AITER's writer."""
        if hi > lo:
            aiter.pa_decode_bf16_write_kv(
                self.k[b][lo:hi], self.v[b][lo:hi], self.kv, self.slots(b, lo, hi)
            )

    def read_back(self, lens):
        """Every request's whole K / V as the cache holds them (FP64)."""
        n = len(lens)
        span = ps11.Ps11PrefillPlan.build(lens, [1] * n, torch.device(DEV)).full
        k8, v8 = ps11.ps11_gather_kv(self.kv, self.read_table[:n], span)
        cu = span.cu_k.tolist()
        ks = [k8[cu[b] : cu[b + 1]].float().double() for b in range(n)]
        vs = [v8[cu[b] : cu[b + 1]].float().double() for b in range(n)]
        return ks, vs


def _padded(table, rows):
    out = torch.zeros(rows, table.shape[1], dtype=torch.int32, device=DEV)
    out[: table.shape[0]] = table
    return out


def _reference(qs, ks, vs, window):
    """FP64 attention of each request's query rows (its last keys) over its
    keys, and PS12's error bound on it."""
    outs, bounds = [], []
    for q, kd, vd in zip(qs, ks, vs):
        ql, L = q.shape[0], kd.shape[0]
        qd = q.double().view(ql, HKV, GQA, D)
        s = torch.einsum("qhgd,khd->qhgk", qd, kd) * SCALE
        pos = torch.arange(ql, device=DEV).view(-1, 1, 1, 1) + (L - ql)
        kp = torch.arange(L, device=DEV).view(1, 1, 1, -1)
        mask = kp <= pos
        if window >= 0:
            mask = mask & (kp >= pos - window)
        p = torch.softmax(s.masked_fill(~mask, float("-inf")), -1)
        outs.append(torch.einsum("qhgk,khd->qhgd", p, vd).reshape(ql, HQ, D))
        bounds.append(
            # PS12's bound (SX1 exp, reference margin 32; aiter's op test)
            torch.einsum("qhgk,khd->qhgd", p / 12 + 2.0**-12.2, vd.abs()).reshape(
                ql, HQ, D
            )
        )
    return torch.cat(outs), torch.cat(bounds)


def _gated(ref, gate):
    """Muse's output gate: head_rms(o) * sigmoid(gate), FP64."""
    r = torch.rsqrt(ref.pow(2).mean(-1, keepdim=True) + EPS)
    return ref * r * torch.sigmoid(gate.double().view(ref.shape)), r


def _gated_err_over_tol(out, ref, bound, gate):
    """The attention's bound carried through the head norm (|d(o r)| <= r |do|
    (1 + |o| r)), plus the epilogue's single BF16 rounding."""
    ref_g, r = _gated(ref, gate)
    tol = (bound + 2e-3 + 8e-3 * ref.abs()).amax(-1, keepdim=True)
    sig = torch.sigmoid(gate.double().view(ref.shape))
    tol_g = tol * r * (1 + ref.abs() * r) * sig + 2.0**-8 * ref_g.abs() + 1e-3
    return ((out.double().view(ref.shape) - ref_g).abs() / tol_g).max().item()


def _impl(*, sliding, swa_pool):
    """A Muse layer: sliding layers have RoPE, the full-attention ones none."""
    impl = ps11.MuseSparkPs11Attention(
        num_heads=HQ,
        head_dim=D,
        scale=SCALE,
        num_kv_heads=HKV,
        alibi_slopes=None,
        sliding_window=2048 if sliding else None,
        kv_cache_dtype="fp8",
        layer_num=0,
        rotary_emb=_Rope() if sliding else None,
        muse_q_scale=Q_SCALE,
        muse_norm_eps=EPS,
    )
    impl.swa_pool = swa_pool
    return impl


def _fwd_ctx(kv, md, *, is_prefill):
    cache = SimpleNamespace(k_cache=kv, v_cache=kv[:0], k_scale=None, v_scale=None)
    return SimpleNamespace(
        kv_cache_data={"layer_0": cache},
        attn_metadata=md,
        context=SimpleNamespace(is_prefill=is_prefill),
    )


def _run(impl, qkvg, positions, fwd_ctx):
    """`PagedAttentionImpl.forward_impl` between its view and its output:
    the step's FP8 Q and the layer's gated output ``[rows, HQ, D]``."""
    q8, gate, v, kv, v_cache, k_scale, v_scale = impl.rope_cache(
        None, None, None, qkvg, positions, fwd_ctx
    )
    assert q8.dtype == FP8 and q8.shape == (qkvg.shape[0], HQ, D)
    attn = impl.dispatch_backend(fwd_ctx, q8, gate, v)
    out = attn(q8, gate, v, kv, v_cache, k_scale, v_scale, fwd_ctx)
    return q8, out.view(-1, HQ, D)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    np.random.seed(0)


def test_the_pool_view_of_an_entry_is_a_ps11_cache():
    """The pool lays a layer's entry out as AITER's allocation does: the writer
    leaves the same bytes in both. The pages are handed out once (V empty), and
    the window variant is its own pool."""
    layout = ps11.MusePs11KvLayout()
    with pytest.raises(ValueError):
        layout.check(64, D, 1)
    pool = mha_kv_pool.MhaKvPool(
        layers=2,
        block_size=256,
        num_kv_heads=HKV,
        head_dim=D,
        kv_dtype=FP8,
        layout=layout,
    )
    assert pool.entry_bytes == 2 * ps11.ps11_page_bytes(HKV)
    pages = 6
    pool.allocate(pages, DEV)
    k_view, v_view = pool.kv_views(1)
    assert k_view.shape == (pages, 2, HKV, ps11.PS11_HEAD_BYTES)
    assert k_view.dtype == FP8 and k_view.is_contiguous()
    assert v_view.numel() == 0
    k_view.view(torch.uint8).zero_()
    own = aiter.pa_decode_bf16_kv_cache(pages, HKV, DEV, fill=0)
    k, v = _unit_rms(700, HKV), torch.randn(700, HKV, D, device=DEV) * 4
    slots = torch.arange(700, device=DEV) + 256 * 2 + 17
    aiter.pa_decode_bf16_write_kv(k, v, k_view, slots)
    aiter.pa_decode_bf16_write_kv(k, v, own, slots)
    assert torch.equal(k_view.view(torch.uint8), own.view(torch.uint8))
    assert ps11.SwaMusePs11KvLayout().swa_pool and not getattr(
        layout, "swa_pool", False
    )
    assert ps11.SwaMusePs11KvLayout() != layout  # two pools, two row spaces


@pytest.mark.parametrize("which", ["full", "window"])
def test_the_gather_returns_the_bytes_the_writer_stored(which):
    lens = [300, 5000, 2049, 256, 70]
    cache = _Cache(lens)
    for b, L in enumerate(lens):
        cache.write(b, 0, L)
    plan = ps11.Ps11PrefillPlan.build(
        lens, [min(L, 100) for L in lens], torch.device(DEV)
    )
    span = getattr(plan, which)
    k8, v8 = ps11.ps11_gather_kv(cache.kv, cache.table, span)
    assert k8.shape[0] == span.total
    starts = span.starts.tolist()
    for b in range(len(lens)):
        lo, hi = span.cu_k[b].item(), span.cu_k[b + 1].item()
        assert torch.equal(
            k8[lo:hi].view(torch.uint8), _fp8(cache.k[b][starts[b] :]).view(torch.uint8)
        )
        assert torch.equal(
            v8[lo:hi].view(torch.uint8), _fp8(cache.v[b][starts[b] :]).view(torch.uint8)
        )


def test_the_decode_plans_update_in_place_over_every_length():
    """GPU-built in block-table mode, from device lengths zero-padded like a
    graph bucket's, from q_len to 200k tokens: every update leaves a non-empty
    schedule in the same metadata objects (a captured graph keeps their
    pointers)."""
    plans = ps11.Ps12DecodePlans(HKV, 64, torch.device(DEV), row_stride=4096)
    assert plans.page_indptr[:3].tolist() == [0, 4096, 8192]
    with pytest.raises(ValueError):
        plans.check_tables(torch.zeros(4, 100, dtype=torch.int32, device=DEV))
    built = {}
    for q_len in (8, 1):
        for lens in (
            [q_len] * 64,
            [q_len],
            [9, 300, 70000],
            [200000] * 3,
            [int(x) for x in np.random.randint(q_len, 40000, size=37)],
        ):
            ctx = torch.zeros(64, dtype=torch.int32, device=DEV)
            ctx[: len(lens)] = torch.tensor(lens, dtype=torch.int32)
            plans.update(ctx, q_len)
            for window in plans.windows(q_len):
                plan = plans.get(q_len, window)
                assert plan.generator == "gpu"
                info = aiter.pa_decode_bf16_metadata_info(plan)
                assert info["status"] == 0 and info["items"] > 0, (q_len, lens, info)
                assert built.setdefault((q_len, window), plan) is plan
    assert set(built) == {(8, -1), (1, -1), (1, ps11.PS11_WINDOW_LEFT)}


@pytest.mark.parametrize("hkv", [2, 4])
@pytest.mark.parametrize("rope", [False, True])
def test_the_fused_writer_matches_muses_math(hkv, rope):
    """Q, K and V from a projection whose V runs past +-448, across pages, with
    skipped slots: Muse's math in torch then AITER-equal writer bytes, but for
    a rare last-bit FP8 rounding; nothing else in the pages touched."""
    hq = hkv * GQA
    pages, n = 5, 600
    qkvg = _qkvg(n, hkv)
    qkvg.view(n, -1, D)[::5, hq + hkv : hq + 2 * hkv] *= 200
    positions = torch.randint(0, MAX_POS, (n,), device=DEV)
    slots = torch.randperm(pages * 256, device=DEV)[:n]
    slots[::7] = -1
    rope_mod = _Rope() if rope else None
    tables = None
    if rope:
        tables = (rope_mod.cos_cache.float(), rope_mod.sin_cache.float())
    ours = aiter.pa_decode_bf16_kv_cache(pages, hkv, DEV, fill=0x11)
    expected = ours.clone()
    q8 = ps11.ps12_write_qkv(
        qkvg, positions, tables, ours, slots, hq, hkv, EPS, Q_SCALE
    )
    q, k, v = _ref_qkv(qkvg, positions, rope_mod, hkv)
    aiter.pa_decode_bf16_write_kv(k, v, expected, slots)
    _assert_fp8_close(q8, _fp8(q.float()))
    _assert_fp8_close(ours, expected)


@pytest.mark.parametrize("q_len", [8, 1])
@pytest.mark.parametrize(
    "sliding,swa_pool", [(False, False), (True, False), (True, True)]
)
def test_a_decode_step_through_the_impl(q_len, sliding, swa_pool):
    """History written beforehand, the step's rows by the impl's fused writer
    from the projection, read back by its decode through the block tables:
    through the window pages when the layer is bound to the window pool (the
    full table then names empty pages)."""
    lens = [q_len + 3, 700, 2047 + q_len, 9000, 33000, 260]
    n_req, bs_pad = len(lens), 8  # a graph bucket's padded requests
    cache = _Cache(lens, window=swa_pool)
    for b, L in enumerate(lens):
        cache.write(b, 0, L - q_len)
    rows = bs_pad * q_len
    qkvg = _qkvg(rows)
    positions = torch.zeros(rows, dtype=torch.int64, device=DEV)
    slots = torch.full((rows,), -1, dtype=torch.int64, device=DEV)
    for b, L in enumerate(lens):
        at = slice(b * q_len, (b + 1) * q_len)
        positions[at] = torch.arange(L - q_len, L, device=DEV)
        slots[at] = cache.slots(b, L - q_len, L)
    context_lens = torch.zeros(bs_pad, dtype=torch.int32, device=DEV)
    context_lens[:n_req] = torch.tensor(lens, dtype=torch.int32)
    full_tables = _padded(cache.table, bs_pad)
    plans = ps11.Ps12DecodePlans(
        HKV, 64, torch.device(DEV), row_stride=full_tables.shape[1]
    )
    plans.update(context_lens, q_len)
    md = SimpleNamespace(
        max_seqlen_q=q_len,
        context_lens=context_lens,
        slot_mapping=slots if not swa_pool else torch.full_like(slots, -1),
        slot_mapping_swa=slots if swa_pool else None,
        block_tables=full_tables,
        block_tables_swa=_padded(cache.window_table, bs_pad) if swa_pool else None,
        muse_ps11_plans=plans,
    )
    impl = _impl(sliding=sliding, swa_pool=swa_pool)
    q8, out = _run(impl, qkvg, positions, _fwd_ctx(cache.kv, md, is_prefill=False))
    torch.cuda.synchronize()
    n = n_req * q_len
    ks, vs = cache.read_back(lens)
    qs = [q8[b * q_len : (b + 1) * q_len].float() for b in range(n_req)]
    ref, bound = _reference(qs, ks, vs, impl.ps11_window)
    gate = qkvg[:n, (HQ + 2 * HKV) * D :]
    assert out.dtype == BF16 and out.shape == (rows, HQ, D)
    assert _gated_err_over_tol(out[:n], ref, bound, gate) <= 1.0
    assert bool((out[n:] == 0).all())


@pytest.fixture(params=["paged", "flydsl"])
def prefill_path(request, monkeypatch):
    """The prefill kernel `ps11_prefill` selects (`ps11_paged_prefill`)."""
    monkeypatch.setenv("ATOM_MUSE_PS11_PREFILL", request.param)
    ps11.ps11_paged_prefill.cache_clear()
    if (request.param == "paged") != ps11.ps11_paged_prefill():
        pytest.skip("this AITER has no paged fmha_fwd_mxfp8_asm (aiter#9582)")
    yield request.param
    ps11.ps11_paged_prefill.cache_clear()


def _prefill(lens, q_lens, *, sliding, swa_pool, cache=None):
    """Requests' last ``q_lens`` rows written by the impl's fused writer and
    attended with their cached prefix through `ps11_prefill`: the step's FP8 Q,
    the gated output and the cache."""
    if cache is None:
        cache = _Cache(lens, window=swa_pool)
        for b, (L, ql) in enumerate(zip(lens, q_lens)):
            cache.write(b, 0, L - ql)
    qkvg = _qkvg(sum(q_lens))
    positions = torch.cat(
        [torch.arange(L - ql, L, device=DEV) for L, ql in zip(lens, q_lens)]
    )
    slots = torch.cat(
        [cache.slots(b, L - ql, L) for b, (L, ql) in enumerate(zip(lens, q_lens))]
    )
    md = SimpleNamespace(
        max_seqlen_q=max(q_lens),
        cu_seqlens_q=torch.tensor(
            [0] + list(np.cumsum(q_lens)), dtype=torch.int32, device=DEV
        ),
        slot_mapping=slots if not swa_pool else torch.full_like(slots, -1),
        slot_mapping_swa=slots if swa_pool else None,
        block_tables=cache.table,
        block_tables_swa=cache.window_table if swa_pool else None,
        muse_ps11_prefill=ps11.Ps11PrefillPlan.build(lens, q_lens, torch.device(DEV)),
    )
    impl = _impl(sliding=sliding, swa_pool=swa_pool)
    q8, out = _run(impl, qkvg, positions, _fwd_ctx(cache.kv, md, is_prefill=True))
    torch.cuda.synchronize()
    return impl, qkvg, q8, out, cache


def _prefill_nrmse(impl, qkvg, q8, out, cache, lens, q_lens):
    """The gated output's NRMSE against Muse's gate on the FP64 attention."""
    ks, vs = cache.read_back(lens)
    cu = np.cumsum([0] + q_lens)
    qs = [q8[cu[b] : cu[b + 1]].float() for b in range(len(lens))]
    ref, _ = _reference(qs, ks, vs, impl.ps11_window)
    ref_g, _ = _gated(ref, qkvg[:, (HQ + 2 * HKV) * D :])
    err = out.double() - ref_g
    return (err.pow(2).mean().sqrt() / ref_g.pow(2).mean().sqrt()).item()


def test_the_prefill_plan_orders_requests_longest_first():
    lens = [300, 9000, 300, 70, 9000, 5000]
    plan = ps11.Ps11PrefillPlan.build(lens, [1] * len(lens), torch.device(DEV))
    expect = torch.argsort(
        torch.tensor(lens, dtype=torch.int32), descending=True, stable=True
    )
    assert plan.order.dtype == torch.int32 and plan.order.is_contiguous()
    assert plan.order.tolist() == expect.tolist()
    assert plan.full.ctx.tolist() == lens and plan.full.max_k == 9000


@pytest.mark.parametrize(
    "sliding,swa_pool", [(False, False), (True, False), (True, True)]
)
def test_a_prefill_through_the_impl(sliding, swa_pool, prefill_path):
    """Chunks after a cached prefix (and a fresh prompt), written by the impl's
    fused writer and attended with their prefix (the paged kernel, or the
    gather + FlyDSL a8w8), then gated."""
    lens = [512, 5000, 3000, 6144]
    q_lens = [512, 300, 1000, 2048]
    nrmse = _prefill_nrmse(
        *_prefill(lens, q_lens, sliding=sliding, swa_pool=swa_pool), lens, q_lens
    )
    # The FP8 P of either kernel: FlyDSL a8w8 ~2e-2; a wrong page, span or mask
    # is far above it.
    assert nrmse < 3e-2, nrmse


@pytest.mark.parametrize("sliding", [False, True])
def test_a_mixed_prefill_batch_over_long_prefixes(sliding, prefill_path):
    """One launch over a first prompt, 1- and 7-row chunks, a chunk ending on a
    page boundary and chunks over 20-40K-token prefixes, in no length order."""
    lens = [3000, 40000, 1, 20007, 600, 25600, 9000]
    q_lens = [3000, 300, 1, 7, 1, 512, 1500]  # FP64 reference: <= 4 GB a request
    nrmse = _prefill_nrmse(
        *_prefill(lens, q_lens, sliding=sliding, swa_pool=sliding), lens, q_lens
    )
    assert nrmse < 3e-2, nrmse


def test_a_sliding_prefill_never_reads_out_of_window_pages(prefill_path):
    """The window pool's table names stale pages outside the window
    (`_swa_expand`); here they hold NaN. The output is bit-identical to the one
    with the pages intact, so they were never read."""
    lens = [12000, 5000, 9000]
    q_lens = [1000, 300, 2048]
    cache = _Cache(lens, window=True)
    for b, (L, ql) in enumerate(zip(lens, q_lens)):
        cache.write(b, 0, L - ql)
    torch.manual_seed(1)
    _, _, _, clean, _ = _prefill(lens, q_lens, sliding=True, swa_pool=True, cache=cache)
    nan_page = 0  # `_Cache` leaves page 0 unwritten (only unused columns name it)
    cache.kv[nan_page].view(torch.uint8).fill_(0x7F)  # FP8 e4m3fn NaN
    stale = cache.window_table.clone()
    for b, (L, ql) in enumerate(zip(lens, q_lens)):
        first = max(L - ql - ps11.PS11_WINDOW_LEFT, 0) // 256
        cache.window_table[b, :first] = nan_page
    assert not torch.equal(stale, cache.window_table)
    torch.manual_seed(1)
    _, _, _, out, _ = _prefill(lens, q_lens, sliding=True, swa_pool=True, cache=cache)
    assert bool(out.isfinite().all())
    assert torch.equal(out, clean)


@pytest.mark.parametrize("sliding", [False, True])
def test_the_paged_prefill_matches_the_flydsl_one(sliding, monkeypatch):
    """The same step through both kernels: equal to within their FP8 P."""
    ps11.ps11_paged_prefill.cache_clear()
    if not ps11.ps11_paged_prefill():
        pytest.skip("this AITER has no paged fmha_fwd_mxfp8_asm (aiter#9582)")
    lens = [9000, 4096, 30000]
    q_lens = [2000, 4096, 1000]
    outs = []
    for path in ("paged", "flydsl"):
        monkeypatch.setenv("ATOM_MUSE_PS11_PREFILL", path)
        ps11.ps11_paged_prefill.cache_clear()
        torch.manual_seed(2)
        cache = _Cache(lens, window=sliding)
        for b, (L, ql) in enumerate(zip(lens, q_lens)):
            cache.write(b, 0, L - ql)
        outs.append(
            _prefill(lens, q_lens, sliding=sliding, swa_pool=sliding, cache=cache)[3]
        )
    ps11.ps11_paged_prefill.cache_clear()
    a, b = (o.double() for o in outs)
    rel = ((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt()).item()
    assert rel < 3e-2, rel


@pytest.mark.parametrize("sliding", [False, True])
def test_a_captured_decode_step_replays_other_steps(sliding):
    """The impl's fused write and decode recorded in a CUDA graph over static
    buffers (as `build_for_cudagraph_capture` sets them up: every request
    `q_len` keys in page 0, nothing written), then replayed for two steps of
    other lengths after the plans are updated in place (`finish_decode`)."""
    q_len, bs = 8, 4
    i32 = torch.int32
    max_pages = 64
    rows = bs * q_len
    static = SimpleNamespace(
        qkvg=torch.zeros(rows, (2 * HQ + 2 * HKV) * D, dtype=BF16, device=DEV),
        positions=torch.zeros(rows, dtype=torch.int64, device=DEV),
        slots=torch.full((rows,), -1, dtype=torch.int64, device=DEV),
        ctx=torch.full((bs,), q_len, dtype=i32, device=DEV),
        tables=torch.zeros(bs, max_pages, dtype=i32, device=DEV),
    )
    plans = ps11.Ps12DecodePlans(HKV, bs, torch.device(DEV), row_stride=max_pages)
    md = SimpleNamespace(
        max_seqlen_q=q_len,
        context_lens=static.ctx,
        slot_mapping=static.slots,
        slot_mapping_swa=None,
        block_tables=static.tables,
        block_tables_swa=None,
        muse_ps11_plans=plans,
    )
    impl = _impl(sliding=sliding, swa_pool=False)
    lens_a, lens_b = [300, 2047 + q_len, 9000], [70, 5000, 260, 12000]
    cache = _Cache([max(a, b) for a, b in zip(lens_a + [0], lens_b)], cols=max_pages)
    fwd_ctx = _fwd_ctx(cache.kv, md, is_prefill=False)
    plans.update(static.ctx, q_len)
    _run(impl, static.qkvg, static.positions, fwd_ctx)  # the capture's warmup
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q8, out = _run(impl, static.qkvg, static.positions, fwd_ctx)
    torch.cuda.synchronize()

    for lens in (lens_a, lens_b):
        for b, L in enumerate(lens):
            cache.write(b, 0, L - q_len)
        static.qkvg.copy_(_qkvg(rows))
        static.positions.zero_()
        static.slots.fill_(-1)
        static.ctx.zero_()
        static.tables.zero_()
        for b, L in enumerate(lens):
            at = slice(b * q_len, (b + 1) * q_len)
            static.positions[at] = torch.arange(L - q_len, L, device=DEV)
            static.slots[at] = cache.slots(b, L - q_len, L)
            static.ctx[b] = L
            static.tables[b] = cache.table[b]
        plans.update(static.ctx, q_len)
        graph.replay()
        torch.cuda.synchronize()
        n = len(lens) * q_len
        ks, vs = cache.read_back(lens)
        qs = [q8[b * q_len : (b + 1) * q_len].float() for b in range(len(lens))]
        ref, bound = _reference(qs, ks, vs, impl.ps11_window)
        gate = static.qkvg[:n, (HQ + 2 * HKV) * D :]
        assert _gated_err_over_tol(out[:n], ref, bound, gate) <= 1.0, lens
        assert bool((out[n:] == 0).all())
