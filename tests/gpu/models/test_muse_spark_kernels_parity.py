# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Muse Spark's gfx950 kernels against the paths they replace, bit for bit."""

import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytestmark = pytest.mark.arch("gfx950")

DEV = "cuda"
H = 8192
MULT = 0.17677669529663687
CAP = 30.0
Q_HEADS, KV_HEADS, DIM, PAGE, LANES = 32, 4, 64, 64, 16
HEADS = Q_HEADS + 2 * KV_HEADS
STEPS = 7
SLOTS = STEPS + 1
VOCAB = 202048
WORLD = 4
QK = 1024
_F8 = torch.float8_e4m3fn


def _all_bf16_patterns(device):
    bits = torch.arange(65536, dtype=torch.int32)
    bits = torch.where(bits >= 32768, bits - 65536, bits).to(torch.int16)
    return bits.view(torch.bfloat16).to(device)


_U8 = torch.float8_e4m3fn, torch.float8_e8m0fnu, torch.float4_e2m1fn_x2, torch.uint8


def _bits(t):
    dt = {torch.float32: torch.int32, torch.bfloat16: torch.int16}.get(t.dtype)
    if dt is not None:
        return t.contiguous().view(dt)
    return t.contiguous().view(torch.uint8) if t.dtype in _U8 else t


def _assert_same_bits(a, b, what=""):
    assert a.shape == b.shape and a.dtype == b.dtype, (what, a.shape, b.shape)
    assert torch.equal(_bits(a), _bits(b)), what


def _assert_same_bytes_chunked(a, b, what, chunk=64 << 20):
    assert a.shape == b.shape and a.dtype == b.dtype, what
    av, bv = a.view(torch.uint8).reshape(-1), b.view(torch.uint8).reshape(-1)
    for s in range(0, av.numel(), chunk):
        assert torch.equal(av[s : s + chunk], bv[s : s + chunk]), f"{what} @ {s}"


def _assert_boundary(k1, fixed_fp8, x, stream, alpha, beta, eps1, kw):
    outs = k1.boundary_encode_flydsl(x, stream, alpha, beta, eps1, **kw)
    ref_s, ref_out2 = k1.boundary_flydsl(x, stream, alpha, beta, eps1, **kw)
    ref_codes, ref_scales = fixed_fp8.encode_rows(ref_out2)
    refs = ref_s, ref_out2, ref_codes, ref_scales
    for what, got, want in zip(("stream", "out2", "codes", "scales"), outs, refs):
        _assert_same_bits(got, want, what)
    return ref_out2


@pytest.mark.parametrize("rows", [33, 64, 128, 256, 512])
def test_boundary_encode_matches_boundary_plus_encode_rows(rows):
    from atom.models.muse_spark import fixed_fp8, k1_flydsl

    pats = _all_bf16_patterns(DEV)
    x = pats.repeat((rows * H + 65535) // 65536)[: rows * H].view(rows, H).contiguous()
    stream = torch.randn((rows, H), dtype=torch.float32, device=DEV)
    alpha = torch.rand(H, dtype=torch.float32, device=DEV) + 0.1
    beta = torch.rand(H, dtype=torch.float32, device=DEV) + 0.1
    w_pre, w2 = (torch.randn(H, dtype=torch.bfloat16, device=DEV) for _ in range(2))
    kw = {"w_pre": w_pre, "w2": w2, "eps2": 1e-6}
    _assert_boundary(k1_flydsl, fixed_fp8, x, stream, alpha, beta, 1e-5, kw)


def test_boundary_encode_special_values_match_encode_rows():
    from atom.models.muse_spark import fixed_fp8, k1_flydsl

    x = torch.zeros((4, H), dtype=torch.bfloat16, device=DEV)
    stream = torch.zeros((4, H), dtype=torch.float32, device=DEV)
    x[0], stream[0] = -0.0, -0.0
    x[1, 0] = float("nan")
    x[2, 0] = x[2, 1] = 1.0
    x[3, 2] = 1.0
    alpha, beta = (torch.ones(H, dtype=torch.float32, device=DEV) for _ in range(2))
    w_pre, w2 = (torch.ones(H, dtype=torch.bfloat16, device=DEV) for _ in range(2))
    w2[0] = torch.finfo(torch.bfloat16).max
    w2[1] = 2.0**-133
    w2[2] = -torch.finfo(torch.bfloat16).max
    kw = {"w_pre": w_pre, "w2": w2, "eps2": 1e-5}
    ref_out2 = _assert_boundary(k1_flydsl, fixed_fp8, x, stream, alpha, beta, 1e-5, kw)
    raw0 = ref_out2[0].view(torch.int16).to(torch.int32) & 0xFFFF
    assert (raw0 == 0x8000).any()
    assert torch.isnan(ref_out2[1].float()).any()
    assert torch.isposinf(ref_out2[2].float()).any()
    assert torch.isneginf(ref_out2[3].float()).any()
    raw2 = ref_out2[2].view(torch.int16).to(torch.int32) & 0xFFFF
    subnormal = (((raw2 >> 7) & 0xFF) == 0) & ((raw2 & 0x7F) != 0)
    assert subnormal.any()


def _kvs(blocks, pairs=2):
    s = (blocks, KV_HEADS, DIM // LANES, PAGE, LANES)
    return tuple(torch.empty(s, dtype=_F8, device=DEV) for _ in range(2 * pairs))


@pytest.mark.parametrize("rope", [True, False], ids=["rope", "no_rope"])
def test_prologue_store_all_bf16_patterns_match_triton(rope):
    from atom.models.muse_spark import k1_store

    torch.manual_seed(7)
    rows, blocks = 256, 4
    qkv = torch.empty((rows, HEADS * DIM), dtype=torch.bfloat16, device=DEV)
    qkv[:, : 36 * DIM] = torch.randn((rows, 36 * DIM), dtype=torch.bfloat16, device=DEV)
    qkv[:, 36 * DIM :] = _all_bf16_patterns(DEV).view(rows, 256)
    slots = torch.arange(rows, dtype=torch.int64 if rope else torch.int32, device=DEV)
    positions = (torch.arange(rows, device=DEV) % 512).to(slots.dtype)
    cos = torch.randn((512, 32), dtype=torch.bfloat16, device=DEV)
    sin = torch.randn((512, 32), dtype=torch.bfloat16, device=DEV)
    k_f, v_f, k_t, v_t = _kvs(blocks)
    for cache in (k_f, v_f, k_t, v_t):
        cache.view(torch.uint8).fill_(0x55)
    plan_f = k1_store.bind_prologue_store(
        k_f, v_f, rope, True, qkv, cos if rope else None, sin if rope else None
    )
    plan_t = k1_store.bind_prologue_store(
        k_t, v_t, rope, False, qkv, cos if rope else None, sin if rope else None
    )
    assert plan_f is not None and plan_f.uses_flydsl is True
    assert plan_t is not None and plan_t.uses_flydsl is False
    args_t = (positions, cos, sin) if rope else (None, None, None)
    q8_f = plan_f(qkv, *args_t, 0.18, 1e-6, slots)
    q8_t = plan_t(qkv, *args_t, 0.18, 1e-6, slots)
    torch.cuda.synchronize()
    _assert_same_bits(q8_f, q8_t, "q8")
    _assert_same_bits(k_f, k_t, "k_cache")
    _assert_same_bits(v_f, v_t, "v_cache")


@pytest.mark.parametrize("rows", [33, 1024], ids=["decode", "prefill"])
def test_prologue_store_large_kv_pool_matches_triton(rows):
    from atom.models.muse_spark import k1_store

    torch.manual_seed(rows)
    block_bytes = PAGE * DIM * KV_HEADS
    blocks = (5 * (1 << 29)) // block_bytes + 2  # > 2.5 GiB per cache
    assert blocks * block_bytes > 5 * (1 << 29)
    mid = (1 << 31) // block_bytes  # first block past 2 GiB
    used = torch.tensor([0, 1, mid - 1, mid] + list(range(blocks - 3, blocks)))
    idx = torch.arange(rows, dtype=torch.int64)
    slots = used[idx % used.numel()].to(DEV) * PAGE + ((idx * 17) % PAGE).to(DEV)
    slots[::31] = -1
    positions = (idx % 128).to(DEV)
    cos = torch.randn((128, 32), dtype=torch.bfloat16, device=DEV)
    sin = torch.randn((128, 32), dtype=torch.bfloat16, device=DEV)
    stride = HEADS * DIM + 128
    base = torch.randn((rows, stride), dtype=torch.bfloat16, device=DEV)
    qkv = base[:, : HEADS * DIM]
    k_a, v_a, k_b, v_b = _kvs(blocks, 2)
    for cache in (k_a, v_a, k_b, v_b):
        cache.view(torch.uint8).fill_(0x55)
    plan_a = k1_store.bind_prologue_store(k_a, v_a, True, True, qkv, cos, sin)
    plan_b = k1_store.bind_prologue_store(k_b, v_b, True, False, qkv, cos, sin)
    assert plan_a is not None and plan_a.uses_flydsl is True
    assert plan_b is not None and plan_b.uses_flydsl is False
    assert plan_a.accepts(qkv, positions, slots)
    q8_a = plan_a(qkv, positions, cos, sin, 0.18, 1e-6, slots)
    q8_b = plan_b(qkv, positions, cos, sin, 0.18, 1e-6, slots)
    torch.cuda.synchronize()
    _assert_same_bits(q8_a, q8_b, "q8")
    _assert_same_bytes_chunked(k_a, k_b, "k_cache")
    _assert_same_bytes_chunked(v_a, v_b, "v_cache")
    del k_a, v_a, k_b, v_b, q8_a, q8_b, base, qkv
    torch.cuda.empty_cache()


def _pack_inputs(n, seed, ids_dtype, scores_dtype):
    from atom.models.muse_spark import l3_experts as l3

    g = torch.Generator().manual_seed(seed)
    a1 = torch.randint(0, 256, (n, l3.FP4_BYTES), generator=g, dtype=torch.uint8)
    sc = torch.randint(0, 256, (n, l3.SCALE_BYTES), generator=g, dtype=torch.uint8)
    ids = torch.randint(0, 256, (n, l3.TOP_K), generator=g).to(ids_dtype)
    scores = torch.randn(n, l3.TOP_K, generator=g).to(scores_dtype)
    return a1.to(DEV), sc.to(DEV), ids.to(DEV), scores.to(DEV)


@pytest.mark.parametrize(
    "nr,ids_dtype,scores_dtype",
    [
        (1, torch.int32, torch.float32),
        (33, torch.int64, torch.bfloat16),
        (257, torch.int32, torch.float32),
    ],
)
def test_l3_pack_unpack_kernels_match_reference(nr, ids_dtype, scores_dtype):
    from atom.models.muse_spark import l3_experts as l3

    a1, sc, ids, scores = _pack_inputs(nr, nr + 5, ids_dtype, scores_dtype)
    ids32, scores32 = ids.to(torch.int32), scores.float()
    got = l3.pack_arrays(a1, sc, ids, scores)
    assert l3._pack_kernel_ok(a1, sc, ids32, scores32, nr, got)
    want = torch.empty_like(got)
    l3._pack_ref(a1, sc, ids, scores, want)
    assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))
    pre = torch.empty_like(got)
    assert l3.pack_arrays(a1, sc, ids, scores, packed=pre) is pre
    assert torch.equal(pre.view(torch.uint8), want.view(torch.uint8))
    t = nr + 5
    packed_all = l3.pack_arrays(*_pack_inputs(t, nr + 17, ids_dtype, scores_dtype))
    for rows in (1, nr):
        outs = l3.unpack_packed(packed_all, rows)
        w = (l3.FP4_BYTES, l3.SCALE_BYTES, l3.TOP_K, l3.TOP_K)
        dt = (torch.uint8, torch.uint8, torch.int32, torch.float32)
        fill = (0xAA, 0xBB, -7, -3.5)
        refs = tuple(torch.empty((rows, a), dtype=b, device=DEV) for a, b in zip(w, dt))
        l3._unpack_ref_into(packed_all, rows, *refs)
        for i, (g, want) in enumerate(zip(outs, refs)):
            assert torch.equal(_bits(g), _bits(want)), (rows, i)
        sentinels = tuple(
            torch.full((t, a), c, dtype=b, device=DEV) for a, b, c in zip(w, dt, fill)
        )
        out_bufs = tuple(t.clone() for t in sentinels)
        rets = l3.unpack_packed(packed_all, rows, out=out_bufs)
        for i, (g, want, buf, before) in enumerate(
            zip(rets, refs, out_bufs, sentinels)
        ):
            assert torch.equal(_bits(g), _bits(want)), (rows, i)
            assert torch.equal(_bits(buf[rows:]), _bits(before[rows:])), (rows, i)


@pytest.mark.parametrize("rows", [129, 256, 257, 384])
def test_moe_prep_fp32_matches_bf16_prep(rows):
    from atom.models.muse_spark import moe_prep

    torch.manual_seed(rows)
    h = (torch.randn((rows, 4096), device=DEV) * 2).to(torch.bfloat16)
    norm_w = (torch.randn((4096,), device=DEV) * 0.1 + 1).to(torch.bfloat16)
    ids = torch.randint(0, 256, (rows, 8), dtype=torch.int32, device=DEV)
    merged = torch.empty((rows, 4608), dtype=torch.float32, device=DEV)
    merged[:, :4096] = h.float()
    merged[:, 4096:] = torch.randn((rows, 512), dtype=torch.float32, device=DEV) * 3
    ref = moe_prep.moe_prep(h, norm_w, 1e-6, ids, 64)
    got = moe_prep.moe_prep_fp32(merged, norm_w, 1e-6, ids, 64)
    assert len(ref) == len(got) == 7
    for i, (g, w) in enumerate(zip(got, ref)):
        _assert_same_bits(g, w, f"moe_prep output {i}")
    assert torch.equal(got[2], ref[2])
    assert torch.equal(got[4], ref[4])


@pytest.mark.parametrize("rows", [129, 384])
def test_route_merged_matches_partials_layout(rows):
    from atom.models.muse_spark import g1_router

    torch.manual_seed(rows)
    merged = torch.randn((rows, 4608), dtype=torch.float32, device=DEV)
    bias = torch.randn(256, dtype=torch.float32, device=DEV)
    want = g1_router._route_partials(merged[:, 4096:].contiguous().unsqueeze(0), bias)
    for what, g, w in zip(
        ("weights", "ids"), g1_router.route_merged(merged, bias), want
    ):
        _assert_same_bits(g, w, what)


def _bf16_order(values):
    bits = values.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    return torch.where((bits & 0x8000) != 0, 0x8000 - (bits & 0x7FFF), 0x8000 + bits)


def _assert_bf16_within_ulp(got, want, ulps=1):
    assert got.shape == want.shape and got.dtype == want.dtype
    gn, wn = torch.isnan(got.float()), torch.isnan(want.float())
    assert torch.equal(gn, wn)
    diff = (_bf16_order(got) - _bf16_order(want)).abs()
    if (~gn).any():
        assert int(diff[~gn].max()) <= ulps


@pytest.mark.parametrize(
    "multiplier,cap",
    ((MULT, CAP), (0.25, 20.0), (0.5, None), (0.5, 0.0)),
    ids=("muse", "cap20", "no_cap", "zero_cap"),
)
def test_muse_logits_bf16_within_one_ulp_of_fp32_reference(multiplier, cap):
    from atom.models.muse_spark import logits_kernel, math_ops

    scale = multiplier / float(cap) if cap else multiplier
    zs = "0.0 -0.0 1e-30 -1e-30 1e-8 -1e-8 1e-4 -1e-4 0.0624 0.0625 0.0626 0.5 1.0 5.0 30.0 100.0 1e4 1e6"
    z_edges = [float(v) for v in zs.split()]
    edge = [z / scale for z in z_edges] + [-z / scale for z in z_edges]
    edge += [float("inf"), float("-inf"), float("nan")]
    torch.manual_seed(11)
    raw = torch.randn((4, 512), dtype=torch.float32, device=DEV) * 50
    raw[0, : len(edge)] = torch.tensor(edge, dtype=torch.float32, device=DEV)
    want = math_ops.muse_logits(raw, multiplier, cap).to(torch.bfloat16)
    _assert_bf16_within_ulp(logits_kernel.muse_logits_bf16(raw, multiplier, cap), want)
    out = torch.empty_like(want)
    assert logits_kernel.muse_logits_bf16(raw, multiplier, cap, out=out) is out
    _assert_bf16_within_ulp(out, want)


def _wire(t):
    cpu = t.contiguous().cpu()
    return cpu.view(torch.int16) if cpu.dtype == torch.bfloat16 else cpu


class _GlooGroup:
    def __init__(self, rank, world, device):
        self.rank_in_group, self.world_size, self._device = rank, world, device
        self._buffers = {}

    def all_to_all_buffer(self, shape, dtype):
        key = (tuple(shape), dtype)
        if key not in self._buffers:
            self._buffers[key] = torch.zeros(shape, dtype=dtype, device=self._device)
        return self._buffers[key]

    def all_to_all(self, send, sd=0, gd=-1, use_custom=True, registered=False):
        assert sd == 0 and gd == -1
        w, r = self.world_size, self.rank_in_group
        assert send.shape[0] % w == 0
        rows = send.shape[0] // w
        cpu = _wire(send)
        parts = [torch.empty_like(cpu) for _ in range(w)]
        dist.all_gather(parts, cpu)
        recv = torch.cat([p[r * rows : (r + 1) * rows] for p in parts], dim=-1)
        if send.dtype == torch.bfloat16:
            recv = recv.view(send.dtype)
        return recv.to(send.device)

    def all_gather(self, flat, dim=0, use_custom=False):
        assert dim == 0
        cpu = _wire(flat)
        parts = [torch.empty_like(cpu) for _ in range(self.world_size)]
        dist.all_gather(parts, cpu)
        gathered = torch.cat(parts, dim=0)
        if flat.dtype == torch.bfloat16:
            gathered = gathered.view(flat.dtype)
        return gathered.to(flat.device)


def _run_a2a_batch(rank, world, bs, od, group):
    from atom.model_ops.rejection_sampler import RejectionSampler, StepSampling
    from atom.model_ops.spec_sampling import sparse_q_store as sq
    from atom.model_ops.spec_sampling.verify import ratio_verify as rv
    from atom.model_ops.spec_sampling.verify.verify_step import VerifyStep
    from atom.models.muse_spark import logits_kernel as lk
    from atom.models.muse_spark import verify_head as vh
    from atom.sampling_params import SAMPLER_EPS
    from atom.utils.forward_context import SpecDecodeMetadata

    g = torch.Generator().manual_seed(2000 + bs)
    nt = bs * SLOTS
    raw_cpu = torch.randn((nt, VOCAB), generator=g) * 4.0
    qk = sq.num_q_candidates_for(VOCAB)
    assert qk == QK
    nq = bs * STEPS
    qid = torch.randint(0, VOCAB, (nq, qk), generator=g, dtype=torch.int32)
    qprob = torch.softmax(torch.randn((nq, qk), generator=g), dim=-1)
    qmeta = torch.nn.functional.pad(torch.full((nq, 1), qk, dtype=torch.int32), (0, 1))
    q = sq.SparseQStore(*(x.to(DEV) for x in (qid, qprob, qmeta)))
    idx = torch.arange(bs)
    smp = (idx % 2 == 1) if bs > 1 else torch.ones(bs, dtype=bool)
    t = torch.where(smp, (idx // 2 % 2).float() * 0.3 + 0.7, SAMPLER_EPS)
    ks = torch.where(idx % 2 == 0, 0, 16).to(torch.int32)
    ps = torch.where(idx % 2 == 0, 1.0, 0.9).to(torch.float32)
    qb = torch.where(smp, idx * STEPS, -1).to(torch.int32)
    nid = torch.arange(bs, dtype=torch.int64) * 11 + 3
    drafts = torch.randint(0, VOCAB, (bs, STEPS), generator=g, dtype=torch.int32)
    s0 = torch.arange(STEPS)
    sr = idx[smp]
    drafts[sr] = qid[qb[sr].long()[:, None] + s0, s0 % qk]
    ids = torch.cat((torch.zeros((bs, 1), dtype=torch.int32), drafts), dim=1)
    cu = torch.arange(1, bs + 1, dtype=torch.int32) * STEPS
    tli = (torch.arange(bs)[:, None] * SLOTS + torch.arange(STEPS)).reshape(-1)
    bli = torch.arange(bs, dtype=torch.int64) * SLOTS + STEPS
    ndt = np.full(bs, STEPS, dtype=np.int32)
    sh = VOCAB // world
    raw_shard = raw_cpu[:, rank * sh : (rank + 1) * sh].contiguous().to(DEV)
    ag, ay = bool((~smp).all()), bool((~smp).any())
    t, ks, ps, qb, nid = t.to(DEV), ks.to(DEV), ps.to(DEV), qb.to(DEV), nid.to(DEV)
    ids, cu, tli, bli = ids.reshape(-1).to(DEV), cu.to(DEV), tli.to(DEV), bli.to(DEV)
    sp = StepSampling(t, ks, ps, ag, ay, False)
    md = SpecDecodeMetadata(ids, STEPS, ndt, cu, tli, bli)
    ratio = rv.RatioVerifyInputs(q, qb, 7, nid, t, ks, ps)
    ls = SimpleNamespace(verify_inputs=lambda _b, s: VerifyStep(ratio))
    lm = SimpleNamespace(num_embeddings=VOCAB, local_logits=lambda _: raw_shard)
    cfg = SimpleNamespace(output_multiplier=MULT, final_logit_softcapping=CAP)
    model = SimpleNamespace(config=cfg, lm_head=lm)
    pc = SimpleNamespace(data_parallel_size=1)
    config = SimpleNamespace(enable_dwdp=False, parallel_config=pc, max_num_seqs=64)
    vh.get_tp_group = lambda: group
    vh.get_forward_context = lambda: SimpleNamespace(spec_decode_metadata=md)
    head = vh.MuseRowA2AVerifyHead(model, config)
    hidden = torch.zeros((nt, 8), dtype=torch.bfloat16, device=DEV)
    out = head._verify_ratio(hidden, bs, sp, ls)
    assert out is not None
    torch.cuda.synchronize()
    torch.save((out.token_ids.cpu(), out.spec_status.cpu()), f"{od}/b{bs}_{rank}.pt")
    local_wire = _wire(lk.muse_logits_bf16(raw_shard, MULT, CAP))
    gathered = [torch.empty_like(local_wire) for _ in range(world)]
    dist.all_gather(gathered, local_wire)
    if rank == 0:
        full_bf16 = torch.cat(gathered, dim=1).view(torch.bfloat16).to(DEV)
        rs = RejectionSampler()
        rs._ratio_scratch = rv.ratio_verify_scratch(64, STEPS, VOCAB, DEV, (1,), qk)
        fl = full_bf16.unsqueeze(1).contiguous()
        full_ids, full_status = rs._verify_by_ratio(md, fl, sp, ls)
        torch.cuda.synchronize()
        torch.save((full_ids.cpu(), full_status.cpu()), f"{od}/b{bs}_full.pt")
    del raw_cpu, drafts, out, hidden
    torch.cuda.empty_cache()


def _a2a_worker(rank, world, init, od, bs_list):
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=world)
    try:
        group = _GlooGroup(rank, world, torch.device(DEV, rank))
        for bs in bs_list:
            _run_a2a_batch(rank, world, bs, od, group)
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.multi_gpu(4)
def test_muse_row_a2a_verify_head_matches_full_vocab_gather():
    bb = (2, 4, 7, 16, 48)
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(
            _a2a_worker,
            args=(WORLD, f"file://{d}/init", d, bb),
            nprocs=WORLD,
            join=True,
        )
        for bs in bb:
            rank_outs = [torch.load(f"{d}/b{bs}_{rank}.pt") for rank in range(WORLD)]
            full = torch.load(f"{d}/b{bs}_full.pt")
            ids0, status0 = rank_outs[0]
            for rank in range(1, WORLD):
                assert torch.equal(rank_outs[rank][0], ids0), (bs, rank, "ids")
                assert torch.equal(rank_outs[rank][1], status0), (bs, rank, "st")
            assert torch.equal(ids0, full[0]), (bs, "ids")
            assert torch.equal(status0, full[1]), (bs, "st")
