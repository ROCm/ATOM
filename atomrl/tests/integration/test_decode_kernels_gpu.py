# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""GPU checks of the q_len=1 alignment kernels against fp32 references.

Covers the paths the batch-invariant decode and the chunked causal forward
take on sequences longer than ``SPLIT_KEYS``: split-KV decode, the CUDA-graph
static decode, the chunked causal forward, and the fused RoPE in the pool
write.
"""

from __future__ import annotations

import math

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
]

HK, REP, D = 2, 4, 128
HQ = HK * REP
SCALE = D**-0.5


def _qk():
    return pytest.importorskip("atomrl.engine.alignment.qlen1_kernels")


def _attend(q_row, keys, vals, scale):
    """One query row (hq, d) over ``keys``/``vals`` (L, hk, d), fp32 result (hq, d)."""
    kh = keys.repeat_interleave(REP, dim=1)  # head h reads KV head h // REP
    vh = vals.repeat_interleave(REP, dim=1)
    s = torch.einsum("hd,lhd->hl", q_row, kh) * scale
    p = torch.softmax(s, dim=-1)
    return torch.einsum("hl,lhd->hd", p, vh)


def _decode_reference(q, k_pool, v_pool, starts, lens, scale):
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    for r, (s, n) in enumerate(zip(starts, lens)):
        out[r] = _attend(
            q[r].float(), k_pool[s : s + n].float(), v_pool[s : s + n].float(), scale
        )
    return out.to(torch.bfloat16)


def _check_close(got, ref, what):
    err = (got.float() - ref.float()).abs()
    assert err.max().item() < 0.05, f"{what}: max abs err {err.max().item():.4f}"
    assert err.mean().item() < 0.01, f"{what}: mean abs err {err.mean().item():.5f}"


def test_split_kv_decode_matches_fp32_reference_on_long_keys():
    """Rows longer than SPLIT_KEYS go through several split blocks and the merge."""
    qk = _qk()
    torch.manual_seed(0)
    pool_rows = 4096
    k_pool = torch.randn(pool_rows, HK, D, dtype=torch.bfloat16, device="cuda")
    v_pool = torch.randn(pool_rows, HK, D, dtype=torch.bfloat16, device="cuda")
    q = torch.randn(2, HQ, D, dtype=torch.bfloat16, device="cuda")
    starts, lens = [0, 1000], [2600, 1500]  # 3 and 2 blocks at SPLIT_KEYS=1024
    src = [0, 1]
    plan = qk.decode_split_plan(src, starts, lens, pool_rows, REP, "cuda")
    assert plan is not None and plan["entries"] == 5

    got = qk.decode_split_attention(q, k_pool, v_pool, plan, SCALE)
    ref = _decode_reference(q, k_pool, v_pool, starts, lens, SCALE)
    _check_close(got, ref, "split-KV decode")


def test_static_decode_graph_replay_matches_eager_and_reference():
    """A CUDA graph captured once replays a later step with other lengths and data."""
    qk = _qk()
    torch.manual_seed(1)
    rows, cap = 2, 4096
    width = cap // qk.SPLIT_KEYS  # entries per row, as decode_align sizes them
    entries = rows * width
    pool_rows = 8192
    dev = "cuda"
    i32 = {"dtype": torch.int32, "device": dev}

    st = {
        "width": width,
        "write_dst": torch.zeros(rows, dtype=torch.long, device=dev),
        "gather": torch.zeros(entries, dtype=torch.long, device=dev),
        "cu_q": torch.zeros(entries + 1, **i32),
        "cu_k": torch.zeros(entries + 1, **i32),
        "k_start": torch.zeros(entries + 1, **i32),
        "idx": torch.zeros((rows, width), **i32),
        "npart": torch.zeros(rows, **i32),
        "dst": torch.arange(rows, **i32),
    }

    def fill(starts, lens):
        """Host contents for one step; used entries first, unused ones are empty."""
        gather, cu_q, cu_k, k_start = [], [0], [0], []
        idx = [[0] * width for _ in range(rows)]
        npart = []
        for r, (s, n) in enumerate(zip(starts, lens)):
            blocks = -(-n // qk.SPLIT_KEYS)
            npart.append(blocks)
            for b in range(blocks):
                idx[r][b] = len(gather)
                gather.append(r)
                cu_q.append(cu_q[-1] + REP)
                cu_k.append(cu_k[-1] + min(qk.SPLIT_KEYS, n - b * qk.SPLIT_KEYS))
                k_start.append(s + b * qk.SPLIT_KEYS)
        used = len(gather)
        for _ in range(entries - used):  # no query rows, gather -1 (skipped)
            gather.append(-1)
            cu_q.append(cu_q[-1])
            cu_k.append(cu_k[-1])
            k_start.append(0)
        st["gather"].copy_(torch.tensor(gather, dtype=torch.long))
        st["cu_q"].copy_(torch.tensor(cu_q, dtype=torch.int32))
        st["cu_k"].copy_(torch.tensor(cu_k, dtype=torch.int32))
        st["k_start"].copy_(torch.tensor(k_start + [0], dtype=torch.int32))
        st["idx"].copy_(torch.tensor(idx, dtype=torch.int32))
        st["npart"].copy_(torch.tensor(npart, dtype=torch.int32))
        st["write_dst"].copy_(
            torch.tensor([s + n - 1 for s, n in zip(starts, lens)], dtype=torch.long)
        )

    starts = [0, 3000]
    lens1 = [2600, 1500]
    lens2 = [2000, 900]  # shorter: fewer used entries, the tail is skipped
    k_pool = torch.randn(pool_rows, HK, D, dtype=torch.bfloat16, device=dev)
    v_pool = torch.randn(pool_rows, HK, D, dtype=torch.bfloat16, device=dev)
    q_s = torch.randn(rows, HQ, D, dtype=torch.bfloat16, device=dev)
    kn_s = torch.randn(rows, HK, D, dtype=torch.bfloat16, device=dev)
    vn_s = torch.randn(rows, HK, D, dtype=torch.bfloat16, device=dev)

    fill(starts, lens1)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            qk.decode_static_attention(q_s, kn_s, vn_s, k_pool, v_pool, st, SCALE)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_g = qk.decode_static_attention(q_s, kn_s, vn_s, k_pool, v_pool, st, SCALE)

    # Step 2: new data, shorter rows. Upload into the same buffers and replay.
    q2 = torch.randn_like(q_s)
    kn2 = torch.randn_like(kn_s)
    vn2 = torch.randn_like(vn_s)
    fill(starts, lens2)
    q_s.copy_(q2)
    kn_s.copy_(kn2)
    vn_s.copy_(vn2)
    pool_k2 = k_pool.clone()
    pool_v2 = v_pool.clone()
    dst = [s + n - 1 for s, n in zip(starts, lens2)]
    pool_k2[dst] = kn2
    pool_v2[dst] = vn2
    ref = _decode_reference(q2, pool_k2, pool_v2, starts, lens2, SCALE)

    # Eager run of the same step on copies of the pool gives the bit-exact value.
    kp_e, vp_e = k_pool.clone(), v_pool.clone()
    eager = qk.decode_static_attention(q2, kn2, vn2, kp_e, vp_e, st, SCALE)

    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g, eager), "graph replay differs from eager"
    _check_close(out_g, ref, "static decode replay")
    assert torch.equal(k_pool[dst], kn2) and torch.equal(v_pool[dst], vn2)


def test_chunked_causal_forward_matches_fp32_reference_across_split_boundary():
    """Packed sequences: a short one, one past SPLIT_KEYS, and one with a cached prefix."""
    qk = _qk()
    torch.manual_seed(2)
    prefix = 1200
    lens_q = [5, 2600, 40]
    prefixes = [0, 0, prefix]
    q_bounds, k_bounds = [0], [0]
    for lq, pf in zip(lens_q, prefixes):
        q_bounds.append(q_bounds[-1] + lq)
        k_bounds.append(k_bounds[-1] + pf + lq)
    rows, total_keys = q_bounds[-1], k_bounds[-1]
    q = torch.randn(rows, HQ, D, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(total_keys, HK, D, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(total_keys, HK, D, dtype=torch.bfloat16, device="cuda")

    plan = qk.causal_chunk_meta(q_bounds, k_bounds, total_keys, "cuda")
    got = qk.chunked_causal_attention(q, k, v, plan, SCALE)

    ref = torch.empty(rows, HQ, D, dtype=torch.float32, device="cuda")
    for s in range(len(lens_q)):
        ka = k_bounds[s]
        for i in range(lens_q[s]):
            r = q_bounds[s] + i
            n = prefixes[s] + i + 1  # keys of this row: the prefix plus rows up to i
            ref[r] = _attend(
                q[r].float(), k[ka : ka + n].float(), v[ka : ka + n].float(), SCALE
            )
    _check_close(got, ref.to(torch.bfloat16), "chunked causal forward")


def test_pool_write_group_queries_rope_equals_rotate_then_write():
    """The fused RoPE gives the same K/V pool rows and grouped queries as rotate-then-copy."""
    qk = _qk()
    torch.manual_seed(3)
    pool_rows, n_kv = 64, 3
    positions = 17
    rows = 4
    d2 = D // 2
    cos = torch.randn(positions, d2, dtype=torch.bfloat16, device="cuda")
    sin = torch.randn(positions, d2, dtype=torch.bfloat16, device="cuda")
    pos = torch.arange(positions - rows, positions, device="cuda", dtype=torch.long)
    pos = pos[:rows]  # positions of the query rows
    pos_k = pos[:n_kv]
    q = torch.randn(rows, HQ, D, dtype=torch.bfloat16, device="cuda")
    k_new = torch.randn(n_kv, HK, D, dtype=torch.bfloat16, device="cuda")
    v_new = torch.randn(n_kv, HK, D, dtype=torch.bfloat16, device="cuda")
    dst = torch.tensor([5, 9, 40], dtype=torch.long, device="cuda")
    src = torch.tensor([0, 2, 3], dtype=torch.long, device="cuda")

    def rope(x, p):
        xf = x.float()
        x0, x1 = xf[..., :d2], xf[..., d2:]
        c = cos.float()[p][:, None, :]
        s = sin.float()[p][:, None, :]
        o0 = x0 * c - x1 * s
        o1 = x1 * c + x0 * s
        return torch.cat([o0, o1], dim=-1).to(torch.bfloat16)

    kp_f = torch.zeros(pool_rows, HK, D, dtype=torch.bfloat16, device="cuda")
    vp_f = torch.zeros_like(kp_f)
    grouped = qk.pool_write_group_queries(
        k_new, v_new, dst, kp_f, vp_f, q, src, HK, rope=(pos, cos, sin)
    )

    kp_r = torch.zeros_like(kp_f)
    vp_r = torch.zeros_like(kp_f)
    q_rot = rope(q, pos)
    k_rot = rope(k_new, pos_k)
    qk.pool_write(k_rot, v_new, dst, kp_r, vp_r)
    expected = qk.group_queries(q_rot, src, HK)

    assert torch.equal(kp_f, kp_r), "pool K rows differ"
    assert torch.equal(vp_f, vp_r), "pool V rows differ"
    assert torch.equal(grouped, expected), "grouped queries differ"
    assert math.isfinite(float(grouped.float().sum()))


def test_pool_write_group_queries_without_rope_passes_typed_empty_tables(monkeypatch):
    """With ``rope=None`` the unused cos/sin pointers are empty tables in q's dtype."""
    qk = _qk()
    torch.manual_seed(4)
    rows, n_kv, pool_rows = 4, 3, 64
    q = torch.randn(rows, HQ, D, dtype=torch.bfloat16, device="cuda")
    k_new = torch.randn(n_kv, HK, D, dtype=torch.bfloat16, device="cuda")
    v_new = torch.randn(n_kv, HK, D, dtype=torch.bfloat16, device="cuda")
    dst = torch.tensor([5, 9, 40], dtype=torch.long, device="cuda")
    src = torch.tensor([0, 2, 3], dtype=torch.long, device="cuda")

    seen = {}
    real_launch = qk._launch

    def spy(*launch_args):
        seen["args"] = launch_args[4]
        return real_launch(*launch_args)

    monkeypatch.setattr(qk, "_launch", spy)
    kp = torch.zeros(pool_rows, HK, D, dtype=torch.bfloat16, device="cuda")
    vp = torch.zeros_like(kp)
    grouped = qk.pool_write_group_queries(k_new, v_new, dst, kp, vp, q, src, HK)

    pos, cos, sin = seen["args"][8:11]
    assert pos.dtype == dst.dtype
    for table in (cos, sin):
        assert table.dtype == q.dtype and table.numel() == 0

    kp_r = torch.zeros_like(kp)
    vp_r = torch.zeros_like(kp)
    qk.pool_write(k_new, v_new, dst, kp_r, vp_r)
    assert torch.equal(kp, kp_r) and torch.equal(vp, vp_r)
    assert torch.equal(grouped, qk.group_queries(q, src, HK))
