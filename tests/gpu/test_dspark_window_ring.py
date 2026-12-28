# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The DSpark window ring's read (aiter `unified_attention` over the ring's
pages) and cache store on the GPU. The ring's arithmetic is in
tests/test_dspark_window_ring.py."""

import aiter
import dspark_ring_reference as ring_ref
import pytest
import torch
from test_dspark_window_ring import _ring_mod, _window

from atom.model_ops.attentions import dspark_block_attn as dba


def _ring_reference(q, k_seq, v_seq, starts, anchors, T, W, scale, hkv):
    """fp32 attention of each block row over keys ``[start, P]`` of the
    window ``(P - W, P]``, from each request's own key sequence."""
    rows, hq, d = q.shape
    g = hq // hkv
    out = torch.empty(rows, hq, d, dtype=torch.float32, device=q.device)
    for b, anchor in enumerate(anchors):
        for i in range(T):
            P = anchor + 1 + i
            lo = max(P - W + 1, starts[b])
            k = k_seq[b][lo : P + 1].float()
            v = v_seq[b][lo : P + 1].float()
            r = b * T + i
            s = torch.einsum("hgd,nhd->hgn", q[r].float().view(hkv, g, d), k) * scale
            out[r] = torch.einsum("hgn,nhd->hgd", torch.softmax(s, -1), v).reshape(
                hq, d
            )
    return out


@pytest.mark.parametrize("kv_dtype", ["bf16", "fp8"])
@pytest.mark.parametrize("T", [4, 7])
def test_ring_read_matches_the_window_mask(kv_dtype, T):
    """`DSparkGQAWindowBlockAttention.prepare_ring` + the read IS the trained
    mask over the ring: TP8 shape (12 q / 2 kv heads, head_dim 64), W 2048,
    the ring of 2176 in 64-token pages. Anchors before the window, one whose
    window wraps the ring's end, one far past it, one whose ring misses keys
    (cut at a page boundary), and a pad row."""
    m = _ring_mod()
    torch.manual_seed(0)
    dev = torch.device("cuda")
    hkv, g, d, W = 2, 6, 64, 2048
    hq = hkv * g
    ring = m.DSparkWindowRing(
        layers=1,
        kv_heads=hkv,
        head_dim=d,
        draft_window=_window(W, T, 64),
        kv_dtype=torch.bfloat16,
    )
    R, E = ring.ring_tokens, ring.page_tokens
    anchors = [5, R * 3 + 30, 9000, 5000]
    slots = [3, 0, 2, 1]
    bs = len(anchors)
    n_slots = 5
    k_seq = [
        torch.randn(a + 1 + T, hkv, d, device=dev, dtype=torch.bfloat16)
        for a in anchors
    ]
    v_seq = [torch.randn_like(k) for k in k_seq]
    q = torch.randn((bs + 1) * T, hq, d, device=dev, dtype=torch.bfloat16)
    q[..., 0] += 4
    k_ring = torch.randn(n_slots, R, hkv, d, device=dev, dtype=torch.bfloat16) * 3
    v_ring = torch.randn_like(k_ring) * 3
    store = torch.full((n_slots * R + 1,), -1, dtype=torch.int32, device=dev)
    tags = store[: n_slots * R].view(n_slots, R)
    for b, (a, s) in enumerate(zip(anchors, slots)):
        k_seq[b][..., 0] -= 4
        hot = list(range(a + 1, a + 1 + T))
        hot += [p for p in range(a + 1 - W - 2, a + 1 + T - W + 2) if p >= 0]
        k_seq[b][hot, :, 0] += 8
        lo = max(0, a + 1 + T - R)
        pos = torch.arange(lo, a + 1 + T, device=dev)
        k_ring[s, pos % R] = k_seq[b][lo:]
        v_ring[s, pos % R] = v_seq[b][lo:]
        ctx = pos[pos <= a]
        tags[s, ctx % R] = ctx.to(torch.int32)
    # Request 3's ring lost everything before 4500 (inside its window).
    lost = torch.arange(5000 - W, 4500, device=dev)
    tags[slots[3], lost % R] = -1
    if kv_dtype == "fp8":
        from aiter import dtypes

        k_ring, v_ring = k_ring.to(dtypes.fp8), v_ring.to(dtypes.fp8)
        k_seq = [k.to(dtypes.fp8) for k in k_seq]
        v_seq = [v.to(dtypes.fp8) for v in v_seq]
    read = dba.DSparkGQAWindowBlockAttention(
        dev,
        max_bs=8,
        num_kv_heads=hkv,
        block_rows=T,
        head_size=d,
        page_tokens=E,
        kv_dtype=k_ring.dtype,
        softmax_scale=d**-0.5,
        window=W,
    )
    row_slots = torch.tensor(slots + [4], dtype=torch.int32, device=dev)
    anchors_t = torch.tensor(anchors + [0], device=dev)
    positions = anchors_t.view(-1, 1) + 1 + torch.arange(T, device=dev).view(1, T)
    avail = ring_ref.ring_window_avail(tags, row_slots, anchors_t, W)
    assert avail.tolist()[:bs] == [0, anchors[1] + 2 - W, 9002 - W, 4500]
    bslots = torch.empty(bs + 1, T, dtype=torch.int64, device=dev)
    read.prepare_ring(row_slots, anchors_t, positions, bslots, bs, tags, store)
    want = torch.tensor(slots, device=dev).view(-1, 1) * R + positions[:bs] % R
    assert torch.equal(bslots[:bs], want) and (bslots[bs] == -1).all()
    k_pages = k_ring.view(n_slots * ring.pages, E, hkv, d)
    v_pages = v_ring.view(n_slots * ring.pages, E, hkv, d)
    one = torch.ones(1, dtype=torch.float32, device=dev)
    q_ref = q.clone()
    o = read(q, k_pages, v_pages, one, one)
    # q is never quantized: the output stays bf16 and q is left as given.
    assert o.dtype == torch.bfloat16 and torch.equal(q, q_ref)
    o = o[: bs * T].float()
    assert torch.isfinite(o).all()
    starts = [0, 0, 0, -(-4500 // E) * E]
    ref = _ring_reference(
        q_ref[: bs * T], k_seq, v_seq, starts, anchors, T, W, d**-0.5, hkv
    )
    tol = 6e-2 if kv_dtype == "fp8" else 2.5e-2
    torch.testing.assert_close(o, ref, atol=tol, rtol=5e-2)


def test_the_cache_store_lands_each_row_at_its_ring_slot():
    """The layers' `reshape_and_cache_flash` over the ring's page view puts
    position p of slot s at ring row ``p % R`` of slot s."""
    m = _ring_mod()
    dev = torch.device("cuda")
    ring = m.DSparkWindowRing(
        layers=2,
        kv_heads=2,
        head_dim=64,
        draft_window=_window(2048, 4, 64),
        kv_dtype=torch.bfloat16,
    )
    R, n_slots = ring.ring_tokens, 3
    kv = torch.zeros(4, n_slots, R, 2, 64, device=dev, dtype=torch.bfloat16)
    k_cache, v_cache = ring.kv_page_view(kv, 1)
    pos = torch.tensor([0, 63, 64, R - 1, R, 3 * R + 7], device=dev)
    slot = torch.tensor([1, 1, 2, 0, 0, 2], device=dev)
    k = torch.randn(len(pos), 2, 64, device=dev, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    one = torch.ones(1, dtype=torch.float32, device=dev)
    aiter.reshape_and_cache_flash(
        k, v, k_cache, v_cache, slot * R + pos % R, "auto", one, one
    )
    for i in range(len(pos)):
        s, r = int(slot[i]), int(pos[i]) % R
        assert torch.equal(kv[2, s, r], k[i]), i
        assert torch.equal(kv[3, s, r], v[i]), i
    # Layer 0's planes and the untouched rows stay zero.
    assert kv[:2].eq(0).all()
    assert int(kv[2].ne(0).any(-1).any(-1).sum()) == len(pos)
