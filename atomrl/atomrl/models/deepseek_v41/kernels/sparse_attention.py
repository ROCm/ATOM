# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DeepSeek-V4.1's shared-KV sparse attention as fused Triton kernels, forward and backward.

`sparse_attention(q, kv, attn_sink, topk_idxs, softmax_scale)` has the semantics of
`ops.sparse_attention`: q [B, S, H, D], kv [B, N, D] (each row both key and value), attn_sink [H]
(an fp32 logit, unscaled), topk_idxs [B, S, T] int with -1 for an empty slot. A query attends to
the kv rows its own row of `topk_idxs` names plus the sink; a slot named twice counts twice; a row
with no valid slot outputs 0.

Forward: a program per (query, block of heads) gathers the query's rows block by block, keeps an
online softmax in fp32 with the sink as one more logit, rounds P to the input dtype for P.V
(accumulated in fp32), and saves each (query, head)'s log-sum-exp.

Backward: a program per (query, block of heads) recomputes P from that log-sum-exp and writes the
query's dq. Each (query, slot)'s kv gradient -- as key and as value, over all heads -- is written
to its own fp32 row; the rows are put in kv-row order by a stable sort of the slot indices and
summed one kv row at a time in that order, so the result does not depend on scheduling.
d(attn_sink) is summed over the queries outside the kernel.
"""

import torch
import triton
import triton.language as tl

# Launch configurations, (BLOCK_H, BLOCK_T, num_warps, waves_per_eu), the fastest of a sweep on
# MI355X at the trainer's shape (H 64, D 512, 640 slots, 4K queries;
# dsv41_lora_rl/kernels/tune_sparse_attention.py). All 64 heads in one program read a query's
# rows once.
FORWARD_CONFIG = (64, 16, 4, 2)
DQ_CONFIG = (64, 16, 4, 1)
DKV_CONFIG = (64, 32, 4, 1)
# "fused": one backward kernel, each block of heads adding its own kv gradient (an atomic add per
# slot and head block). "split": dq in one kernel, the kv gradient in another that runs every head
# block of a slot block before its one atomic add, at the price of recomputing P. "sorted": as
# "split", but each (query, slot)'s kv gradient is written out, sorted by kv row and summed a row
# at a time in a fixed order: no atomics, and deterministic.
BACKWARD = "sorted"
# Queries whose kv gradients "sorted" writes out at once: [chunk * slots, D] fp32.
DKV_QUERY_CHUNK = 1024
# "sorted"'s per-(query, slot) kernel: (BLOCK_H, BLOCK_T, slots a program, num_warps,
# waves_per_eu). With every head in one block, a program reads its query's q and dO once for all
# its slots.
PARTS_CONFIG = (64, 16, 640, 4, 1)
# BF16 halves the buffer's traffic (5.87 -> 5.33 ms forward + backward at the trainer's shape) at
# one more rounding per (query, slot): dkv's error against fp32 rose from 2.2e-3 to 2.8e-3.
PARTS_DTYPE = torch.float32
REDUCE_CONFIG = (64, 128, 8)  # (rows a step, BLOCK_D, num_warps)


@triton.jit
def _forward_kernel(
    q_ptr,  # [B*S, H, D]
    kv_ptr,  # [B, N, D]
    idx_ptr,  # [B*S, T] int32
    sink_ptr,  # [H] fp32
    out_ptr,  # [B*S, H, D]
    lse_ptr,  # [B*S, H] fp32
    S,
    N,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    scale,
    BLOCK_H: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    query = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    batch = query // S
    d = tl.arange(0, D)
    h_mask = heads < H

    rows_q = (query * H + heads)[:, None] * D + d[None, :]
    q = tl.load(q_ptr + rows_q, mask=h_mask[:, None], other=0.0)
    qk_scale = scale * 1.4426950408889634

    m_i = tl.full((BLOCK_H,), -3.4028234663852886e38, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, D), dtype=tl.float32)
    kv_base = kv_ptr + batch * N * D
    for start in range(0, T, BLOCK_T):
        t = start + tl.arange(0, BLOCK_T)
        slot = tl.load(idx_ptr + query * T + t, mask=t < T, other=-1)
        valid = slot >= 0
        kv = tl.load(
            kv_base + tl.maximum(slot, 0).to(tl.int64)[:, None] * D + d[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        live = h_mask[:, None] & valid[None, :]
        scores = tl.where(
            live, tl.dot(q, tl.trans(kv)) * qk_scale, -3.4028234663852886e38
        )
        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.where(live, tl.exp2(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(kv.dtype), kv)
        m_i = m_new

    sink = (
        tl.load(sink_ptr + heads, mask=h_mask, other=0.0).to(tl.float32)
        * 1.4426950408889634
    )
    m_final = tl.maximum(m_i, sink)
    alpha = tl.exp2(m_i - m_final)
    l_final = l_i * alpha + tl.exp2(sink - m_final)
    out = acc * (alpha / l_final)[:, None]
    tl.store(out_ptr + rows_q, out.to(out_ptr.dtype.element_ty), mask=h_mask[:, None])
    lse = (m_final + tl.log2(l_final)) * 0.6931471805599453
    tl.store(lse_ptr + query * H + heads, lse, mask=h_mask)


@triton.jit
def _backward_kernel(
    q_ptr,  # [B*S, H, D]
    kv_ptr,  # [B, N, D]
    idx_ptr,  # [B*S, T] int32
    sink_ptr,  # [H] fp32
    out_ptr,  # [B*S, H, D]
    dout_ptr,  # [B*S, H, D]
    lse_ptr,  # [B*S, H] fp32
    dq_ptr,  # [B*S, H, D]
    dkv_ptr,  # [B, N, D] fp32, accumulated
    dsink_ptr,  # [B*S, H] fp32, a query's share
    S,
    N,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    scale,
    BLOCK_H: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    query = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    batch = query // S
    d = tl.arange(0, D)
    h_mask = heads < H

    rows_q = (query * H + heads)[:, None] * D + d[None, :]
    q = tl.load(q_ptr + rows_q, mask=h_mask[:, None], other=0.0)
    do = tl.load(dout_ptr + rows_q, mask=h_mask[:, None], other=0.0)
    o = tl.load(out_ptr + rows_q, mask=h_mask[:, None], other=0.0)
    delta = tl.sum(do.to(tl.float32) * o.to(tl.float32), axis=1)
    lse = tl.load(lse_ptr + query * H + heads, mask=h_mask, other=0.0)

    dq = tl.zeros((BLOCK_H, D), dtype=tl.float32)
    kv_base = kv_ptr + batch * N * D
    dkv_base = dkv_ptr + batch * N * D
    for start in range(0, T, BLOCK_T):
        t = start + tl.arange(0, BLOCK_T)
        slot = tl.load(idx_ptr + query * T + t, mask=t < T, other=-1)
        valid = slot >= 0
        rows = tl.maximum(slot, 0).to(tl.int64)[:, None] * D + d[None, :]
        kv = tl.load(kv_base + rows, mask=valid[:, None], other=0.0)
        live = h_mask[:, None] & valid[None, :]
        p = tl.where(live, tl.exp(tl.dot(q, tl.trans(kv)) * scale - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(kv))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(kv.dtype), kv)
        # As key (scale * ds.T @ q) and as value (p.T @ dO), over this block's heads.
        dkv = tl.dot(tl.trans((ds * scale).to(q.dtype)), q) + tl.dot(
            tl.trans(p.to(do.dtype)), do
        )
        tl.atomic_add(dkv_base + rows, dkv, mask=valid[:, None])

    tl.store(
        dq_ptr + rows_q, (dq * scale).to(dq_ptr.dtype.element_ty), mask=h_mask[:, None]
    )
    sink = tl.load(sink_ptr + heads, mask=h_mask, other=0.0).to(tl.float32)
    tl.store(dsink_ptr + query * H + heads, -tl.exp(sink - lse) * delta, mask=h_mask)


@triton.jit
def _backward_dq_kernel(
    q_ptr,  # [B*S, H, D]
    kv_ptr,  # [B, N, D]
    idx_ptr,  # [B*S, T] int32
    sink_ptr,  # [H] fp32
    out_ptr,  # [B*S, H, D]
    dout_ptr,  # [B*S, H, D]
    lse_ptr,  # [B*S, H] fp32
    delta_ptr,  # [B*S, H] fp32, written: rowsum(dO * O)
    dq_ptr,  # [B*S, H, D]
    dsink_ptr,  # [B*S, H] fp32, a query's share
    S,
    N,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    scale,
    BLOCK_H: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    query = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    batch = query // S
    d = tl.arange(0, D)
    h_mask = heads < H

    rows_q = (query * H + heads)[:, None] * D + d[None, :]
    q = tl.load(q_ptr + rows_q, mask=h_mask[:, None], other=0.0)
    do = tl.load(dout_ptr + rows_q, mask=h_mask[:, None], other=0.0)
    o = tl.load(out_ptr + rows_q, mask=h_mask[:, None], other=0.0)
    delta = tl.sum(do.to(tl.float32) * o.to(tl.float32), axis=1)
    tl.store(delta_ptr + query * H + heads, delta, mask=h_mask)
    lse = tl.load(lse_ptr + query * H + heads, mask=h_mask, other=0.0)

    dq = tl.zeros((BLOCK_H, D), dtype=tl.float32)
    kv_base = kv_ptr + batch * N * D
    for start in range(0, T, BLOCK_T):
        t = start + tl.arange(0, BLOCK_T)
        slot = tl.load(idx_ptr + query * T + t, mask=t < T, other=-1)
        valid = slot >= 0
        kv = tl.load(
            kv_base + tl.maximum(slot, 0).to(tl.int64)[:, None] * D + d[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        live = h_mask[:, None] & valid[None, :]
        p = tl.where(live, tl.exp(tl.dot(q, tl.trans(kv)) * scale - lse[:, None]), 0.0)
        ds = p * (tl.dot(do, tl.trans(kv)) - delta[:, None])
        dq += tl.dot(ds.to(kv.dtype), kv)

    tl.store(
        dq_ptr + rows_q, (dq * scale).to(dq_ptr.dtype.element_ty), mask=h_mask[:, None]
    )
    sink = tl.load(sink_ptr + heads, mask=h_mask, other=0.0).to(tl.float32)
    tl.store(dsink_ptr + query * H + heads, -tl.exp(sink - lse) * delta, mask=h_mask)


@triton.jit
def _backward_dkv_kernel(
    q_ptr,  # [B*S, H, D]
    kv_ptr,  # [B, N, D]
    idx_ptr,  # [B*S, T] int32
    dout_ptr,  # [B*S, H, D]
    lse_ptr,  # [B*S, H] fp32
    delta_ptr,  # [B*S, H] fp32
    dkv_ptr,  # [B, N, D] fp32, accumulated
    S,
    N,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    scale,
    BLOCK_H: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    query = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1) * BLOCK_T + tl.arange(0, BLOCK_T)
    batch = query // S
    d = tl.arange(0, D)

    slot = tl.load(idx_ptr + query * T + t, mask=t < T, other=-1)
    valid = slot >= 0
    rows = tl.maximum(slot, 0).to(tl.int64)[:, None] * D + d[None, :]
    kv = tl.load(kv_ptr + batch * N * D + rows, mask=valid[:, None], other=0.0)
    dkv = tl.zeros((BLOCK_T, D), dtype=tl.float32)
    for h0 in range(0, H, BLOCK_H):
        heads = h0 + tl.arange(0, BLOCK_H)
        h_mask = heads < H
        rows_q = (query * H + heads)[:, None] * D + d[None, :]
        q = tl.load(q_ptr + rows_q, mask=h_mask[:, None], other=0.0)
        do = tl.load(dout_ptr + rows_q, mask=h_mask[:, None], other=0.0)
        lse = tl.load(lse_ptr + query * H + heads, mask=h_mask, other=0.0)
        delta = tl.load(delta_ptr + query * H + heads, mask=h_mask, other=0.0)
        live = h_mask[:, None] & valid[None, :]
        p = tl.where(live, tl.exp(tl.dot(q, tl.trans(kv)) * scale - lse[:, None]), 0.0)
        ds = p * (tl.dot(do, tl.trans(kv)) - delta[:, None])
        # As key (scale * ds.T @ q) and as value (p.T @ dO).
        dkv += tl.dot(tl.trans((ds * scale).to(q.dtype)), q) + tl.dot(
            tl.trans(p.to(do.dtype)), do
        )
    tl.atomic_add(dkv_ptr + batch * N * D + rows, dkv, mask=valid[:, None])


@triton.jit
def _kv_grad(q, do, lse, delta, kv, live, scale):
    """A block of heads' gradient for a block of kv rows, as key (scale * ds.T @ q) and as value
    (p.T @ dO)."""
    p = tl.where(live, tl.exp(tl.dot(q, tl.trans(kv)) * scale - lse[:, None]), 0.0)
    ds = p * (tl.dot(do, tl.trans(kv)) - delta[:, None])
    return tl.dot(tl.trans((ds * scale).to(q.dtype)), q) + tl.dot(
        tl.trans(p.to(do.dtype)), do
    )


@triton.jit
def _backward_dkv_parts_kernel(
    q_ptr,  # [B*S, H, D]
    kv_ptr,  # [B, N, D]
    idx_ptr,  # [B*S, T] int32
    dout_ptr,  # [B*S, H, D]
    lse_ptr,  # [B*S, H] fp32
    delta_ptr,  # [B*S, H] fp32
    parts_ptr,  # [chunk * T, D] fp32: each (query, slot)'s kv gradient
    first,  # the chunk's first query
    S,
    N,
    T,
    SPAN,  # slots a program, a multiple of BLOCK_T
    H: tl.constexpr,
    D: tl.constexpr,
    scale,
    BLOCK_H: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    local = tl.program_id(0).to(tl.int64)
    query = first + local
    batch = query // S
    d = tl.arange(0, D)
    t_begin = tl.program_id(1) * SPAN
    t_end = tl.minimum(t_begin + SPAN, T)
    if BLOCK_H >= H:
        heads = tl.arange(0, BLOCK_H)
        h_mask = heads < H
        rows_q = (query * H + heads)[:, None] * D + d[None, :]
        q = tl.load(q_ptr + rows_q, mask=h_mask[:, None], other=0.0)
        do = tl.load(dout_ptr + rows_q, mask=h_mask[:, None], other=0.0)
        lse = tl.load(lse_ptr + query * H + heads, mask=h_mask, other=0.0)
        delta = tl.load(delta_ptr + query * H + heads, mask=h_mask, other=0.0)
    for t0 in range(t_begin, t_end, BLOCK_T):
        t = t0 + tl.arange(0, BLOCK_T)
        slot = tl.load(idx_ptr + query * T + t, mask=t < t_end, other=-1)
        valid = slot >= 0
        kv = tl.load(
            kv_ptr
            + batch * N * D
            + tl.maximum(slot, 0).to(tl.int64)[:, None] * D
            + d[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        if BLOCK_H >= H:
            dkv = _kv_grad(
                q, do, lse, delta, kv, h_mask[:, None] & valid[None, :], scale
            )
        else:
            dkv = tl.zeros((BLOCK_T, D), dtype=tl.float32)
            for h0 in range(0, H, BLOCK_H):
                heads = h0 + tl.arange(0, BLOCK_H)
                h_mask = heads < H
                rows_q = (query * H + heads)[:, None] * D + d[None, :]
                dkv += _kv_grad(
                    tl.load(q_ptr + rows_q, mask=h_mask[:, None], other=0.0),
                    tl.load(dout_ptr + rows_q, mask=h_mask[:, None], other=0.0),
                    tl.load(lse_ptr + query * H + heads, mask=h_mask, other=0.0),
                    tl.load(delta_ptr + query * H + heads, mask=h_mask, other=0.0),
                    kv,
                    h_mask[:, None] & valid[None, :],
                    scale,
                )
        entry = local * T + t.to(tl.int64)
        tl.store(
            parts_ptr + entry[:, None] * D + d[None, :],
            dkv.to(parts_ptr.dtype.element_ty),
            mask=(t < t_end)[:, None],
        )


@triton.jit
def _sum_rows_kernel(
    parts_ptr,  # [entries, D] fp32
    order_ptr,  # [entries] int64: the entries by kv row
    starts_ptr,  # [rows + 1] int64: each row's run in `order`
    dkv_ptr,  # [rows, D] fp32, added to
    D: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d < D
    begin = tl.load(starts_ptr + row)
    end = tl.load(starts_ptr + row + 1)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for e0 in range(begin, end, BLOCK_E):
        e = e0 + tl.arange(0, BLOCK_E)
        entry = tl.load(order_ptr + e, mask=e < end, other=0)
        part = tl.load(
            parts_ptr + entry[:, None] * D + d[None, :],
            mask=(e < end)[:, None] & d_mask[None, :],
            other=0.0,
        )
        acc += tl.sum(part.to(tl.float32), axis=0)
    out = dkv_ptr + row * D + d
    tl.store(out, tl.load(out, mask=d_mask, other=0.0) + acc, mask=d_mask)


def _sorted_dkv(q, kv, idx, dout, lse, delta, dkv, softmax_scale):
    """`dkv` += every (query, slot)'s kv gradient, summed a kv row at a time in a fixed order."""
    b, s, h, d = q.shape
    n, t = kv.shape[1], idx.shape[-1]
    rows = b * n
    block_h, block_t, span, warps, waves = PARTS_CONFIG
    block_e, block_d, reduce_warps = REDUCE_CONFIG
    # The sort's cost grows with the key's width; the largest key is `rows`, the empty slots' row.
    key_dtype = torch.int16 if rows < 2**15 else torch.int32
    batch = (
        torch.arange(b * s, device=q.device).div(s, rounding_mode="floor").view(-1, 1)
    )
    flat = dkv.view(rows, d)
    for first in range(0, b * s, DKV_QUERY_CHUNK):
        count = min(DKV_QUERY_CHUNK, b * s - first)
        parts = torch.empty(count * t, d, device=q.device, dtype=PARTS_DTYPE)
        _backward_dkv_parts_kernel[(count, triton.cdiv(t, span))](
            q,
            kv,
            idx,
            dout,
            lse,
            delta,
            parts,
            first,
            s,
            n,
            t,
            span,
            h,
            d,
            float(softmax_scale),
            BLOCK_H=block_h,
            BLOCK_T=block_t,
            num_warps=warps,
            waves_per_eu=waves,
        )
        slots = idx.view(b * s, t)[first : first + count].long()
        keys = torch.where(
            slots >= 0, batch[first : first + count] * n + slots, rows
        ).view(-1)
        order = torch.argsort(keys.to(key_dtype), stable=True)
        starts = torch.zeros(rows + 2, device=q.device, dtype=torch.int64)
        starts[1:] = torch.bincount(keys, minlength=rows + 1).cumsum(0)
        _sum_rows_kernel[(rows, triton.cdiv(d, block_d))](
            parts,
            order,
            starts,
            flat,
            d,
            BLOCK_E=block_e,
            BLOCK_D=block_d,
            num_warps=reduce_warps,
        )


def _check(q, kv, attn_sink, topk_idxs):
    b, s, h, d = q.shape
    if kv.dim() != 3 or kv.shape[0] != b or kv.shape[2] != d:
        raise ValueError(f"kv {tuple(kv.shape)} does not match q {tuple(q.shape)}")
    if topk_idxs.shape[:2] != (b, s):
        raise ValueError(
            f"topk_idxs {tuple(topk_idxs.shape)} does not match q {tuple(q.shape)}"
        )
    if attn_sink.shape != (h,):
        raise ValueError(
            f"attn_sink {tuple(attn_sink.shape)} is not one logit per head ({h})"
        )
    if d & (d - 1):
        raise ValueError(f"head dim {d} is not a power of two")


def _forward(q, kv, attn_sink, idx, softmax_scale):
    b, s, h, d = q.shape
    out = torch.empty_like(q)
    lse = torch.empty(b * s, h, device=q.device, dtype=torch.float32)
    block_h, block_t, warps, waves = FORWARD_CONFIG
    _forward_kernel[(b * s, triton.cdiv(h, block_h))](
        q,
        kv,
        idx,
        attn_sink,
        out,
        lse,
        s,
        kv.shape[1],
        idx.shape[-1],
        h,
        d,
        float(softmax_scale),
        BLOCK_H=block_h,
        BLOCK_T=block_t,
        num_warps=warps,
        waves_per_eu=waves,
    )
    return out, lse


def _backward(q, kv, attn_sink, idx, out, lse, dout, softmax_scale):
    b, s, h, d = q.shape
    dq = torch.empty_like(q)
    dkv = torch.zeros(kv.shape, device=kv.device, dtype=torch.float32)
    dsink = torch.empty(b * s, h, device=q.device, dtype=torch.float32)
    n, t = kv.shape[1], idx.shape[-1]
    if BACKWARD in ("split", "sorted"):
        delta = torch.empty(b * s, h, device=q.device, dtype=torch.float32)
        block_h, block_t, warps, waves = DQ_CONFIG
        _backward_dq_kernel[(b * s, triton.cdiv(h, block_h))](
            q,
            kv,
            idx,
            attn_sink,
            out,
            dout,
            lse,
            delta,
            dq,
            dsink,
            s,
            n,
            t,
            h,
            d,
            float(softmax_scale),
            BLOCK_H=block_h,
            BLOCK_T=block_t,
            num_warps=warps,
            waves_per_eu=waves,
        )
        if BACKWARD == "sorted":
            _sorted_dkv(q, kv, idx, dout, lse, delta, dkv, softmax_scale)
            return dq, dkv, dsink.sum(0)
        block_h, block_t, warps, waves = DKV_CONFIG
        _backward_dkv_kernel[(b * s, triton.cdiv(t, block_t))](
            q,
            kv,
            idx,
            dout,
            lse,
            delta,
            dkv,
            s,
            n,
            t,
            h,
            d,
            float(softmax_scale),
            BLOCK_H=block_h,
            BLOCK_T=block_t,
            num_warps=warps,
            waves_per_eu=waves,
        )
        return dq, dkv, dsink.sum(0)
    block_h, block_t, warps, waves = DQ_CONFIG
    _backward_kernel[(b * s, triton.cdiv(h, block_h))](
        q,
        kv,
        idx,
        attn_sink,
        out,
        dout,
        lse,
        dq,
        dkv,
        dsink,
        s,
        n,
        t,
        h,
        d,
        float(softmax_scale),
        BLOCK_H=block_h,
        BLOCK_T=block_t,
        num_warps=warps,
        waves_per_eu=waves,
    )
    return dq, dkv, dsink.sum(0)


class _SparseAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kv, attn_sink, topk_idxs, softmax_scale):
        q, kv = q.contiguous(), kv.contiguous()
        sink = attn_sink.float().contiguous()
        idx = topk_idxs.to(torch.int32).contiguous()
        out, lse = _forward(q, kv, sink, idx, softmax_scale)
        ctx.save_for_backward(q, kv, sink, idx, out, lse)
        ctx.softmax_scale = softmax_scale
        ctx.sink_dtype = attn_sink.dtype
        return out

    @staticmethod
    def backward(ctx, dout):
        q, kv, sink, idx, out, lse = ctx.saved_tensors
        dq, dkv, dsink = _backward(
            q, kv, sink, idx, out, lse, dout.contiguous(), ctx.softmax_scale
        )
        return dq, dkv.to(kv.dtype), dsink.to(ctx.sink_dtype), None, None


def sparse_attention(q, kv, attn_sink, topk_idxs, softmax_scale):
    """`ops.sparse_attention` through the fused kernels (see the module docstring)."""
    _check(q, kv, attn_sink, topk_idxs)
    return _SparseAttention.apply(q, kv, attn_sink, topk_idxs, softmax_scale)
