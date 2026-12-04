# SPDX-License-Identifier: MIT
"""Windowed, bidirectional DFlash2 attention over committed pages and a local block."""

import torch
import triton
import triton.language as tl


@triton.jit
def _attend(
    Q,
    K,
    V,
    KC,
    VC,
    POS,
    TABLE,
    OUT,
    QS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    CS: tl.constexpr,
    TS: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    T: tl.constexpr,
    PAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    SCALE: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    b = tl.program_id(0)
    hk = tl.program_id(1)
    rows = tl.program_id(2) * M + tl.arange(0, M)
    group: tl.constexpr = HQ // HK
    row = rows // group
    head = hk * group + rows % group
    feat = tl.arange(0, D)
    qt = (b * T + row)[:, None]
    q = tl.load(
        Q + qt * QS + head[:, None] * D + feat[None, :],
        mask=row[:, None] < T,
        other=0.0,
    )
    # All T block rows are visible even if the scheduler's last page ends
    # inside the block. Keep these transient K/V out of the committed cache.
    col = tl.arange(0, N)
    local = (b * T + col)[:, None]
    k = tl.load(K + local * KS + hk * D + feat[None, :], col[:, None] < T, 0.0)
    v = tl.load(V + local * VS + hk * D + feat[None, :], col[:, None] < T, 0.0)
    scores = tl.dot(q, tl.trans(k)) * SCALE
    scores = tl.where(col[None, :] < T, scores, -float("inf"))
    peak = tl.max(scores, 1)
    p = tl.exp2(scores - peak[:, None])
    denom = tl.sum(p, 1)
    acc = tl.dot(p.to(v.dtype), v)
    prefix = tl.load(POS + b * T).to(tl.int32)
    start = tl.maximum(0, prefix - WINDOW + 1)
    for off in range(start, prefix, N):
        pos = off + col
        page = tl.load(TABLE + b * TS + pos // PAGE, pos < prefix, 0).to(tl.int64)
        idx = page * CS + ((pos % PAGE) * HK + hk) * D
        k = tl.load(KC + idx[:, None] + feat[None, :], pos[:, None] < prefix, 0.0)
        v = tl.load(VC + idx[:, None] + feat[None, :], pos[:, None] < prefix, 0.0)
        scores = tl.dot(q, tl.trans(k)) * SCALE
        visible = (pos[None, :] < prefix) & (
            pos[None, :] > prefix + row[:, None] - WINDOW
        )
        scores = tl.where(visible, scores, -float("inf"))
        new_peak = tl.maximum(peak, tl.max(scores, 1))
        alpha = tl.exp2(peak - new_peak)
        p = tl.exp2(scores - new_peak[:, None])
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        denom = denom * alpha + tl.sum(p, 1)
        peak = new_peak
    tl.store(
        OUT + (qt * HQ + head[:, None]) * D + feat[None, :],
        acc / denom[:, None],
        row[:, None] < T,
    )


def block_attention(q, k, v, k_cache, v_cache, positions, tables, rows, window):
    """Q/K/V are [batch * rows, heads, dim]; the caches use FLASH page order."""
    n, hq, d = q.shape
    hk = k.shape[1]
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    m = 32
    _attend[(n // rows, hk, triton.cdiv(rows * (hq // hk), m))](
        q,
        k,
        v,
        k_cache,
        v_cache,
        positions,
        tables,
        out,
        q.stride(0),
        k.stride(0),
        v.stride(0),
        k_cache.stride(0),
        tables.stride(0),
        hq,
        hk,
        d,
        rows,
        k_cache.shape[1],
        window,
        d**-0.5 * 1.4426950408889634,
        m,
        max(32, triton.next_power_of_2(rows)),
    )
    return out
