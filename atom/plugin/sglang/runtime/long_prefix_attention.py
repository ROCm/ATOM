# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MI308X BF16 sparse attention for single-request continuation prefill chunks."""

from functools import wraps

import torch
import triton
import triton.language as tl
from sglang.srt.model_executor.forward_batch_info import ForwardMode

from atom.model_ops.v4_kernels import paged_2src
from atom.model_ops.v4_kernels.pool_index import row_offset
from atom.plugin.sglang.runtime.context import get_current_forward_batch

# Match the paged two-source kernel's 32-key reduction order and MI308X launch
# settings. The continuation-prefill replay used 4K/6K/8K query rows, 16 heads
# of width 512, with up to 512 prefix and 128 window slots per row.
_KEY_TILE = 32
_NUM_WARPS = 4
_NUM_STAGES = 1
_WAVES_PER_EU = 2


@triton.jit
def _rounded_fp32(value):
    # Materialize the FP32 product before subtraction in the softmax.
    # The deployed masked kernel rounds both score and sink at this point.
    return tl.inline_asm_elementwise(
        "v_mov_b32 $0, $1",
        constraints="=v,v",
        args=[value],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _update(q, kv, valid, scale: tl.constexpr, m_i, l_i, acc, masked: tl.constexpr):
    scores = _rounded_fp32(tl.dot(q, tl.trans(kv)) * scale)
    if masked:
        scores = tl.where(valid[None, :], scores, -3.4028234663852886e38)
    m_new = tl.maximum(m_i, tl.max(scores, axis=1))
    alpha = tl.exp2(m_i - m_new)
    p = tl.exp2(scores - m_new[:, None])
    if masked:
        p = tl.where(valid[None, :], p, 0.0)
    l_new = l_i * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + tl.dot(p.to(kv.dtype), kv)
    return m_new, l_new, acc


@triton.jit
def _masked_source(
    q,
    source,
    indices,
    start,
    end,
    capacity,
    stride_r: tl.constexpr,
    stride_d: tl.constexpr,
    scale: tl.constexpr,
    m,
    l,
    acc,
    tile: tl.constexpr,
):
    k = tl.arange(0, tile)
    d = tl.arange(0, 512)
    for offset in tl.range(0, end - start, tile):
        within = offset + k < end - start
        slots = tl.load(indices + start + offset + k, mask=within, other=-1)
        valid = within & (slots >= 0) & (slots < capacity)
        slots = tl.where(valid, slots, 0)
        kv = tl.load(
            source + row_offset(slots, stride_r)[:, None] + d[None, :] * stride_d,
            mask=valid[:, None],
            other=0.0,
        )
        m, l, acc = _update(q, kv, valid, scale, m, l, acc, True)
    return m, l, acc


@triton.jit
def attention(
    q_ptr,
    pool,
    prefix,
    pp,
    ring,
    window,
    wp,
    sink_ptr,
    out_ptr,
    pool_rows,
    ring_rows,
    qr: tl.constexpr,
    qh: tl.constexpr,
    qd: tl.constexpr,
    pr: tl.constexpr,
    pd: tl.constexpr,
    wr: tl.constexpr,
    wd: tl.constexpr,
    yr: tl.constexpr,
    yh: tl.constexpr,
    yd: tl.constexpr,
    scale: tl.constexpr,
    tile: tl.constexpr,
):
    t = tl.program_id(0)
    p0 = tl.load(pp + t)
    p1 = tl.load(pp + t + 1)
    w0 = tl.load(wp + t)
    w1 = tl.load(wp + t + 1)
    h = tl.arange(0, 16)
    d = tl.arange(0, 512)
    k = tl.arange(0, tile)
    q = tl.load(q_ptr + t * qr + h[:, None] * qh + d[None, :] * qd)
    row_max = tl.full((16,), -3.4028234663852886e38, tl.float32)
    normalizer = tl.zeros((16,), tl.float32)
    acc = tl.zeros((16, 512), tl.float32)
    complete = (p1 - p0 == 512) & (w1 - w0 == 128)
    if complete:
        pslots = tl.load(prefix + p0 + tl.arange(0, 512))
        wslots = tl.load(window + w0 + tl.arange(0, 128))
        complete = (tl.min(pslots, 0) >= 0) & (tl.max(pslots, 0) < pool_rows)
        complete &= (tl.min(wslots, 0) >= 0) & (tl.max(wslots, 0) < ring_rows)
    if complete:
        for start in tl.range(0, 512, tile, loop_unroll_factor=1):
            slots = tl.load(prefix + p0 + start + k)
            kv = tl.load(pool + row_offset(slots, pr)[:, None] + d[None, :] * pd)
            row_max, normalizer, acc = _update(
                q, kv, True, scale * 1.4426950408889634, row_max, normalizer, acc, False
            )
        for start in tl.range(0, 128, tile, loop_unroll_factor=1):
            slots = tl.load(window + w0 + start + k)
            kv = tl.load(ring + row_offset(slots, wr)[:, None] + d[None, :] * wd)
            row_max, normalizer, acc = _update(
                q, kv, True, scale * 1.4426950408889634, row_max, normalizer, acc, False
            )
    else:
        row_max, normalizer, acc = _masked_source(
            q,
            pool,
            prefix,
            p0,
            p1,
            pool_rows,
            pr,
            pd,
            scale * 1.4426950408889634,
            row_max,
            normalizer,
            acc,
            tile,
        )
        row_max, normalizer, acc = _masked_source(
            q,
            ring,
            window,
            w0,
            w1,
            ring_rows,
            wr,
            wd,
            scale * 1.4426950408889634,
            row_max,
            normalizer,
            acc,
            tile,
        )
    sink = tl.load(sink_ptr + h).to(tl.float32) * 1.4426950408889634
    sink = _rounded_fp32(sink)
    m_final = tl.maximum(row_max, sink)
    alpha = tl.exp2(row_max - m_final)
    l_final = normalizer * alpha + tl.exp2(sink - m_final)
    denom = tl.maximum(l_final, 1.0e-30)
    result = tl.where(
        l_final[:, None] > 0.0, (acc * alpha[:, None]) / denom[:, None], 0.0
    )
    tl.store(out_ptr + t * yr + h[:, None] * yh + d[None, :] * yd, result)


def _launch(args, out):
    q, pool, prefix, pp, ring, window, wp, sink, scale = args
    return attention[(len(q), 1)](
        q,
        pool,
        prefix,
        pp,
        ring,
        window,
        wp,
        sink,
        out,
        len(pool),
        len(ring),
        *q.stride(),
        *pool.stride(),
        *ring.stride(),
        *out.stride(),
        float(scale),
        _KEY_TILE,
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
        waves_per_eu=_WAVES_PER_EU,
    )


def mark_long_prefix_batch(batch):
    prefix = getattr(batch, "extend_prefix_lens_cpu", None)
    batch._atom_v41_long_prefix = (
        getattr(batch, "forward_mode", None) == ForwardMode.EXTEND
        and getattr(batch, "batch_size", None) == 1
        and isinstance(prefix, (list, tuple))
        and len(prefix) == 1
        and prefix[0] >= 8192
    )


def install_long_prefix_attention():
    original = paged_2src._sparse_attn_v4_paged_2src_triton
    if getattr(original, "_atom_v41_long_prefix", False):
        return
    if paged_2src.get_gfx_runtime() != "gfx942" or paged_2src._cu_count() != 80:
        return
    from aiter.jit.utils import chip_info

    get_num_xcds = getattr(chip_info, "get_num_xcds", None)
    if get_num_xcds is None or get_num_xcds(default=0) != 4:
        return

    @wraps(original)
    def attend(
        q,
        unified_kv,
        kv_indices_prefix,
        kv_indptr_prefix,
        kv,
        kv_indices_extend,
        kv_indptr_extend,
        attn_sink,
        softmax_scale,
        out=None,
    ):
        args = (
            q,
            unified_kv,
            kv_indices_prefix,
            kv_indptr_prefix,
            kv,
            kv_indices_extend,
            kv_indptr_extend,
            attn_sink,
            softmax_scale,
        )
        rows = q.shape[0]
        if not 3072 < rows <= 8192 or not getattr(
            get_current_forward_batch(), "_atom_v41_long_prefix", False
        ):
            return original(*args, out=out)
        indices = (
            kv_indices_prefix,
            kv_indptr_prefix,
            kv_indices_extend,
            kv_indptr_extend,
        )
        if (
            q.ndim != 3
            or q.shape[1:] != (16, 512)
            or q.dtype != torch.bfloat16
            or not q.is_cuda
            or torch.cuda.is_current_stream_capturing()
            or out is None
            or out.shape != q.shape
            or not out.is_contiguous()
            or not all(
                v.device == q.device for v in (out, unified_kv, kv, attn_sink, *indices)
            )
            or not all(v.dtype == q.dtype for v in (unified_kv, kv, out))
            or any(v.ndim != 2 or v.shape[1] != 512 for v in (unified_kv, kv))
            or attn_sink.ndim != 1
            or attn_sink.numel() != 16
            or not attn_sink.is_contiguous()
            or any(
                v.ndim != 1 or v.dtype not in (torch.int32, torch.int64)
                for v in indices
            )
            or kv_indices_prefix.numel() <= 16 * rows
            or kv_indptr_prefix.numel() != rows + 1
            or kv_indptr_extend.numel() != rows + 1
        ):
            return original(*args, out=out)
        prefix, pp, window, wp = (v.contiguous() for v in indices)
        _launch(
            (q, unified_kv, prefix, pp, kv, window, wp, attn_sink, softmax_scale), out
        )
        return out

    attend._atom_v41_long_prefix = True
    paged_2src._sparse_attn_v4_paged_2src_triton = attend
