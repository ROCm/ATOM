# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# Adapted from TokenSpeed's gfx950 QSA sparse attention
# (tokenspeed-kernel-amd 0.1.4.post20261130,
# tokenspeed_kernel_amd/ops/gfx950/attention/qsa/sparse_attention.py),
# Copyright (c) 2026 LightSeek Foundation, MIT licensed:
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""QSA sparse paged GQA for gfx950 in Gluon (one-wave workgroups).

Same contract as ``qsa.qsa_sparse_paged_gqa``: every query row attends to its
own logical token selection (-1 = padding) through the request's block table,
over BF16 K/V or FP8 K/V with one FP32 scale per (token, KV head).

Design (TokenSpeed's): a one-wave workgroup owns one query row, the 16-row
MFMA block of one KV head's GQA group and a share of the row's selection. The
row's selection is translated to physical slots and compacted in LDS, so
padding costs no gathers. Each 16-slot tile is gathered one tile ahead of the
compute as whole cache rows (16 bytes a lane), passes through LDS into the
MFMA operand layouts, and small batches split the slots over enough
workgroups to fill the GPU, merging the partial softmax states afterwards.

ATOM changes: logical -> physical translation through the block table inside
the compaction, per-(token, head) FP8 scales (the key's scales its score
column; the value's folds into that column's probability, the row sum stays
over unscaled probabilities), padded rows (token_to_request < 0) produce
zeros, and lanes past the valid slots re-read the row's first valid slot
instead of a reserved slot.
"""

from __future__ import annotations

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

cdna4 = gl.amd.cdna4

# Validated on Triton 3.9's Gluon CDNA4 API (cdna4.buffer, cdna4.async_copy).
# Older pins such as 3.8.0+git4cff872c lack cdna4.buffer: keep the Triton
# kernels there.
GLUON_RUNTIME_OK = hasattr(cdna4, "buffer") and hasattr(cdna4, "async_copy")

_LOG2E = 1.4426950408889634
_BLOCK_N = 16
GLUON_ATTN_MAX_WIDTH = 8192
_MAX_SPLITS = 32


@gluon.jit
def _compacted_slot(
    head_smem,
    tail_smem,
    position,
    num_head_valid,
    WIDTH_HEAD: gl.constexpr,
    WIDTH_TAIL: gl.constexpr,
):
    slot = head_smem.gather(gl.minimum(position, WIDTH_HEAD - 1), 0)
    if WIDTH_TAIL > 0:
        tail = tail_smem.gather(
            gl.minimum(gl.maximum(position - num_head_valid, 0), WIDTH_TAIL - 1), 0
        )
        slot = gl.where(position < num_head_valid, slot, tail)
    return slot


@gluon.jit
def _gather_rows(
    cache_words,
    slots,
    head_words,
    row_words,
    layout: gl.constexpr,
    DIM_WORDS: gl.constexpr,
):
    d = gl.arange(0, DIM_WORDS, layout=gl.SliceLayout(0, layout))
    return gl.load(
        cache_words + head_words + slots.to(gl.int64)[:, None] * row_words + d[None, :]
    )


@gluon.jit
def _tile_slots(
    slots_smem,
    tail_smem,
    num_head_valid,
    first_slot,
    n,
    num_valid,
    active,
    WIDTH_HEAD: gl.constexpr,
    WIDTH_TAIL: gl.constexpr,
):
    # Lanes past the row's valid slots re-read its first valid slot (finite,
    # written data), so the gathers need no predication.
    return gl.where(
        (n < num_valid) & active,
        _compacted_slot(
            slots_smem, tail_smem, n, num_head_valid, WIDTH_HEAD, WIDTH_TAIL
        ),
        first_slot,
    )


@gluon.jit
def _load_tile(
    slots_smem,
    tail_smem,
    num_head_valid,
    first_slot,
    k_words,
    v_words,
    k_scale,
    v_scale,
    tile,
    num_valid,
    active,
    k_head,
    v_head,
    k_row_words,
    v_row_words,
    s_row,
    s_head,
    k_load: gl.constexpr,
    v_load: gl.constexpr,
    s_layout: gl.constexpr,
    K_WORDS: gl.constexpr,
    V_WORDS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WIDTH_HEAD: gl.constexpr,
    WIDTH_TAIL: gl.constexpr,
    HAS_SCALES: gl.constexpr,
    PAIRED_TILES: gl.constexpr,
):
    k_n = tile * BLOCK_N + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, k_load))
    v_n = tile * BLOCK_N + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, v_load))
    s_n = tile * BLOCK_N + gl.arange(0, BLOCK_N, layout=s_layout)
    k_slots = _tile_slots(
        slots_smem,
        tail_smem,
        num_head_valid,
        first_slot,
        k_n,
        num_valid,
        active,
        WIDTH_HEAD,
        WIDTH_TAIL,
    )
    v_slots = _tile_slots(
        slots_smem,
        tail_smem,
        num_head_valid,
        first_slot,
        v_n,
        num_valid,
        active,
        WIDTH_HEAD,
        WIDTH_TAIL,
    )
    keys = _gather_rows(k_words, k_slots, k_head, k_row_words, k_load, K_WORDS)
    values = _gather_rows(v_words, v_slots, v_head, v_row_words, v_load, V_WORDS)
    if HAS_SCALES:
        if PAIRED_TILES:
            # One slot and one scale per lane (lanes 16-63 repeat lanes 0-15),
            # moved to the score columns' layout where they are used
            # (`_attend_tile`): in that layout every lane holds four columns,
            # so the scales took four LDS slot reads and four global loads a
            # lane per tensor.
            lane_layout: gl.constexpr = gl.BlockedLayout([1], [64], [1], [0])
            lane_n = tile * BLOCK_N + gl.arange(0, BLOCK_N, layout=lane_layout)
            s_slots = _tile_slots(
                slots_smem,
                tail_smem,
                num_head_valid,
                first_slot,
                lane_n,
                num_valid,
                active,
                WIDTH_HEAD,
                WIDTH_TAIL,
            )
        else:
            s_slots = _tile_slots(
                slots_smem,
                tail_smem,
                num_head_valid,
                first_slot,
                s_n,
                num_valid,
                active,
                WIDTH_HEAD,
                WIDTH_TAIL,
            )
        offs = s_slots.to(gl.int64) * s_row + s_head
        ks = gl.load(k_scale + offs)
        vs = gl.load(v_scale + offs)
    else:
        ks = gl.full([BLOCK_N], 1.0, gl.float32, s_layout)
        vs = ks
    return keys, values, ks, vs, s_n < num_valid


@gluon.jit
def _attend_tile(
    q_op,
    k_tile,
    v_tile,
    ks,
    vs,
    s_valid,
    m_i,
    l_i,
    acc,
    qk_scale,
    k_word_smem,
    k_smem,
    v_word_smem,
    v_smem,
    qk_mma: gl.constexpr,
    k_layout: gl.constexpr,
    pv_mma: gl.constexpr,
    p_layout: gl.constexpr,
    v_layout: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    IS_FP8: gl.constexpr,
    HAS_SCALES: gl.constexpr,
    PAIRED_TILES: gl.constexpr,
):
    k_word_smem.store(k_tile)
    keys = k_smem.permute([1, 0]).load(k_layout)
    if IS_FP8:
        keys = keys.to(q_op.dtype)
    scores = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, qk_mma)
    scores = cdna4.mfma(q_op, keys, scores)
    if HAS_SCALES:
        if PAIRED_TILES:
            ks = gl.convert_layout(ks, gl.SliceLayout(0, qk_mma))
            vs = gl.convert_layout(vs, gl.SliceLayout(0, qk_mma))
        scores = scores * (ks * qk_scale)[None, :]
    else:
        scores = scores * qk_scale
    scores = gl.where(s_valid[None, :], scores, float("-inf"))
    m_new = gl.maximum(m_i, gl.max(scores, axis=1))
    m_safe = gl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = gl.exp2(m_i - m_safe)
    p = gl.exp2(scores - m_safe[:, None])
    l_i = l_i * alpha + gl.sum(p, axis=1)
    acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, pv_mma))[:, None]
    if HAS_SCALES:
        p = p * vs[None, :]
    p_op = gl.convert_layout(p.to(q_op.dtype), p_layout)
    v_word_smem.store(v_tile)
    v_op = v_smem.load(v_layout)
    if IS_FP8:
        v_op = v_op.to(q_op.dtype)
    acc = cdna4.mfma(p_op, v_op, acc)
    return m_new, l_i, acc


@gluon.constexpr_function
def _tile_layouts(dim, block_n, element_bits):
    words = dim * element_bits // 32
    pad_words = 16 * element_bits // 32
    return (
        gl.PaddedSharedLayout.with_identity_for([[dim, 16]], [block_n, dim], [1, 0]),
        gl.PaddedSharedLayout.with_identity_for(
            [[words, pad_words]], [block_n, words], [1, 0]
        ),
    )


@gluon.constexpr_function
def _word_load_layout(dim, element_bits):
    lanes = dim * element_bits // 128
    return gl.BlockedLayout([1, 4], [64 // lanes, lanes], [1, 1], [1, 0])


@gluon.jit(
    do_not_specialize=[
        "num_splits",
        "num_rows",
        "num_cache_pages",
        "num_requests",
        "table_cols",
    ]
)
def _qsa_gluon_paged_gqa_gfx950(
    q,
    k_cache,
    v_cache,
    k_scale,
    v_scale,
    logical_indices,
    block_table,
    token_to_request,
    output,
    partial_out,
    partial_lse,
    scale_log2,
    num_splits,
    num_rows,
    num_cache_pages,
    num_requests,
    table_cols,
    stride_q_n,
    stride_q_h,
    stride_k_slot,
    stride_k_h,
    stride_v_slot,
    stride_v_h,
    stride_s_slot,
    stride_s_h,
    stride_i_n,
    stride_t_r,
    stride_o_n,
    stride_o_h,
    GROUP: gl.constexpr,
    NUM_KV_HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    VALUE_DIM: gl.constexpr,
    WIDTH: gl.constexpr,
    WIDTH_HEAD: gl.constexpr,
    WIDTH_TAIL: gl.constexpr,
    PAGE_SIZE: gl.constexpr,
    TABLE_WIDTH: gl.constexpr,
    BLOCK_N: gl.constexpr,
    SPLIT: gl.constexpr,
    HAS_SCALES: gl.constexpr,
    PAIRED_TILES: gl.constexpr,
    num_warps: gl.constexpr,
):
    BLOCK_M: gl.constexpr = 16
    HEAD_BLOCKS: gl.constexpr = (GROUP + BLOCK_M - 1) // BLOCK_M
    gl.static_assert(num_warps == 1)
    gl.static_assert(BLOCK_N == 16)
    kv_dtype: gl.constexpr = k_cache.dtype.element_ty
    IS_FP8: gl.constexpr = kv_dtype.primitive_bitwidth == 8
    qk_mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[1, 1]
    )
    pv_mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 16], transposed=True, warps_per_cta=[1, 1]
    )
    q_layout: gl.constexpr = gl.DotOperandLayout(0, qk_mma, 8)
    k_layout: gl.constexpr = gl.DotOperandLayout(1, qk_mma, 8)
    p_layout: gl.constexpr = gl.DotOperandLayout(0, pv_mma, 4)
    v_layout: gl.constexpr = gl.DotOperandLayout(1, pv_mma, 4)
    KV_BITS: gl.constexpr = kv_dtype.primitive_bitwidth
    K_WORDS: gl.constexpr = HEAD_DIM * KV_BITS // 32
    V_WORDS: gl.constexpr = VALUE_DIM * KV_BITS // 32
    k_load: gl.constexpr = _word_load_layout(HEAD_DIM, KV_BITS)
    v_load: gl.constexpr = _word_load_layout(VALUE_DIM, KV_BITS)
    head_layout: gl.constexpr = gl.BlockedLayout([4], [64], [1], [0])
    tail_layout: gl.constexpr = gl.BlockedLayout([1], [64], [1], [0])
    s_layout: gl.constexpr = gl.SliceLayout(0, qk_mma)
    slots_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])

    work = gl.program_id(0)
    split = work % num_splits
    row_head = work // num_splits
    head_block = row_head % HEAD_BLOCKS
    kv_head = row_head // HEAD_BLOCKS % NUM_KV_HEADS
    row = row_head // (HEAD_BLOCKS * NUM_KV_HEADS)
    group_start = head_block * BLOCK_M

    request = gl.load(token_to_request + row).to(gl.int32)
    row_ok = (request >= 0) & (request < num_requests) & (row < num_rows)
    safe_request = gl.minimum(gl.maximum(request, 0), num_requests - 1)
    table_row = block_table + safe_request.to(gl.int64) * stride_t_r
    index_row = logical_indices + row.to(gl.int64) * stride_i_n

    # Translate the row's logical selection to physical slots (-1 invalid) and
    # compact the valid ones to the front, in LDS: a power-of-two head plus a
    # short padded tail, each compacted in its own list.
    head_cols = gl.arange(0, WIDTH_HEAD, layout=head_layout)
    logical = cdna4.buffer_load(index_row, head_cols)
    lpage = gl.maximum(logical, 0) // PAGE_SIZE
    if PAIRED_TILES:
        # Unmasked page reads clamped into the table row's real width: the
        # masked gather compiled to one branch per element. Entries past the
        # selection are masked out below by `ok`, as before.
        ok = row_ok & (logical >= 0) & (lpage < table_cols)
        page = gl.load(table_row + gl.minimum(lpage, table_cols - 1))
    else:
        ok = row_ok & (logical >= 0) & (lpage < TABLE_WIDTH)
        page = gl.load(
            table_row + gl.minimum(lpage, TABLE_WIDTH - 1), mask=ok, other=-1
        )
    ok = ok & (page >= 0) & (page < num_cache_pages)
    head = gl.where(ok, page * PAGE_SIZE + gl.maximum(logical, 0) % PAGE_SIZE, -1)
    head_valid = ok.to(gl.int32)
    head_before = gl.cumsum(head_valid, axis=0) - head_valid
    num_head_valid = gl.sum(head_valid, axis=0)
    num_valid = num_head_valid
    slots_smem = gl.allocate_shared_memory(gl.int32, [WIDTH_HEAD], slots_layout)
    tail_smem = slots_smem
    first_slot = gl.max(gl.where(head_before == 0, head, -1), axis=0)
    if WIDTH_TAIL > 0:
        tail_smem = gl.allocate_shared_memory(gl.int32, [WIDTH_TAIL], slots_layout)
        tail_cols = gl.arange(0, WIDTH_TAIL, layout=tail_layout)
        tl_logical = cdna4.buffer_load(
            index_row,
            WIDTH_HEAD + tail_cols,
            mask=WIDTH_HEAD + tail_cols < WIDTH,
            other=-1,
        )
        tl_lpage = gl.maximum(tl_logical, 0) // PAGE_SIZE
        if PAIRED_TILES:
            tl_ok = row_ok & (tl_logical >= 0) & (tl_lpage < table_cols)
            tl_page = gl.load(table_row + gl.minimum(tl_lpage, table_cols - 1))
        else:
            tl_ok = row_ok & (tl_logical >= 0) & (tl_lpage < TABLE_WIDTH)
            tl_page = gl.load(
                table_row + gl.minimum(tl_lpage, TABLE_WIDTH - 1),
                mask=tl_ok,
                other=-1,
            )
        tl_ok = tl_ok & (tl_page >= 0) & (tl_page < num_cache_pages)
        tail = gl.where(
            tl_ok, tl_page * PAGE_SIZE + gl.maximum(tl_logical, 0) % PAGE_SIZE, -1
        )
        tail_valid = tl_ok.to(gl.int32)
        tail_before = gl.cumsum(tail_valid, axis=0) - tail_valid
        num_tail_valid = gl.sum(tail_valid, axis=0)
        num_valid = num_head_valid + num_tail_valid
        first_tail = gl.max(
            gl.where((tail_before == 0) & (tail_valid > 0), tail, -1), axis=0
        )
        first_slot = gl.where(num_head_valid > 0, first_slot, first_tail)
        tail_pos = gl.where(
            tail_valid > 0, tail_before, num_tail_valid + tail_cols - tail_before
        )
        tail_smem.scatter(tail, tail_pos, 0)
    head_pos = gl.where(
        head_valid > 0, head_before, num_head_valid + head_cols - head_before
    )
    slots_smem.scatter(head, head_pos, 0)
    first_slot = gl.maximum(first_slot, 0)

    num_tiles = gl.cdiv(num_valid, BLOCK_N)
    per_split = gl.cdiv(num_tiles, num_splits)
    first = split * per_split
    last = gl.minimum(first + per_split, num_tiles)

    q_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, q_layout))
    q_d = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, q_layout))
    q_offsets = (
        row.to(gl.int64) * stride_q_n
        + ((kv_head * GROUP + group_start + q_m) * stride_q_h)[:, None]
        + q_d[None, :]
    )
    q_op = gl.load(q + q_offsets, mask=(group_start + q_m < GROUP)[:, None], other=0.0)
    k_tile_layout: gl.constexpr = _tile_layouts(HEAD_DIM, BLOCK_N, KV_BITS)
    v_tile_layout: gl.constexpr = _tile_layouts(VALUE_DIM, BLOCK_N, KV_BITS)
    k_smem = gl.allocate_shared_memory(kv_dtype, [BLOCK_N, HEAD_DIM], k_tile_layout[0])
    k_word_smem = k_smem.reinterpret(gl.int32, [BLOCK_N, K_WORDS], k_tile_layout[1])
    v_smem = gl.allocate_shared_memory(kv_dtype, [BLOCK_N, VALUE_DIM], v_tile_layout[0])
    v_word_smem = v_smem.reinterpret(gl.int32, [BLOCK_N, V_WORDS], v_tile_layout[1])

    ELEMS_PER_WORD: gl.constexpr = 32 // KV_BITS
    k_words = k_cache.to(gl.pointer_type(gl.int32))
    v_words = v_cache.to(gl.pointer_type(gl.int32))
    k_head = kv_head * (stride_k_h // ELEMS_PER_WORD)
    v_head = kv_head * (stride_v_h // ELEMS_PER_WORD)
    k_row_words = stride_k_slot // ELEMS_PER_WORD
    v_row_words = stride_v_slot // ELEMS_PER_WORD
    s_head = kv_head * stride_s_h
    m_i = gl.full([BLOCK_M], float("-inf"), gl.float32, gl.SliceLayout(1, qk_mma))
    l_i = gl.zeros([BLOCK_M], gl.float32, gl.SliceLayout(1, qk_mma))
    acc = gl.zeros([BLOCK_M, VALUE_DIM], gl.float32, pv_mma)
    qk_scale = scale_log2

    k_cur, v_cur, ks_cur, vs_cur, s_cur = _load_tile(
        slots_smem,
        tail_smem,
        num_head_valid,
        first_slot,
        k_words,
        v_words,
        k_scale,
        v_scale,
        first,
        num_valid,
        first < last,
        k_head,
        v_head,
        k_row_words,
        v_row_words,
        stride_s_slot,
        s_head,
        k_load,
        v_load,
        s_layout,
        K_WORDS,
        V_WORDS,
        BLOCK_N,
        WIDTH_HEAD,
        WIDTH_TAIL,
        HAS_SCALES,
        PAIRED_TILES,
    )
    if PAIRED_TILES:
        # Two tiles per trip on two register sets. With one tile per trip the
        # loop-carried `cur = nxt` copies read the prefetched registers, so
        # every trip ended in vmcnt(0); here tile i + 2 is gathered into the
        # registers tile i just freed. Same tile order and arithmetic.
        for i in range(first, last, 2):
            k_b, v_b, ks_b, vs_b, s_b = _load_tile(
                slots_smem,
                tail_smem,
                num_head_valid,
                first_slot,
                k_words,
                v_words,
                k_scale,
                v_scale,
                i + 1,
                num_valid,
                i + 1 < last,
                k_head,
                v_head,
                k_row_words,
                v_row_words,
                stride_s_slot,
                s_head,
                k_load,
                v_load,
                s_layout,
                K_WORDS,
                V_WORDS,
                BLOCK_N,
                WIDTH_HEAD,
                WIDTH_TAIL,
                HAS_SCALES,
                PAIRED_TILES,
            )
            m_i, l_i, acc = _attend_tile(
                q_op,
                k_cur,
                v_cur,
                ks_cur,
                vs_cur,
                s_cur,
                m_i,
                l_i,
                acc,
                qk_scale,
                k_word_smem,
                k_smem,
                v_word_smem,
                v_smem,
                qk_mma,
                k_layout,
                pv_mma,
                p_layout,
                v_layout,
                BLOCK_M,
                BLOCK_N,
                IS_FP8,
                HAS_SCALES,
                PAIRED_TILES,
            )
            k_cur, v_cur, ks_cur, vs_cur, s_cur = _load_tile(
                slots_smem,
                tail_smem,
                num_head_valid,
                first_slot,
                k_words,
                v_words,
                k_scale,
                v_scale,
                i + 2,
                num_valid,
                i + 2 < last,
                k_head,
                v_head,
                k_row_words,
                v_row_words,
                stride_s_slot,
                s_head,
                k_load,
                v_load,
                s_layout,
                K_WORDS,
                V_WORDS,
                BLOCK_N,
                WIDTH_HEAD,
                WIDTH_TAIL,
                HAS_SCALES,
                PAIRED_TILES,
            )
            # An odd tile count ends on an empty tile: every column of `s_b`
            # is masked, which leaves m_i, l_i and acc unchanged.
            m_i, l_i, acc = _attend_tile(
                q_op,
                k_b,
                v_b,
                ks_b,
                vs_b,
                s_b & (i + 1 < last),
                m_i,
                l_i,
                acc,
                qk_scale,
                k_word_smem,
                k_smem,
                v_word_smem,
                v_smem,
                qk_mma,
                k_layout,
                pv_mma,
                p_layout,
                v_layout,
                BLOCK_M,
                BLOCK_N,
                IS_FP8,
                HAS_SCALES,
                PAIRED_TILES,
            )
    else:
        for i in range(first, last):
            k_nxt, v_nxt, ks_nxt, vs_nxt, s_nxt = _load_tile(
                slots_smem,
                tail_smem,
                num_head_valid,
                first_slot,
                k_words,
                v_words,
                k_scale,
                v_scale,
                i + 1,
                num_valid,
                i + 1 < last,
                k_head,
                v_head,
                k_row_words,
                v_row_words,
                stride_s_slot,
                s_head,
                k_load,
                v_load,
                s_layout,
                K_WORDS,
                V_WORDS,
                BLOCK_N,
                WIDTH_HEAD,
                WIDTH_TAIL,
                HAS_SCALES,
                PAIRED_TILES,
            )
            m_i, l_i, acc = _attend_tile(
                q_op,
                k_cur,
                v_cur,
                ks_cur,
                vs_cur,
                s_cur,
                m_i,
                l_i,
                acc,
                qk_scale,
                k_word_smem,
                k_smem,
                v_word_smem,
                v_smem,
                qk_mma,
                k_layout,
                pv_mma,
                p_layout,
                v_layout,
                BLOCK_M,
                BLOCK_N,
                IS_FP8,
                HAS_SCALES,
                PAIRED_TILES,
            )
            k_cur = k_nxt
            v_cur = v_nxt
            ks_cur = ks_nxt
            vs_cur = vs_nxt
            s_cur = s_nxt

    l_i = gl.convert_layout(l_i, gl.SliceLayout(1, pv_mma))
    m_i = gl.convert_layout(m_i, gl.SliceLayout(1, pv_mma))
    out = acc * (1.0 / gl.where(l_i > 0, l_i, 1.0))[:, None]
    o_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, pv_mma))
    o_d = gl.arange(0, VALUE_DIM, layout=gl.SliceLayout(0, pv_mma))
    o_heads = kv_head * GROUP + group_start + o_m
    o_valid = group_start + o_m < GROUP
    head_mask = o_valid[:, None]
    if SPLIT:
        part = (
            row.to(gl.int64) * (GROUP * NUM_KV_HEADS) + o_heads
        ) * num_splits + split
        gl.store(
            partial_out + part[:, None] * VALUE_DIM + o_d[None, :], out, mask=head_mask
        )
        lse = gl.where(l_i > 0, m_i + gl.log2(l_i), float("-inf"))
        gl.store(partial_lse + part, lse, mask=o_valid)
    else:
        o_offsets = (
            row.to(gl.int64) * stride_o_n
            + o_heads[:, None].to(gl.int64) * stride_o_h
            + o_d[None, :]
        )
        gl.store(output + o_offsets, out.to(output.dtype.element_ty), mask=head_mask)


@gluon.jit(do_not_specialize=["num_splits"])
def _qsa_gluon_merge_gfx950(
    partial_out,
    partial_lse,
    output,
    num_splits,
    stride_o_n,
    stride_o_h,
    NUM_HEADS: gl.constexpr,
    VALUE_DIM: gl.constexpr,
    MAX_SPLITS: gl.constexpr,
    num_warps: gl.constexpr,
):
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [1, 64], [num_warps, 1], [1, 0])
    row = gl.program_id(0)
    head = gl.program_id(1)
    splits = gl.arange(0, MAX_SPLITS, layout=gl.SliceLayout(1, layout))
    dv = gl.arange(0, VALUE_DIM, layout=gl.SliceLayout(0, layout))
    split_mask = splits < num_splits
    base = (row.to(gl.int64) * NUM_HEADS + head) * num_splits
    lse = gl.load(partial_lse + base + splits, mask=split_mask, other=float("-inf"))
    parts = gl.load(
        partial_out + (base + splits)[:, None] * VALUE_DIM + dv[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    lse_max = gl.max(lse, axis=0)
    lse_max = gl.where(lse_max == float("-inf"), 0.0, lse_max)
    weights = gl.exp2(lse - lse_max)
    total = gl.sum(weights, axis=0)
    acc = gl.sum(parts * weights[:, None], axis=0)
    acc = acc / gl.where(total > 0, total, 1.0)
    gl.store(
        output + row.to(gl.int64) * stride_o_n + head * stride_o_h + dv,
        acc.to(output.dtype.element_ty),
    )


def _num_splits(programs: int, width: int, num_cu: int) -> int:
    # Four one-wave workgroups per CU in one round; a second partial round
    # leaves most CUs idle (TokenSpeed's measurement).
    max_splits = min(_MAX_SPLITS, triton.cdiv(width, _BLOCK_N))
    return max(1, min(max_splits, (4 * num_cu) // programs))


def gluon_qsa_supports(
    q, k_cache, v_cache, logical_indices, block_table, k_scale, v_scale
) -> bool:
    """Shapes and layouts this kernel handles; anything else keeps the Triton path."""
    if not GLUON_RUNTIME_OK or k_cache.shape[0] == 0:  # no pages: nothing to load
        return False
    if q.ndim != 3 or k_cache.ndim != 4 or q.dtype != torch.bfloat16:
        return False
    _, page, heads, dim = k_cache.shape
    if v_cache.shape != k_cache.shape or q.shape[2] != dim or q.shape[1] % heads:
        return False
    if q.shape[1] // heads > 16 or dim != 256:
        return False
    if k_cache.dtype == torch.bfloat16:
        if k_scale is not None or v_cache.dtype != torch.bfloat16:
            return False
    elif k_cache.element_size() == 1:
        if k_scale is None or v_scale is None or v_cache.dtype != k_cache.dtype:
            return False
        if k_scale.shape != k_cache.shape[:3] or v_scale.stride() != k_scale.stride():
            return False
        if (
            k_scale.stride(0) != page * k_scale.stride(1)
            or k_scale.dtype != torch.float32
        ):
            return False
    else:
        return False
    for c in (k_cache, v_cache):
        if c.stride(3) != 1 or c.stride(0) != page * c.stride(1):
            return False
        if (
            c.data_ptr() % 16
            or (c.stride(1) * c.element_size()) % 16
            or (c.stride(2) * c.element_size()) % 16
        ):
            return False
    if q.stride(2) != 1:
        return False
    if logical_indices.dtype != torch.int32 or logical_indices.stride(1) != 1:
        return False
    if block_table.stride(1) != 1 or block_table.dtype not in (torch.int32,):
        return False
    # The selected slots sit in LDS (4 B each, head + power-of-two tail) beside
    # the K/V tiles: 8192 keeps them at 32 KB.
    return 16 <= logical_indices.shape[1] <= GLUON_ATTN_MAX_WIDTH


def qsa_gluon_paged_gqa_gfx950(
    q,
    k_cache,
    v_cache,
    logical_indices,
    block_table,
    token_to_request,
    softmax_scale,
    table_width,
    num_cu,
    k_scale=None,
    v_scale=None,
    paired_tiles=False,
) -> torch.Tensor:
    """With `paired_tiles` (prefill callers), calls that need no split with an
    FP8 cache take the paired-tile schedule (one workgroup per row and KV head): two tiles a
    trip on two register sets, scales gathered one per lane, page reads
    clamped into the table instead of masked, at two waves per SIMD. Same
    arithmetic in the same order, so the output is bit-identical to the
    single-tile schedule, which split calls and BF16 caches keep."""
    rows, num_heads, head_dim = q.shape
    pages, page, num_kv_heads, _ = k_cache.shape
    group = num_heads // num_kv_heads
    width = logical_indices.shape[1]
    output = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    if rows == 0:
        return output
    num_splits = _num_splits(rows * num_kv_heads, width, num_cu)
    use_split = num_splits > 1
    if use_split:
        partial_out = torch.empty(
            (rows, num_heads, num_splits, head_dim),
            dtype=torch.float32,
            device=q.device,
        )
        partial_lse = torch.empty(
            (rows, num_heads, num_splits), dtype=torch.float32, device=q.device
        )
    else:
        partial_out = partial_lse = output
    width_head = 1 << (width.bit_length() - 1)
    width_tail = (
        0 if width == width_head else triton.next_power_of_2(width - width_head)
    )
    has_scales = k_scale is not None
    # BF16 caches (the MTP layer) keep the single-tile schedule: two BF16
    # tiles at two waves per SIMD ran 1.7x slower in the forward trace.
    paired = bool(paired_tiles) and not use_split and has_scales
    paired = paired and block_table.shape[0] > 0 and block_table.shape[1] > 0
    ks = k_scale if has_scales else output
    vs = v_scale if has_scales else output
    _qsa_gluon_paged_gqa_gfx950[(rows * num_kv_heads * num_splits,)](
        q,
        k_cache,
        v_cache,
        ks,
        vs,
        logical_indices,
        block_table,
        token_to_request,
        output,
        partial_out,
        partial_lse,
        float(softmax_scale) * _LOG2E,
        num_splits,
        rows,
        pages,
        block_table.shape[0],
        max(int(block_table.shape[1]), 1),
        q.stride(0),
        q.stride(1),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(1),
        v_cache.stride(2),
        k_scale.stride(1) if has_scales else 0,
        k_scale.stride(2) if has_scales else 0,
        logical_indices.stride(0),
        block_table.stride(0),
        output.stride(0),
        output.stride(1),
        GROUP=group,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        VALUE_DIM=head_dim,
        WIDTH=width,
        WIDTH_HEAD=width_head,
        WIDTH_TAIL=width_tail,
        PAGE_SIZE=page,
        TABLE_WIDTH=table_width,
        BLOCK_N=_BLOCK_N,
        SPLIT=use_split,
        HAS_SCALES=has_scales,
        PAIRED_TILES=paired,
        num_warps=1,
        **({"waves_per_eu": 2} if paired else {}),
    )
    if use_split:
        _qsa_gluon_merge_gfx950[(rows, num_heads)](
            partial_out,
            partial_lse,
            output,
            num_splits,
            output.stride(0),
            output.stride(1),
            NUM_HEADS=num_heads,
            VALUE_DIM=head_dim,
            MAX_SPLITS=_MAX_SPLITS,
            num_warps=2,
        )
    return output
