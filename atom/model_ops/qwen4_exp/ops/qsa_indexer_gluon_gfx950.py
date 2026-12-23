# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# Adapted from TokenSpeed's gfx950 QSA indexer
# (tokenspeed-kernel-amd 0.1.4.post20261130,
# tokenspeed_kernel_amd/ops/gfx950/attention/qsa/indexer.py and the wave
# intrinsics of tokenspeed_kernel_amd/_intrinsics/_wave.ll),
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
"""QSA indexer block scoring and top-k selection for gfx950 in Gluon.

Same contract as ``qsa.qsa_select_paged_groups`` for BF16 compressed keys:
each query row's ``block_topk`` best visible compressed groups, scored as
``sum_h relu(q_h . k) / score_divisor``, ``-1`` padded.

Design (TokenSpeed's): the score kernel stacks a tile of query rows' index
heads into the MFMA M dimension, so a gathered key tile is shared by every
row of the tile that belongs to its request; keys stream through two LDS
stages. The selection kernel bounds the top-k threshold with a histogram of
group maxima, compacts the candidates into LDS and resolves the threshold
with 8-bit radix passes; ties at the threshold keep the smaller column ids.

ATOM changes: each row's visible group count is derived in both kernels from
``token_to_request`` / ``query_positions`` / ``context_lens`` exactly as
ATOM's scorers do (no separate ``complete_blocks`` tensor or launch); the
compressed cache is addressed as ``[pages, page_size, 1, head_dim]`` with
its own page and row strides (ATOM's block table maps a logical page to the
compressed page directly); the score is divided by ``score_divisor`` like
ATOM's logits, so the values match the Triton scorers'. Columns past a row's
visible count are never read by the selection (its length bound), which is
what the -inf fill of ATOM's scorers achieves.
"""

from __future__ import annotations

from pathlib import Path

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language import core as tlc

cdna4 = gl.amd.cdna4

# Validated on Triton 3.9's Gluon CDNA4 API (cdna4.buffer, cdna4.async_copy).
# Older pins such as 3.8.0+git4cff872c lack cdna4.buffer: keep the Triton
# kernels there.
GLUON_RUNTIME_OK = hasattr(cdna4, "buffer") and hasattr(cdna4, "async_copy")

# Wave-wide prefix sums through DPP, from an LLVM IR library (TokenSpeed's
# _wave.ll) linked into the kernels that call it.
_WAVE_LIB = "atom_qsa_wave"
_WAVE_LIB_PATH = str(Path(__file__).with_name("qsa_indexer_wave_gfx950.ll"))

_SCORE_BLOCK_M = 16
_SCORE_LARGE_BLOCK_M = 64
_SCORE_LARGE_ROWS = 512
_SCORE_TARGET_PROGRAMS = 1024
_NUM_XCDS = 8
_SCORE_BLOCK_N = 128
_SCORE_STAGES = 2
_SCORE_CHUNK_TILES = 4
_SCORE_LARGE_CHUNK_TILES = 16
_SELECT_WARPS = 8
_SELECT_LARGE_WARPS = 4
_SELECT_LARGE_ROWS = 1024
_SELECT_LIST = 4096
_SELECT_MAX_GROUP = 8
_SELECT_GROUP_UNROLL = 4
_SELECT_UNROLL_ROWS = 256
_FP32_LOWEST = gl.constexpr(-3.4028234663852886e38)

# Below this many scored columns the Triton scorers and aiter's top-k are as
# fast (TokenSpeed's kernels pay for their histogram pass).
GLUON_INDEXER_MIN_COLUMNS = 8192
# The widest block top-k whose candidate list fits in LDS (`gluon_indexer_supports`).
GLUON_INDEXER_MAX_TOPK = 8192


def _compile_options() -> dict:
    return {"extern_libs": {_WAVE_LIB: _WAVE_LIB_PATH}}


@tlc.extern
def _wave_inclusive_sum(value, _semantic=None):
    # Inclusive int32 sum over the 64 lanes of each wave (one value a lane).
    return tlc.extern_elementwise(
        _WAVE_LIB,
        _WAVE_LIB_PATH,
        [value],
        {(tlc.int32,): (f"__{_WAVE_LIB}_inclusive_sum_i32", tlc.int32)},
        is_pure=True,
        _semantic=_semantic,
    )


@gluon.jit
def _row_visible(
    token_to_request,
    positions,
    context_lens,
    rows,
    mask,
    num_requests,
    RATIO: gl.constexpr,
):
    # ATOM's scorers' visible group count: min((pos + 1) // R, ctx // R),
    # zero for padded rows (request outside [0, num_requests)). Returns the
    # request (-1 when invalid) and the count.
    request = gl.load(token_to_request + rows, mask=mask, other=-1).to(gl.int32)
    ok = mask & (request >= 0) & (request < num_requests)
    safe = gl.minimum(gl.maximum(request, 0), num_requests - 1)
    position = gl.load(positions + rows, mask=mask, other=-1).to(gl.int32)
    context = gl.load(context_lens + safe, mask=ok, other=0).to(gl.int32)
    visible = gl.maximum(gl.minimum((position + 1) // RATIO, context // RATIO), 0)
    return gl.where(ok, request, -1), gl.where(ok, visible, 0)


@gluon.jit
def _load_tile_slots(
    page_table,
    request,
    slot_smem,
    first_tile,
    tile_step,
    frontier,
    stride_pt_b,
    PAGE_SIZE: gl.constexpr,
    BLOCK_N: gl.constexpr,
    CHUNK_TILES: gl.constexpr,
    num_warps: gl.constexpr,
):
    layout: gl.constexpr = gl.BlockedLayout(
        [1, BLOCK_N // 64], [1, 64], [num_warps, 1], [1, 0]
    )
    tiles = first_tile + tile_step * gl.arange(
        0, CHUNK_TILES, layout=gl.SliceLayout(1, layout)
    )
    k_n = (
        tiles[:, None] * BLOCK_N
        + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, layout))[None, :]
    )
    live = k_n < frontier
    pages = cdna4.buffer_load(
        page_table,
        (request * stride_pt_b + k_n // PAGE_SIZE).to(gl.int32),
        mask=live,
        other=0,
    )
    # Compressed slot = page * PAGE_SIZE + row; -1 at or past the frontier.
    slot_smem.reshape([CHUNK_TILES, BLOCK_N]).store(
        gl.where(live, pages * PAGE_SIZE + k_n % PAGE_SIZE, -1).to(gl.int32)
    )


@gluon.jit
def _copy_key_tile(
    key_cache,
    key_smem,
    slot_smem,
    tile,
    chunk_tiles,
    stride_k_page,
    stride_k_row,
    PAGE_SIZE: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    HEAD_DIM_PAD: gl.constexpr,
    BLOCK_N: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    CHUNK_TILES: gl.constexpr,
    num_warps: gl.constexpr,
):
    VEC: gl.constexpr = 8
    layout: gl.constexpr = gl.BlockedLayout(
        [VEC, 1],
        [HEAD_DIM_PAD // VEC, 64 // (HEAD_DIM_PAD // VEC)],
        [1, num_warps],
        [0, 1],
    )
    cols = gl.minimum(tile, CHUNK_TILES - 1) * BLOCK_N + gl.arange(
        0, BLOCK_N, layout=gl.SliceLayout(0, layout)
    )
    slots = slot_smem.gather(cols, axis=0)
    d = gl.arange(0, HEAD_DIM_PAD, layout=gl.SliceLayout(1, layout))
    # The launcher checks 16-byte aligned rows and pages.
    page_vecs = stride_k_page // VEC
    row_vecs = stride_k_row // VEC
    if HEAD_DIM == HEAD_DIM_PAD:
        safe = gl.maximum(slots, 0)
        rows = (
            (safe // PAGE_SIZE).to(gl.int64) * page_vecs
            + (safe % PAGE_SIZE).to(gl.int64) * row_vecs
        ) * VEC
        cdna4.async_copy.global_load_to_shared(
            key_smem.index(tile % NUM_STAGES), key_cache + rows[None, :] + d[:, None]
        )
    else:
        live = ((slots >= 0) & (tile < chunk_tiles))[None, :]
        safe = gl.maximum(slots, 0)
        rows = (
            (safe // PAGE_SIZE).to(gl.int64) * page_vecs
            + (safe % PAGE_SIZE).to(gl.int64) * row_vecs
        ) * VEC
        cdna4.async_copy.global_load_to_shared(
            key_smem.index(tile % NUM_STAGES),
            key_cache + rows[None, :] + d[:, None],
            mask=live & (d < HEAD_DIM)[:, None],
            other=0.0,
        )
    cdna4.async_copy.commit_group()


@gluon.jit
def _store_scores(scores, out_base, out_offsets, block_ids, limits):
    cdna4.buffer_store(
        scores,
        out_base,
        out_offsets[:, None] + block_ids[None, :],
        mask=block_ids[None, :] < limits[:, None],
    )


@gluon.jit
def _head_sum(
    acc, BLOCK_Q: gl.constexpr, HEADS_PAD: gl.constexpr, BLOCK_N: gl.constexpr
):
    if HEADS_PAD == 1:
        return gl.reshape(acc, [BLOCK_Q, BLOCK_N])
    else:
        halves = gl.sum(gl.reshape(acc, [BLOCK_Q, 2, HEADS_PAD // 2, BLOCK_N]), axis=1)
        return _head_sum(
            gl.reshape(halves, [BLOCK_Q * (HEADS_PAD // 2), BLOCK_N]),
            BLOCK_Q,
            HEADS_PAD // 2,
            BLOCK_N,
        )


@gluon.jit(do_not_specialize=["rows", "num_blocks", "col_splits", "num_requests"])
def _qsa_block_scores_kernel(
    query,
    key_cache,
    page_table,
    token_to_request,
    positions,
    context_lens,
    logits,
    rows,
    num_blocks,
    col_splits,
    num_requests,
    score_divisor,
    stride_q_n,
    stride_q_h,
    stride_k_page,
    stride_k_row,
    stride_pt_b,
    stride_l_n,
    NUM_HEADS: gl.constexpr,
    HEADS_PAD: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    HEAD_DIM_PAD: gl.constexpr,
    PAGE_SIZE: gl.constexpr,
    RATIO: gl.constexpr,
    BLOCK_Q: gl.constexpr,
    BLOCK_N: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    CHUNK_TILES: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    num_warps: gl.constexpr,
):
    BLOCK_M: gl.constexpr = BLOCK_Q * HEADS_PAD
    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=False,
        warps_per_cta=[1, num_warps],
    )
    q_layout: gl.constexpr = gl.DotOperandLayout(0, mma, 8)
    k_layout: gl.constexpr = gl.DotOperandLayout(1, mma, 8)
    meta_layout: gl.constexpr = gl.BlockedLayout([1], [64], [num_warps], [0])

    pid = gl.program_id(0)
    xcd_index = pid // NUM_XCDS
    row_tiles = gl.cdiv(rows, BLOCK_Q)
    row0 = (xcd_index % row_tiles) * BLOCK_Q
    split = pid % NUM_XCDS + NUM_XCDS * (xcd_index // row_tiles)
    q_idx = gl.arange(0, BLOCK_Q, layout=meta_layout)
    q_rows = row0 + q_idx
    row_mask = q_rows < rows
    requests, complete = _row_visible(
        token_to_request, positions, context_lens, q_rows, row_mask, num_requests, RATIO
    )

    m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, q_layout))
    d = gl.arange(0, HEAD_DIM_PAD, layout=gl.SliceLayout(0, q_layout))
    m_row = row0 + m // HEADS_PAD
    m_head = m % HEADS_PAD
    q_tile = cdna4.buffer_load(
        query,
        (m_row * stride_q_n + m_head * stride_q_h)[:, None] + d[None, :],
        mask=((m_row < rows) & (m_head < NUM_HEADS))[:, None] & (d < HEAD_DIM)[None, :],
        other=0.0,
    )

    key_smem = gl.allocate_shared_memory(
        key_cache.type.element_ty,
        [NUM_STAGES, HEAD_DIM_PAD, BLOCK_N],
        gl.SwizzledSharedLayout(
            vec=8, per_phase=1, max_phase=HEAD_DIM_PAD // 8, order=[0, 1]
        ),
    )
    slot_smem = gl.allocate_shared_memory(
        gl.int32, [CHUNK_TILES * BLOCK_N], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )

    score_layout: gl.constexpr = _head_sum(
        gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mma), BLOCK_Q, HEADS_PAD, BLOCK_N
    ).type.layout
    score_rows: gl.constexpr = gl.SliceLayout(1, score_layout)
    score_cols: gl.constexpr = gl.SliceLayout(0, score_layout)
    s_rows = row0 + gl.arange(0, BLOCK_Q, layout=score_rows)
    s_requests, s_complete = _row_visible(
        token_to_request,
        positions,
        context_lens,
        s_rows,
        s_rows < rows,
        num_requests,
        RATIO,
    )
    out_base = logits + row0.to(gl.int64) * stride_l_n
    out_offsets = (s_rows - row0) * stride_l_n

    start = 0
    while start < BLOCK_Q:
        request = gl.sum(gl.where(q_idx == start, requests, 0), axis=0)
        run_end = gl.min(
            gl.where((q_idx > start) & (requests != request), q_idx, BLOCK_Q), axis=0
        )
        in_run = row_mask & (q_idx >= start) & (q_idx < run_end)
        frontier = gl.where(
            request >= 0,
            gl.minimum(gl.max(gl.where(in_run, complete, 0), axis=0), num_blocks),
            0,
        ).to(gl.int32)
        my_tiles = gl.maximum(gl.cdiv(frontier, BLOCK_N) - split, 0)
        my_tiles = gl.cdiv(my_tiles, col_splits)
        s_limit = gl.where(
            (s_rows < rows) & (s_requests == request) & (request >= 0),
            gl.minimum(s_complete, num_blocks),
            0,
        ).to(gl.int32)
        for chunk in range(0, my_tiles, CHUNK_TILES):
            chunk_tiles = gl.minimum(my_tiles - chunk, CHUNK_TILES)
            first_tile = split + chunk * col_splits
            _load_tile_slots(
                page_table,
                request,
                slot_smem,
                first_tile,
                col_splits,
                frontier,
                stride_pt_b,
                PAGE_SIZE,
                BLOCK_N,
                CHUNK_TILES,
                num_warps,
            )
            for s in gl.static_range(NUM_STAGES - 1):
                _copy_key_tile(
                    key_cache,
                    key_smem,
                    slot_smem,
                    s,
                    chunk_tiles,
                    stride_k_page,
                    stride_k_row,
                    PAGE_SIZE,
                    HEAD_DIM,
                    HEAD_DIM_PAD,
                    BLOCK_N,
                    NUM_STAGES,
                    CHUNK_TILES,
                    num_warps,
                )
            pending = gl.zeros([BLOCK_Q, BLOCK_N], gl.float32, score_layout)
            pending_ids = gl.full([BLOCK_N], 2147483647, gl.int32, score_cols)
            for t in range(chunk_tiles):
                cdna4.async_copy.wait_group(NUM_STAGES - 2)
                _store_scores(pending, out_base, out_offsets, pending_ids, s_limit)
                keys = key_smem.index(t % NUM_STAGES).load(k_layout)
                _copy_key_tile(
                    key_cache,
                    key_smem,
                    slot_smem,
                    t + NUM_STAGES - 1,
                    chunk_tiles,
                    stride_k_page,
                    stride_k_row,
                    PAGE_SIZE,
                    HEAD_DIM,
                    HEAD_DIM_PAD,
                    BLOCK_N,
                    NUM_STAGES,
                    CHUNK_TILES,
                    num_warps,
                )
                acc = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mma)
                acc = cdna4.mfma(q_tile, keys, acc)
                pending = (
                    _head_sum(gl.maximum(acc, 0.0), BLOCK_Q, HEADS_PAD, BLOCK_N)
                    / score_divisor
                )
                pending_ids = (first_tile + t * col_splits) * BLOCK_N + gl.arange(
                    0, BLOCK_N, layout=score_cols
                )
            _store_scores(pending, out_base, out_offsets, pending_ids, s_limit)
            cdna4.async_copy.wait_group(0)
        start = run_end


@gluon.jit
def _select_key(values):
    bits = values.to(gl.uint32, bitcast=True)
    return bits ^ gl.where((bits >> 31) != 0, 0, 0x7FFFFFFF).to(gl.uint32)


@gluon.jit
def _key_score(keys):
    return (keys ^ gl.where(keys < 0x80000000, 0x7FFFFFFF, 0).to(gl.uint32)).to(
        gl.float32, bitcast=True
    )


@gluon.jit
def _chunk_scores(row_desc, start, cols, n_cols):
    values = cdna4.buffer.load(row_desc, cols, soffset=start)
    return gl.where(start + cols < n_cols, values, float("-inf"))


@gluon.jit
def _pick_digit(hist, topk, BINS: gl.constexpr, num_warps: gl.constexpr):
    V: gl.constexpr = BINS // 64
    layout: gl.constexpr = gl.BlockedLayout([1, V], [64, 1], [num_warps, 1], [1, 0])
    counts = hist.slice(0, BINS).load(gl.BlockedLayout([V], [64], [num_warps], [0]))
    counts = gl.convert_layout(gl.reshape(counts, [64, V]), layout)
    lane_total = gl.sum(counts, axis=1)
    lane_inclusive = _wave_inclusive_sum(lane_total)
    total = gl.max(lane_inclusive, axis=0)
    k = gl.minimum(total, topk)
    inclusive = (lane_inclusive - lane_total)[:, None] + gl.cumsum(counts, 1)
    before = inclusive - counts
    chosen = (before < k) & (inclusive >= k)
    bins = (
        gl.arange(0, 64, layout=gl.SliceLayout(1, layout))[:, None] * V
        + gl.arange(0, V, layout=gl.SliceLayout(0, layout))[None, :]
    )
    digit = gl.sum(gl.sum(gl.where(chosen, bins, 0), axis=1), axis=0)
    above = gl.sum(gl.sum(gl.where(chosen, before, 0), axis=1), axis=0)
    bucket = gl.sum(gl.sum(gl.where(chosen, counts, 0), axis=1), axis=0)
    return digit, above, bucket, total


@gluon.jit
def _exclusive_scan(counts, num_warps: gl.constexpr):
    lane_total = gl.sum(counts, axis=1)
    lane_inclusive = _wave_inclusive_sum(lane_total)
    waves_layout: gl.constexpr = gl.BlockedLayout(
        [1, num_warps], [64, 1], [num_warps, 1], [1, 0]
    )
    wave_total = gl.max(gl.reshape(lane_inclusive, [num_warps, 64]), axis=1)
    totals = gl.convert_layout(wave_total, gl.SliceLayout(0, waves_layout))
    waves = gl.arange(0, num_warps, layout=gl.SliceLayout(1, waves_layout))
    lower = gl.arange(0, num_warps, layout=gl.SliceLayout(0, waves_layout))
    wave_below = gl.sum(
        gl.where(lower[None, :] < waves[:, None], totals[None, :], 0), axis=1
    )
    wave_below = gl.convert_layout(wave_below, wave_total.type.layout)
    lane_below = gl.reshape(
        wave_below[:, None] + gl.reshape(lane_inclusive - lane_total, [num_warps, 64]),
        [num_warps * 64],
    )
    lane_below = gl.convert_layout(lane_below, lane_total.type.layout)
    return gl.cumsum(counts, 1) - counts + lane_below[:, None], gl.sum(totals, axis=0)


@gluon.jit
def _write_selected(
    out_row,
    ids,
    keys,
    live,
    threshold,
    remaining,
    written_above,
    equal_seen,
    num_warps: gl.constexpr,
):
    above = live & (keys < threshold)
    equal = live & (keys == threshold)
    exclusive, total = _exclusive_scan(
        above.to(gl.int32) | (equal.to(gl.int32) << 16), num_warps
    )
    equal_rank = equal_seen + (exclusive >> 16)
    take = above | (equal & (equal_rank < remaining))
    position = written_above + (exclusive & 0xFFFF) + gl.minimum(equal_rank, remaining)
    gl.store(out_row + position, ids, mask=take)
    return written_above + (total & 0xFFFF), equal_seen + (total >> 16)


@gluon.jit
def _spare_slots(values, base):
    lane = gl.arange(0, values.shape[0], layout=gl.SliceLayout(1, values.type.layout))
    return base + lane[:, None] % 64


@gluon.jit
def _count_digits(hist, keys, mask, shift):
    digits = gl.where(
        mask, ((keys >> shift) & 0xFF).to(gl.int32), _spare_slots(keys, 0)
    )
    hist.atomic_scatter_add(
        gl.reshape(mask.to(gl.int32), [keys.numel]), gl.reshape(digits, [keys.numel]), 0
    )


@gluon.jit
def _radix_digits(hist_smem, keys, live, topk, num_warps: gl.constexpr):
    hist = hist_smem.slice(0, 256)
    _count_digits(hist, keys, live, 24)
    digit, before, bucket, total = _pick_digit(hist, topk, 256, num_warps)
    prefix = digit.to(gl.uint32)
    remaining = gl.minimum(total, topk) - before
    shift = gl.to_tensor(24).to(gl.uint32)
    for p in gl.static_range(1, 4):
        if bucket > remaining:
            _count_digits(
                hist_smem.slice(256 * p, 256),
                keys,
                live & ((keys >> shift) == prefix),
                24 - 8 * p,
            )
            digit, before, bucket, _ = _pick_digit(
                hist_smem.slice(256 * p, 256), remaining, 256, num_warps
            )
            prefix = (prefix << 8) | digit.to(gl.uint32)
            remaining -= before
            shift = gl.to_tensor(24 - 8 * p).to(gl.uint32)
    return prefix, shift, remaining


@gluon.jit
def _select_full_rows(
    out_row,
    row_desc,
    n_cols,
    hist_smem,
    TOPK: gl.constexpr,
    VEC: gl.constexpr,
    num_warps: gl.constexpr,
):
    layout: gl.constexpr = gl.BlockedLayout([1, VEC], [64, 1], [num_warps, 1], [1, 0])
    CHUNK: gl.constexpr = 64 * num_warps * VEC
    lane = gl.arange(0, 64 * num_warps, layout=gl.SliceLayout(1, layout))
    cols = (
        lane[:, None] * VEC
        + gl.arange(0, VEC, layout=gl.SliceLayout(0, layout))[None, :]
    )
    prefix = gl.to_tensor(0).to(gl.uint32)
    remaining = gl.to_tensor(TOPK)
    selected = gl.to_tensor(0)
    for p in gl.static_range(4):
        hist = hist_smem.slice(256 * (4 + p), 256)
        for start in range(0, n_cols, CHUNK):
            values = _chunk_scores(row_desc, start, cols, n_cols)
            keys = _select_key(values)
            live = values >= _FP32_LOWEST
            if p > 0:
                live = live & ((keys >> (32 - 8 * p)) == prefix)
            _count_digits(hist, keys, live, 24 - 8 * p)
        digit, before, _, total = _pick_digit(hist, remaining, 256, num_warps)
        if p == 0:
            selected = gl.minimum(total, TOPK)
            remaining = selected
        prefix = (prefix << 8) | digit.to(gl.uint32)
        remaining -= before
    written_above = gl.to_tensor(0)
    equal_seen = gl.to_tensor(0)
    for start in range(0, n_cols, CHUNK):
        values = _chunk_scores(row_desc, start, cols, n_cols)
        written_above, equal_seen = _write_selected(
            out_row,
            start + cols,
            _select_key(values),
            values >= _FP32_LOWEST,
            prefix,
            remaining,
            written_above,
            equal_seen,
            num_warps,
        )
    return selected


@gluon.jit(do_not_specialize=["n_cols", "stride_l_n", "stride_o_n", "num_requests"])
def _qsa_block_topk_select_kernel(
    logits,
    token_to_request,
    positions,
    context_lens,
    out,
    n_cols,
    stride_l_n,
    stride_o_n,
    num_requests,
    RATIO: gl.constexpr,
    TOPK: gl.constexpr,
    GROUP: gl.constexpr,
    LIST_VEC: gl.constexpr,
    GROUP_UNROLL: gl.constexpr,
    num_warps: gl.constexpr,
):
    # TokenSpeed's selection (see the module docstring); the row's length is
    # its visible group count.
    THREADS: gl.constexpr = 64 * num_warps
    CAP: gl.constexpr = THREADS * LIST_VEC
    BINS: gl.constexpr = 2048
    DIGIT_SHIFT: gl.constexpr = 20
    group_layout: gl.constexpr = gl.BlockedLayout(
        [GROUP_UNROLL, GROUP], [64, 1], [num_warps, 1], [1, 0]
    )
    COMPACT_VEC: gl.constexpr = 32
    compact_layout: gl.constexpr = gl.BlockedLayout(
        [1, COMPACT_VEC], [64, 1], [num_warps, 1], [1, 0]
    )
    list_layout: gl.constexpr = gl.BlockedLayout(
        [1, LIST_VEC], [64, 1], [num_warps, 1], [1, 0]
    )
    out_layout: gl.constexpr = gl.BlockedLayout([1], [64], [num_warps], [0])
    row = gl.program_id(0)
    row_ptr = gl.multiple_of(logits + row.to(gl.int64) * stride_l_n, 16)
    out_row = out + row.to(gl.int64) * stride_o_n
    request = gl.load(token_to_request + row).to(gl.int32)
    ok = (request >= 0) & (request < num_requests)
    position = gl.load(positions + row).to(gl.int32)
    context = gl.load(
        context_lens + gl.minimum(gl.maximum(request, 0), num_requests - 1),
        mask=ok,
        other=0,
    ).to(gl.int32)
    visible = gl.maximum(gl.minimum((position + 1) // RATIO, context // RATIO), 0)
    n_cols = gl.minimum(gl.where(ok, visible, 0), n_cols).to(gl.int32)
    row_desc = cdna4.buffer.make_buffer_descriptor(row_ptr, n_cols * 4)

    smem_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    LIST_CAP: gl.constexpr = CAP - 64
    GROUP_REGION: gl.constexpr = BINS
    HIST_SIZE: gl.constexpr = GROUP_REGION + 8 * 256
    hist_smem = gl.allocate_shared_memory(gl.int32, [HIST_SIZE], smem_layout)
    list_scores = gl.allocate_shared_memory(gl.int32, [CAP], smem_layout)
    list_cols = gl.allocate_shared_memory(gl.int32, [CAP], smem_layout)
    hist_smem.store(
        gl.zeros(
            [HIST_SIZE],
            gl.int32,
            gl.BlockedLayout([HIST_SIZE // THREADS], [64], [num_warps], [0]),
        )
    )
    group_hist = hist_smem.slice(0, BINS)

    GROUP_CHUNK: gl.constexpr = THREADS * GROUP_UNROLL * GROUP
    lane = gl.arange(0, THREADS * GROUP_UNROLL, layout=gl.SliceLayout(1, group_layout))
    cols = (
        lane[:, None] * GROUP
        + gl.arange(0, GROUP, layout=gl.SliceLayout(0, group_layout))[None, :]
    )
    ahead = _chunk_scores(row_desc, 0, cols, n_cols)
    for start in range(0, n_cols, GROUP_CHUNK):
        values = ahead
        ahead = _chunk_scores(row_desc, start + GROUP_CHUNK, cols, n_cols)
        group_max = gl.max(values, axis=1)
        keys = _select_key(group_max)
        live = group_max > float("-inf")
        digits = gl.where(
            live, gl.minimum(keys >> DIGIT_SHIFT, BINS - 1).to(gl.int32), lane % 64
        )
        group_hist.atomic_scatter_add(live.to(gl.int32), digits, 0)
    digit, _, _, live_groups = _pick_digit(group_hist, TOPK, BINS, num_warps)
    bound = gl.where(
        (live_groups > TOPK) & (digit < BINS - 1),
        _key_score(((digit.to(gl.uint32) + 1) << DIGIT_SHIFT) - 1),
        _FP32_LOWEST,
    )

    COMPACT_CHUNK: gl.constexpr = THREADS * COMPACT_VEC
    lane = gl.arange(0, THREADS, layout=gl.SliceLayout(1, compact_layout))
    cols = (
        lane[:, None] * COMPACT_VEC
        + gl.arange(0, COMPACT_VEC, layout=gl.SliceLayout(0, compact_layout))[None, :]
    )
    listed = gl.to_tensor(0)
    ahead = _chunk_scores(row_desc, 0, cols, n_cols)
    for start in range(0, n_cols, COMPACT_CHUNK):
        values = ahead
        ahead = _chunk_scores(row_desc, start + COMPACT_CHUNK, cols, n_cols)
        keep = values >= bound
        slot, kept = _exclusive_scan(keep.to(gl.int32), num_warps)
        slot = gl.where(
            keep, gl.minimum(slot + listed, LIST_CAP), _spare_slots(values, LIST_CAP)
        )
        slot = gl.reshape(slot, [COMPACT_CHUNK])
        list_scores.scatter(
            gl.reshape(values.to(gl.int32, bitcast=True), [COMPACT_CHUNK]), slot, 0
        )
        list_cols.scatter(gl.reshape(start + cols, [COMPACT_CHUNK]), slot, 0)
        listed += kept

    if listed <= LIST_CAP:
        shape: gl.constexpr = [THREADS, LIST_VEC]
        keys = _select_key(
            list_scores.reshape(shape).load(list_layout).to(gl.float32, bitcast=True)
        )
        list_lane = gl.arange(0, THREADS, layout=gl.SliceLayout(1, list_layout))
        index = (
            list_lane[:, None] * LIST_VEC
            + gl.arange(0, LIST_VEC, layout=gl.SliceLayout(0, list_layout))[None, :]
        )
        live = index < listed
        prefix, shift, remaining = _radix_digits(
            hist_smem.slice(GROUP_REGION, 8 * 256), keys, live, TOPK, num_warps
        )
        _write_selected(
            out_row,
            list_cols.reshape(shape).load(list_layout),
            keys >> shift,
            live,
            prefix,
            remaining,
            0,
            0,
            num_warps,
        )
        selected = gl.minimum(listed, TOPK)
    else:
        selected = _select_full_rows(
            out_row,
            row_desc,
            n_cols,
            hist_smem.slice(GROUP_REGION, 8 * 256),
            TOPK,
            COMPACT_VEC,
            num_warps,
        )
    pad = gl.arange(0, TOPK, layout=out_layout)
    gl.store(
        out_row + pad, gl.full([TOPK], -1, gl.int32, out_layout), mask=pad >= selected
    )


def gluon_indexer_supports(
    q, compressed_k_cache, compressed_k_scale, page_table, block_topk
) -> bool:
    """BF16 keys and queries of head dim 128, 16-byte aligned rows and pages, at
    most 16 index heads, a power-of-two page of at least 4 rows and a power-of-two
    top-k."""
    if not GLUON_RUNTIME_OK:
        return False
    if compressed_k_scale is not None or compressed_k_cache.dtype != torch.bfloat16:
        return False
    if q.dtype != torch.bfloat16 or q.ndim != 3 or q.stride(2) != 1:
        return False
    if compressed_k_cache.ndim != 4 or compressed_k_cache.shape[2] != 1:
        return False
    head_dim = q.shape[2]
    page_size = compressed_k_cache.shape[1]
    if (
        head_dim != 128
        or head_dim != compressed_k_cache.shape[3]
        or compressed_k_cache.stride(3) != 1
        or compressed_k_cache.stride(0) % 8
        or compressed_k_cache.stride(1) % 8
        or compressed_k_cache.data_ptr() % 16
    ):
        return False
    # A page of at least 4 rows keeps every FP32 score row 16-byte aligned:
    # the scored columns are a multiple of the page, or a power of two.
    if page_size < 4 or page_size & (page_size - 1) or q.shape[1] > 16:
        return False
    if page_table.ndim != 2 or page_table.stride(1) != 1:
        return False
    # The top-k keeps 2 * block_topk candidates (scores and ids) in LDS beside
    # its 16 KB histogram: 8192 (144 KB) is the widest that fits gfx950's 160 KB.
    return 16 <= block_topk <= GLUON_INDEXER_MAX_TOPK and not block_topk & (
        block_topk - 1
    )


def _score_tile(num_rows: int, num_heads: int) -> dict:
    heads_pad = triton.next_power_of_2(num_heads)
    if num_rows >= _SCORE_LARGE_ROWS:
        return {
            "block_q": max(1, _SCORE_LARGE_BLOCK_M // heads_pad),
            "heads_pad": heads_pad,
            "chunk_tiles": _SCORE_LARGE_CHUNK_TILES,
        }
    return {
        "block_q": max(1, _SCORE_BLOCK_M // heads_pad),
        "heads_pad": heads_pad,
        "chunk_tiles": _SCORE_CHUNK_TILES,
    }


def qsa_gluon_block_scores_gfx950(
    q,
    compressed_k_cache,
    page_table,
    token_to_request,
    query_positions,
    context_lens,
    logits,
    compress_ratio,
    score_divisor,
    large_tile=False,
):
    """Fill each row of ``logits`` below its visible group count (the rest is
    left undefined; the top-k never reads it).

    As in ATOM's batches, each request's rows are contiguous in
    ``token_to_request`` (padding rows, ``-1``, may follow), and every page the
    visible groups span is mapped in ``page_table``."""
    num_rows, num_heads, head_dim = q.shape
    num_blocks = logits.shape[1]
    if num_rows == 0:
        return logits
    tile = _score_tile(_SCORE_LARGE_ROWS if large_tile else num_rows, num_heads)
    block_q = tile["block_q"]
    row_tiles = triton.cdiv(num_rows, block_q)
    col_splits = min(
        triton.cdiv(num_blocks, _SCORE_BLOCK_N),
        triton.cdiv(_SCORE_TARGET_PROGRAMS, row_tiles),
    )
    col_splits = triton.cdiv(col_splits, _NUM_XCDS) * _NUM_XCDS
    _qsa_block_scores_kernel[(row_tiles * col_splits,)](
        q,
        compressed_k_cache,
        page_table,
        token_to_request,
        query_positions,
        context_lens,
        logits,
        num_rows,
        num_blocks,
        col_splits,
        context_lens.shape[0],
        float(score_divisor),
        q.stride(0),
        q.stride(1),
        compressed_k_cache.stride(0),
        compressed_k_cache.stride(1),
        page_table.stride(0),
        logits.stride(0),
        NUM_HEADS=num_heads,
        HEADS_PAD=tile["heads_pad"],
        HEAD_DIM=head_dim,
        HEAD_DIM_PAD=max(32, triton.next_power_of_2(head_dim)),
        PAGE_SIZE=compressed_k_cache.shape[1],
        RATIO=compress_ratio,
        BLOCK_Q=block_q,
        BLOCK_N=_SCORE_BLOCK_N,
        NUM_STAGES=_SCORE_STAGES,
        CHUNK_TILES=tile["chunk_tiles"],
        NUM_XCDS=_NUM_XCDS,
        num_warps=4,
    )
    return logits


def qsa_gluon_block_topk_gfx950(
    logits,
    token_to_request,
    query_positions,
    context_lens,
    out,
    compress_ratio,
    block_topk,
):
    """Each row's ``block_topk`` best visible group ids into ``out``, ``-1``
    padded; a row reads only its visible columns."""
    num_rows = logits.shape[0]
    if num_rows == 0:
        return out
    if logits.stride(-1) != 1 or logits.stride(0) % 4 or logits.data_ptr() % 16:
        raise ValueError("top-k score rows must be contiguous and 16-byte aligned")
    warps = _SELECT_LARGE_WARPS if num_rows >= _SELECT_LARGE_ROWS else _SELECT_WARPS
    group = min(_SELECT_MAX_GROUP, max(1, _SELECT_LIST // (2 * block_topk)))
    cap = max(_SELECT_LIST, 2 * block_topk * group)
    _qsa_block_topk_select_kernel[(num_rows,)](
        logits,
        token_to_request,
        query_positions,
        context_lens,
        out,
        logits.shape[1],
        logits.stride(0),
        out.stride(0),
        context_lens.shape[0],
        RATIO=compress_ratio,
        TOPK=block_topk,
        GROUP=group,
        LIST_VEC=cap // (64 * warps),
        GROUP_UNROLL=_SELECT_GROUP_UNROLL if num_rows < _SELECT_UNROLL_ROWS else 1,
        num_warps=warps,
        **_compile_options(),
    )
    return out


def qsa_gluon_select_groups_gfx950(
    q,
    compressed_k_cache,
    page_table,
    token_to_request,
    query_positions,
    context_lens,
    groups,
    columns,
    block_topk,
    compress_ratio,
    score_divisor,
    logits_workspace_bytes,
):
    """Score and select into ``groups`` (num_tokens, block_topk) int32, chunked
    over rows so the FP32 scores stay within ``logits_workspace_bytes``. Row
    layout as in ``qsa_gluon_block_scores_gfx950``."""
    num_rows = q.shape[0]
    if num_rows == 0:
        return groups
    rows_per_chunk = max(
        1, min(num_rows, logits_workspace_bytes // max(columns * 4, 1))
    )
    large_tile = num_rows >= _SCORE_LARGE_ROWS
    logits = torch.empty(
        (rows_per_chunk, columns), dtype=torch.float32, device=q.device
    )
    for start in range(0, num_rows, rows_per_chunk):
        end = min(num_rows, start + rows_per_chunk)
        chunk = logits[: end - start]
        qsa_gluon_block_scores_gfx950(
            q[start:end],
            compressed_k_cache,
            page_table,
            token_to_request[start:end],
            query_positions[start:end],
            context_lens,
            chunk,
            compress_ratio,
            score_divisor,
            large_tile=large_tile,
        )
        qsa_gluon_block_topk_gfx950(
            chunk,
            token_to_request[start:end],
            query_positions[start:end],
            context_lens,
            groups[start:end],
            compress_ratio,
            block_topk,
        )
    return groups
