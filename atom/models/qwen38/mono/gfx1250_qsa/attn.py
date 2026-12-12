# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""QSA sparse attention on gfx1250 from the selected groups to the gated o_proj input.

`_qsa_sparse_paged_gqa_gfx1250_kernel` (``ops/qsa_gfx1250.py``) with the three kernels around it folded in:

* the group -> token expansion (`_expand_selected_groups`): a tile's token ids are computed from the row's
  selected groups, its position and its request's context, column for column as the expansion writes them;
* the sigmoid output gate (`sigmoid_mul`): the attention output is rounded to BF16, multiplied by the BF16-rounded
  sigmoid of the gate and rounded again, as `_gated_pointwise_kernel` does;
* with one split the gate is the kernel's epilogue; with more, the split-K reduce (aiter's
  `_mla_decode_fwd_reduce_kernel` math) and the gate are one small kernel instead of two.
"""

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from atom.model_ops.qwen4_exp.ops.qsa_gfx1250 import _BLOCK_H, qsa_gfx1250_launch_config
from atom.model_ops.qwen4_exp.ops.qsa_split_k import split_k_buffers


@gluon.jit
def _expanded_tile_rows(
    groups_base,
    table_base,
    col0,
    col_end,
    columns,
    request_valid,
    history_end,
    full_groups,
    tail_start,
    length,
    kv_head,
    num_cache_pages,
    RATIO: gl.constexpr,
    PAGE_SIZE: gl.constexpr,
    PAGE_TABLE_WIDTH: gl.constexpr,
    ROWS_PER_PAGE: gl.constexpr,
    NUM_KV_HEADS: gl.constexpr,
):
    """Row ids into the `[rows, head_dim]` cache view for one tile, and their validity; invalid columns map to
    row 0 (TDM gather needs in-bounds ids)."""
    cols = col0 + columns
    in_range = cols < col_end
    is_history = cols < history_end
    group = gl.load(groups_base + cols // RATIO, mask=in_range & is_history, other=-1)
    history = gl.where(
        (group >= 0) & (group < full_groups), group * RATIO + cols % RATIO, -1
    )
    tail_offset = cols - history_end
    tail = gl.where(
        (tail_offset >= 0) & (tail_offset < length - tail_start),
        tail_start + tail_offset,
        -1,
    )
    logical = gl.where(in_range, gl.where(is_history, history, tail), -1)
    safe_logical = gl.maximum(logical, 0)
    logical_page = safe_logical // PAGE_SIZE
    page_offset = safe_logical % PAGE_SIZE
    valid = request_valid & (logical >= 0) & (logical_page < PAGE_TABLE_WIDTH)
    physical_page = gl.load(
        table_base + gl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
        mask=valid,
        other=-1,
    )
    valid = valid & (physical_page >= 0) & (physical_page < num_cache_pages)
    rows = physical_page * ROWS_PER_PAGE + page_offset * NUM_KV_HEADS + kv_head
    return gl.where(valid, rows, 0).to(gl.int32), valid


@gluon.jit
def _qsa_gated_gqa_gfx1250_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    groups_ptr,
    context_ptr,
    positions_ptr,
    block_table_ptr,
    token_to_request_ptr,
    gate_ptr,
    output_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    stride_q_token,
    stride_q_head,
    stride_groups_token,
    stride_table_request,
    stride_gate_token,
    stride_output_token,
    stride_output_head,
    num_cache_rows,
    num_cache_pages,
    num_requests,
    softmax_scale,
    TOPK: gl.constexpr,
    N_GROUPS: gl.constexpr,
    RATIO: gl.constexpr,
    PAGE_SIZE: gl.constexpr,
    PAGE_TABLE_WIDTH: gl.constexpr,
    ROWS_PER_PAGE: gl.constexpr,
    NUM_KV_HEADS: gl.constexpr,
    GROUP_SIZE: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    BLOCK_H: gl.constexpr,
    BLOCK_K: gl.constexpr,
    KV_SPLITS: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    num_warps: gl.constexpr,
):
    WARP_SIZE: gl.constexpr = 32
    LOG2E: gl.constexpr = 1.4426950408889634

    if num_warps == 1:
        warp_bases: gl.constexpr = []
    elif num_warps == 2:
        warp_bases: gl.constexpr = [[0, 1]]
    else:
        warp_bases: gl.constexpr = [[0, 1], [0, 2]]
    WMMA: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3, transposed=True, instr_shape=[16, 16, 32], warp_bases=warp_bases
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=WMMA, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=WMMA, k_width=8)
    ROW: gl.constexpr = gl.SliceLayout(1, WMMA)
    COL: gl.constexpr = gl.SliceLayout(0, WMMA)

    TPW_D: gl.constexpr = min(16, HEAD_DIM // 8)
    IO: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 8],
        threads_per_warp=[WARP_SIZE // TPW_D, TPW_D],
        warps_per_cta=[num_warps, 1],
        order=[1, 0],
    )
    INDEX: gl.constexpr = gl.BlockedLayout([1], [WARP_SIZE], [num_warps], [0])
    GATHER: gl.constexpr = gl.BlockedLayout([BLOCK_K], [WARP_SIZE], [num_warps], [0])
    KV_SHARED: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[HEAD_DIM, 8]], [BLOCK_K, HEAD_DIM], [1, 0]
    )

    token = gl.program_id(0)
    kv_head = gl.program_id(1)
    part = gl.program_id(2)

    PARTITION: gl.constexpr = (
        (TOPK + KV_SPLITS * BLOCK_K - 1) // (KV_SPLITS * BLOCK_K)
    ) * BLOCK_K
    col_begin = part * PARTITION
    if col_begin >= TOPK:
        return
    col_end = gl.minimum(col_begin + PARTITION, TOPK)
    num_tiles = gl.cdiv(col_end - col_begin, BLOCK_K)

    request = gl.load(token_to_request_ptr + token)
    request_valid = (request >= 0) & (request < num_requests)
    safe_request = gl.minimum(gl.maximum(request, 0), num_requests - 1)
    # the expansion's per-row counts
    context = gl.load(context_ptr + safe_request).to(gl.int32)
    position = gl.load(positions_ptr + token).to(gl.int32)
    length = gl.where(
        request_valid & (position >= 0) & (position < context), position + 1, 0
    )
    full_groups = length // RATIO
    tail_start = full_groups * RATIO
    history_end = gl.minimum(full_groups, N_GROUPS) * RATIO
    groups_base = groups_ptr + token * stride_groups_token
    table_base = block_table_ptr + safe_request * stride_table_request
    columns = gl.arange(0, BLOCK_K, layout=INDEX)

    first_q_head = kv_head * GROUP_SIZE
    heads = gl.arange(0, BLOCK_H, layout=gl.SliceLayout(1, IO))
    dims = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, IO))
    head_mask = (heads < GROUP_SIZE)[:, None]
    q = gl.amd.cdna4.buffer_load(
        ptr=q_ptr + token * stride_q_token,
        offsets=((first_q_head + heads)[:, None] * stride_q_head + dims[None, :]).to(
            gl.int32
        ),
        mask=head_mask,
        other=0.0,
    )
    q = (q.to(gl.float32) * (softmax_scale * LOG2E)).to(q_ptr.dtype.element_ty)
    q_op = gl.convert_layout(q, dot_a)

    k_bufs = gl.allocate_shared_memory(
        k_cache_ptr.dtype.element_ty, [NUM_STAGES, BLOCK_K, HEAD_DIM], KV_SHARED
    )
    v_bufs = gl.allocate_shared_memory(
        v_cache_ptr.dtype.element_ty, [NUM_STAGES, BLOCK_K, HEAD_DIM], KV_SHARED
    )
    k_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=k_cache_ptr,
        shape=[num_cache_rows, HEAD_DIM],
        strides=[HEAD_DIM, 1],
        block_shape=[BLOCK_K, HEAD_DIM],
        layout=KV_SHARED,
    )
    v_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=v_cache_ptr,
        shape=[num_cache_rows, HEAD_DIM],
        strides=[HEAD_DIM, 1],
        block_shape=[BLOCK_K, HEAD_DIM],
        layout=KV_SHARED,
    )

    rows, valid_0 = _expanded_tile_rows(
        groups_base,
        table_base,
        col_begin,
        col_end,
        columns,
        request_valid,
        history_end,
        full_groups,
        tail_start,
        length,
        kv_head,
        num_cache_pages,
        RATIO,
        PAGE_SIZE,
        PAGE_TABLE_WIDTH,
        ROWS_PER_PAGE,
        NUM_KV_HEADS,
    )
    rows = gl.convert_layout(rows, GATHER)
    gl.amd.gfx1250.tdm.async_gather(k_desc, rows, k_bufs.index(0))
    gl.amd.gfx1250.tdm.async_gather(v_desc, rows, v_bufs.index(0))
    valid_1 = valid_0
    if NUM_STAGES == 3:
        rows, valid_1 = _expanded_tile_rows(
            groups_base,
            table_base,
            col_begin + BLOCK_K,
            col_end,
            columns,
            request_valid,
            history_end,
            full_groups,
            tail_start,
            length,
            kv_head,
            num_cache_pages,
            RATIO,
            PAGE_SIZE,
            PAGE_TABLE_WIDTH,
            ROWS_PER_PAGE,
            NUM_KV_HEADS,
        )
        rows = gl.convert_layout(rows, GATHER)
        gl.amd.gfx1250.tdm.async_gather(k_desc, rows, k_bufs.index(1))
        gl.amd.gfx1250.tdm.async_gather(v_desc, rows, v_bufs.index(1))

    m_i = gl.full([BLOCK_H], -1.0e20, gl.float32, layout=ROW)
    l_i = gl.zeros([BLOCK_H], gl.float32, layout=ROW)
    acc = gl.zeros([BLOCK_H, HEAD_DIM], gl.float32, layout=WMMA)

    for i in range(num_tiles):
        ahead = i + NUM_STAGES - 1
        rows, valid_n = _expanded_tile_rows(
            groups_base,
            table_base,
            col_begin + ahead * BLOCK_K,
            col_end,
            columns,
            request_valid,
            history_end,
            full_groups,
            tail_start,
            length,
            kv_head,
            num_cache_pages,
            RATIO,
            PAGE_SIZE,
            PAGE_TABLE_WIDTH,
            ROWS_PER_PAGE,
            NUM_KV_HEADS,
        )
        rows = gl.convert_layout(rows, GATHER)
        stage_n = ahead % NUM_STAGES
        gl.amd.gfx1250.tdm.async_gather(k_desc, rows, k_bufs.index(stage_n))
        gl.amd.gfx1250.tdm.async_gather(v_desc, rows, v_bufs.index(stage_n))
        gl.amd.gfx1250.tdm.async_wait(2 * (NUM_STAGES - 1))

        stage = i % NUM_STAGES
        k_t = k_bufs.index(stage).permute([1, 0]).load(dot_b)
        scores = gl.amd.gfx1250.wmma(
            q_op, k_t, gl.zeros([BLOCK_H, BLOCK_K], gl.float32, layout=WMMA)
        )
        valid = gl.convert_layout(valid_0, COL)[None, :]
        scores = gl.where(valid, scores, -1.0e20)
        m_new = gl.maximum(m_i, gl.max(scores, axis=1))
        alpha = gl.exp2(m_i - m_new)
        probabilities = gl.where(valid, gl.exp2(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + gl.sum(probabilities, axis=1)
        v_t = v_bufs.index(stage).load(dot_b)
        p_op = gl.convert_layout(probabilities.to(q_ptr.dtype.element_ty), dot_a)
        acc = gl.amd.gfx1250.wmma(p_op, v_t, acc * alpha[:, None])
        m_i = m_new
        if NUM_STAGES == 3:
            valid_0 = valid_1
            valid_1 = valid_n
        else:
            valid_0 = valid_n

    gl.amd.gfx1250.tdm.async_wait(0)

    out_heads = first_q_head + heads
    if KV_SPLITS > 1:
        gl.amd.cdna4.buffer_store(
            gl.convert_layout(acc, IO),
            ptr=output_ptr + token * stride_output_token + part * HEAD_DIM,
            offsets=(out_heads[:, None] * stride_output_head + dims[None, :]).to(
                gl.int32
            ),
            mask=head_mask,
        )
        stat_heads = gl.arange(0, BLOCK_H, layout=ROW)
        stat_offset = (
            token * NUM_KV_HEADS * GROUP_SIZE + first_q_head + stat_heads
        ).to(gl.int64) * KV_SPLITS + part
        stat_mask = stat_heads < GROUP_SIZE
        gl.store(partial_max_ptr + stat_offset, m_i, mask=stat_mask)
        gl.store(partial_sum_ptr + stat_offset, l_i, mask=stat_mask)
    else:
        attn = gl.where(l_i[:, None] > 0, acc / gl.maximum(l_i, 1.0e-20)[:, None], 0.0)
        attn = gl.convert_layout(attn.to(q_ptr.dtype.element_ty), IO).to(gl.float32)
        gate_offsets = (out_heads[:, None] * HEAD_DIM + dims[None, :]).to(gl.int32)
        gate = gl.amd.cdna4.buffer_load(
            ptr=gate_ptr + token * stride_gate_token,
            offsets=gate_offsets,
            mask=head_mask,
            other=0.0,
        ).to(gl.float32)
        gate = (1.0 / (1.0 + gl.exp(-gate))).to(q_ptr.dtype.element_ty).to(gl.float32)
        gl.amd.cdna4.buffer_store(
            (attn * gate).to(output_ptr.dtype.element_ty),
            ptr=output_ptr + token * stride_output_token,
            offsets=(out_heads[:, None] * stride_output_head + dims[None, :]).to(
                gl.int32
            ),
            mask=head_mask,
        )


@triton.jit
def _qsa_reduce_gate_kernel(
    out_ptr,
    partial_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    gate_ptr,
    stride_out_token,
    stride_gate_token,
    NUM_HEADS: tl.constexpr,
    TOPK: tl.constexpr,
    TILE: tl.constexpr,
    SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """The split-K reduce of aiter's `_mla_decode_fwd_reduce_kernel` (all-decode rows, width TOPK), its BF16
    result times the BF16 sigmoid of the gate, rounded to BF16; one program per (token, head, BLOCK_D dims).
    """
    token = tl.program_id(0)
    head = tl.program_id(1)
    tiles_per_segment = tl.cdiv(TOPK, SPLITS * TILE)
    act = tl.cdiv(TOPK, tiles_per_segment * TILE)
    segs = tl.arange(0, SPLITS)
    mask = segs < act
    base = (token.to(tl.int64) * NUM_HEADS + head) * SPLITS
    smax = tl.load(partial_max_ptr + base + segs, mask=mask, other=float("-inf"))
    overall = tl.max(smax)
    ssum = tl.load(partial_sum_ptr + base + segs, mask=mask, other=0.0) * tl.math.exp2(
        smax - overall
    )
    total = tl.sum(ssum)
    dims = tl.program_id(2) * BLOCK_D + tl.arange(0, BLOCK_D)
    seg_out = tl.load(
        partial_ptr + (base + segs)[:, None] * HEAD_DIM + dims[None, :],
        mask=mask[:, None],
        other=0.0,
    )
    seg_out *= tl.math.exp2(smax - overall)[:, None]
    acc = tl.sum(seg_out, axis=0)
    attn = tl.where(total == 0.0, 0.0, acc / total)
    attn = attn.to(out_ptr.dtype.element_ty).to(tl.float32)
    gate = tl.load(gate_ptr + token * stride_gate_token + head * HEAD_DIM + dims).to(
        tl.float32
    )
    gate = tl.sigmoid(gate).to(out_ptr.dtype.element_ty).to(tl.float32)
    tl.store(
        out_ptr + token * stride_out_token + head * HEAD_DIM + dims,
        (attn * gate).to(out_ptr.dtype.element_ty),
    )


def qsa_gated_sparse_gqa(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    groups: torch.Tensor,
    width: int,
    context_lens: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    token_to_request: torch.Tensor,
    gate: torch.Tensor,
    scale: float,
    ratio: int,
    page_table_width: int,
    num_cu: int,
    reduce_cfg: tuple[int, int] = (256, 4),
) -> torch.Tensor:
    """`sigmoid_mul(qsa_sparse_paged_gqa(q, expand(groups)), gate)` as `[tokens, heads * head_dim]` BF16.

    `reduce_cfg`: (dims per program, warps) of the split-K reduce. The default lays the segment sum out as
    aiter's `_mla_decode_fwd_reduce_kernel` launch does (all dims, 4 warps), so the summation order -- and the
    bytes -- match it whatever Triton compiles them; (64, 1) is ~0.7 us faster but its order matched on one
    Triton release and differed by an ulp in rare elements on another."""
    tokens, q_heads, head_dim = q.shape
    pages, page_size, kv_heads, _ = k_cache.shape
    group_size = q_heads // kv_heads
    block_k, num_stages, num_warps, kv_splits = qsa_gfx1250_launch_config(
        tokens, kv_heads, width, num_cu
    )
    rows_per_page = k_cache.stride(0) // head_dim
    num_cache_rows = (pages - 1) * rows_per_page + page_size * kv_heads
    gated = torch.empty((tokens, q_heads * head_dim), dtype=q.dtype, device=q.device)
    if tokens == 0:
        return gated
    attn_view = gated.view(tokens, q_heads, head_dim)
    target, partial_max, partial_sum, _ = split_k_buffers(attn_view, kv_splits)
    _qsa_gated_gqa_gfx1250_kernel[(tokens, kv_heads, kv_splits)](
        q,
        k_cache,
        v_cache,
        groups,
        context_lens,
        positions,
        block_table,
        token_to_request,
        gate,
        target,
        partial_max,
        partial_sum,
        q.stride(0),
        q.stride(1),
        groups.stride(0),
        block_table.stride(0),
        gate.stride(0),
        target.stride(0),
        target.stride(1),
        num_cache_rows,
        pages,
        block_table.shape[0],
        float(scale),
        TOPK=width,
        N_GROUPS=groups.shape[1],
        RATIO=ratio,
        PAGE_SIZE=page_size,
        PAGE_TABLE_WIDTH=page_table_width,
        ROWS_PER_PAGE=rows_per_page,
        NUM_KV_HEADS=kv_heads,
        GROUP_SIZE=group_size,
        HEAD_DIM=head_dim,
        BLOCK_H=_BLOCK_H,
        BLOCK_K=block_k,
        KV_SPLITS=kv_splits,
        NUM_STAGES=num_stages,
        num_warps=num_warps,
    )
    if kv_splits > 1:
        block_d, warps = reduce_cfg
        _qsa_reduce_gate_kernel[(tokens, q_heads, head_dim // block_d)](
            gated,
            target,
            partial_max,
            partial_sum,
            gate,
            gated.stride(0),
            gate.stride(0),
            NUM_HEADS=q_heads,
            TOPK=width,
            TILE=block_k,
            SPLITS=kv_splits,
            HEAD_DIM=head_dim,
            BLOCK_D=block_d,
            num_warps=warps,
        )
    return gated
