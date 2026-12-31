# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The NVFP4 writer of MiniMax-M3's sparse K/V (``ATOM_M3_SPARSE_KV_NVFP4=1``) and of
the index keys beside them (``--index-cache-dtype nvfp4``).

One cached K or V row (one head of one token, head dim D = 128) is two planes of
the same page-128 block:

- payload ``[blocks, Hkv, 128, D // 2]`` uint8: two e2m1 codes per byte, the even
  element in the low nibble;
- scale ``[blocks, Hkv, 128, D // 16]`` uint8: one E4M3 block scale per 16
  elements, unit outer scale.

This is the NVFP4 (MSA-v1) row layout aiter's paged decode reads, 72 bytes per head
and token against 132 for FP8 with its fp32 scale, quantized per 16 elements as
``scale = e4m3(amax / 6)`` with codes rounded half-to-even, saturating at 6.

An index key, one a token, is encoded the same way, in the pages of
:func:`~atom.model_ops.minimax_m3.nvfp4_pages.index_page_views`.

The fused qk-norm / rope / cache kernel (aiter ``fused_qknorm_idxrqknorm``) only
writes model-dtype or FP8 rows on gfx1250. It writes this step's, in the model dtype,
into token-major staging buffers (``slot_mapping`` = token number), and
:func:`kv_nvfp4_store` and :func:`index_nvfp4_store` quantize them into the cache at the
step's real slots.
"""

import torch
import triton
import triton.language as tl

from atom.model_ops.minimax_m3.nvfp4_pages import index_page_views


@triton.jit
def _f32_to_e2m1(x):
    """Round fp32 to e2m1 codes (round half to even, saturating at 6)."""
    a = tl.abs(x)
    mag = (
        (a > 0.25).to(tl.int32)
        + (a >= 0.75).to(tl.int32)
        + (a > 1.25).to(tl.int32)
        + (a >= 1.75).to(tl.int32)
        + (a > 2.5).to(tl.int32)
        + (a >= 3.5).to(tl.int32)
        + (a > 5.0).to(tl.int32)
    )
    return mag | tl.where(x < 0, 8, 0)


@triton.jit
def _nvfp4_store_kernel(
    stage_ptr,  # staged rows (model dtype) of this step's tokens, any page-major layout
    slot_ptr,  # [tokens] int64 cache slot of token t (-1 = padding)
    payload_ptr,  # [blocks, (heads,) PAGE, D // 2] uint8
    scale_ptr,  # [blocks, (heads,) PAGE, D // 16] uint8
    num_tokens,
    stride_st_blk,  # stage stride per 128-token stage page
    stride_st_tok,  # stage stride per token inside a stage page
    stride_st_head,
    stride_p_blk,
    stride_p_head,
    stride_p_pos,
    stride_s_blk,
    stride_s_head,
    stride_s_pos,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    HALF: tl.constexpr = D // 2
    NBLK: tl.constexpr = D // 16
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t < num_tokens
    slot = tl.load(slot_ptr + t, mask=t_mask, other=-1).to(tl.int64)
    valid = t_mask & (slot >= 0)
    t64 = t.to(tl.int64)
    st_row = (t64 // PAGE) * stride_st_blk + (t64 % PAGE) * stride_st_tok
    page = slot // PAGE
    pos = slot % PAGE
    d = tl.arange(0, D)
    pc = tl.arange(0, HALF)
    sc = tl.arange(0, NBLK)
    for h in tl.static_range(NUM_HEADS):
        x = tl.load(
            stage_ptr + (st_row + h * stride_st_head)[:, None] + d[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        blocks = tl.reshape(x, (BLOCK_T, NBLK, 16))
        amax = tl.max(tl.abs(blocks), axis=2)
        scale_e4m3 = (amax / 6.0).to(tl.float8e4nv)
        scale = scale_e4m3.to(tl.float32)
        inv = tl.where(scale > 0.0, 1.0 / scale, 0.0)
        codes = _f32_to_e2m1(blocks * inv[:, :, None])
        lo, hi = tl.split(tl.reshape(codes, (BLOCK_T, HALF, 2)))
        payload = (lo | (hi << 4)).to(tl.uint8)
        p_row = page * stride_p_blk + h * stride_p_head + pos * stride_p_pos
        tl.store(
            payload_ptr + p_row[:, None] + pc[None, :], payload, mask=valid[:, None]
        )
        s_row = page * stride_s_blk + h * stride_s_head + pos * stride_s_pos
        tl.store(
            scale_ptr + s_row[:, None] + sc[None, :],
            scale_e4m3.to(tl.uint8, bitcast=True),
            mask=valid[:, None],
        )


def _nvfp4_store(
    stage, stage_strides, num_heads, head_dim, slot_mapping, payload, scale
):
    """``stage_strides`` = (per stage page, per token, per head) in elements;
    ``payload`` / ``scale`` are ``[blocks, heads, PAGE, x]``."""
    num_tokens = slot_mapping.shape[0]
    p_strides = (payload.stride(0), payload.stride(1), payload.stride(2))
    s_strides = (scale.stride(0), scale.stride(1), scale.stride(2))
    block_t = 16
    _nvfp4_store_kernel[(triton.cdiv(num_tokens, block_t),)](
        stage,
        slot_mapping,
        payload,
        scale,
        num_tokens,
        *stage_strides,
        *p_strides,
        *s_strides,
        D=head_dim,
        PAGE=payload.shape[2],
        NUM_HEADS=num_heads,
        BLOCK_T=block_t,
    )


def kv_nvfp4_store(
    kv_stage: torch.Tensor,  # [stage_pages, 2, PAGE, Hkv, D] model dtype, token-major
    slot_mapping: torch.Tensor,  # [tokens]
    k_payload: torch.Tensor,  # [blocks, Hkv, PAGE, D // 2] uint8
    k_scale: torch.Tensor,  # [blocks, Hkv, PAGE, D // 16] uint8
    v_payload: torch.Tensor,
    v_scale: torch.Tensor,
) -> None:
    """Quantize this step's staged K and V into the paged NVFP4 cache."""
    num_heads, head_dim = kv_stage.shape[3], kv_stage.shape[4]
    strides = (kv_stage.stride(0), kv_stage.stride(2), kv_stage.stride(3))
    _nvfp4_store(
        kv_stage[:, 0], strides, num_heads, head_dim, slot_mapping, k_payload, k_scale
    )
    _nvfp4_store(
        kv_stage[:, 1], strides, num_heads, head_dim, slot_mapping, v_payload, v_scale
    )


def index_nvfp4_store(
    stage: torch.Tensor,  # [stage_pages, PAGE, D] model dtype, token-major
    slot_mapping: torch.Tensor,  # [tokens]
    pages: torch.Tensor,  # [blocks, INDEX_PAGE_BYTES] uint8
) -> None:
    """Quantize this step's staged index keys into the NVFP4 index pages."""
    data, scale = index_page_views(pages)
    _nvfp4_store(
        stage,
        (stage.stride(0), stage.stride(1), 0),
        1,
        stage.shape[2],
        slot_mapping,
        data.unsqueeze(1),
        scale.unsqueeze(1),
    )
