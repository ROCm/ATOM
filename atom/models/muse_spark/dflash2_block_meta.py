# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Fused one-launch block staging for ``MuseSparkDFlash2.build_block_metadata``."""

import triton
import triton.language as tl

from atom.spec_decode.dspark_proposer import stage_anchor_row


def next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


@triton.jit(
    do_not_specialize=[
        "bt_stride",
        "cols",
        "write_ctx_n",
        "scheduled_bs",
        "entry_tokens",
        "pad_ctx_len",
        "vocab_max",
    ],
)
def _stage_block_fused_kernel(
    anchor_ptr,  # [running_bs] int64 out: each row's anchor position
    bt_ptr,  # [running_bs, cols] int32 page ids, row stride bt_stride
    bt_stride,
    cols,
    alloc_ptr,  # [running_bs] int32 device pages each row holds (pad: 1)
    next_ids_ptr,  # [scheduled_bs] int32 verified anchor tokens
    positions_ptr,  # the target step's positions
    rows_ptr,  # [scheduled_bs] each anchor's row in them
    ids_out_ptr,  # [running_bs] int32 out: the block's anchor ids (0 on pad)
    pos_ptr,  # [running_bs, T] int64 out: the block's absolute positions
    slot_ptr,  # [running_bs, T] int64 out: its KV slots, -1 dropped
    ctx_ptr,  # [running_bs] int32 out: context length capped by allocation
    ctx_n_ptr,  # [>=1] int32: receives T when write_ctx_n != 0
    write_ctx_n,  # 0 = no write, 1 = program 0 stores T
    scheduled_bs,
    entry_tokens,
    pad_ctx_len,
    vocab_max,
    T: tl.constexpr,
    TP: tl.constexpr,
):
    """One-launch fused block staging, bit-identical to ``_stage_anchors_kernel``
    + ``anchor + 1..T`` ramp + ``_stage_block_kernel`` + ``AllocationCap.apply``.
    Reads allocated page counts from ``alloc_ptr`` on the device so a whole-step
    graph never syncs on the host, and writes ``ctx_n`` in the same launch when
    ``write_ctx_n`` is set so the staged context rows fold in."""
    i = tl.program_id(0)
    real = i < scheduled_bs
    anchor = stage_anchor_row(
        ids_out_ptr,
        anchor_ptr,
        next_ids_ptr,
        positions_ptr,
        rows_ptr,
        i,
        real,
        vocab_max,
    ).to(tl.int64)
    pages = tl.load(alloc_ptr + i, mask=real, other=1)
    pages = tl.where(real, tl.maximum(pages, 1), 1).to(tl.int32)
    alloc_tok = (pages * entry_tokens).to(tl.int32)
    j = tl.arange(0, TP)
    jm = j < T
    pos = anchor + 1 + j.to(tl.int64)
    tl.store(pos_ptr + i * T + j, pos, mask=jm)
    page = pos // entry_tokens
    in_table = real & (page < cols)
    safe_page = tl.minimum(page, cols - 1)
    entry = tl.load(
        bt_ptr + i.to(tl.int64) * bt_stride + safe_page, mask=jm, other=0
    ).to(tl.int64)
    slot = entry * entry_tokens + (pos % entry_tokens)
    slot = tl.where(jm & in_table & (pos < alloc_tok.to(tl.int64)), slot, -1)
    tl.store(slot_ptr + i * T + j, slot, mask=jm)
    ctx = tl.where(real, (anchor + (1 + T)).to(tl.int32), pad_ctx_len)
    ctx = tl.minimum(ctx, alloc_tok)
    tl.store(ctx_ptr + i, ctx)
    if write_ctx_n != 0 and i == 0:
        tl.store(ctx_n_ptr, T)
