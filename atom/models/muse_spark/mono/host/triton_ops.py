# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Custom Triton kernels for the Muse mono host runtime."""

from __future__ import annotations

import triton
import triton.language as tl

# Every kernel below is a single-program scalar metadata update (one row or one
# request): one warp is enough to cover its lanes and keeps the launch minimal.
SCALAR_KERNEL_NUM_WARPS = 1


@triton.jit(
    do_not_specialize=[
        "bt_stride_r",
        "bt_cols",
        "ring_starts_stride_r",
        "block_size",
        "page_tokens",
        "entry_tokens",
        "ring_blocks",
        "ring_tokens",
    ],
    do_not_specialize_on_alignment=[
        "spec_status_ptr",
        "next_ids_ptr",
        "tk_drafts_ptr",
        "input_ids_ptr",
        "positions_ptr",
        "context_lens_ptr",
        "slot_mapping_ptr",
        "kv_indptr_ptr",
        "slot_swa_ptr",
        "ring_slots_ptr",
        "block_tables_ptr",
        "pages_swa_ptr",
        "alloc_ptr",
        "ring_starts_ptr",
    ],
)
def _muse_device_step_advance_kernel(
    spec_status_ptr,  # int32 [3]: [num_acc, num_rejected, num_acc]
    next_ids_ptr,  # int32 [1]: previous verify's next token id
    tk_drafts_ptr,  # int64 [T]: previous topk16 walk draft ids (T = ROWS)
    input_ids_ptr,  # int32 [>=T] out: [next_id, draft[0..T-2]]
    positions_ptr,  # int64 [>=T]: in = previous step's positions, out = new ramp
    context_lens_ptr,  # int32 [1] out: min(anchor + 1 + T, alloc_tok)
    slot_mapping_ptr,  # int64 [T] out: target KV slots (-1 when invalid)
    kv_indptr_ptr,  # int32 [2] out: [0, cdiv(ctx, page_tokens)]
    slot_swa_ptr,  # int64 [T] out: SWA slot mapping
    ring_slots_ptr,  # int64 [T] out: draft-ring context slots
    block_tables_ptr,  # int32 [rows, cols]: scheduler block table row 0
    pages_swa_ptr,  # int32 [>=cols*ratio]: row 0 of the expanded SWA page table
    alloc_ptr,  # int32 [1]: allocated scheduler block count
    ring_starts_ptr,  # int32 [rows, 2]: draft_ring_starts (row 0 col 0 = start)
    bt_stride_r,
    bt_cols,
    ring_starts_stride_r,
    block_size,
    page_tokens,
    entry_tokens,
    ring_blocks,
    ring_tokens,
    T: tl.constexpr,
):
    """Device step advance: one launch at the head of the clean unified decode
    graph derives every per-step device metadata field from the previous
    graph's device verdict (`spec_status[0]` / `next_ids[0]` and the draft ids)
    plus GPU-resident `block_tables` / `page_tables_swa` / `draft_ring_starts`
    / `draft_alloc_pages`.

    Bit-exact mirror of the host metadata path (``T`` = ``ROWS``):
      * input_ids[0..T-1]   = [next_id, int32(drafts[0..T-2])]
      * positions[0..T-1]   = old_positions[num_acc] + 1..T (anchor read BEFORE
                              overwriting positions; 0 RAW overlap)
      * context_lens[0]     = min(int32(anchor + 1 + T), alloc_tok)
      * slot_mapping[0..T-1] = block_tables[pos // block_size] * block_size +
                              pos % block_size, or -1 when out of
                              table/allocation
      * kv_indptr[0..1]     = [0, cdiv(context_lens, page_tokens)]
      * slot_mapping_swa    = page_tables_swa[pos // page_tokens] * page_tokens +
                              pos % page_tokens (or -1 for invalid target slot),
                              the stock `_swa_slot_mapping_kernel` mapping in
                              kernel-page terms: page_tables_swa[col * RATIO + j]
                              is swa_map[block] * RATIO + j, so
                              page_tables_swa[p] * page_tokens + r equals
                              swa_map[block] * block_size + pos % block_size
      * draft_ring_slots    = ring context slots (or -1 outside the ring window)
    """
    lane = tl.arange(0, T)
    ms = lane < T
    raw_acc = tl.load(spec_status_ptr).to(tl.int32)
    num_acc = tl.minimum(tl.maximum(raw_acc, 0), T - 1).to(tl.int64)
    next_id = tl.load(next_ids_ptr).to(tl.int32)

    # ---- input_ids[0..T-1] ---------------------------------------------
    draft_idx = tl.maximum(lane - 1, 0)
    drafts = tl.load(
        tk_drafts_ptr + draft_idx,
        mask=(lane > 0) & ms,
        other=0,
    )
    ids = tl.where(lane == 0, next_id, drafts.to(tl.int32))
    tl.store(input_ids_ptr + lane, ids, mask=ms)

    # ---- positions: read the old anchor first, then write the new ramp ---
    anchor = tl.load(positions_ptr + num_acc).to(tl.int64)
    pos = anchor + 1 + lane.to(tl.int64)
    tl.store(positions_ptr + lane, pos, mask=ms)

    # ---- context_lens = min(int32(anchor + 1 + T), alloc_tok) -----------
    alloc_pages = tl.load(alloc_ptr).to(tl.int32)
    safe_pages = tl.maximum(alloc_pages, 1)
    alloc_tok = (safe_pages * entry_tokens).to(tl.int32)
    ctx_i32 = (anchor + (1 + T)).to(tl.int32)
    ctx = tl.minimum(ctx_i32, alloc_tok)
    tl.store(context_lens_ptr + lane, ctx, mask=lane == 0)

    # ---- slot_mapping[0..T-1] ------------------------------------------
    alloc_tok64 = alloc_tok.to(tl.int64)
    page = pos // block_size
    rem = pos - page * block_size
    in_table = (pos >= 0) & (page >= 0) & (page < bt_cols) & (pos < alloc_tok64)
    safe_page = tl.minimum(tl.maximum(page, 0), tl.maximum(bt_cols - 1, 0))
    entry = tl.load(block_tables_ptr + safe_page, mask=ms, other=0).to(tl.int64)
    slot_raw = entry * block_size + rem
    slot = tl.where(in_table, slot_raw, -1)
    tl.store(slot_mapping_ptr + lane, slot, mask=ms)

    # ---- kv_indptr[0..1] = [0, cdiv(ctx, page_tokens)] -----------------
    kv_end = (ctx + (page_tokens - 1)) // page_tokens
    kv_val = tl.where(lane == 0, 0, kv_end)
    tl.store(kv_indptr_ptr + lane, kv_val, mask=lane < 2)

    # ---- slot_mapping_swa[0..T-1] --------------------------------------
    swa_valid = slot >= 0
    swa_p = tl.where(swa_valid, pos // page_tokens, 0)
    swa_r = pos - swa_p * page_tokens
    swa_entry = tl.load(pages_swa_ptr + swa_p, mask=ms & swa_valid, other=0).to(
        tl.int64
    )
    swa_slot = tl.where(swa_valid, swa_entry * page_tokens + swa_r, -1)
    tl.store(slot_swa_ptr + lane, swa_slot, mask=ms)

    # ---- draft_ring_slots[0..T-1] --------------------------------------
    ring_start = tl.load(ring_starts_ptr).to(tl.int64)
    end64 = ctx.to(tl.int64)
    pos_blk = pos // block_size
    ring_off = pos_blk - (pos_blk // ring_blocks) * ring_blocks
    ring_entries = ring_start + ring_off
    ring_raw = ring_entries * block_size + (pos - pos_blk * block_size)
    ring_keep = (ring_start > 0) & (pos >= end64 - ring_tokens)
    ring_val = tl.where(ring_keep, ring_raw, -1)
    tl.store(ring_slots_ptr + lane, ring_val, mask=ms)


@triton.jit
def _muse_next_id_kernel(
    out_ptr, spec_status_ptr, next_ids_ptr, num_tokens_per_req: tl.constexpr
):
    """next_ids[0] = out[0, clamp(spec_status[0], 0, num_tokens_per_req - 1)]."""
    b = tl.program_id(0)
    base = b * num_tokens_per_req
    acc = tl.load(spec_status_ptr + b)
    idx = tl.minimum(tl.maximum(acc, 0), num_tokens_per_req - 1)
    val = tl.load(out_ptr + base + idx)
    tl.store(next_ids_ptr + b, val)
