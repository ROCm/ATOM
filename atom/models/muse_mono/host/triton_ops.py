# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Custom Triton kernels for the Muse mono host runtime."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def stage_anchor_row(
    ids_out, positions_out, next_token_ids, positions, rows, i, real, vocab_max
):
    """Stage row ``i``'s anchor token and position (token 0 at position 0 on a
    row that is not ``real``) and return the position. Shared by
    `_stage_anchors_kernel` and a draft's fused block-metadata kernel."""
    # Seatbelt: markov_w1 is a raw nn.Embedding, so a -1 anchor traps it.
    token = tl.load(next_token_ids + i, mask=real, other=0)
    tl.store(ids_out + i, tl.minimum(tl.maximum(token, 0), vocab_max))
    row = tl.load(rows + i, mask=real, other=0)
    anchor = tl.load(positions + row, mask=real, other=0)
    tl.store(positions_out + i, anchor)
    return anchor


@triton.jit(
    do_not_specialize=[
        "bt_stride",
        "cols",
        "scheduled_bs",
        "entry_tokens",
        "pad_ctx_len",
        "vocab_max",
        "write_ctx_n",
    ],
    do_not_specialize_on_alignment=[
        "anchor_ptr",
        "bt_ptr",
        "alloc_ptr",
        "next_ids_ptr",
        "positions_ptr",
        "rows_ptr",
        "ids_out_ptr",
        "pos_ptr",
        "slot_ptr",
        "ctx_ptr",
        "ctx_n_ptr",
    ],
)
def _muse_block_meta_kernel(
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
    # Always a valid int32* (the real 1-element tensor, or a static int32
    # sink when write_ctx_n == 0): no int address, no int_to_ptr cast, and
    # the pointer type never changes between warmup and serving (no i32/i64
    # signature split, no second JIT at the first ctx_n-bearing step).
    ctx_n_ptr,  # [>=1] int32: receives 8 (`MD_NCTX`) when write_ctx_n != 0
    write_ctx_n,  # 0 = no write, 1 = program 0 stores 8 (runtime i32 scalar)
    scheduled_bs,
    entry_tokens,
    pad_ctx_len,
    vocab_max,
    T: tl.constexpr,
    TP: tl.constexpr,
):
    """One request row of the block's metadata, bit-identical to the chain
    ``_stage_anchors_kernel`` + ``anchor + 1..T`` ramp + ``_stage_block_kernel``
    + ``AllocationCap.apply`` (``slots.masked_fill_(block_positions >= alloc)``
    and ``torch.minimum(ctx_lens, alloc)``): pages come from the step's device
    ``draft_alloc_pages`` (int32, pad rows masked to 1), so the host never
    syncs, uploads or walks the allocation. A position is dropped (slot -1)
    past the table or past the allocation; a padded row keeps slot -1 and
    ``pad_ctx_len`` (capped by one entry, as ``torch.minimum`` does).
    ``write_ctx_n != 0`` stores int32 8 at ``ctx_n_ptr`` (program 0 only)."""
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
    # `real` selects but does not suppress the load: mask it so a padded
    # program never reads past the published pages.
    pages = tl.load(alloc_ptr + i, mask=real, other=1)
    pages = tl.where(real, tl.maximum(pages, 1), 1).to(tl.int32)
    # int32 as `AllocationCap`: `alloc.mul_(entry_tokens)` wraps in int32 and
    # both the slot mask and `torch.minimum` read that width.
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
        tl.store(ctx_n_ptr, 8)


@triton.jit(
    do_not_specialize=[
        "blocks_stride_r",
        "blocks_stride_c",
        "table_stride_r",
        "swap_stride_r",
        "n_slot",
        "cols",
        "rows",
        "active_pages",
        "max_q_tokens",
        "page_tokens",
    ]
)
def _muse_expand_meta_kernel(
    blocks_ptr,  # int32 [rows, cols], strides (blocks_stride_r, blocks_stride_c)
    table_ptr,  # int32 [rows, cols * RATIO], row stride table_stride_r
    swap_ptr,  # int32 [rows, cols * RATIO] (page_tables_swa), row stride swap_stride_r
    smap_ptr,  # int32 [num_blocks]
    slot_ptr,  # int64 [n_slot]
    slot_out_ptr,  # int64 [n_slot]
    blocks_stride_r,
    blocks_stride_c,
    table_stride_r,
    swap_stride_r,
    n_slot,
    cols,  # runtime: blocks.shape[1] changes as sequences grow; never constexpr
    rows,  # runtime: blocks.shape[0]
    active_pages,  # per-row active page count
    ctx_ptr,  # int32*: context_lens view; only read when BOUND_DEVICE
    max_q_tokens,  # query width bound for BOUND_DEVICE
    page_tokens,  # tokens per kernel page (builder block_size)
    RATIO: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_SWAP: tl.constexpr,
    HAS_SLOT: tl.constexpr,
    BLOCK: tl.constexpr,
    BOUND_DEVICE: tl.constexpr,
):
    """Replace `_muse_expand_pages` + `_swa_expand`'s integer chains (page
    tables, SWA page tables and SWA slot mapping) with one launch on the
    persistent buffers.

    Only the first `active_pages` pages of every row are written
    (rows of `active_pages` packed into the program space; each program owns a
    BLOCK-column tile of one row).  `BOUND_DEVICE` derives the page bound from
    the step's device `context_lens` (for a captured graph whose grid is
    fixed); otherwise `active_pages` is the host-computed bound.

    Bit-exact to the PyTorch ops, including int32 wrap, `clamp_min(0) // bs`,
    `s % bs` on valid (s >= 0) slots and the -1 on negative slots. Every
    program writes its slice of all enabled outputs: no cross-program ordering
    exists, so the launch is CUDA-graph capturable on static buffers. (The
    `swa_assign` scatter needs its own launch because its smap writes must
    complete before arbitrary smap gathers in this kernel.)
    """
    pid = tl.program_id(0)
    ep = pid
    if BOUND_DEVICE:
        max_ctx = tl.load(ctx_ptr)
        tok = tl.maximum(max_ctx, 0) + max_q_tokens + 8
        active = (tok + page_tokens - 1) // page_tokens + 16
        active = tl.minimum(tl.maximum(active, 1), cols * RATIO)
    else:
        active = tl.minimum(tl.maximum(active_pages, 1), cols * RATIO)
    row_blocks = (active + BLOCK - 1) // BLOCK
    r = ep // row_blocks
    rb = ep - r * row_blocks
    local = rb * BLOCK + tl.arange(0, BLOCK)
    is_row = r < rows
    m = is_row & (local < active)
    c = local // RATIO
    k = local - c * RATIO
    blk_off = r * blocks_stride_r + c * blocks_stride_c
    b = tl.load(blocks_ptr + blk_off, mask=m, other=0)
    tl.store(
        table_ptr + r * table_stride_r + c * RATIO + k,
        b * RATIO + k,
        mask=m,
    )

    if HAS_SWAP:
        # page_tables_swa: smap[blocks[r, c]] * RATIO + k
        p = tl.load(smap_ptr + b, mask=m, other=0)
        tl.store(
            swap_ptr + r * swap_stride_r + c * RATIO + k,
            p * RATIO + k,
            mask=m,
        )

    if HAS_SLOT:
        offs = ep * BLOCK + tl.arange(0, BLOCK)
        ms = offs < n_slot
        s = tl.load(slot_ptr + offs, mask=ms, other=-1)
        valid = s >= 0
        # `s.clamp_min(0) // BLOCK_SIZE`: nonnegative floor division; invalid
        # slots index 0 just like the clamp does, then select -1 below.
        idx = tl.where(valid, s // BLOCK_SIZE, 0)
        sp = tl.load(smap_ptr + idx, mask=ms & valid, other=0)
        mapped = sp.to(tl.int64) * BLOCK_SIZE + (s - idx * BLOCK_SIZE)
        tl.store(
            slot_out_ptr + offs,
            tl.where(valid, mapped, -1),
            mask=ms,
        )


@triton.jit(
    do_not_specialize=[
        "draft_row_stride",
        "num_requests",
        "width",
        "n_fill_progs",
        "blocks_stride_r",
        "blocks_stride_c",
        "table_stride_r",
        "swap_stride_r",
        "n_slot",
        "cols",
        "rows",
        "active_pages",
        "max_q_tokens",
        "page_tokens",
    ],
    do_not_specialize_on_alignment=[
        "ids_out_ptr",
        "cu_ptr",
        "src_ptr",
        "prev_ptr",
        "draft_ptr",
        "blocks_ptr",
        "table_ptr",
        "swap_ptr",
        "smap_ptr",
        "slot_ptr",
        "slot_out_ptr",
        "ctx_ptr",
    ],
)
def _muse_fill_expand_meta_kernel(
    ids_out_ptr,  # int32 [>=width] staged scheduler ids / fill-deferred output
    cu_ptr,  # int32 [bs+1] exclusive prefix sum
    src_ptr,  # int32 [bs] prev-row or NEW_SEQUENCE
    prev_ptr,  # int32 [>=num_prev] last step's sampled ids
    draft_ptr,  # int32 [num_prev, k] or prev_ptr when HAS_DRAFT is false
    draft_row_stride,
    num_requests,
    width,
    n_fill_progs,  # programs [0, n_fill_progs) run the fill-deferred task
    blocks_ptr,  # int32 [rows, cols]
    table_ptr,  # int32 [rows, cols*RATIO]
    swap_ptr,  # int32 [rows, cols*RATIO]
    smap_ptr,  # int32 [num_blocks]
    slot_ptr,  # int64 [n_slot]
    slot_out_ptr,  # int64 [n_slot]
    blocks_stride_r,
    blocks_stride_c,
    table_stride_r,
    swap_stride_r,
    n_slot,
    cols,
    rows,
    active_pages,
    ctx_ptr,
    max_q_tokens,
    page_tokens,
    BLOCK_Q: tl.constexpr,
    BLOCK_PAD: tl.constexpr,
    HAS_DRAFT: tl.constexpr,
    RATIO: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_SWAP: tl.constexpr,
    HAS_SLOT: tl.constexpr,
    BLOCK: tl.constexpr,
    BOUND_DEVICE: tl.constexpr,
):
    """`_fill_deferred_decode_ids_kernel` + `_muse_expand_meta_kernel` in one
    launch.  The two tasks are independent (disjoint outputs), so their
    programs share one grid without cross-program ordering; the SWA assign
    scatter still runs as its own earlier launch because this task's SWAP
    reads depend on it.

    The expand programs cover only `active_pages` pages of every row
    (packed by row) plus enough programs for `n_slot`; `BOUND_DEVICE`
    derives the bound from the device `context_lens` instead of the host
    scalar `active_pages`."""
    pid = tl.program_id(0)
    if pid < n_fill_progs:
        i = pid
        if i >= num_requests:
            col = (i - num_requests) * BLOCK_PAD + tl.arange(0, BLOCK_PAD)
            end = tl.load(cu_ptr + num_requests)
            tl.store(ids_out_ptr + col, 0, mask=(col >= end) & (col < width))
        else:
            src = tl.load(src_ptr + i)
            if src >= 0:
                start = tl.load(cu_ptr + i)
                end = tl.load(cu_ptr + i + 1)
                col = tl.arange(0, BLOCK_Q)
                live = col < (end - start)
                val = tl.load(prev_ptr + src)
                if HAS_DRAFT:
                    drafts = tl.load(
                        draft_ptr + src * draft_row_stride + (col - 1),
                        mask=live & (col > 0),
                        other=0,
                    )
                    val = tl.where(col == 0, val, drafts)
                else:
                    val = tl.broadcast_to(val, [BLOCK_Q])
                tl.store(ids_out_ptr + start + col, val, mask=live)
    else:
        ep = pid - n_fill_progs
        if BOUND_DEVICE:
            max_ctx = tl.load(ctx_ptr)
            tok = tl.maximum(max_ctx, 0) + max_q_tokens + 8
            active = (tok + page_tokens - 1) // page_tokens + 16
            active = tl.minimum(tl.maximum(active, 1), cols * RATIO)
        else:
            active = tl.minimum(tl.maximum(active_pages, 1), cols * RATIO)
        row_blocks = (active + BLOCK - 1) // BLOCK
        r = ep // row_blocks
        rb = ep - r * row_blocks
        local = rb * BLOCK + tl.arange(0, BLOCK)
        is_row = r < rows
        m = is_row & (local < active)
        c = local // RATIO
        k = local - c * RATIO
        blk_off = r * blocks_stride_r + c * blocks_stride_c
        b = tl.load(blocks_ptr + blk_off, mask=m, other=0)
        tl.store(
            table_ptr + r * table_stride_r + c * RATIO + k,
            b * RATIO + k,
            mask=m,
        )
        if HAS_SWAP:
            p = tl.load(smap_ptr + b, mask=m, other=0)
            tl.store(
                swap_ptr + r * swap_stride_r + c * RATIO + k,
                p * RATIO + k,
                mask=m,
            )
        if HAS_SLOT:
            offs = ep * BLOCK + tl.arange(0, BLOCK)
            ms = offs < n_slot
            s = tl.load(slot_ptr + offs, mask=ms, other=-1)
            valid = s >= 0
            idx = tl.where(valid, s // BLOCK_SIZE, 0)
            sp = tl.load(smap_ptr + idx, mask=ms & valid, other=0)
            mapped = sp.to(tl.int64) * BLOCK_SIZE + (s - idx * BLOCK_SIZE)
            tl.store(
                slot_out_ptr + offs,
                tl.where(valid, mapped, -1),
                mask=ms,
            )


@triton.jit(
    do_not_specialize=[
        "draft_row_stride",
        "num_requests",
        "width",
        "n_fill_progs",
        "n_slot",
    ],
    do_not_specialize_on_alignment=[
        "ids_out_ptr",
        "cu_ptr",
        "src_ptr",
        "prev_ptr",
        "draft_ptr",
        "smap_ptr",
        "slot_ptr",
        "slot_out_ptr",
    ],
)
def _muse_clean_lite_meta_kernel(
    ids_out_ptr,  # int32 [>=width] staged scheduler ids / fill-deferred output
    cu_ptr,  # int32 [bs+1] exclusive prefix sum
    src_ptr,  # int32 [bs] prev-row or NEW_SEQUENCE
    prev_ptr,  # int32 [>=num_prev] last step's sampled ids
    draft_ptr,  # int32 [num_prev, k] or prev_ptr when HAS_DRAFT is false
    draft_row_stride,
    num_requests,
    width,
    n_fill_progs,  # programs [0, n_fill_progs) run the fill-deferred task
    smap_ptr,  # int32 [num_blocks]
    slot_ptr,  # int64 [n_slot]
    slot_out_ptr,  # int64 [n_slot]
    n_slot,
    BLOCK_Q: tl.constexpr,
    BLOCK_PAD: tl.constexpr,
    HAS_DRAFT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Clean-lite metadata kernel.  The two remaining independent tasks of
    a clean decode step: the deferred `fill_deferred_decode_ids` task (verbatim
    from `_muse_fill_expand_meta_kernel`) and the `slot_mapping_swa` mapping
    (verbatim from its HAS_SLOT branch), with no page expansion at all.

    Only called when `_muse_tables_clean` proved `page_tables` and
    `page_tables_swa` already hold every page this step's attention can read
    and no block table/SWA mapping changed since the last full expansion.
    Bit-exact to the fused kernel's two branches."""
    pid = tl.program_id(0)
    if pid < n_fill_progs:
        i = pid
        if i >= num_requests:
            col = (i - num_requests) * BLOCK_PAD + tl.arange(0, BLOCK_PAD)
            end = tl.load(cu_ptr + num_requests)
            tl.store(ids_out_ptr + col, 0, mask=(col >= end) & (col < width))
        else:
            src = tl.load(src_ptr + i)
            if src >= 0:
                start = tl.load(cu_ptr + i)
                end = tl.load(cu_ptr + i + 1)
                col = tl.arange(0, BLOCK_Q)
                live = col < (end - start)
                val = tl.load(prev_ptr + src)
                if HAS_DRAFT:
                    drafts = tl.load(
                        draft_ptr + src * draft_row_stride + (col - 1),
                        mask=live & (col > 0),
                        other=0,
                    )
                    val = tl.where(col == 0, val, drafts)
                else:
                    val = tl.broadcast_to(val, [BLOCK_Q])
                tl.store(ids_out_ptr + start + col, val, mask=live)
    else:
        ep = pid - n_fill_progs
        offs = ep * BLOCK + tl.arange(0, BLOCK)
        ms = offs < n_slot
        s = tl.load(slot_ptr + offs, mask=ms, other=-1)
        valid = s >= 0
        idx = tl.where(valid, s // BLOCK_SIZE, 0)
        sp = tl.load(smap_ptr + idx, mask=ms & valid, other=0)
        mapped = sp.to(tl.int64) * BLOCK_SIZE + (s - idx * BLOCK_SIZE)
        tl.store(
            slot_out_ptr + offs,
            tl.where(valid, mapped, -1),
            mask=ms,
        )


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
        "smap_ptr",
        "alloc_ptr",
        "ring_starts_ptr",
    ],
)
def _muse_device_step_advance_kernel(
    spec_status_ptr,  # int32 [3]: [num_acc, num_rejected, num_acc]
    next_ids_ptr,  # int32 [1]: previous verify's next token id
    tk_drafts_ptr,  # int64 [7]: previous topk16 walk draft ids
    input_ids_ptr,  # int32 [>=8] out: [next_id, draft[0..6]]
    positions_ptr,  # int64 [>=8]: in = previous step's positions, out = new ramp
    context_lens_ptr,  # int32 [1] out: min(anchor + 9, alloc_tok)
    slot_mapping_ptr,  # int64 [8] out: target KV slots (-1 when invalid)
    kv_indptr_ptr,  # int32 [2] out: [0, cdiv(ctx, page_tokens)]
    slot_swa_ptr,  # int64 [8] out: SWA slot mapping
    ring_slots_ptr,  # int64 [8] out: draft-ring context slots
    block_tables_ptr,  # int32 [rows, cols]: scheduler block table row 0
    smap_ptr,  # int32 [num_blocks]: swa_map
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
    plus GPU-resident `block_tables` / `swa_map` / `draft_ring_starts` /
    `draft_alloc_pages`.

    Bit-exact mirror of the host metadata path:
      * input_ids[0..7]   = [next_id, int32(drafts[0..6])]
      * positions[0..7]   = old_positions[num_acc] + 1..8 (anchor read BEFORE
                            overwriting positions; 0 RAW overlap)
      * context_lens[0]   = min(int32(anchor + 9), alloc_tok)
      * slot_mapping[0..7] = block_tables[pos // block_size] * block_size +
                            pos % block_size, or -1 when out of table/allocation
      * kv_indptr[0..1]   = [0, cdiv(context_lens, page_tokens)]
      * slot_mapping_swa  = swa_map[s // block_size] * block_size + s % block_size
                            (or -1 for invalid target slot)
      * draft_ring_slots  = ring context slots (or -1 outside the ring window)
    """
    lane = tl.arange(0, T)
    ms = lane < T
    raw_acc = tl.load(spec_status_ptr).to(tl.int32)
    num_acc = tl.minimum(tl.maximum(raw_acc, 0), T - 1).to(tl.int64)
    next_id = tl.load(next_ids_ptr).to(tl.int32)

    # ---- input_ids[0..7] ------------------------------------------------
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

    # ---- context_lens = min(int32(anchor + 9), alloc_tok) ---------------
    alloc_pages = tl.load(alloc_ptr).to(tl.int32)
    safe_pages = tl.maximum(alloc_pages, 1)
    alloc_tok = (safe_pages * entry_tokens).to(tl.int32)
    ctx_i32 = (anchor + (1 + T)).to(tl.int32)
    ctx = tl.minimum(ctx_i32, alloc_tok)
    tl.store(context_lens_ptr + lane, ctx, mask=lane == 0)

    # ---- slot_mapping[0..7] --------------------------------------------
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

    # ---- slot_mapping_swa[0..7] ----------------------------------------
    swa_valid = slot >= 0
    swa_idx = tl.where(swa_valid, slot // block_size, 0)
    sp = tl.load(
        smap_ptr + swa_idx,
        mask=ms & swa_valid,
        other=0,
    ).to(tl.int64)
    swa_raw = sp * block_size + (slot - swa_idx * block_size)
    swa_slot = tl.where(swa_valid, swa_raw, -1)
    tl.store(slot_swa_ptr + lane, swa_slot, mask=ms)

    # ---- draft_ring_slots[0..7] ----------------------------------------
    ring_start = tl.load(ring_starts_ptr).to(tl.int64)
    end64 = ctx.to(tl.int64)
    pos_blk = pos // block_size
    ring_off = pos_blk - (pos_blk // ring_blocks) * ring_blocks
    ring_entries = ring_start + ring_off
    ring_raw = ring_entries * block_size + (pos - pos_blk * block_size)
    ring_keep = (ring_start > 0) & (pos >= end64 - ring_tokens)
    ring_val = tl.where(ring_keep, ring_raw, -1)
    tl.store(ring_slots_ptr + lane, ring_val, mask=ms)


@triton.jit(do_not_specialize=["n"])
def _swa_assign_scatter_kernel(
    both_ptr,  # int32 [2 * n]: ids then pages
    smap_ptr,  # int32 [num_blocks]
    n,
    BLOCK: tl.constexpr,
):
    """`smap[ids] = pages` without the intermediate `.long()` cast tensor."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    idx = tl.load(both_ptr + offs, mask=m, other=0)
    val = tl.load(both_ptr + n + offs, mask=m, other=0)
    tl.store(smap_ptr + idx, val, mask=m)


@triton.jit(
    do_not_specialize=[
        "cols",
        "ring_blocks",
        "starts_stride_r",
        "table_stride_r",
    ]
)
def _draft_ring_table_kernel(
    starts_ptr,  # int32 [rows, 2] (ring_starts, holds_flag)
    table_ptr,  # int32 [rows, cols]
    cols,
    ring_blocks,
    starts_stride_r,
    table_stride_r,
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0)
    blk = tl.program_id(1)
    st = r * starts_stride_r
    s0 = tl.load(starts_ptr + st)
    s1 = tl.load(starts_ptr + st + 1)
    c = blk * BLOCK + tl.arange(0, BLOCK)
    m = c < cols
    val = s1 * (c % ring_blocks) + s0
    tl.store(table_ptr + r * table_stride_r + c, val, mask=m)


@triton.jit
def _muse_next_id_kernel(out_ptr, spec_status_ptr, next_ids_ptr, rq: tl.constexpr):
    """next_ids[0] = out[0, clamp(spec_status[0], 0, rq - 1)] for one request."""
    b = tl.program_id(0)
    base = b * rq
    acc = tl.load(spec_status_ptr + b)
    idx = tl.minimum(tl.maximum(acc, 0), rq - 1)
    val = tl.load(out_ptr + base + idx)
    tl.store(next_ids_ptr + b, val)


_KERNEL_NAMES = (
    "_muse_block_meta_kernel",
    "_muse_expand_meta_kernel",
    "_muse_fill_expand_meta_kernel",
    "_muse_clean_lite_meta_kernel",
    "_muse_device_step_advance_kernel",
    "_swa_assign_scatter_kernel",
    "_draft_ring_table_kernel",
    "_muse_next_id_kernel",
)


def kernels():
    """Mapping of kernel name to the Triton JIT function."""
    return {name: globals()[name] for name in _KERNEL_NAMES}


def get(name):
    """The Triton JIT function registered under ``name``."""
    return kernels()[name]
