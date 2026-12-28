# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Custom Triton kernels and launch plans for the Muse mono host runtime."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from atom.models.muse_spark.mono.config import ROWS

from .shadows import contig, ok_1d, ok_2d

# Every kernel below is a single-program scalar metadata update (one row or one
# request): one warp is enough to cover its lanes and keeps the launch minimal.
SCALAR_KERNEL_NUM_WARPS = 1

ADV_PLAN_VARS = (
    "input_ids",
    "positions",
    "context_lens",
    "slot_mapping",
    "kv_indptr",
    "block_tables",
    "draft_ring_slots",
    "draft_ring_starts",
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
def muse_next_id_kernel(
    out_ptr, spec_status_ptr, next_ids_ptr, num_tokens_per_req: tl.constexpr
):
    """next_ids[0] = out[0, clamp(spec_status[0], 0, num_tokens_per_req - 1)]."""
    b = tl.program_id(0)
    base = b * num_tokens_per_req
    acc = tl.load(spec_status_ptr + b)
    idx = tl.minimum(tl.maximum(acc, 0), num_tokens_per_req - 1)
    val = tl.load(out_ptr + base + idx)
    tl.store(next_ids_ptr + b, val)


# ------------------------------------------------------- launch plans


def tensor_sig(t):
    return (
        int(t.data_ptr()),
        tuple(int(x) for x in t.shape),
        tuple(int(x) for x in t.stride()),
        str(t.dtype),
    )


def _adv_scalars(runner, builder):
    forward_vars = runner.forward_vars
    window = builder.state_owner.window
    blocks = forward_vars["block_tables"].gpu
    ring_starts = forward_vars["draft_ring_starts"].gpu
    return (
        int(blocks.stride(0)),
        int(blocks.shape[1]),
        int(ring_starts.stride(0)),
        int(runner.block_size),
        int(builder.block_size),
        int(runner.block_size),
        int(window.ring_blocks),
        int(window.ring_tokens),
    )


def _adv_tensors(runner, captured, verifier, head, draft_alloc_pages):
    forward_vars = runner.forward_vars
    return (
        verifier.spec_status,
        head.next_ids_buffer(verifier),
        head.draft_tokens_buffer,
        forward_vars["input_ids"].gpu,
        forward_vars["positions"].gpu,
        forward_vars["context_lens"].gpu,
        forward_vars["slot_mapping"].gpu,
        forward_vars["kv_indptr"].gpu,
        captured.slot_mapping_swa,
        forward_vars["draft_ring_slots"].gpu,
        forward_vars["block_tables"].gpu,
        captured.page_tables_swa,
        draft_alloc_pages[:1],
        forward_vars["draft_ring_starts"].gpu,
    )


def make_step_advance_plan(
    runner, builder, captured, verifier, head, draft_alloc_pages
):
    """Frozen step-advance launch plan, or None when a static
    buffer/layout/scalar is off."""
    if (
        verifier is None
        or head is None
        or captured is None
        or draft_alloc_pages is None
    ):
        return None
    forward_vars = runner.forward_vars
    owner = builder.state_owner
    window = owner.window if owner is not None else None
    if window is None:
        return None
    if any(name not in forward_vars for name in ADV_PLAN_VARS):
        return None
    spec = verifier.spec_status
    next_ids = head.next_ids_buffer(verifier)
    tk = head.draft_tokens_buffer
    blocks = forward_vars["block_tables"].gpu
    ratio = int(builder.block_ratio)
    if not (
        contig(spec, torch.int32, 3)
        and contig(next_ids, torch.int32, 1)
        and contig(tk, torch.int64, ROWS - 1)
        and ok_1d(forward_vars["input_ids"].gpu, torch.int32, ROWS)
        and ok_1d(forward_vars["positions"].gpu, torch.int64, ROWS)
        and ok_1d(forward_vars["context_lens"].gpu, torch.int32, 1)
        and ok_1d(forward_vars["slot_mapping"].gpu, torch.int64, ROWS)
        and ok_1d(forward_vars["kv_indptr"].gpu, torch.int32, 2)
        and ok_1d(captured.slot_mapping_swa, torch.int64, ROWS)
        and ok_1d(forward_vars["draft_ring_slots"].gpu, torch.int64, ROWS)
        and ok_2d(blocks, torch.int32)
        and ok_2d(captured.page_tables_swa, torch.int32)
        and int(captured.page_tables_swa.shape[1]) >= int(blocks.shape[1]) * ratio
        and ok_1d(draft_alloc_pages, torch.int32, 1)
        and ok_2d(forward_vars["draft_ring_starts"].gpu, torch.int32, 1, 2)
    ):
        return None
    scalars = _adv_scalars(runner, builder)
    if min(scalars) <= 0:
        return None
    args = _adv_tensors(runner, captured, verifier, head, draft_alloc_pages)
    args = args + scalars
    sig = tuple(tensor_sig(t) for t in args[:14]) + tuple(scalars)
    return {
        "kernel": _muse_device_step_advance_kernel,
        "grid": (1, 1, 1),
        "args": args,
        "kwargs": {"T": ROWS, "num_warps": SCALAR_KERNEL_NUM_WARPS},
        "sig": sig,
    }


def step_advance_sig_now(runner, builder, captured, verifier, head, draft_alloc_pages):
    if (
        verifier is None
        or head is None
        or captured is None
        or draft_alloc_pages is None
    ):
        return None
    owner = builder.state_owner
    if owner is None or owner.window is None:
        return None
    tensors = _adv_tensors(runner, captured, verifier, head, draft_alloc_pages)
    if any(t is None for t in tensors):
        return None
    scalars = _adv_scalars(runner, builder)
    return tuple(tensor_sig(t) for t in tensors) + tuple(scalars)


def adv_compile_key(plan):
    kwargs = plan["kwargs"]
    static = (kwargs.get("T"), kwargs.get("num_warps"))
    dtypes = tuple(
        a.dtype if isinstance(a, torch.Tensor) else None for a in plan["args"]
    )
    return (id(plan["kernel"]), (1, 1, 1), static, dtypes)


def warm_step_advance(plan, device, runners):
    """Compile the step-advance kernel on safe scratch buffers before graph
    capture (never a JIT compile inside a capture); returns (compiled, refs)."""
    if plan is None:
        return None, None
    key = adv_compile_key(plan)
    if key in runners:
        return runners[key], None

    def _z(n, dtype):
        return torch.zeros(n, dtype=dtype, device=device)

    scalars_list = [int(a) for a in plan["args"][14:]]
    real_bt_cols = scalars_list[1] if len(scalars_list) > 1 else 2
    scratch_bt_cols = max(2, real_bt_cols, 16)
    if scalars_list:
        scalars_list[0] = scratch_bt_cols
    if len(scalars_list) > 1:
        scalars_list[1] = scratch_bt_cols
    scratch_args = (
        _z(3, torch.int32),
        _z(1, torch.int32),
        _z(ROWS - 1, torch.int64),
        _z(ROWS, torch.int32),
        _z(ROWS, torch.int64),
        _z(1, torch.int32),
        _z(ROWS, torch.int64),
        _z(2, torch.int32),
        _z(ROWS, torch.int64),
        _z(ROWS, torch.int64),
        torch.zeros((1, scratch_bt_cols), dtype=torch.int32, device=device),
        _z(16, torch.int32),
        _z(1, torch.int32),
        torch.zeros((1, 2), dtype=torch.int32, device=device),
    ) + tuple(scalars_list)
    grid = tuple(int(x) for x in plan["grid"])
    compiled = plan["kernel"][grid](*scratch_args, **plan["kwargs"])
    if compiled is not None:
        if len(runners) >= 8:
            runners.clear()
        runners[key] = compiled
        return compiled, scratch_args
    return None, scratch_args


def launch_step_advance(plan, runners) -> None:
    if plan is None:
        return
    key = adv_compile_key(plan)
    grid = tuple(int(x) for x in plan["grid"])
    compiled = runners.get(key)
    if compiled is not None:
        compiled[grid](*plan["args"], plan["kwargs"]["T"])
        return
    compiled = plan["kernel"][grid](*plan["args"], **plan["kwargs"])
    if compiled is not None:
        runners[key] = compiled
