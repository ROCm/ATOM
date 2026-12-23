# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""One request's deferred verify step, its device-side metadata in one launch (``ATOM_M3_STEP_PROLOGUE``).

On the device verdict (``ATOM_M3_DEVICE_VERDICT``) three launches of one small program each run between the previous
draft and the forward: ``fill_deferred_decode_ids`` (this step's ids from the previous verify and draft),
``shift_decode_metadata`` (lengths, positions, slots less the rejected drafts) and the sparse rows' valid-column map.
None reads another's output but the map (the shifted length), so for one request one program writes all of them. The
statements are those kernels' own, for one row.
"""

import torch
import triton
import triton.language as tl

try:
    from aiter.ops.triton.utils.fast_launch import fast_launch
except ImportError:

    def fast_launch(kernel, **_):
        return kernel


MAX_WIDTH = 64  # tokens the forward reads


@triton.jit(do_not_specialize=["width", "num_q", "total_q"])
def _step_prologue_kernel(
    ids_ptr,  # [>= width] int32, in place
    decode_src_ptr,  # [1] int32: the request's row in the previous batch, or -1
    cu_q_ptr,  # [2] int32
    prev_ptr,  # [previous bs] the previous verify's ids
    draft_ptr,  # [previous bs, k] the previous drafts
    draft_row_stride,
    width,
    rejected_ptr,  # [previous bs]
    block_tables_ptr,  # [1, W]
    context_lens_ptr,  # [1] int32, in place
    positions_ptr,  # [tokens], in place
    slot_mapping_ptr,  # [tokens] int64, in place
    kv_indptr_ptr,  # [2] int32: entry 1 rewritten
    n_valid_ptr,  # [heads * num_q] int32 out
    num_q,  # query rows of the request in the valid-column map
    total_q,
    page_size: tl.constexpr,
    kv_block_size: tl.constexpr,
    SPARSE_BLOCK: tl.constexpr,
    NUM_IDX_HEADS: tl.constexpr,
    BLOCK_Q: tl.constexpr,  # >= width
):
    src = tl.load(decode_src_ptr)
    carried = src >= 0
    q0 = tl.load(cu_q_ptr)
    q1 = tl.load(cu_q_ptr + 1)
    j = tl.arange(0, BLOCK_Q)
    live = j < (q1 - q0)
    # the ids: the anchor, then the drafts; a new sequence keeps the staged ones
    anchor = tl.load(prev_ptr + src, mask=carried, other=0)
    drafts = tl.load(
        draft_ptr + src * draft_row_stride + (j - 1),
        mask=carried & live & (j > 0),
        other=0,
    )
    tl.store(ids_ptr + q0 + j, tl.where(j == 0, anchor, drafts), mask=carried & live)
    tl.store(ids_ptr + j, 0, mask=(j >= q1) & (j < width))
    # the shift
    r = tl.load(rejected_ptr + src, mask=carried, other=0).to(tl.int32)
    ctx = tl.load(context_lens_ptr) - r
    tl.store(context_lens_ptr, ctx)
    tl.store(kv_indptr_ptr + 1, (ctx + kv_block_size - 1) // kv_block_size)
    moved = carried & (r > 0) & live
    pos = tl.load(positions_ptr + q0 + j, mask=moved, other=0) - r
    tl.store(positions_ptr + q0 + j, pos, mask=moved)
    page = tl.load(block_tables_ptr + pos // page_size, mask=moved, other=0)
    slot = page.to(tl.int64) * page_size + pos % page_size
    tl.store(slot_mapping_ptr + q0 + j, slot, mask=moved)
    # the valid columns of each sparse row, from the shifted length
    n_valid = (ctx - num_q + j + SPARSE_BLOCK) // SPARSE_BLOCK
    for h in tl.static_range(NUM_IDX_HEADS):
        tl.store(n_valid_ptr + h * total_q + j, n_valid, mask=j < num_q)


_launch = fast_launch(_step_prologue_kernel, by_specialization=True)


def step_prologue(
    *,
    fill: dict,  # the deferred `fill_deferred_decode_ids` arguments
    rejected: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_indptr: torch.Tensor,
    n_valid: torch.Tensor,
    num_q: int,
    num_idx_heads: int,
    page_size: int,
    kv_block_size: int,
    sparse_block: int,
) -> torch.Tensor:
    """Run the launch; returns the valid-column map's rows, ``[num_idx_heads * num_q]``."""
    rows = num_idx_heads * num_q
    draft = fill["draft_token_ids"]
    assert (
        fill["src"].shape[0] == 1 and fill["width"] <= MAX_WIDTH and num_q <= MAX_WIDTH
    )
    assert n_valid.numel() >= rows and rejected.is_contiguous()
    assert fill["max_tokens_per_seq"] <= MAX_WIDTH
    _launch[(1,)](
        fill["out"], fill["src"], fill["cu"], fill["prev_token_ids"],
        draft, draft.stride(0), int(fill["width"]),
        rejected, block_tables, context_lens, positions, slot_mapping, kv_indptr,
        n_valid, int(num_q), int(num_q),
        page_size=page_size, kv_block_size=kv_block_size, SPARSE_BLOCK=sparse_block,
        NUM_IDX_HEADS=num_idx_heads, BLOCK_Q=MAX_WIDTH, num_warps=2,
    )  # fmt: skip
    return n_valid[:rows]
