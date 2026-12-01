# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A deferred speculative decode step's attention metadata, shifted on the
device by the previous verify's rejected-draft counts.

A deferred step's scheduler lays every carried request out at its full
reservation: the previous verify window's `k + 1` slots all still counted in
`context_lens`. The host takes that window's verdict (`recv_spec_status`) and
subtracts each request's rejected count before it writes the metadata
(`tokenIDProcessor.verify_ctx_lens`). A builder that consumes the verdict on the
device (`AttentionMetadataBuilder.consumes_device_verdict`) has the host write
the metadata at the reservation instead -- no wait -- and this one launch,
after the metadata's upload and before anything reads it, subtracts the count
the previous verify left on the device:

* ``context_lens[i] -= r``, ``r`` the rejected count of request ``i``'s row in
  the previous batch (``decode_src[i]``, -1 for a request with no such row);
* each of its query tokens' ``positions[j] -= r`` and ``slot_mapping[j]``
  re-derived from the block table: ``table[i, pos // page] * page + pos % page``;
* ``kv_indptr`` rebuilt from the shifted lengths: the prefix sums of
  ``cdiv(len, kv_block)``, flat over the pad rows.

That is everything `AiterAttentionMetadataBuilder.stage_decode` derives from
`verify_ctx_lens`; the GPU work that reads them (`finish_decode`: the KV
indices, the FlyDSL plan, the sparse tables) runs after. `max_seqlen_k` stays
the reservation's, an upper bound, which a replayed whole-forward decode graph
does not read (its grids were sized at capture).
"""

import torch
import triton
import triton.language as tl

try:
    from aiter.ops.triton.utils.fast_launch import fast_launch
except ImportError:  # aiter before ROCm/aiter#8061: Triton's own dispatch

    def fast_launch(kernel, **_):
        return kernel


@triton.jit
def _add(a, b):
    return a + b


@triton.jit(do_not_specialize=["bt_stride", "bs", "running_bs"])
def _decode_shift_kernel(
    decode_src_ptr,
    rejected_ptr,
    cu_q_ptr,
    block_tables_ptr,
    bt_stride,
    context_lens_ptr,
    positions_ptr,
    slot_mapping_ptr,
    kv_indptr_ptr,
    bs,
    running_bs,
    page_size: tl.constexpr,
    kv_block_size: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_Q: tl.constexpr,
):
    rows = tl.arange(0, BLOCK_B)
    live = rows < bs
    src = tl.load(decode_src_ptr + rows, mask=live, other=-1)
    carried = live & (src >= 0)
    r = tl.load(rejected_ptr + src, mask=carried, other=0).to(tl.int32)
    ctx = tl.load(context_lens_ptr + rows, mask=live, other=0) - r
    tl.store(context_lens_ptr + rows, ctx, mask=live)
    # Pad rows add no blocks: their entries repeat the last request's. The
    # scan's combine is this module's (`tl.cumsum`'s does not run in the
    # Triton interpreter, which the CPU tests use).
    blocks = tl.where(live, (ctx + kv_block_size - 1) // kv_block_size, 0)
    indptr = tl.associative_scan(blocks, 0, _add)
    tl.store(kv_indptr_ptr + 1 + rows, indptr, mask=rows < running_bs)

    q0 = tl.load(cu_q_ptr + rows, mask=live, other=0)
    q1 = tl.load(cu_q_ptr + rows + 1, mask=live, other=0)
    tok = q0[:, None] + tl.arange(0, BLOCK_Q)[None, :]
    moved = (carried & (r > 0))[:, None] & (tok < q1[:, None])
    pos = tl.load(positions_ptr + tok, mask=moved, other=0) - r[:, None]
    tl.store(positions_ptr + tok, pos, mask=moved)
    page = tl.load(
        block_tables_ptr + rows[:, None].to(tl.int64) * bt_stride + pos // page_size,
        mask=moved,
        other=0,
    )
    slot = page.to(tl.int64) * page_size + pos % page_size
    tl.store(slot_mapping_ptr + tok, slot, mask=moved)


# A launch whose key Triton compiled before skips its per-call dispatch: host
# time on the decode step's critical path.
_shift_launch = fast_launch(_decode_shift_kernel, by_specialization=True)


def shift_decode_metadata(
    *,
    decode_src: torch.Tensor,  # [>= bs] int32, the previous-batch row or -1
    rejected: torch.Tensor,  # [previous bs] the previous verify's rejected counts
    cu_seqlens_q: torch.Tensor,  # [>= bs + 1] int32
    block_tables: torch.Tensor,  # [>= bs, W] int32, page ids at `page_size`
    context_lens: torch.Tensor,  # [>= bs] int32, in place
    positions: torch.Tensor,  # [tokens], in place
    slot_mapping: torch.Tensor,  # [tokens] int64, in place
    kv_indptr: torch.Tensor,  # [>= running_bs + 1] int32, in place
    bs: int,
    running_bs: int,
    max_q: int,
    max_bs: int,
    page_size: int,
    kv_block_size: int,
) -> None:
    """Shift the first ``bs`` requests' uploaded decode metadata by their
    previous rows' rejected counts (module docstring), in one launch.

    ``max_bs`` (the builder's batch capacity) sizes the request tile, so one
    compiled kernel serves every batch size; ``max_q`` bounds a request's
    query tokens.
    """
    if bs == 0:
        return
    assert bs <= running_bs <= max_bs, (bs, running_bs, max_bs)
    assert block_tables.stride(1) == 1 and rejected.is_contiguous()
    _shift_launch[(1,)](
        decode_src,
        rejected,
        cu_seqlens_q,
        block_tables,
        block_tables.stride(0),
        context_lens,
        positions,
        slot_mapping,
        kv_indptr,
        bs,
        running_bs,
        page_size=page_size,
        kv_block_size=kv_block_size,
        BLOCK_B=triton.next_power_of_2(max(max_bs, 2)),
        BLOCK_Q=triton.next_power_of_2(max(max_q, 2)),
        num_warps=4,
    )
