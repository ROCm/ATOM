# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import torch
import triton
import triton.language as tl
from aiter.ops.triton.utils.fast_launch import fast_launch


@triton.jit
def block_table_convert_kernel(
    blk_table_ptr,
    output_ptr,
    context_lens_ptr,
    ratio: tl.constexpr,
    n_input_elements,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_input_elements

    # Load original values
    val = tl.load(blk_table_ptr + offsets, mask=mask, other=-1)

    # Compute row (batch) and column indices from flattened offsets
    row = offsets // n_cols
    col = offsets % n_cols

    # Load per-batch context length
    ctx = tl.load(context_lens_ptr + row, mask=mask, other=0)

    # Vectorized expansion over ratio
    i = tl.arange(0, ratio)
    val_exp = val[:, None]
    is_neg_one = val_exp == -1
    new_val = val_exp * ratio + i[None, :]

    # For each expanded position, check against context length limit
    expanded_col = col[:, None] * ratio + i[None, :]
    valid = expanded_col < ctx[:, None]

    # If original was -1 or exceeds context, write -1
    write_val = tl.where(is_neg_one | (~valid), -1, new_val)

    # Compute output indices in flattened space
    out_idx = offsets[:, None] * ratio + i[None, :]
    tl.store(output_ptr + out_idx, write_val, mask=mask[:, None])


def block_table_convert_triton(block_table, block_table_convert, context_lens, ratio):
    if not block_table.is_contiguous():
        block_table = block_table.contiguous()
    assert block_table.shape[1] * ratio == block_table_convert.shape[1]
    assert context_lens.shape[0] == block_table.shape[0]

    n_input_elements = block_table.numel()
    n_cols = block_table.shape[1]

    def grid(meta):
        return (triton.cdiv(n_input_elements, meta["BLOCK_SIZE"]),)

    block_table_convert_kernel[grid](
        block_table,
        block_table_convert,
        context_lens,
        ratio,
        n_input_elements,
        n_cols,
        BLOCK_SIZE=256,
    )

    return block_table_convert


@triton.jit(do_not_specialize=["n_input_elements"])
def kv_indices_convert_kernel(
    kv_indices_ptr,
    output_ptr,
    kv_indptr_convert_ptr,
    n_input_elements,
    ratio: tl.constexpr,
    ori_block_size: tl.constexpr,
    bs: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_input_elements

    # Load original values
    val = tl.load(kv_indices_ptr + offsets, mask=mask, other=-1)

    col = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    ctx = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    out_bs_start = tl.zeros([BLOCK_SIZE], dtype=tl.int32)

    acc_block = 0
    for j in range(0, bs):
        start_j = tl.load(kv_indptr_convert_ptr + j)
        end_j = tl.load(kv_indptr_convert_ptr + (j + 1))
        ctx_len = end_j - start_j
        num_block = tl.cdiv(ctx_len, ori_block_size)
        in_this = (offsets >= acc_block) & (offsets < (acc_block + num_block)) & mask
        col = tl.where(in_this, (offsets - acc_block) * ratio, col)
        ctx = tl.where(in_this, ctx_len, ctx)
        out_bs_start = tl.where(in_this, start_j, out_bs_start)
        acc_block += num_block

    for r_i in range(0, ratio):
        cond = (col + r_i) < ctx
        cand = val * ratio + r_i
        tl.store(output_ptr + out_bs_start + col + r_i, cand, mask=mask & cond)


def kv_indices_convert_triton(
    kv_indices, kv_indices_convert, kv_indptr_convert, ratio, block_size
):
    ori_block_size = block_size * ratio
    bs = kv_indptr_convert.shape[0] - 1
    n_input_elements = kv_indices.numel()

    def grid(meta):
        return (triton.cdiv(n_input_elements, meta["BLOCK_SIZE"]),)

    kv_indices_convert_kernel[grid](
        kv_indices,
        kv_indices_convert,
        kv_indptr_convert,
        n_input_elements,
        ratio,
        ori_block_size,
        bs,
        BLOCK_SIZE=256,
    )

    return kv_indices_convert


@triton.jit
def kv_indices_generate_kernel(
    block_tables_ptr,
    output_ptr,
    kv_indptr_convert_ptr,
    n_cols: tl.constexpr,
    ratio: tl.constexpr,
    BLOCKS_PER_TILE: tl.constexpr,
    RATIO_PAD: tl.constexpr,
):
    """Block-centric kernel: load each block table entry ONCE, expand to ratio outputs.
    ZERO integer division. Fully coalesced stores.
    2D grid: (tiles_over_blocks, bs).
    Each tile: load BLOCKS_PER_TILE block ids → write BLOCKS_PER_TILE * ratio outputs.
    """
    batch_idx = tl.program_id(1)
    tile_idx = tl.program_id(0)

    out_start = tl.load(kv_indptr_convert_ptr + batch_idx)
    ctx_len = tl.load(kv_indptr_convert_ptr + batch_idx + 1) - out_start

    # Block columns this tile processes: [BPT]
    block_start = tile_idx * BLOCKS_PER_TILE
    block_cols = block_start + tl.arange(0, BLOCKS_PER_TILE)
    load_mask = block_cols < n_cols

    # Load block table entries — each loaded ONCE, broadcast to ratio outputs: [BPT]
    table_idx = batch_idx * n_cols + block_cols
    vals = tl.load(block_tables_ptr + table_idx, mask=load_mask, other=0)

    # 2D expansion: [BPT, RATIO_PAD] — zero division, pure add/mul
    sub = tl.arange(0, RATIO_PAD)
    expanded_vals = vals[:, None] * ratio + sub[None, :]
    out_pos = block_cols[:, None] * ratio + sub[None, :]

    # Store mask: valid block × valid sub-index × within context length
    store_mask = load_mask[:, None] & (sub[None, :] < ratio) & (out_pos < ctx_len)
    tl.store(output_ptr + out_start + out_pos, expanded_vals, mask=store_mask)


# A launch whose key Triton compiled before skips its per-call dispatch.
_kv_indices_launch = fast_launch(kv_indices_generate_kernel, by_specialization=True)


def kv_indices_generate_triton(
    block_tables, kv_indices_convert, kv_indptr_convert, ratio, max_ctx_len
):
    """Generate converted kv_indices directly from block_tables.

    Args:
        block_tables: [bs, max_blocks] int32 tensor of physical block ids
        kv_indices_convert: output tensor, size >= kv_indptr_convert[-1]
        kv_indptr_convert: [bs+1] int32, token-level indptr at converted page size
        ratio: block_size_old // block_size_new
        max_ctx_len: max context length across all batches (avoids GPU sync)
    """
    bs = block_tables.shape[0]
    n_cols = block_tables.shape[1]

    ratio_pad = triton.next_power_of_2(ratio)
    blocks_per_tile = max(1, 4096 // ratio_pad)
    max_num_blocks = (max_ctx_len + ratio - 1) // ratio

    grid = (triton.cdiv(max_num_blocks, blocks_per_tile), bs)

    _kv_indices_launch[grid](
        block_tables,
        kv_indices_convert,
        kv_indptr_convert,
        n_cols,
        ratio,
        BLOCKS_PER_TILE=blocks_per_tile,
        RATIO_PAD=ratio_pad,
    )

    return kv_indices_convert


@triton.jit
def mtp_prepare_decode_mla_kernel(
    kv_indptr_ptr,  # int32 [bs+1] in/out: += cu_seqlens_q
    cu_seqlens_q_ptr,  # int32 [bs+1] in
    sparse_kv_indptr_ptr,  # int32 [bs+1] out (IS_SPARSE only)
    positions_ptr,  # int64 [bs] in/out (UPDATE_POSITIONS only)
    context_lens_ptr,  # int32 [bs] in/out (UPDATE_CONTEXT_LENS only)
    bs,
    index_topk,
    position_stride,
    IS_SPARSE: tl.constexpr,
    UPDATE_POSITIONS: tl.constexpr,
    UPDATE_CONTEXT_LENS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Single-program fused per-draft-step MTP-decode metadata for MLA.

    Collapses the elementwise chain that used to launch ~4 tiny kernels
    (``kv_indptr += cu_seqlens_q``; ``counts = diff(kv_indptr)``;
    ``clamp(index_topk)``; ``cumsum -> sparse_kv_indptr``) plus eagle's two
    per-step bumps (``positions += 1``, ``context_lens += 1``) into one launch.
    One program owns the whole batch so the sparse cumsum is a single in-register
    ``tl.cumsum``; the caller guarantees ``bs + 1 <= BLOCK`` (bs <= max_bs). All
    reads happen before any write, so the in-place ``kv_indptr`` update is
    hazard-free. ``sparse_kv_indptr[0]`` is written on-device (no Python-scalar
    H2D copy, which is what caused the original hot-path Host-Device sync).
    """
    offs = tl.arange(0, BLOCK)
    mask_p1 = offs < (bs + 1)  # indptr arrays are length bs+1
    mask_bs = offs < bs  # per-seq arrays are length bs

    # Load originals first (into registers) so the kv_indptr store below cannot
    # clobber the shifted [i+1] read used for per-seq counts.
    kvi = tl.load(kv_indptr_ptr + offs, mask=mask_p1, other=0)
    cuq = tl.load(cu_seqlens_q_ptr + offs, mask=mask_p1, other=0)
    new_kvi = kvi + cuq

    if IS_SPARSE:
        kvi_next = tl.load(kv_indptr_ptr + offs + 1, mask=mask_bs, other=0)
        cuq_next = tl.load(cu_seqlens_q_ptr + offs + 1, mask=mask_bs, other=0)
        counts = tl.where(mask_bs, (kvi_next + cuq_next) - new_kvi, 0)
        clamped = tl.minimum(counts, index_topk)
        # inclusive scan: csum[i] == sparse_kv_indptr[i + 1]
        csum = tl.cumsum(clamped, axis=0)
        tl.store(sparse_kv_indptr_ptr + offs + 1, csum, mask=mask_bs)
        tl.store(sparse_kv_indptr_ptr + offs, tl.zeros_like(csum), mask=(offs == 0))

    tl.store(kv_indptr_ptr + offs, new_kvi, mask=mask_p1)

    if UPDATE_POSITIONS:
        pos = tl.load(positions_ptr + offs * position_stride, mask=mask_bs, other=0)
        tl.store(positions_ptr + offs * position_stride, pos + 1, mask=mask_bs)

    if UPDATE_CONTEXT_LENS:
        ctx = tl.load(context_lens_ptr + offs, mask=mask_bs, other=0)
        tl.store(context_lens_ptr + offs, ctx + 1, mask=mask_bs)


_DRAFT_KV_WRITE_SLOTS_BLOCK = 256


@triton.jit
def _store_draft_kv_write_slots(
    kv_indices_ptr, kv_indptr_ptr, out_ptr, rows, live, writes
):
    """``out[r] = kv_indices[kv_indptr[r + 1] - 1]`` on a row that writes, -1
    (no KV write) on every other live row. A row that does not write never
    reads its `kv_indptr` entry."""
    end = tl.load(kv_indptr_ptr + 1 + rows, mask=writes, other=1)
    slot = tl.load(kv_indices_ptr + (end - 1), mask=writes, other=-1)
    tl.store(out_ptr + rows, slot, mask=live)


# Both row counts are mask bounds only, so one compile serves them all: a
# specialization per value (1, multiples of 16) would compile on the first
# serving step that brings a new one.
@triton.jit(do_not_specialize=["num_rows", "num_real_rows"])
def _mla_draft_kv_write_slots_kernel(
    kv_indices_ptr,
    kv_indptr_ptr,
    out_ptr,
    num_rows,
    num_real_rows,
    BLOCK: tl.constexpr,
):
    """A real row's slot, -1 on a pad row from ``num_real_rows`` on."""
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = rows < num_rows
    _store_draft_kv_write_slots(
        kv_indices_ptr,
        kv_indptr_ptr,
        out_ptr,
        rows,
        live,
        live & (rows < num_real_rows),
    )


@triton.jit(do_not_specialize=["num_rows", "num_real_rows"])
def _mla_dcp_draft_kv_write_slots_kernel(
    kv_indices_ptr,
    kv_indptr_ptr,
    out_ptr,
    num_rows,
    num_real_rows,
    context_lens_ptr,
    dcp_world_size,
    dcp_rank,
    cp_kv_cache_interleave_size,
    BLOCK: tl.constexpr,
):
    """`_mla_draft_kv_write_slots_kernel` under DCP: a real row whose newest
    token, at ``context_lens[r] - 1``, another rank owns gets -1 too."""
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = rows < num_rows
    real = live & (rows < num_real_rows)
    ctx = tl.load(context_lens_ptr + rows, mask=real, other=1)
    owner = ((ctx - 1) // cp_kv_cache_interleave_size) % dcp_world_size
    # A row this rank does not own may hold no local token at all, so its
    # `kv_indptr` entry is never read.
    _store_draft_kv_write_slots(
        kv_indices_ptr,
        kv_indptr_ptr,
        out_ptr,
        rows,
        live,
        real & (owner == dcp_rank),
    )


# Once a mid-step: a key compiled before skips Triton's per-call dispatch.
# `fast_launch` keys every argument of every call, so the DCP arguments get
# an entry of their own rather than riding on the default launch.
_mla_draft_kv_write_slots_launch = fast_launch(
    _mla_draft_kv_write_slots_kernel, by_specialization=True
)
_mla_dcp_draft_kv_write_slots_launch = fast_launch(
    _mla_dcp_draft_kv_write_slots_kernel, by_specialization=True
)


def mla_draft_kv_write_slots(
    kv_indices: torch.Tensor,
    kv_indptr: torch.Tensor,
    out: torch.Tensor,
    num_real_rows: int,
    *,
    context_lens: torch.Tensor | None = None,
    dcp_world_size: int = 1,
    dcp_rank: int = 0,
    cp_kv_cache_interleave_size: int = 1,
) -> torch.Tensor:
    """KV slot of each row's newest token, written to `out` in one launch: the
    last entry of the row's `kv_indices` range,
    `kv_indices[kv_indptr[row + 1] - 1]`, as a page-size-1 MLA cache
    addresses tokens. Rows from `num_real_rows` on are padding and get -1,
    which the cache kernels skip.

    Under DCP (`dcp_world_size > 1`) a rank holds only the tokens it owns and
    its `kv_indptr` grew for those alone, so a row writes its slot only on the
    rank owning the token at `context_lens - 1`, rank
    `((context_lens - 1) // cp_kv_cache_interleave_size) % dcp_world_size`
    (interleave 1: round-robin), and -1 on every other rank. That rule is
    its own launch entry: without DCP the launch carries none of its
    arguments.

    `draft_kv_write_slots` (GDN, MHA) reads the slot off `context_lens` and
    the block table instead; here that is not the same slot: the drafter
    rebases `kv_indptr` by each sequence's rejected tokens and leaves
    `context_lens` at the verify window's end.
    """
    num_rows = out.shape[0]
    if num_rows:
        block = _DRAFT_KV_WRITE_SLOTS_BLOCK
        grid = ((num_rows + block - 1) // block,)
        if dcp_world_size > 1:
            _mla_dcp_draft_kv_write_slots_launch[grid](
                kv_indices,
                kv_indptr,
                out,
                num_rows,
                num_real_rows,
                context_lens,
                dcp_world_size,
                dcp_rank,
                cp_kv_cache_interleave_size,
                BLOCK=block,
            )
        else:
            _mla_draft_kv_write_slots_launch[grid](
                kv_indices, kv_indptr, out, num_rows, num_real_rows, BLOCK=block
            )
    return out


@triton.jit(do_not_specialize=["n_slots", "n_iota"])
def decompose_slots_kernel(
    slots_ptr,
    n_slots,
    n_iota,
    row_lut_ptr,
    slot_page_ptr,
    slot_row_ptr,
    slot_lut_row_ptr,
    iota_page_ptr,
    iota_row_ptr,
    iota_lut_row_ptr,
    LOG2_BLOCK: tl.constexpr,
    TILE: tl.constexpr,
):
    # Widen before the multiply so large offsets don't wrap in i32.
    offs = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    # Shift/mask, not // and %: triton's division truncates, torch's floors.
    mask = offs < n_slots
    slot = tl.load(slots_ptr + offs, mask=mask, other=0)
    row = slot & ((1 << LOG2_BLOCK) - 1)
    tl.store(slot_page_ptr + offs, slot >> LOG2_BLOCK, mask=mask)
    tl.store(slot_row_ptr + offs, row, mask=mask)
    tl.store(slot_lut_row_ptr + offs, tl.load(row_lut_ptr + row), mask=mask)

    mask = offs < n_iota
    token = offs.to(tl.int32)
    row = token & ((1 << LOG2_BLOCK) - 1)
    tl.store(iota_page_ptr + offs, token >> LOG2_BLOCK, mask=mask)
    tl.store(iota_row_ptr + offs, row, mask=mask)
    tl.store(iota_lut_row_ptr + offs, tl.load(row_lut_ptr + row), mask=mask)


def decompose_slots_triton(
    slots: torch.Tensor, n_iota: int, block_size: int, row_lut: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """Split int32 `slots` and `arange(n_iota)` into (page, row, row_lut[row]).

    Returns six int32 tensors, `slots`' three then the iota's, in one launch.
    Sizes are not specialized; call once at startup to keep the JIT out of serving.
    """
    if block_size & (block_size - 1) or block_size <= 0:
        raise ValueError(f"block_size must be a power of two, got {block_size}")
    if slots.dtype != torch.int32 or row_lut.dtype != torch.int32:
        raise TypeError(
            f"slots and row_lut must be int32, got {slots.dtype} and {row_lut.dtype}"
        )
    if n_iota < 0:
        raise ValueError(f"n_iota must be non-negative, got {n_iota}")
    if row_lut.numel() != block_size:
        raise ValueError(
            f"row_lut must have {block_size} entries, got {row_lut.numel()}"
        )
    slots = slots.contiguous()
    n_slots = slots.numel()
    dev = slots.device
    out = tuple(
        torch.empty(n, dtype=torch.int32, device=dev)
        for n in (n_slots, n_slots, n_slots, n_iota, n_iota, n_iota)
    )
    tile = 1024
    grid = (max(triton.cdiv(max(n_slots, n_iota), tile), 1),)
    decompose_slots_kernel[grid](
        slots,
        n_slots,
        n_iota,
        row_lut,
        *out,
        LOG2_BLOCK=block_size.bit_length() - 1,
        TILE=tile,
    )
    return out


if __name__ == "__main__":
    # Example usage and test

    block_table = torch.tensor(
        [[0, 1, 2, -1], [3, 4, -1, -1], [5, 6, 7, 8]], dtype=torch.int32
    ).cuda()
    context_lens = torch.tensor([10, 5, 15], dtype=torch.int32).cuda()
    ratio = 4
    block_table_converted = torch.empty(
        (block_table.shape[0], block_table.shape[1] * ratio),
        dtype=torch.int32,
    ).cuda()

    block_table_convert_triton(block_table, block_table_converted, context_lens, ratio)

    print("Original Block Table:")
    print(block_table.cpu().numpy())
    print("Converted Block Table:")
    print(block_table_converted.cpu().numpy())

    kv_indices = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int32).cuda()
    kv_indptr_convert = torch.tensor([0, 3, 9, 11, 18], dtype=torch.int32).cuda()
    ori_block_size = 4
    kv_indices_converted = torch.zeros(
        (kv_indices.shape[0] * ratio,), dtype=torch.int32
    ).cuda()
    kv_indices_convert_triton(
        kv_indices, kv_indices_converted, kv_indptr_convert, ratio, 1
    )
    print("Original KV Indices:")
    print(kv_indices.cpu().numpy())
    print("Converted KV Indices:")
    print(kv_indices_converted.cpu().numpy())
