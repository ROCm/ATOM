# SPDX-License-Identifier: MIT
"""MiniMax-M3 prefill top-k merge: one compiled kernel at every context.

`_prefill_merge_topk_kernel` reads a row's lists ``PREFILL_MERGE_TILE`` keys at
a time with runtime bounds (list count and chunk), where it used to take the
whole row as one compile-time width. Here it is held to that one-tile kernel,
kept below as the reference, bit for bit: random keys, exact ties (equal
scores, the block id decides), NaN and infinities, zero padding and lists a row
does not reach, at list counts on and off the tile and past 16384. On a GPU, or
on the CPU under ``TRITON_INTERPRET=1``.
"""

from __future__ import annotations

import os

import pytest
import torch

triton = pytest.importorskip("triton", reason="index_topk defines @triton.jit kernels")
import triton.language as tl

from atom.model_ops.minimax_m3 import index_topk as m

PAGE, TOPK, PPB = m.SPARSE_BLOCK_SIZE, 16, m.PAGES_PER_SPARSE_BLOCK
DEV = "cuda" if torch.cuda.is_available() else "cpu"
pytestmark = pytest.mark.skipif(
    DEV == "cpu" and os.environ.get("TRITON_INTERPRET") != "1",
    reason="needs a GPU, or TRITON_INTERPRET=1 to run on the CPU",
)


@triton.jit
def _one_tile_merge_kernel(
    partial_key_ptr,
    topk_ptr,
    row_starts,
    row_prefix,
    topk,
    num_partial,
    stride_p_h,
    stride_p_n,
    stride_p_k,
    stride_ti_h,
    stride_ti_n,
    stride_ti_t,
    block_table_ptr,
    sparse_bt_ptr,
    sparse_ctx_ptr,
    stride_bt_b,
    stride_sbt_n,
    NUM_KV_HEADS: tl.constexpr,
    SPARSE_BLOCK: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    MERGE_SIZE: tl.constexpr,
    pages_per_block: tl.constexpr,
    block_page_stride: tl.constexpr,
    CHUNK_BLOCKS: tl.constexpr,
):
    """The merge before the loop: the whole row as one MERGE_SIZE tile."""
    pid_q = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_h = tl.program_id(2)
    seq_start = tl.load(row_starts + pid_b)
    block_num = tl.load(row_starts + pid_b + 1) - seq_start
    if pid_q >= block_num:
        return
    prefix_len = tl.load(row_prefix + pid_b)
    valid_blocks = (prefix_len + pid_q + SPARSE_BLOCK) // SPARSE_BLOCK
    if CHUNK_BLOCKS > 0:
        num_partial = (valid_blocks + CHUNK_BLOCKS - 1) // CHUNK_BLOCKS * BLOCK_SIZE_T
    cols = tl.arange(0, MERGE_SIZE)
    keys = tl.load(
        partial_key_ptr
        + pid_h * stride_p_h
        + (seq_start + pid_q) * stride_p_n
        + cols * stride_p_k,
        mask=cols < num_partial,
        other=0,
    )
    winners = tl.topk(keys, BLOCK_SIZE_T)
    slots = tl.arange(0, BLOCK_SIZE_T)
    topk_idx = (winners & 0xFFFF).to(tl.int32) - 1
    topk_idx = tl.where(slots < tl.minimum(topk, valid_blocks), topk_idx, -1)
    tl.store(
        topk_ptr
        + pid_h * stride_ti_h
        + (seq_start + pid_q) * stride_ti_n
        + slots * stride_ti_t,
        topk_idx,
        mask=slots < topk,
    )
    emit_row = (seq_start + pid_q) * NUM_KV_HEADS + pid_h
    m._emit_sparse_block_table_row(
        topk_idx,
        block_table_ptr + pid_b * stride_bt_b,
        sparse_bt_ptr + emit_row * stride_sbt_n,
        sparse_ctx_ptr + emit_row,
        prefix_len + pid_q + 1,
        topk,
        pid_h,
        SPARSE_BLOCK,
        pages_per_block,
        block_page_stride=block_page_stride,
        NUM_KV_HEADS=NUM_KV_HEADS,
        BLOCK_SIZE_T=BLOCK_SIZE_T,
    )


def _keys(heads, rows, lists, dist, g):
    """``_pack_score_key`` keys as the selectors write them: the 1-based block
    id in the low 16 bits (unique in a row), bit 48 set; ``ties`` gives many
    rows equal scores, ``pad`` zeroes a third of the entries (lists a row
    does not reach)."""
    n = lists * TOPK
    score = torch.randint(0, 1 << 32, (heads, rows, n), generator=g, dtype=torch.int64)
    if dist == "ties":
        score = score % 5
    if dist == "extremes":
        # +inf / -inf images and NaN (sent to 0): the ends of the score range.
        pick = torch.randint(0, 3, score.shape, generator=g)
        score = torch.where(pick == 0, 0xFF800000, score)
        score = torch.where(pick == 1, 0x007FFFFF, score)
        score = torch.where(pick == 2, 0, score)
    ids = torch.stack(
        [torch.randperm(0xFFFF, generator=g)[:n] + 1 for _ in range(heads * rows)]
    ).view(heads, rows, n)
    keys = (1 << 48) | (score << 16) | ids
    if dist == "pad":
        keys = keys.masked_fill(torch.rand(keys.shape, generator=g) < 0.3, 0)
    return keys


def _run(fn, keys, starts, prefix, bt, rows_per_req, chunk):
    heads, rows, num_partial = keys.shape
    idx = torch.full((heads, rows, TOPK), -7, dtype=torch.int32, device=DEV)
    out, args = m._alloc_emit(rows, heads, TOPK, bt, True, DEV, PPB)
    fn(keys, idx, starts, prefix, bt, args, rows_per_req, num_partial, chunk)
    return idx, *out


def _looped(keys, idx, starts, prefix, bt, args, rows_per_req, _, chunk):
    m._launch_prefill_merge(
        keys, idx, starts, prefix, bt, args, rows_per_req, TOPK, PPB, PPB, chunk
    )


def _one_tile(keys, idx, starts, prefix, bt, args, rows_per_req, num_partial, chunk):
    heads, batch = keys.shape[0], starts.shape[0] - 1
    sbt, sctx, stride_bt_b, stride_sbt_n = args
    _one_tile_merge_kernel[(rows_per_req, batch, heads)](
        keys, idx, starts, prefix, TOPK, num_partial, *keys.stride(), *idx.stride(),
        bt, sbt, sctx, stride_bt_b, stride_sbt_n,
        NUM_KV_HEADS=heads, SPARSE_BLOCK=PAGE, BLOCK_SIZE_T=TOPK,
        MERGE_SIZE=max(256, triton.next_power_of_2(num_partial)),
        pages_per_block=PPB, block_page_stride=PPB, CHUNK_BLOCKS=chunk, num_warps=1,
    )  # fmt: skip


DISTS = ["random", "ties", "extremes", "pad"]
CASES = [
    (1, 0),  # fewer keys than the tile
    (16, 0),  # one tile, exactly
    (17, 0),  # one key list past it
    (100, 0),  # 1600: off the tile
    (64, 32),  # fused lists, rows reaching 1..64 of them
]
# Past the old widest tile: slow under the interpreter, so two key distributions.
LONG = [
    (1030, 0),  # 16480: past the old 16384 width
    (1100, 2),  # 17600, the rows' own list counts on and off the tile
]


@pytest.mark.parametrize(
    "dist, lists, chunk",
    [(d, *c) for c in CASES for d in DISTS]
    + [(d, *c) for c in LONG for d in ("ties", "pad")],
)
def test_looped_merge_is_the_one_tile_merge(dist, lists, chunk):
    g = torch.Generator().manual_seed(lists * 31 + chunk)
    heads = 1 if (lists, chunk) in LONG else 2
    qlens = torch.tensor([3, 0, 2])
    # Contexts that reach every list when chunked (``chunk`` blocks a list),
    # and rows short of a block (few valid blocks: the top-k past them is -1).
    span = lists * max(chunk, 1) * PAGE
    prefix = torch.tensor([span - 4, 7, span // 2], dtype=torch.int32)
    rows, batch = int(qlens.sum()), len(qlens)
    starts = torch.cat([torch.zeros(1), qlens.cumsum(0)]).to(torch.int32).to(DEV)
    # Every 16-bit block id has a table entry: the emission reads the winners'.
    bt = torch.randint(0, 1 << 20, (batch, 1 << 16), generator=g, dtype=torch.int32)
    bt = bt.to(DEV)
    keys = _keys(heads, rows, lists, dist, g)
    if chunk:
        # Lists past a row's chunks are never written: poison, never read.
        req = torch.repeat_interleave(torch.arange(batch), qlens)
        pos = prefix[req] + torch.arange(rows) - starts.cpu()[req]
        reached = (pos // PAGE + chunk) // chunk * TOPK
        unread = torch.arange(lists * TOPK) >= reached[:, None]
        keys = keys.masked_fill(unread, 0x7EAD_BEEF_7EAD_BEEF)
    keys, prefix = keys.to(DEV), prefix.to(DEV)
    want = _run(_one_tile, keys, starts, prefix, bt, int(qlens.max()), chunk)
    got = _run(_looped, keys, starts, prefix, bt, int(qlens.max()), chunk)
    for w, o in zip(want, got):
        assert torch.equal(o, w)
