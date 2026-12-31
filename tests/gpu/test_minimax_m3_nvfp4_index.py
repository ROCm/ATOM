# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3's NVFP4 index (``--index-cache-dtype nvfp4``) beside the NVFP4 K/V pool, on
a gfx1250 GPU against torch: the keys a step stores, and the blocks a prefill and a
decode step select from them. aiter's own tests hold its scorers to their scores, block
by block."""

import pytest
import torch

from atom.model_ops.minimax_m3.nvfp4_pages import INDEX_PAGE_BYTES, index_page_views
from gpu.test_minimax_m3_nvfp4_fused_paths import decode_rows, page_table, prefill_rows
from gpu.test_minimax_m3_nvfp4_kernels import dequant, quantize_ref

DEV, D, PAGE, TOPK = "cuda", 128, 128, 16
SCALE = D**-0.5
pytestmark = pytest.mark.arch("gfx1250")


def empty_index(blocks):
    """The pages of an index of ``blocks`` blocks."""
    return torch.zeros(blocks, INDEX_PAGE_BYTES, dtype=torch.uint8, device=DEV)


def held(pages):
    """The keys ``pages`` hold, in fp32: ``[blocks, 128, D]``."""
    return dequant(*index_page_views(pages))


def test_store_matches_torch_and_skips_padding():
    from atom.model_ops.minimax_m3.nvfp4_kernels.store import index_nvfp4_store

    torch.manual_seed(1)
    blocks, tokens = 16, 700
    stage = torch.randn(6, PAGE, D, device=DEV, dtype=torch.bfloat16) * 3
    slots = torch.randperm(blocks * PAGE, device=DEV)[:tokens]
    slots[3] = -1  # a graph pad row: must not be written
    index = empty_index(blocks)
    index_nvfp4_store(stage, slots, index)
    kept = slots >= 0
    got = held(index).view(-1, D)
    want = quantize_ref(stage.view(-1, D)[:tokens])
    assert torch.equal(got[slots[kept]], want[kept])
    untouched = torch.ones(blocks * PAGE, dtype=torch.bool, device=DEV)
    untouched[slots[kept]] = False
    for view in index_page_views(index):
        assert not view.flatten(0, 1)[untouched].any()


@pytest.mark.parametrize("tokens", [5, 300])
def test_a_staged_key_is_the_one_a_bf16_index_gets(tokens):
    """The fused writer with the stages of the pool, then the store, against the same
    writer into a BF16 index at the step's own slots."""
    import aiter

    from atom.model_ops.minimax_m3.nvfp4_kernels.store import index_nvfp4_store

    torch.manual_seed(2)
    heads, kv_heads, rot, blocks = 64, 4, 64, 8
    row = heads + 2 * kv_heads + kv_heads + 1
    qkv = torch.randn(tokens, row * D, dtype=torch.bfloat16, device=DEV)
    norms = [torch.rand(D, dtype=torch.bfloat16, device=DEV) for _ in range(4)]
    cos_sin = torch.rand(4096, rot, dtype=torch.bfloat16, device=DEV)
    positions = torch.arange(tokens, device=DEV) + 900
    slots = torch.randperm(blocks * PAGE, device=DEV)[:tokens]
    pages = -(-tokens // PAGE)
    steps = torch.arange(tokens, device=DEV)

    def write(index, index_slots):
        kv = torch.zeros(pages, 2, PAGE, kv_heads, D, dtype=qkv.dtype, device=DEV)
        q = torch.empty(tokens, heads * D, dtype=qkv.dtype, device=DEV)
        index_q = torch.empty(tokens, kv_heads * D, dtype=qkv.dtype, device=DEV)
        aiter.fused_qknorm_idxrqknorm(
            qkv.clone(),
            norms[0],
            norms[1],
            cos_sin,
            positions,
            heads,
            kv_heads,
            rot,
            1e-6,
            norms[2],
            norms[3],
            kv_heads,
            steps,
            kv[:, 0],
            kv[:, 1],
            index,
            PAGE,
            q,
            index_q,
            index_slots,
            kv_cache_dtype="auto",
            index_cache_dtype="auto",
            k_scale=None,
            v_scale=None,
            asm_layout=False,
        )

    direct = torch.zeros(blocks, PAGE, D, dtype=qkv.dtype, device=DEV)
    write(direct, slots)
    stage = torch.zeros(pages, PAGE, D, dtype=qkv.dtype, device=DEV)
    write(stage, steps)
    index = empty_index(blocks)
    index_nvfp4_store(stage, slots, index)
    keys = direct.view(-1, D)[slots]
    assert keys.abs().sum(-1).all()  # every token's key was written
    assert torch.equal(held(index).view(-1, D)[slots], quantize_ref(keys))


def stored_index(blocks):
    """An index of random keys: its pages, and in fp32 what they hold."""
    from atom.model_ops.minimax_m3.nvfp4_kernels.store import index_nvfp4_store

    keys = torch.randn(blocks, PAGE, D, dtype=torch.bfloat16, device=DEV)
    index = empty_index(blocks)
    index_nvfp4_store(keys, torch.arange(blocks * PAGE, device=DEV), index)
    return index, held(index)


def check_selection(ids, q, keys, block_table, row_req, row_seq):
    """Each row's ids: its own last block, then its best of the blocks before, by the
    largest dot of a block's keys up to the row's position; -1 past its blocks."""
    heads, rows, _ = ids.shape
    for row in range(rows):
        tokens = int(row_seq[row])
        blocks = -(-tokens // PAGE)
        pages = block_table[int(row_req[row]), :blocks].long()
        dots = q[row] @ keys[pages].flatten(0, 1).T  # [heads, blocks * PAGE]
        dots[:, tokens:] = -torch.inf
        score = dots.view(heads, blocks, PAGE).amax(-1) * SCALE
        score[:, -1] = torch.inf
        kept = min(TOPK, blocks)
        got = ids[:, row]
        assert (got[:, kept:] == -1).all() and (got[:, :kept] >= 0).all()
        assert all(len(set(head)) == kept for head in got[:, :kept].tolist())
        # By value, for ties: aiter's scaled WMMA adds up to its own rounding.
        want = score.sort(dim=-1, descending=True).values[:, :kept]
        found = score.gather(1, got[:, :kept].long())
        torch.testing.assert_close(found, want, atol=5e-2, rtol=0)


def random_table(requests, columns, blocks):
    picks = [torch.randperm(blocks, device=DEV)[:columns] for _ in range(requests)]
    return torch.stack(picks).to(torch.int32)


@pytest.mark.parametrize("heads", [1, 4])
def test_a_prefill_step_selects_the_best_blocks(heads):
    from atom.model_ops.minimax_m3.index_topk import (
        build_n_valid_column_per_row,
        minimax_m3_index_topk,
    )

    torch.manual_seed(3)
    new = torch.tensor([300, 1, 40], dtype=torch.int32, device=DEV)
    cached = torch.tensor([0, 700, 4970], dtype=torch.int32, device=DEV)
    starts = torch.cat([new.new_zeros(1), new.cumsum(0)]).to(torch.int32)
    rows, longest = int(starts[-1]), int((new + cached).max())
    index, keys = stored_index(64)
    table = random_table(3, -(-longest // PAGE), 64)
    q = torch.randn(rows, heads, D, dtype=torch.bfloat16, device=DEV)
    ids, pages, lengths = minimax_m3_index_topk(
        q,
        index,
        table,
        starts,
        new + cached,
        cached,
        int(new.max()),
        longest,
        TOPK,
        0,
        1,
        heads,
        SCALE,
        emit_sparse_block_table=True,
        block_page_stride=1,
        n_valid_column_per_row=build_n_valid_column_per_row(
            starts, cached, batch=3, total_q=rows, num_idx_heads=heads, decode_max_q=0
        ),
        pages_per_block=1,
        pool_index=True,
    )
    row_req, row_seq = prefill_rows(starts, cached, rows)
    e4m3 = q.float().clamp(-448, 448).to(torch.float8_e4m3fn).float()
    check_selection(ids, e4m3, keys, table, row_req, row_seq)
    want_pages, want_lengths = page_table(ids, table, row_req, row_seq)
    assert torch.equal(pages, want_pages) and torch.equal(lengths, want_lengths)


@pytest.mark.parametrize("heads, queries", [(1, 1), (1, 8), (4, 1), (4, 8)])
def test_a_decode_step_selects_the_best_blocks(heads, queries):
    from atom.model_ops.minimax_m3.index_topk import minimax_m3_index_topk_decode

    torch.manual_seed(4)
    lens = torch.tensor([9, 700, 5010], dtype=torch.int32, device=DEV)
    rows, longest = 3 * queries, 8192  # the graph's bound, past the longest request
    index, keys = stored_index(64)
    table = random_table(3, longest // PAGE, 64)
    q = torch.randn(rows, heads, D, dtype=torch.bfloat16, device=DEV)
    ids, pages, lengths = minimax_m3_index_topk_decode(
        q,
        index,
        table,
        lens,
        longest,
        TOPK,
        0,
        1,
        heads,
        SCALE,
        emit_sparse_block_table=True,
        max_query_len=queries,
        block_page_stride=1,
        pages_per_block=1,
        pool_index=True,
    )
    row_req, row_seq = decode_rows(lens, rows, queries)
    check_selection(ids, q.float(), keys, table, row_req, row_seq)
    want_pages, want_lengths = page_table(ids, table, row_req, row_seq)
    assert torch.equal(pages, want_pages) and torch.equal(lengths, want_lengths)
