# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`DSparkGQAWindowWalkAttention` against a torch reference of the block read:
each block row sees every block row and the context keys inside its own
sliding window."""

import pytest
import torch

from atom.model_ops.attentions.dspark_block_attn import DSparkGQAWindowWalkAttention

NUM_QUERY_HEADS = 16
NUM_KV_HEADS = 2
HEAD_SIZE = 128
NUM_BLOCK_ROWS = 8
ENTRY_TOKENS = 16


def reference(q, k_cache, v_cache, block_tables, kv_lens, window, scale):
    """fp32 softmax over each row's visible keys, ``[bs * T, HQ, D]``."""
    group = NUM_QUERY_HEADS // NUM_KV_HEADS
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    for b, kv_len in enumerate(kv_lens.tolist()):
        pos = torch.arange(kv_len, device=q.device)
        slots = block_tables[b, pos // ENTRY_TOKENS].long() * ENTRY_TOKENS + (
            pos % ENTRY_TOKENS
        )
        keys = k_cache.flatten(0, 1)[slots].float()  # [kv_len, HKV, D]
        values = v_cache.flatten(0, 1)[slots].float()
        prefix = kv_len - NUM_BLOCK_ROWS
        for r in range(NUM_BLOCK_ROWS):
            visible = (pos >= prefix) | (pos > prefix + r - window)
            for h in range(NUM_QUERY_HEADS):
                kv_head = h // group
                scores = keys[:, kv_head] @ q[b * NUM_BLOCK_ROWS + r, h].float()
                scores = scores * scale
                scores[~visible] = float("-inf")
                p = torch.softmax(scores, dim=0)
                out[b * NUM_BLOCK_ROWS + r, h] = p @ values[:, kv_head]
    return out


@pytest.mark.parametrize("window", [24, 1000])
def test_window_walk_matches_reference(window):
    torch.manual_seed(0)
    device = "cuda"
    kv_lens = torch.tensor(
        [NUM_BLOCK_ROWS, 30, 47, 100], dtype=torch.int32, device=device
    )
    bs = kv_lens.shape[0]
    num_entries = 64
    cols = 8
    block_tables = (
        torch.randperm(num_entries, device=device)[: bs * cols]
        .view(bs, cols)
        .to(torch.int32)
    )
    k_cache = torch.randn(
        num_entries,
        ENTRY_TOKENS,
        NUM_KV_HEADS,
        HEAD_SIZE,
        dtype=torch.bfloat16,
        device=device,
    )
    v_cache = torch.randn_like(k_cache)
    # q as the layer hands it: a view of the fused qkv rows, token stride wider
    # than the heads it holds.
    qkv = torch.randn(
        bs * NUM_BLOCK_ROWS,
        (NUM_QUERY_HEADS + 2 * NUM_KV_HEADS) * HEAD_SIZE,
        dtype=torch.bfloat16,
        device=device,
    )
    q = qkv[:, : NUM_QUERY_HEADS * HEAD_SIZE].view(-1, NUM_QUERY_HEADS, HEAD_SIZE)
    scale = HEAD_SIZE**-0.5
    unit = torch.ones(1, dtype=torch.float32, device=device)
    read = DSparkGQAWindowWalkAttention(
        num_query_heads=NUM_QUERY_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        block_size=ENTRY_TOKENS,
        kv_dtype=torch.bfloat16,
        softmax_scale=scale,
        window=window,
    )
    read.check_cache(k_cache, v_cache)
    out = read(q, k_cache, v_cache, block_tables, kv_lens, unit, unit)
    want = reference(q, k_cache, v_cache, block_tables, kv_lens, window, scale)
    assert out.shape == q.shape and out.dtype == q.dtype
    torch.testing.assert_close(out.float(), want, atol=2e-2, rtol=2e-2)


def test_window_walk_refuses_another_pool():
    read = DSparkGQAWindowWalkAttention(
        num_query_heads=NUM_QUERY_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        block_size=ENTRY_TOKENS,
        kv_dtype=torch.bfloat16,
        softmax_scale=1.0,
        window=8,
    )
    cache = torch.empty(
        4, ENTRY_TOKENS * 2, NUM_KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16
    )
    with pytest.raises(ValueError):
        read.check_cache(cache, cache)
