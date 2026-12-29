# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`DSparkGQAWindowWalkAttention` against a torch reference of the block read:
each block row sees every block row and the context keys inside its own
sliding window."""

import pytest
import torch
from aiter import dtypes

from atom.model_ops.attentions.dspark_block_attn import DSparkGQAWindowWalkAttention

NUM_QUERY_HEADS = 16
NUM_KV_HEADS = 2
HEAD_SIZE = 128
NUM_BLOCK_ROWS = 8


def reference(q, k_cache, v_cache, block_tables, kv_lens, window, scale):
    """Dense fp32 attention on the dequantized pages in logical order."""
    group = NUM_QUERY_HEADS // NUM_KV_HEADS
    queries = q.float().reshape(-1, NUM_BLOCK_ROWS, NUM_KV_HEADS, group, HEAD_SIZE)
    out = torch.empty_like(queries)
    for b, kv_len in enumerate(kv_lens.tolist()):
        pages = block_tables[b].long()
        keys = k_cache[pages].flatten(0, 1)[:kv_len]
        values = v_cache[pages].flatten(0, 1)[:kv_len]
        # SpecForge's non-causal sliding window uses absolute position distance.
        # The final T positions are the queries; W >= T includes the whole block.
        pos = torch.arange(kv_len, device=q.device)
        distance = (pos[-NUM_BLOCK_ROWS:, None] - pos[None, :]).abs()
        scores = torch.einsum("thgd,nhd->thgn", queries[b], keys) * scale
        scores.masked_fill_(distance[:, None, None, :] >= window, float("-inf"))
        out[b] = torch.einsum("thgn,nhd->thgd", scores.softmax(-1), values)
    return out.reshape(q.shape)


@pytest.mark.parametrize(
    "window,entry_tokens,longest",
    [(24, 16, 100), (1000, 16, 100), (2048, 256, 2100)],
)
@pytest.mark.parametrize(
    "kv_dtype,k_scale,v_scale",
    [(torch.bfloat16, 1.0, 1.0), (dtypes.fp8, 1.0, 1.0), (dtypes.fp8, 0.5, 0.25)],
    ids=["bf16", "fp8", "fp8-scaled"],
)
def test_window_walk_matches_reference(
    window, entry_tokens, longest, kv_dtype, k_scale, v_scale
):
    torch.manual_seed(0)
    device = "cuda"
    kv_lens = torch.tensor(
        [NUM_BLOCK_ROWS, 30, 47, longest], dtype=torch.int32, device=device
    )
    bs = kv_lens.shape[0]
    cols = (longest + entry_tokens - 1) // entry_tokens
    num_entries = bs * cols
    block_tables = torch.randperm(num_entries, dtype=torch.int32, device=device).view(
        bs, cols
    )
    k_cache = torch.randn(
        num_entries,
        entry_tokens,
        NUM_KV_HEADS,
        HEAD_SIZE,
        dtype=torch.bfloat16,
        device=device,
    )
    v_cache = torch.randn_like(k_cache)
    k_cache, v_cache = k_cache.to(kv_dtype), v_cache.to(kv_dtype)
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
    k_descale = torch.tensor([k_scale], dtype=torch.float32, device=device)
    v_descale = torch.tensor([v_scale], dtype=torch.float32, device=device)
    read = DSparkGQAWindowWalkAttention(
        num_query_heads=NUM_QUERY_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        block_size=entry_tokens,
        kv_dtype=kv_dtype,
        softmax_scale=scale,
        window=window,
    )
    read.check_cache(k_cache, v_cache)
    out = read(q, k_cache, v_cache, block_tables, kv_lens, k_descale, v_descale)
    want = reference(
        q,
        k_cache.float() * k_scale,
        v_cache.float() * v_scale,
        block_tables,
        kv_lens,
        window,
        scale,
    )
    assert out.shape == q.shape and out.dtype == q.dtype
    torch.testing.assert_close(out.float(), want, atol=2e-2, rtol=2e-2)
