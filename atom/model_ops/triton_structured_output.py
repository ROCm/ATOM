# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Apply packed grammar masks without materializing a vocabulary-sized mask.

The logits are ``(num_tokens, num_vocab_shards, vocab_shard_size)`` as the
LM head lays them (`ParallelLMHead.forward`): id ``i`` lies in shard
``i // vocab_shard_size`` at ``i % vocab_shard_size``, so each program masks
one block of one shard where it lies."""

import triton
import triton.language as tl


@triton.jit(
    do_not_specialize=["vocab_shard_stride", "vocab_shard_size", "blocks_per_shard"]
)
def _mask_logits(
    logits,
    masks,
    token_indices,
    logits_stride,
    vocab_shard_stride,
    token_stride,
    mask_stride,
    vocab_shard_size,
    blocks_per_shard,
    BLOCK: tl.constexpr,
):
    mask_row = tl.program_id(0).to(tl.int64)
    token_index = tl.load(token_indices + mask_row).to(tl.int64)
    block = tl.program_id(1)
    shard = block // blocks_per_shard
    vocab_id_in_shard = (block - shard * blocks_per_shard) * BLOCK + tl.arange(0, BLOCK)
    in_vocab_shard = vocab_id_in_shard < vocab_shard_size
    token = shard * vocab_shard_size + vocab_id_in_shard
    word = tl.load(
        masks + mask_row * mask_stride + token // 32,
        mask=in_vocab_shard,
        other=-1,
    )
    forbidden = ((word >> (token % 32)) & 1) == 0
    tl.store(
        logits
        + token_index * logits_stride
        + shard.to(tl.int64) * vocab_shard_stride
        + vocab_id_in_shard.to(tl.int64) * token_stride,
        -float("inf"),
        mask=in_vocab_shard & forbidden,
    )


def apply_packed_bitmask(logits, masks, token_indices):
    if token_indices.numel() == 0:
        return
    block = 1024
    num_vocab_shards, vocab_shard_size = logits.shape[1:]
    blocks_per_shard = triton.cdiv(vocab_shard_size, block)
    _mask_logits[(token_indices.numel(), num_vocab_shards * blocks_per_shard)](
        logits,
        masks,
        token_indices,
        logits.stride(0),
        logits.stride(1),
        logits.stride(2),
        masks.stride(0),
        vocab_shard_size,
        blocks_per_shard,
        BLOCK=block,
    )
