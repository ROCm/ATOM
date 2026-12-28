# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Logits as the LM head lays them (`ParallelLMHead.forward`), for tests."""

import torch


def all2all_logits(
    logits: torch.Tensor, num_vocab_shards: int, num_padded_tokens: int = 3
) -> torch.Tensor:
    """``logits`` ``(num_tokens, vocab_size)`` as the DP-sharded head's
    all2all leaves them (`ParallelLMHead._dp_sharded_logits`): a receive
    buffer ``(num_vocab_shards, num_tokens + num_padded_tokens,
    vocab_shard_size)``, source-major, every padded token's logits NaN, read
    as the strided view ``(num_tokens, num_vocab_shards, vocab_shard_size)``.
    One shard is the same view of the contiguous logits."""
    num_tokens, vocab_size = logits.shape
    vocab_shard_size = vocab_size // num_vocab_shards
    assert vocab_shard_size * num_vocab_shards == vocab_size, (
        vocab_size,
        num_vocab_shards,
    )
    recv = logits.new_full(
        (num_vocab_shards, num_tokens + num_padded_tokens, vocab_shard_size),
        float("nan"),
    )
    recv[:, :num_tokens] = logits.view(
        num_tokens, num_vocab_shards, vocab_shard_size
    ).transpose(0, 1)
    return recv[:, :num_tokens].permute(1, 0, 2)
