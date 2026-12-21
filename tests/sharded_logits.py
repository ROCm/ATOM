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


def peer_logits(logits: torch.Tensor, num_vocab_shards: int, rank: int = 0):
    """``logits`` ``(num_tokens, vocab_size)`` as a TP head leaves them for a
    verify that reads them in the ranks' peer buffers
    (`peer_logits.PeerVerifyLogits`), its ranks emulated on one device: each
    rank's buffer its own allocation (``num_tokens`` rows of its shard, then
    as many shard-table rows as far apart, NaN past what is written), read
    as rank ``rank``'s `logits.PeerShardLogits`."""
    from atom.model_ops.spec_sampling.verify.logits import PeerShardLogits

    num_tokens, vocab_size = logits.shape
    shard = vocab_size // num_vocab_shards
    assert shard * num_vocab_shards == vocab_size, (vocab_size, num_vocab_shards)
    esize = logits.element_size()
    assert 8 * num_vocab_shards <= shard * esize
    buffers = []
    for r in range(num_vocab_shards):
        b = logits.new_full((2 * num_tokens * shard,), float("nan"))
        b[: num_tokens * shard].view(num_tokens, shard).copy_(
            logits[:, r * shard : (r + 1) * shard]
        )
        buffers.append(b)
    mine = buffers[rank]
    deltas = torch.tensor(
        [(b.data_ptr() - mine.data_ptr()) // esize for b in buffers],
        dtype=torch.int64,
        device=logits.device,
    )
    tables = mine[num_tokens * shard :].view(torch.uint8).view(num_tokens, -1)
    tables[:, : 8 * num_vocab_shards].copy_(
        deltas.view(torch.uint8).unsqueeze(0).expand(num_tokens, -1)
    )
    view = PeerShardLogits(
        mine[: num_tokens * shard].view(num_tokens, shard),
        num_vocab_shards,
        num_tokens * shard,
    )
    view.buffers = buffers  # every rank's kept alive with the view
    return view
