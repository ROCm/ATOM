# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""A `RequiredChannel` as the kernels read it, and its pure-torch twins.

The kernels are in `triton_required_channel.py`. This module holds what they
share with the CPU tests: `DeviceChannel`, the launch constants, and the twins
that follow `RequiredChannel.step` one token at a time.
"""

from typing import NamedTuple

import torch

from atom.sampling_params import RequiredChannel

BLOCK_V = 1024
"""Vocabulary columns a `constrain_logits` program writes at a time."""

VOCAB_PROGRAMS = 16
"""`constrain_logits` programs per request, splitting a forced token's blocks.

Measured on MI355X over K3's vocabulary: a DSpark7 step with all seven draft
tokens forced takes 14 / 20 / 52 us at bs 1 / 16 / 64, and one with none forced
5 / 7 / 7 us, as with one program per request. A program per block (160)
halves the first at bs 1 but quadruples the second at bs 64, and that is the
step a request takes every time until its channel opens."""


class DeviceChannel(NamedTuple):
    """A `RequiredChannel` as the kernels read it."""

    table: torch.Tensor  # int32 `RequiredChannel.table`
    after_len: int
    open_len: int
    opens_at: int
    end_len: int

    @classmethod
    def of(cls, channel: RequiredChannel, device) -> "DeviceChannel":
        return cls(
            torch.tensor(channel.table, dtype=torch.int32, device=device),
            len(channel.after),
            len(channel.opening),
            channel.opens_at,
            len(channel.end_ids),
        )


def _constrain_token_logits_reference(
    token_logits: torch.Tensor, state: int, channel: RequiredChannel
):
    """``token_logits``: one token's logits ``(num_vocab_shards,
    vocab_shard_size)`` as the LM head lays them, id ``i`` at
    ``divmod(i, vocab_shard_size)``."""
    if state < 0:
        return
    vocab_shard_size = token_logits.shape[1]
    if len(channel.after) <= state < len(channel.after) + len(channel.opening):
        forced = divmod(channel.table[state], vocab_shard_size)
        kept = token_logits[forced].clone()
        if kept == float("-inf"):
            kept.zero_()
        token_logits.fill_(float("-inf"))
        token_logits[forced] = kept
    else:
        for end in channel.end_ids:
            token_logits[divmod(end, vocab_shard_size)] = float("-inf")


def constrain_logits_reference(
    channel: RequiredChannel,
    states: torch.Tensor,
    logits: torch.Tensor,
    *,
    carried_from: torch.Tensor | None = None,
    carried_states: torch.Tensor | None = None,
    cu_num_draft_tokens: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
    target_logits_indices: torch.Tensor | None = None,
    bonus_logits_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pure-torch twin of `constrain_logits`, runnable on CPU, on the same
    ``(num_tokens, num_vocab_shards, vocab_shard_size)`` logits.

    A loop over requests and tokens through `RequiredChannel.step`, so it
    states which token gets which state rather than re-deriving the kernel's
    moves.
    """
    base = states.clone()
    if carried_from is not None:
        for i, src in enumerate(carried_from.tolist()):
            if src >= 0:
                base[i] = carried_states[src]
    for i, state in enumerate(base.tolist()):
        if state < 0:
            continue
        last_token_index = i
        if bonus_logits_indices is not None:
            last_token_index = int(bonus_logits_indices[i])
            start = 0 if i == 0 else int(cu_num_draft_tokens[i - 1])
            for r in range(start, int(cu_num_draft_tokens[i])):
                token_index = int(target_logits_indices[r])
                _constrain_token_logits_reference(logits[token_index], state, channel)
                state = channel.step(state, int(input_ids[token_index + 1]))
        _constrain_token_logits_reference(logits[last_token_index], state, channel)
    return base


def advance_states_reference(
    channel: RequiredChannel, base: torch.Tensor, sampled_tokens: torch.Tensor
) -> torch.Tensor:
    """Pure-torch twin of `advance_states`, runnable on CPU."""
    sampled_per_req = sampled_tokens.view(base.shape[0], -1).tolist()
    out = []
    for state, sampled in zip(base.tolist(), sampled_per_req):
        emitted = sampled[: sampled.index(-1)] if -1 in sampled else sampled
        out.append(channel.advance(state, emitted))
    return torch.tensor(out, dtype=base.dtype)
