# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""Hold a step's target logits to each request's `RequiredChannel`.

A request with a required channel (Kimi-K3's tools channel under
`tool_choice="required"`) may not end before the channel opens, and once its
output ends with `after` the next tokens are `opening`. Both are decided per
token's logits, from the state the output has reached by that token:

* a decode token's state is its sequence's state after the anchor;
* a verification token's state is that, advanced over the drafts before it --
  the token checks the draft that follows those, so it must be constrained as
  if they had been accepted;
* the bonus token comes after every draft.

Masking the target tokens' logits is enough for every sampling path. A sampled
target token that disagrees with its draft rejects it, greedy verification
compares against the argmax of the masked logits, and the bonus is sampled from
its masked logits like a plain decode.

Where the anchor's state comes from:

* the host, when it has every token up to the anchor (`batch` state, staged
  with the other sampling parameters);
* the previous forward's output, on the GPU, when deferred output means the
  host has not seen that forward's tokens yet (`carried_from` names the
  request's index in it).
  `advance_states` computes that output after each forward from the tokens
  actually emitted, so the next one reads it in place, as it reads the anchor
  itself.

The host cannot patch a token after the fact: the next forward has already
taken the sampled ids as its input, and its KV and recurrent state with them.

`constrain_logits` runs `VOCAB_PROGRAMS` programs per request: a forced token's
logits span K3's whole 163,840-id vocabulary, and one program per request wrote
them serially at ~58 us a token (~400 us for a DSpark7 step's seven). Each
program writes every `VOCAB_PROGRAMS`-th block of the token's logits, -inf
everywhere but the forced id, without reading them. Few enough programs per
request that a step with no forced token costs what one program per request
did. `advance_states`
runs one program per request. The pure-torch twins in
`required_channel.py` follow `RequiredChannel.step` one token at a time and are
what the CPU tests check.
"""

import torch
import triton
import triton.language as tl

from atom.model_ops.required_channel import BLOCK_V, VOCAB_PROGRAMS, DeviceChannel
from atom.sampling_params import UNCONSTRAINED

_UNCONSTRAINED = tl.constexpr(UNCONSTRAINED)


@triton.jit
def _step(
    s,
    tok,
    table_ptr,
    AFTER_LEN: tl.constexpr,
    OPEN_LEN: tl.constexpr,
    OPENS_AT: tl.constexpr,
):
    """`RequiredChannel.step`, move for move."""
    forced_end = AFTER_LEN + OPEN_LEN
    in_after = s < AFTER_LEN
    forcing = (s >= AFTER_LEN) & (s < forced_end)
    own = s - forced_end + 1  # past the forced states: it ends with opening[:own]
    want = tl.load(
        table_ptr
        + tl.minimum(
            tl.maximum(tl.where(in_after, s, AFTER_LEN + own), 0), forced_end - 1
        )
    )
    own_next = tl.where(own + 1 >= OPENS_AT, _UNCONSTRAINED, s + 1)
    matched = tl.where(in_after, s + 1, own_next)
    if OPENS_AT == 1:
        own_first = _UNCONSTRAINED
    else:
        own_first = forced_end
    missed = tl.where(
        tok == tl.load(table_ptr),
        1,
        tl.where(tok == tl.load(table_ptr + AFTER_LEN), own_first, 0),
    )
    forced = tl.where(s + 1 < forced_end, s + 1, _UNCONSTRAINED)
    return tl.where(
        s < 0,
        s,
        tl.where(forcing, forced, tl.where(tok == want, matched, missed)),
    )


@triton.jit
def _logit_ptr(token_logits_ptr, token, vocab_shard_stride, vocab_shard_size):
    """Where id `token` lies in one token's logits, vocab shards of
    `vocab_shard_size` ids, shard `s` `s * vocab_shard_stride` elements past
    `token_logits_ptr`."""
    shard = token // vocab_shard_size
    vocab_id_in_shard = token - shard * vocab_shard_size
    return (
        token_logits_ptr + shard.to(tl.int64) * vocab_shard_stride + vocab_id_in_shard
    )


@triton.jit
def _constrain_token_logits_block(
    token_logits_ptr,
    s,
    vb,
    nprog,
    vocab_shard_stride,
    vocab_shard_size,
    blocks_per_shard,
    num_vocab_blocks,
    table_ptr,
    AFTER_LEN: tl.constexpr,
    OPEN_LEN: tl.constexpr,
    END_LEN: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Mask program `vb`'s share of one token's logits for state `s`.

    A token's `num_vocab_blocks` blocks are each shard's `blocks_per_shard`
    blocks of `BLOCK_V` ids, the last one short of `vocab_shard_size`. A
    forced token's logits are the whole vocabulary, so each of the request's
    `nprog` programs writes every `nprog`-th block of them; a token that only
    bans the end ids is program 0's alone. An `UNCONSTRAINED` token is left
    alone.
    """
    neg_inf = float("-inf")
    forced_end = AFTER_LEN + OPEN_LEN
    if (s >= AFTER_LEN) & (s < forced_end):
        forced = tl.load(table_ptr + s)
        # Written, not read: only the forced column keeps a value.
        for block in range(vb, num_vocab_blocks, nprog):
            shard = block // blocks_per_shard
            col = (block - shard * blocks_per_shard) * BLOCK_V + tl.arange(0, BLOCK_V)
            tl.store(
                token_logits_ptr + shard.to(tl.int64) * vocab_shard_stride + col,
                neg_inf,
                mask=(col < vocab_shard_size)
                & (shard * vocab_shard_size + col != forced),
            )
        forced_shard = forced // vocab_shard_size
        forced_in_shard = forced - forced_shard * vocab_shard_size
        forced_block = forced_shard * blocks_per_shard + forced_in_shard // BLOCK_V
        if forced_block % nprog == vb:
            # Its own value, unless the model ruled it out too: then 0, so the
            # token keeps a finite logit and its softmax is not NaN.
            forced_ptr = _logit_ptr(
                token_logits_ptr, forced, vocab_shard_stride, vocab_shard_size
            )
            x = tl.load(forced_ptr)
            tl.store(forced_ptr, tl.where(x == neg_inf, 0.0, x))
    elif (s >= 0) & (vb == 0):
        # No all -inf guard here, unlike the forced branch: this writes only
        # the few end ids and leaves every other column as the LM head wrote
        # it, finite, so the token keeps all of them. A guard would have to
        # read the token's whole logits to know, on the step a request takes
        # every time until its channel opens.
        for e in tl.static_range(END_LEN):
            end = tl.load(table_ptr + forced_end + e)
            end_ptr = _logit_ptr(
                token_logits_ptr, end, vocab_shard_stride, vocab_shard_size
            )
            tl.store(end_ptr, neg_inf)


@triton.jit(
    do_not_specialize=[
        "vocab_shard_stride",
        "vocab_shard_size",
        "blocks_per_shard",
        "num_vocab_blocks",
    ]
)
def _constrain_logits_kernel(
    # (num_tokens, num_vocab_shards, vocab_shard_size) -- the step's logits,
    # as the LM head lays them
    logits_ptr,
    logits_stride,
    vocab_shard_stride,
    vocab_shard_size,
    blocks_per_shard,
    num_vocab_blocks,
    states_ptr,  # [bs] int32 -- the host's state after each anchor
    carried_from_ptr,  # [bs] int32 -- index in the previous forward, or < 0
    carried_ptr,  # [num_prev] int32 -- previous forward's states
    base_ptr,  # [bs] int32 out -- the state each request starts this step in
    cu_num_draft_tokens_ptr,  # [bs] int32 -- inclusive prefix sum of drafts
    input_ids_ptr,  # the step's input ids
    target_logits_indices_ptr,  # [num_drafts] -- each draft's logits index
    bonus_logits_indices_ptr,  # [bs] -- each request's bonus logits index
    table_ptr,
    HAS_CARRY: tl.constexpr,
    HAS_DRAFTS: tl.constexpr,
    AFTER_LEN: tl.constexpr,
    OPEN_LEN: tl.constexpr,
    OPENS_AT: tl.constexpr,
    END_LEN: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    # Every one of the request's programs walks its drafts for the states;
    # each writes only its own share of the tokens' logits.
    i = tl.program_id(0)
    vb = tl.program_id(1)
    nprog = tl.num_programs(1)
    s = tl.load(states_ptr + i)
    if HAS_CARRY:
        src = tl.load(carried_from_ptr + i)
        carried = tl.load(carried_ptr + tl.maximum(src, 0))
        s = tl.where(src >= 0, carried, s)
    if vb == 0:
        tl.store(base_ptr + i, s)
    if s < 0:  # UNCONSTRAINED
        return

    last_token_index = i
    if HAS_DRAFTS:
        last_token_index = tl.load(bonus_logits_indices_ptr + i)
        start = tl.load(cu_num_draft_tokens_ptr + i - 1, mask=i > 0, other=0)
        end = tl.load(cu_num_draft_tokens_ptr + i)
        for r in range(start, end):
            token_index = tl.load(target_logits_indices_ptr + r)
            _constrain_token_logits_block(
                logits_ptr + token_index.to(tl.int64) * logits_stride,
                s,
                vb,
                nprog,
                vocab_shard_stride,
                vocab_shard_size,
                blocks_per_shard,
                num_vocab_blocks,
                table_ptr,
                AFTER_LEN,
                OPEN_LEN,
                END_LEN,
                BLOCK_V,
            )
            draft = tl.load(input_ids_ptr + token_index + 1)
            s = _step(s, draft, table_ptr, AFTER_LEN, OPEN_LEN, OPENS_AT)
    _constrain_token_logits_block(
        logits_ptr + last_token_index.to(tl.int64) * logits_stride,
        s,
        vb,
        nprog,
        vocab_shard_stride,
        vocab_shard_size,
        blocks_per_shard,
        num_vocab_blocks,
        table_ptr,
        AFTER_LEN,
        OPEN_LEN,
        END_LEN,
        BLOCK_V,
    )


@triton.jit(do_not_specialize=["num_tokens_per_req"])
def _advance_states_kernel(
    base_ptr,  # [bs] int32
    # [bs, num_tokens_per_req] int32 -- emitted ids, -1 after the last
    sampled_ptr,
    sampled_stride,
    num_tokens_per_req,
    out_ptr,  # [bs] int32
    table_ptr,
    AFTER_LEN: tl.constexpr,
    OPEN_LEN: tl.constexpr,
    OPENS_AT: tl.constexpr,
):
    i = tl.program_id(0)
    s = tl.load(base_ptr + i)
    if s >= 0:
        live = s >= 0
        for j in range(num_tokens_per_req):
            tok = tl.load(sampled_ptr + i.to(tl.int64) * sampled_stride + j)
            live = live & (tok >= 0)
            s = tl.where(
                live, _step(s, tok, table_ptr, AFTER_LEN, OPEN_LEN, OPENS_AT), s
            )
    tl.store(out_ptr + i, s)


def constrain_logits(
    channel: DeviceChannel,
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
    """Mask the step's target tokens' ``logits`` in place; return each
    request's base state.

    Args:
      channel:      the batch's channel, on the device.
      states:       `[bs]` int32 -- the host's state after each anchor, or
                    `UNCONSTRAINED`.
      logits:       `(num_tokens, num_vocab_shards, vocab_shard_size)` -- the
                    step's logits as the LM head lays them
                    (`ParallelLMHead.forward`), masked where each shard lies:
                    token `i` is request `i`'s decode token, or on a
                    verification step the tokens the indices below name.
      carried_from: `[bs]` int32 -- the index each request held in the
                    previous forward, negative for one the host has caught up
                    with; None when no request carries over.
      carried_states: `[num_prev]` int32 -- `advance_states` of the previous
                    forward, which `carried_from` indexes.
      cu_num_draft_tokens, input_ids, target_logits_indices,
      bonus_logits_indices:
                    a verification step's (`SpecDecodeMetadata`): draft `r`
                    is checked on token `target_logits_indices[r]` and is
                    `input_ids[target_logits_indices[r] + 1]`; request `i`'s
                    bonus token is `bonus_logits_indices[i]`.

    The base state is what `advance_states` folds this step's output into.
    """
    bs = int(states.shape[0])
    base = torch.empty_like(states)
    if bs == 0:
        return base
    has_carry = carried_from is not None
    has_drafts = bonus_logits_indices is not None
    assert logits.stride(2) == 1
    num_vocab_shards, vocab_shard_size = logits.shape[1:]
    blocks_per_shard = triton.cdiv(vocab_shard_size, BLOCK_V)
    num_vocab_blocks = num_vocab_shards * blocks_per_shard
    nprog = min(VOCAB_PROGRAMS, num_vocab_blocks)
    _constrain_logits_kernel[(bs, nprog)](
        logits,
        logits.stride(0),
        logits.stride(1),
        vocab_shard_size,
        blocks_per_shard,
        num_vocab_blocks,
        states,
        carried_from if has_carry else states,
        carried_states if has_carry else states,
        base,
        cu_num_draft_tokens if has_drafts else states,
        input_ids if has_drafts else states,
        target_logits_indices if has_drafts else states,
        bonus_logits_indices if has_drafts else states,
        channel.table,
        HAS_CARRY=has_carry,
        HAS_DRAFTS=has_drafts,
        AFTER_LEN=channel.after_len,
        OPEN_LEN=channel.open_len,
        OPENS_AT=channel.opens_at,
        END_LEN=channel.end_len,
        BLOCK_V=BLOCK_V,
    )
    return base


def advance_states(
    channel: DeviceChannel, base: torch.Tensor, sampled_tokens: torch.Tensor
) -> torch.Tensor:
    """Each request's state after the tokens this step emitted.

    `sampled_tokens` is `[bs]` or `[bs, num_tokens_per_req]`, with -1 after
    each request's last
    emitted id -- the rejection sampler's layout."""
    bs = int(base.shape[0])
    out = torch.empty_like(base)
    if bs == 0:
        return out
    sampled = sampled_tokens.view(bs, -1)
    _advance_states_kernel[(bs,)](
        base,
        sampled,
        sampled.stride(0),
        sampled.shape[1],
        out,
        channel.table,
        AFTER_LEN=channel.after_len,
        OPEN_LEN=channel.open_len,
        OPENS_AT=channel.opens_at,
    )
    return out
