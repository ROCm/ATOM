# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""How many tokens an offload tier moves for a request, and where a prefill
resumes a per-request state, in one place.

The offload scheduler and `BlockManager` decide loads and resume points with
these functions, and DP routing (`OffloadTierProfile`) uses them to predict
what the same engine will load and resume. Pure integer arithmetic, so the two
cannot drift apart.
"""

from __future__ import annotations

from math import gcd


def chunk_floor(tokens: int, chunk: int) -> int:
    """`tokens` rounded down to a whole number of `chunk`s."""
    return (max(0, int(tokens)) // int(chunk)) * int(chunk)


def load_start(hbm: int, chunk: int) -> int:
    """Where a tier load starts for a request with `hbm` tokens cached
    locally: `hbm` when it is a chunk boundary, else the next one."""
    chunk = int(chunk)
    return -(-int(hbm) // chunk) * chunk


def anchor_room(successor_room: float, final_rows: int, end_margin: int) -> int:
    """Tokens a prompt-end anchor leaves behind it: the state class's
    successor room, the rows the model's final prefill forward runs, and the
    chat template's end margin, the largest of them."""
    return max(int(successor_room), int(final_rows), int(end_margin))


def replay_backoff(replays: bool, state_replay_tokens: int, block: int) -> int:
    """How far below a hit a replayed state's prefill starts: a hash `block`
    under a `replay` state transfer, else DeepSeek-V4's bounded
    `state_replay_tokens` (0 for none)."""
    return int(block) if replays else int(state_replay_tokens)


def anchor_end(prompt: int, room: int, block: int, seq_len: int | None = None) -> int:
    """Where a `prompt`-token prompt's end anchor sits before any grid floor:
    the last hash-block boundary leaving `room` tokens behind it, and at most
    the start of the last hash block of the `seq_len` tokens (the prompt by
    default) a lookup can match. Negative or 0 for no anchor."""
    block = int(block)
    seq_len = prompt if seq_len is None else seq_len
    last = (-(-int(seq_len) // block) - 1) * block
    return min((int(prompt) - int(room)) // block * block, last)


def anchor_backoff(room: int, block: int) -> int:
    """How far below a hash-block-aligned hit the end anchor of a prompt
    ending there sits (`anchor_end` moves by whole blocks with the prompt); a
    longer prompt with the same last full block anchors no lower."""
    return -anchor_end(0, room, block)


def midstep_snap_bound(grid: int, block: int) -> int:
    """The most `snap_midstep_position` moves a hash-block-aligned position
    back in a forward that starts on the hash-block grid: the largest
    `(pos - start) % grid` over multiples of `block`."""
    return int(grid) - gcd(int(grid), int(block))


def anchor_grid(chunk: int, block: int) -> int:
    """The grid prompt-end anchors are floored to: a tier's `chunk` when it is
    a coarser multiple of the hash `block`, else the hash block."""
    chunk = int(chunk or 0)
    return chunk if chunk > block and chunk % block == 0 else block


def anchor_floor(end: int, chunk: int, block: int) -> int:
    """An anchor at `end` tokens on the hash `block` grid, floored to
    `anchor_grid` only once it reaches one step of it: one below has no whole
    chunk to restore from and keeps its HBM reuse. 0 for no anchor."""
    end = chunk_floor(end, block)
    grid = anchor_grid(chunk, block)
    return chunk_floor(end, grid) if end >= grid else end


def rebuild_boundary(
    cap: int, seq_len: int, tail: int, chunk: int, resident: int
) -> int:
    """The furthest boundary, in tokens and at most `cap`, a prefill can resume
    at on a fresh state slot: `tail` or more before the sequence's end, on the
    `chunk` grid, and past the `resident` tokens the HBM hit holds; 0 for none."""
    tokens = chunk_floor(min(int(cap), int(seq_len) - int(tail)), chunk)
    return tokens if tokens > resident else 0


def loadable_hit(hit: int, num_prompt: int | None, chunk: int) -> int:
    """A lookup `hit` as a length the tier can serve.

    A hit covering the whole prompt leaves nothing to compute, so it steps back
    one token; then it floors to a chunk (`retrieve` resolves the tier at chunk
    granularity). The floor comes second: stepping back from a chunk multiple
    walks off the boundary.
    """
    hit = int(hit)
    if num_prompt is not None and hit == int(num_prompt):
        hit -= 1
    return chunk_floor(hit, chunk)


def tier_load_tokens(hbm: int, loadable: int, chunk: int, min_load: int) -> int:
    """Tokens the tier moves for a request with `hbm` tokens cached locally and
    a servable tier hit of `loadable` (`loadable_hit`); 0 if the load is too
    small to be worth it.

    A load starts on a chunk boundary: from `hbm` when it is one, else from the
    next boundary (the tokens in between are recomputed first).
    """
    moved = int(loadable) - load_start(hbm, chunk)
    return moved if moved > 0 and moved >= int(min_load) else 0
