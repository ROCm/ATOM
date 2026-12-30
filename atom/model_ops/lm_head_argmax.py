# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
import torch
import triton
import triton.language as tl
from aiter.jit.utils.torch_guard import torch_compile_guard

from atom.model_ops.dp_head_picks import source_winner
from atom.model_ops.tile_argmax import argmax_lowest_id
from atom.utils import envs

# Cap the vector width; larger vocabularies stream through multiple tiles.
_MAX_BLOCK_M = 131072


@triton.jit
def _lm_head_argmax_pack_kernel(
    logits_ptr,
    packed_ptr,
    vocab_start_idx,
    temps_ptr,
    tag_ptr,
    seed,
    rq,
    vocab_total,
    greedy_t,
    M: tl.constexpr,
    stride_logits_n: tl.constexpr,
    stride_logits_m: tl.constexpr,
    stride_packed_n: tl.constexpr,
    BLOCK_M: tl.constexpr,
    DRAW: tl.constexpr,
):
    """Row r's best (value, global id) of this shard; ``DRAW``
    (``verify_ids.HeadDraw``): a row of temperature T > ``greedy_t`` by its
    Gumbel-max scores logit / T - log(-log U), U uniform under
    ``seed`` + the step's tag at offset r ``vocab_total`` + id."""
    row = tl.program_id(0)
    block_offs = tl.arange(0, BLOCK_M)
    best_val = tl.full((), -float("inf"), dtype=tl.float32)
    invalid_idx = tl.full((), M, dtype=tl.int64)
    best_idx = invalid_idx
    if DRAW:
        temp = tl.load(temps_ptr + row // rq)
        draws = temp > greedy_t
        key = seed + tl.load(tag_ptr)

    for block_start in tl.range(0, M, BLOCK_M):
        offs = block_start + block_offs
        mask = offs < M
        vals = tl.load(
            logits_ptr + row * stride_logits_n + offs * stride_logits_m,
            mask=mask,
            other=-float("inf"),
        ).to(tl.float32)
        if DRAW:  # noqa: SIM102 (a constexpr branch, then a traced one)
            if draws:
                u = tl.rand(key, row * vocab_total + vocab_start_idx + offs)
                vals = vals / temp - tl.log(-tl.log(u))

        block_max = tl.max(vals, axis=0)
        idxs = offs.to(tl.int64)
        block_idx = tl.min(
            tl.where((vals == block_max) & mask, idxs, invalid_idx), axis=0
        )
        take_block = (block_max > best_val) | (
            (block_max == best_val) & (block_idx < best_idx)
        )
        best_val = tl.where(take_block, block_max, best_val)
        best_idx = tl.where(take_block, block_idx, best_idx)

    global_idx = best_idx + vocab_start_idx
    tl.store(packed_ptr + row * stride_packed_n, best_val)
    tl.store(packed_ptr + row * stride_packed_n + 1, global_idx.to(tl.float32))


@triton.jit
def _lm_head_tile_bests_kernel(
    logits_ptr,
    bests_ptr,  # [tiles * rows, 2] f32, tile major
    vocab_start_idx,
    temps_ptr,
    tag_ptr,
    seed,
    rq,
    vocab_total,
    greedy_t,
    rows,
    M: tl.constexpr,
    stride_logits_n: tl.constexpr,
    stride_logits_m: tl.constexpr,
    BLOCK_M: tl.constexpr,
    DRAW: tl.constexpr,
):
    """`_lm_head_argmax_pack_kernel`'s tiles side by side instead of one after
    another: tile t's best (value, global id) of row r, the same scores by the
    same rule. A tile no lane of which equals its max (NaN) can win no row:
    (-inf, the id past the shard's last), as there."""
    row = tl.program_id(0)
    tile = tl.program_id(1)
    offs = tile * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = offs < M
    vals = tl.load(
        logits_ptr + row * stride_logits_n + offs * stride_logits_m,
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)
    if DRAW:
        temp = tl.load(temps_ptr + row // rq)
        key = seed + tl.load(tag_ptr)
        if temp > greedy_t:
            u = tl.rand(key, row * vocab_total + vocab_start_idx + offs)
            vals = vals / temp - tl.log(-tl.log(u))

    best, idx = argmax_lowest_id(vals, offs, mask, M)
    out = bests_ptr + (tile * rows + row) * 2
    tl.store(out, tl.where(idx == M, -float("inf"), best))
    tl.store(out + 1, (idx + vocab_start_idx).to(tl.float32))


def argmax_tile(columns: int) -> int:
    """The logits one vector of the launch takes of a row of ``columns``:
    ``ATOM_LM_HEAD_ARGMAX_TILE`` rounded up to a power of two, unset the whole
    row's; at most `_MAX_BLOCK_M`."""
    whole = min(_MAX_BLOCK_M, triton.next_power_of_2(columns))
    tile = envs.ATOM_LM_HEAD_ARGMAX_TILE
    return min(whole, triton.next_power_of_2(tile)) if tile else whole


def _lm_head_argmax_pack_fake(
    logits: torch.Tensor,
    vocab_start_idx: int,
) -> torch.Tensor:
    return torch.empty((logits.shape[0], 2), dtype=torch.float32, device=logits.device)


@torch_compile_guard(gen_fake=_lm_head_argmax_pack_fake)
def lm_head_argmax_pack(logits: torch.Tensor, vocab_start_idx: int) -> torch.Tensor:
    """Reduce and fp32-pack local LM-head argmax in one Triton launch."""
    return _pack(logits, vocab_start_idx, None, 0)


def lm_head_draw_pack(
    logits: torch.Tensor, vocab_start_idx: int, draw, vocab_total: int
) -> torch.Tensor:
    """``lm_head_argmax_pack`` with ``draw``'s rows (``verify_ids.HeadDraw``)
    by their draw scores over a vocab of ``vocab_total`` ids."""
    return _pack(logits, vocab_start_idx, draw, vocab_total)


def _lm_head_tile_bests_fake(
    logits: torch.Tensor,
    vocab_start_idx: int,
) -> torch.Tensor:
    rows, columns = logits.shape
    tiles = triton.cdiv(columns, argmax_tile(columns))
    return torch.empty((tiles * rows, 2), dtype=torch.float32, device=logits.device)


@torch_compile_guard(gen_fake=_lm_head_tile_bests_fake)
def lm_head_tile_bests(logits: torch.Tensor, vocab_start_idx: int) -> torch.Tensor:
    """``lm_head_argmax_pack``'s pair of every `argmax_tile` of a row, f32
    ``[tiles * N, 2]``, tile major (each tile's N rows together): what
    `dp_head_picks.source_winner` picks a row's id over, the ranks' tiles in id
    order. One tile a row: ``lm_head_argmax_pack``'s pairs."""
    return _pack(logits, vocab_start_idx, None, 0, side_by_side=True)


def lm_head_tile_draws(
    logits: torch.Tensor, vocab_start_idx: int, draw, vocab_total: int
) -> torch.Tensor:
    """``lm_head_tile_bests`` with ``draw``'s rows by their draw scores
    (``lm_head_draw_pack``)."""
    return _pack(logits, vocab_start_idx, draw, vocab_total, side_by_side=True)


def _lm_head_winner_ids_fake(gathered: torch.Tensor, out: torch.Tensor) -> None:
    return None


@torch_compile_guard(gen_fake=_lm_head_winner_ids_fake, mutates_args=["out"])
def lm_head_winner_ids(gathered: torch.Tensor, out: torch.Tensor) -> None:
    """Each row's id into ``out`` (int32 ``[N]``, contiguous) from the ranks'
    ``lm_head_tile_bests``, all-gathered in rank order (``[ranks * tiles * N,
    2]``): the largest value's, the lowest id among equal ones. One launch."""
    rows = out.shape[0]
    if rows:
        source_winner(gathered, gathered.shape[0] // rows, rows, 0, rows, out=out)


def _pack(
    logits, vocab_start_idx: int, draw, vocab_total: int, side_by_side: bool = False
) -> torch.Tensor:
    if logits.dim() != 2:
        raise ValueError("lm_head_argmax_pack expects a 2-D logits tensor")

    N, M = logits.shape
    if N == 0:
        return torch.empty((0, 2), dtype=torch.float32, device=logits.device)
    if M == 0:
        raise ValueError("lm_head_argmax_pack requires a non-empty vocabulary")

    block_m = argmax_tile(M)
    tiles = triton.cdiv(M, block_m) if side_by_side else 1
    packed = torch.empty((tiles * N, 2), dtype=torch.float32, device=logits.device)
    args = (
        logits,
        packed,
        vocab_start_idx,
        packed if draw is None else draw.temperatures,
        packed if draw is None else draw.tag,
        0 if draw is None else draw.seed,
        1 if draw is None else draw.rq,
        vocab_total,
        0.0 if draw is None else draw.greedy_t,
    )
    consts = {
        "M": M,
        "stride_logits_n": logits.stride(0),
        "stride_logits_m": logits.stride(1),
        "BLOCK_M": block_m,
        "DRAW": draw is not None,
        "num_warps": 8 if block_m >= 2048 else 4,
    }
    if tiles > 1:
        _lm_head_tile_bests_kernel[(N, tiles)](*args, N, **consts)
    else:
        _lm_head_argmax_pack_kernel[(N,)](
            *args, stride_packed_n=packed.stride(0), num_stages=2, **consts
        )
    return packed
