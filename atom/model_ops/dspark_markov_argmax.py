# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fused DSpark Markov block-sampling step: low-rank bias GEMV + argmax.

DSpark drafts a T-token block in one backbone pass, then samples it
left-to-right with a first-order Markov head whose ``V x V`` transition matrix
is factorized as ``W1 @ W2^T`` (``W1, W2 in R^{V x r}``)::

    logits_k = base_logits_k + W1[x_{k-1}] @ W2^T ;   x_k = argmax(logits_k)

Only the argmax and the ``[B, r]`` row the bias came from leave this step, so
nothing needs the ``[B, V]`` biased logits. The unfused spelling materializes
them three times over -- an fp32 copy of the whole ``W2`` table, the ``[B, V]``
bias, and the ``[B, V]`` sum -- and then reads the sum back for the reduction.
This op keeps ``W2`` bf16, adds the base logits in the GEMM epilogue and
reduces to ids in registers, so per block position the only large read is
``W2`` itself, exactly once.

The sampled lossless draft shares the stage-1 GEMV and its launch
(`dspark_markov_stage1`); it is `dspark_markov_sample.dspark_markov_sample`.

Numerics. The reference does the GEMV as an fp32 matmul over an fp32 copy of
bf16 data. Here ``tl.dot`` takes the bf16 operands directly into MFMA with an
fp32 accumulator: a bf16 value is exactly representable in fp32 and the
product of two bf16 values needs 16 mantissa bits, so every product is exact
in fp32 either way and the two paths sum the SAME r terms. What they do not
share is summation order (MFMA's K-blocking vs whatever tiling hipBLASLt
picks), and fp32 addition is not associative -- so this is equal to the
reference *up to accumulation order*, not bit-identical. The fp32
accumulator is what the existing "this bias lands inside the softmax that
decides acceptance" guarantee asks for, and that is preserved; what no argument
settles is whether an argmax anywhere flips on a pair of logits separated by
less than the last-ulp disagreement. That one is answered by measurement rather
than by proof, which is why ``ATOM_DSPARK_FUSED_MARKOV_SAMPLE`` remains a
switch after being turned on by default (see it for the acceptance-rate
numbers).

Tie-breaking matches ``torch.argmax``: lowest index wins. Within a V tile the
lowest index attaining the tile max is taken, and the cross-tile reduce takes
the lowest index among tiles attaining the global max -- tiles being ordered by
vocab id, that is the global lowest index.

A row that is entirely NaN attains no maximum, and stage 2 answers 0 for it
rather than the sentinel it carries. Reachable: the warmup forward drafts
before ``allocate_kv_cache``, reading an fp8 KV pool where ``0x7F`` is NaN.

The whole block over a TP-sharded vocab is `dspark_markov_block_argmax_tp`:
up to `MARKOV_ATOMIC_MAX_ROWS` rows it folds each position into one launch
(the bias GEMV plus a 64-bit ``atomic_max`` of each tile's packed
``(value, id)``, `packed_argmax`) and one all-gather of a word per row;
above it, `dspark_markov_argmax_tp` per position. The same ids either way.

CUDA-graph safety. Both launches have host-int grids derived from static
shapes, no host sync and no ``.item()``; the ``prev_ids`` dependence is a
data-dependent *address* inside stage 1's W1 gather, never a data-dependent
shape. See ``docs/environment_variables.md``.
"""

import torch
import triton
import triton.language as tl
from aiter.jit.utils.torch_guard import torch_compile_guard

from atom.model_ops.dspark_markov_stage1 import (
    BLOCK_K,
    BLOCK_V,
    markov_launch_geometry,
    markov_logits_tile,
    markov_logits_tile_of,
    publish_tile_argmax,
)
from atom.model_ops.packed_argmax import (
    EMPTY,
    EMPTY_K,
    pack_max_id,
    ranks_best,
    unpack_id,
)
from atom.model_ops.tile_argmax import argmax_lowest_id, argmax_of_tiles

# The GEMV addresses base, W1 and W2 in int64 (`markov_logits_tile`), but the
# id and output offsets are still formed in int32 before sign-extending into
# the pointer, so a tensor whose largest element offset does not fit is
# handed to torch instead of silently wrapping.
_MAX_INT32 = 2**31 - 1
# An id block is one of these two; both ends of this op index with it.
_ID_DTYPES = (torch.int32, torch.int64)


@triton.jit
def _markov_stage1(
    base_ptr,
    prev_ids_ptr,
    w1_ptr,
    w2_ptr,
    embed_out_ptr,
    part_val_ptr,
    part_idx_ptr,
    num_rows,
    vocab_size,
    rank,
    stride_base_row,
    stride_prev,
    stride_w1_vocab,
    stride_embed_row,
    stride_w2_vocab,
    vocab_offset,
    BLOCK_ROW: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """One (V tile, row tile): bias GEMV, add base logits, publish the tile's
    (max, lowest id) of the logits.

    ``base_ptr`` holds ``vocab_size`` columns starting at vocab id
    ``vocab_offset`` (a TP rank's shard of the LM head; 0 for the whole
    vocab), so W2 is read from that row on and the ids published are global.
    """
    tile = tl.program_id(0)
    offs_row = tl.program_id(1) * BLOCK_ROW + tl.arange(0, BLOCK_ROW)
    offs_v = tile * BLOCK_V + tl.arange(0, BLOCK_V)
    row_mask = offs_row < num_rows
    v_mask = offs_v < vocab_size
    vals = markov_logits_tile(
        base_ptr,
        prev_ids_ptr,
        w1_ptr,
        w2_ptr,
        embed_out_ptr,
        tile,
        offs_row,
        offs_v,
        row_mask,
        v_mask,
        rank,
        stride_base_row,
        stride_prev,
        stride_w1_vocab,
        stride_embed_row,
        stride_w2_vocab,
        vocab_offset,
        BLOCK_ROW,
        BLOCK_V,
        BLOCK_K,
        True,
    )
    publish_tile_argmax(
        vals,
        tile,
        offs_row,
        offs_v,
        row_mask,
        v_mask,
        num_rows,
        vocab_offset,
        part_val_ptr,
        part_idx_ptr,
    )


@triton.jit
def _dspark_markov_argmax_stage2(
    part_val_ptr,
    part_idx_ptr,
    out_ptr,
    num_rows,
    num_tiles,
    stride_out,
    packed_ptr,
    BLOCK_TILE: tl.constexpr,
    PACKED: tl.constexpr,
):
    """One row: pick the winning V tile, lowest id among tiles that tie.

    ``PACKED`` writes ``(max, id)`` as two fp32 to ``packed_ptr`` instead of
    the id to ``out_ptr``: the TP form, whose ranks then compare their bests.
    """
    row = tl.program_id(0)
    # NaN never equals itself, so an all-NaN row answers id 0: what
    # `torch.argmax` does, so a caller gathering `W1[x]` cannot read past the
    # table. Packed, the NaN goes out with it, which `torch.argmax` across
    # ranks then treats as the max, as it would the whole row's.
    best, winner = argmax_of_tiles(
        part_val_ptr, part_idx_ptr, row, num_rows, num_tiles, BLOCK_TILE
    )
    if PACKED:
        # ids < 2**24 are exact in fp32 (V4.1's vocab is 129280).
        tl.store(packed_ptr + row * 2, best)
        tl.store(packed_ptr + row * 2 + 1, winner.to(tl.float32))
        return
    # Strided and in the destination's own dtype: the caller's `[B, T + 1]`
    # block is int32, and the copy this replaces was narrowing as well as
    # moving -- doing one and not the other would just relocate the cast.
    tl.store(out_ptr + row * stride_out, winner.to(out_ptr.dtype.element_ty))


@triton.jit
def _argmax_gather_kernel(
    pairs_ptr,
    out_ptr,
    num_rows,
    stride_out,
    NUM_J: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
):
    """``out[i] = ids[argmax_j vals[j, i], i]`` over ``pairs`` ``[J, N, 2]``
    fp32 ``(val, id)``: ``torch.argmax`` over ``j``, the gather of the ids at
    the winner and the copy into a strided, integer ``out`` in one launch.

    The same pick as ``torch.argmax``: the lowest ``j`` among equal values,
    and the first NaN if any (``torch.argmax`` takes NaN as the max).
    """
    rows = tl.program_id(0) * BLOCK_ROW + tl.arange(0, BLOCK_ROW)
    mask = rows < num_rows
    best = tl.load(pairs_ptr + rows * 2, mask=mask, other=0.0)
    best_id = tl.load(pairs_ptr + rows * 2 + 1, mask=mask, other=0.0)
    best_nan = best != best  # noqa: PLR0124 -- NaN test in Triton
    for j in tl.static_range(1, NUM_J):
        base = pairs_ptr + (j * num_rows + rows) * 2
        val = tl.load(base, mask=mask, other=0.0)
        idx = tl.load(base + 1, mask=mask, other=0.0)
        val_nan = val != val  # noqa: PLR0124
        # strict `>`: an equal value keeps the lower j
        take = (~best_nan) & (val_nan | (val > best))
        best = tl.where(take, val, best)
        best_id = tl.where(take, idx, best_id)
        best_nan = best_nan | val_nan
    tl.store(
        out_ptr + rows * stride_out,
        best_id.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def argmax_gather(pairs: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out[i] = pairs[argmax_j pairs[j, i, 0], i, 1]`` for fp32 ``pairs``
    ``[J, N, 2]`` of ``(value, id)``, written into integer ``out`` ``[N]``
    (strided is fine); see ``_argmax_gather_kernel``."""
    num_j, num_rows = pairs.shape[0], pairs.shape[1]
    if pairs.shape != (num_j, num_rows, 2) or pairs.dtype != torch.float32:
        raise ValueError(
            f"pairs {tuple(pairs.shape)} {pairs.dtype} is not [J, N, 2] fp32"
        )
    if out.shape != (num_rows,):
        raise ValueError(f"out {tuple(out.shape)} is not [{num_rows}]")
    if num_rows:
        pairs = pairs if pairs.is_contiguous() else pairs.contiguous()
        block_row = min(1024, triton.next_power_of_2(num_rows))
        _argmax_gather_kernel[(triton.cdiv(num_rows, block_row),)](
            pairs,
            out,
            num_rows,
            out.stride(0),
            NUM_J=num_j,
            BLOCK_ROW=block_row,
            num_warps=1 if block_row <= 64 else 4,
        )
    return out


def _dspark_markov_argmax_fake(
    base_logits: torch.Tensor,
    prev_ids: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    return torch.empty(
        base_logits.shape[0],
        markov_w1.shape[1],
        dtype=markov_w1.dtype,
        device=base_logits.device,
    )


def _torch_dspark_markov_argmax(
    base_logits: torch.Tensor,
    prev_ids: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """The reference this op replaces, kept as the out-of-range fallback."""
    markov_embed = markov_w1[prev_ids]
    bias = torch.matmul(markov_embed.float(), markov_w2.float().t())
    out.copy_((base_logits + bias).argmax(dim=-1))
    return markov_embed


def markov_weights_unsupported(
    markov_w1: torch.Tensor, markov_w2: torch.Tensor
) -> str | None:
    """Why the fused Markov kernels cannot run these weights, or None. The one
    check both ops, and lossless sampling's arming, ask."""
    if not markov_w1.is_cuda:
        return "the markov head is not on a GPU"
    # tl.dot wants one dtype for both operands, and bf16/fp16 are the only ones
    # whose products are exactly representable in the fp32 accumulator -- which
    # is the whole numerics argument above.
    if markov_w1.dtype is not markov_w2.dtype or markov_w1.dtype not in (
        torch.bfloat16,
        torch.float16,
    ):
        return f"markov weights are {markov_w1.dtype}/{markov_w2.dtype}"
    # The kernels index the rank axis with stride 1; anything else would need
    # a transposed load path.
    if markov_w1.stride(1) != 1 or markov_w2.stride(1) != 1:
        return "markov weights are not contiguous along the rank axis"
    return None


def check_markov_inputs(
    op: str,
    base_logits: torch.Tensor,
    prev_ids: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Raise ``ValueError`` unless the inputs are a ``[B, V]`` logits block,
    ``[B]`` previous and output ids, and ``[V, r]`` W1 / W2 tables over the
    same V. Both ops index W2 by the logits' column, so a table of another
    vocab would read the wrong rows or past the end."""
    if base_logits.dim() != 2 or markov_w1.dim() != 2 or markov_w2.dim() != 2:
        raise ValueError(f"{op} expects 2-D base_logits/w1/w2")
    num_rows, vocab_size = base_logits.shape
    rank = markov_w2.shape[1]
    if prev_ids.shape != (num_rows,) or prev_ids.dtype not in _ID_DTYPES:
        raise ValueError(
            f"prev_ids {tuple(prev_ids.shape)} {prev_ids.dtype} is not the "
            f"[{num_rows}] int32 or int64 an id block is made of"
        )
    if markov_w2.shape[0] != vocab_size:
        raise ValueError(
            f"markov_w2 covers {markov_w2.shape[0]} ids but base_logits has "
            f"{vocab_size} columns"
        )
    if markov_w1.shape != (vocab_size, rank):
        raise ValueError(
            f"markov_w1 {tuple(markov_w1.shape)} does not match markov_w2's "
            f"{tuple(markov_w2.shape)}"
        )
    if out.shape != (num_rows,) or out.dtype not in _ID_DTYPES:
        raise ValueError(
            f"out {tuple(out.shape)} {out.dtype} is not the [{num_rows}] int32 "
            "or int64 an id block is made of"
        )


def _fused_is_supported(
    base_logits: torch.Tensor,
    prev_ids: torch.Tensor,
    out: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
) -> bool:
    num_rows = base_logits.shape[0]
    if not base_logits.is_cuda or base_logits.stride(1) != 1:
        return False
    if markov_weights_unsupported(markov_w1, markov_w2) is not None:
        return False
    # base, W1 and W2 are addressed in int64; only these two are not.
    largest_offset = max(
        (num_rows - 1) * prev_ids.stride(0) + 1,
        (num_rows - 1) * out.stride(0) + 1,
    )
    return largest_offset <= _MAX_INT32


@torch_compile_guard(gen_fake=_dspark_markov_argmax_fake, mutates_args=["out"])
def dspark_markov_argmax(
    base_logits: torch.Tensor,
    prev_ids: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """``out[b] = argmax_v(base_logits[b, v] + W1[prev_ids[b]] . markov_w2[v])``.

    Matches ``(base_logits + bias).argmax(-1)`` including its lowest-index
    tie-break.

    Args:
        base_logits: [B, V]  this block position's base logits.
        prev_ids:    [B]     ids of the previously sampled token x_{k-1}.
        markov_w1:   [V, r]  the table the bias row is gathered from.
        markov_w2:   [V, r]  the shared projection table.
        out:         [B]     int32 or int64, where the ids land. Required and
                             never handed back: `torch.compile` is free to
                             functionalize this call, and what it returns then
                             is a copy, so the destination is the one place an
                             id can be read from. A strided view is fine, which
                             is how the caller's own block becomes the
                             destination rather than a copy's source.

    Returns:
        ``[B, r]`` ``W1[prev_ids]``. The gather belongs to this op because
        every tile program reads those same rows to form the bias: handing
        them in costs a launch that reads what the kernel is about to read
        anyway.
    """
    check_markov_inputs(
        "dspark_markov_argmax", base_logits, prev_ids, markov_w1, markov_w2, out
    )
    if base_logits.shape[0] == 0 or not _fused_is_supported(
        base_logits, prev_ids, out, markov_w1, markov_w2
    ):
        return _torch_dspark_markov_argmax(
            base_logits, prev_ids, markov_w1, markov_w2, out
        )
    return _launch(base_logits, prev_ids, markov_w1, markov_w2, out, 0, None)


def dspark_markov_argmax_into(
    base_logits: torch.Tensor,
    prev_ids: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    out: torch.Tensor,
    embed_out: torch.Tensor,
) -> torch.Tensor:
    """``dspark_markov_argmax`` for a caller that owns the ``W1[prev_ids]`` rows.

    ``embed_out``, ``[B, r]`` with unit stride along ``r`` (its rows may be
    strided: a column of a ``[B, T, r]`` block), receives them instead of a
    fresh tensor, so a block of positions needs no stack afterwards. The same
    launches and the same ids as ``dspark_markov_argmax``. Not a custom op:
    called from the eager draft head only.
    """
    check_markov_inputs(
        "dspark_markov_argmax_into",
        base_logits,
        prev_ids,
        markov_w1,
        markov_w2,
        out,
    )
    if base_logits.shape[0] == 0 or not _fused_is_supported(
        base_logits, prev_ids, out, markov_w1, markov_w2
    ):
        embed_out.copy_(
            _torch_dspark_markov_argmax(
                base_logits, prev_ids, markov_w1, markov_w2, out
            )
        )
        return embed_out
    return _launch(base_logits, prev_ids, markov_w1, markov_w2, out, 0, None, embed_out)


def _launch(
    base_logits,
    prev_ids,
    markov_w1,
    markov_w2,
    out,
    vocab_offset,
    packed,
    embed_out=None,
):
    """Both stages over ``base_logits``' columns, which are vocab ids
    ``vocab_offset ..``; ids to ``out``, or ``(max, id)`` to ``packed``.
    ``W1[prev_ids]`` goes to ``embed_out`` (rows may be strided) when given."""
    num_rows, vocab_size = base_logits.shape
    rank = markov_w2.shape[1]
    markov_embed = (
        torch.empty(num_rows, rank, dtype=markov_w1.dtype, device=base_logits.device)
        if embed_out is None
        else embed_out
    )
    geometry = markov_launch_geometry(num_rows, vocab_size)
    num_tiles = geometry.v_tiles
    # Fresh per call rather than a persistent buffer: under CUDA-graph capture
    # these come from the graph's private pool and are freed back into it each
    # block position, so the pool holds one pair of them and replay reuses the
    # recorded addresses. A module-level cache would instead hand graph-private
    # memory to whatever ran next.
    part_val = torch.empty(
        (num_tiles, num_rows), dtype=torch.float32, device=base_logits.device
    )
    part_idx = torch.empty(
        (num_tiles, num_rows), dtype=torch.int32, device=base_logits.device
    )
    _markov_stage1[(num_tiles, geometry.row_tiles)](
        base_logits,
        prev_ids,
        markov_w1,
        markov_w2,
        markov_embed,
        part_val,
        part_idx,
        num_rows,
        vocab_size,
        rank,
        stride_base_row=base_logits.stride(0),
        stride_prev=prev_ids.stride(0),
        stride_w1_vocab=markov_w1.stride(0),
        stride_embed_row=markov_embed.stride(0),
        stride_w2_vocab=markov_w2.stride(0),
        vocab_offset=vocab_offset,
        BLOCK_ROW=geometry.block_row,
        BLOCK_V=BLOCK_V,
        BLOCK_K=BLOCK_K,
        num_warps=geometry.num_warps,
        num_stages=2,
    )
    _dspark_markov_argmax_stage2[(num_rows,)](
        part_val,
        part_idx,
        out if packed is None else part_idx,
        num_rows,
        num_tiles,
        out.stride(0) if packed is None else 0,
        part_val if packed is None else packed,
        BLOCK_TILE=triton.next_power_of_2(num_tiles),
        PACKED=packed is not None,
        num_warps=4,
        num_stages=1,
    )
    return markov_embed


def dspark_markov_argmax_tp(
    base_logits: torch.Tensor,
    prev_ids: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    out: torch.Tensor,
    vocab_start: int,
    tp_group,
    use_custom: bool = True,
    embed_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``dspark_markov_argmax`` over a TP-sharded vocab.

    ``embed_out``, ``[B, r]`` with unit stride along ``r``, receives the
    gathered ``W1[prev_ids]`` rows instead of a fresh tensor: a caller that
    stacks the steps hands in its block's column and skips the stack.

    ``base_logits`` is this rank's ``[B, V / tp]`` slice of the LM head, ids
    ``vocab_start ..``; the Markov tables are whole. Each rank reduces its
    slice to ``(max, id)`` and only those ``[B, 2]`` cross ranks, rather than
    the ``[B, V]`` logits. Bit-identical to the whole-vocab op: each column's
    bias is the same ``r``-term dot product in the same K order whichever tile
    holds it, the base logit is the same bf16 value, and the cross-rank pick
    takes the lowest rank among equal maxima -- the lowest id, as
    ``torch.argmax`` does.
    """
    num_rows = base_logits.shape[0]
    if num_rows == 0:
        return markov_w1.new_empty(0, markov_w1.shape[1])
    packed = torch.empty((num_rows, 2), dtype=torch.float32, device=base_logits.device)
    markov_embed = _launch(
        base_logits,
        prev_ids,
        markov_w1,
        markov_w2,
        out,
        vocab_start,
        packed,
        embed_out,
    )
    gathered = tp_group.all_gather(packed, dim=0, use_custom=use_custom)
    # each rank's (max, id) -> the id of the largest max
    argmax_gather(gathered.view(tp_group.world_size, num_rows, 2), out)
    return markov_embed


# ---- the whole block over a TP-sharded vocab --------------------------------

# Rows up to which `dspark_markov_block_argmax_tp` takes the atomic fold. The
# fold saves a launch per position (launch-bound at small row counts) but each
# row's packed word takes one `atomic_max` per V tile, so its edge decays with
# rows x V tiles per rank. Rank-0 sweep, TP4 on MI355X (gfx950), V / tp = 50016
# (391 V tiles per row), r = 256, the whole 7-position block, atomic vs
# `dspark_markov_argmax_tp` per position: -43% up to 128 rows, -35% at 256,
# -20% at 384, -5% at 512, a tie at about 768, within +/-5% up to 2048. So 512
# is a TP4 gfx950 number: other TP sizes and archs take it unmeasured (fewer
# ranks mean more tiles per row and an earlier crossover).
MARKOV_ATOMIC_MAX_ROWS = 512


def markov_atomic_fits(num_rows: int) -> bool:
    """Whether a ``num_rows`` block takes the atomic fold, not the two-stage op."""
    return num_rows <= MARKOV_ATOMIC_MAX_ROWS


def markov_block_packed(num_draft: int, max_rows: int, device) -> torch.Tensor:
    """The persistent ``[num_draft, min(max_rows, MARKOV_ATOMIC_MAX_ROWS)]`` int64
    words the atomic fold of `dspark_markov_block_argmax_tp` keeps each
    position's packed best in. Allocate it once, ahead of graph capture (a
    captured graph holds its address); it is back at ``EMPTY`` after every
    block, so nothing clears it in between."""
    return torch.full(
        (num_draft, min(max_rows, MARKOV_ATOMIC_MAX_ROWS)),
        EMPTY,
        dtype=torch.int64,
        device=device,
    )


@triton.jit
def _ranks_best_id(gathered_ptr, offs_row, row_mask, num_rows, W: tl.constexpr):
    """The id of the largest packed word over the W ranks' rows ``[W, B]``."""
    return unpack_id(ranks_best(gathered_ptr, offs_row, row_mask, num_rows, W, 1))


@triton.jit
def _markov_step_atomic(
    base_ptr,  # this position's base logits, this rank's vocab shard, rows strided
    prev_ids_ptr,  # FIRST: [B] the anchors
    gathered_ptr,  # not FIRST: [W, B] int64, every rank's packed best of the previous position
    prev_packed_ptr,  # not FIRST: [B] int64, this rank's packed best of the previous position (reset here)
    out_prev_ptr,  # not FIRST: the previous position's column of the [B, T] ids
    w1_ptr,
    w2_ptr,
    packed_ptr,  # [B] int64: this position's best on this rank, atomic_max (reset by the next launch)
    num_rows,
    vocab_size,
    rank,
    stride_base_row,
    stride_prev,
    stride_out,
    stride_w1_vocab,
    stride_w2_vocab,
    vocab_offset,
    FIRST: tl.constexpr,
    W: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """One block position in one launch: the previous position's cross-rank
    winner (tile 0 also writes it into the previous column and resets this
    rank's previous packed best), the bias GEMV of `markov_logits_tile_of`,
    and each tile's (max, lowest id) folded into the row's packed best by
    ``atomic_max`` in place of stage 2. The same values and tie rule, so the
    same ids."""
    tile = tl.program_id(0)
    offs_row = tl.program_id(1) * BLOCK_ROW + tl.arange(0, BLOCK_ROW)
    offs_v = tile * BLOCK_V + tl.arange(0, BLOCK_V)
    row_mask = offs_row < num_rows
    v_mask = offs_v < vocab_size
    if FIRST:
        prev = tl.load(prev_ids_ptr + offs_row * stride_prev, mask=row_mask, other=0)
    else:
        prev = _ranks_best_id(gathered_ptr, offs_row, row_mask, num_rows, W)
        if tile == 0:
            tl.store(out_prev_ptr + offs_row * stride_out, prev, mask=row_mask)
            tl.store(
                prev_packed_ptr + offs_row,
                tl.full([BLOCK_ROW], EMPTY_K, tl.int64),
                mask=row_mask,
            )
    vals = markov_logits_tile_of(
        prev, base_ptr, w1_ptr, w2_ptr, base_ptr, tile, offs_row, offs_v, row_mask,
        v_mask, rank, stride_base_row, stride_w1_vocab, 0, stride_w2_vocab,
        vocab_offset, BLOCK_ROW, BLOCK_V, BLOCK_K, False,
    )  # fmt: skip
    tile_max, tile_idx = argmax_lowest_id(
        vals, offs_v[None, :], v_mask[None, :], 2147483647
    )
    hit = tile_idx != 2147483647
    packed = pack_max_id(tile_max, tile_idx + vocab_offset)
    tl.atomic_max(packed_ptr + offs_row, packed, mask=row_mask & hit, sem="relaxed")


@triton.jit
def _markov_last_atomic(
    gathered_ptr,
    packed_ptr,
    out_ptr,
    num_rows,
    stride_out,
    W: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
):
    """The last position's cross-rank winner into its column; resets this rank's
    packed best for the next block."""
    offs_row = tl.program_id(0) * BLOCK_ROW + tl.arange(0, BLOCK_ROW)
    row_mask = offs_row < num_rows
    best_id = _ranks_best_id(gathered_ptr, offs_row, row_mask, num_rows, W)
    tl.store(out_ptr + offs_row * stride_out, best_id, mask=row_mask)
    tl.store(
        packed_ptr + offs_row, tl.full([BLOCK_ROW], EMPTY_K, tl.int64), mask=row_mask
    )


def _markov_block_atomic(
    base_logits, anchor_ids, markov_w1, markov_w2, out, vocab_start, tp_group,
    packed, use_custom,
):  # fmt: skip
    """The atomic fold: one launch and one all-gather of one int64 word per row
    per position, and one closing launch. Each position's word is reset by the
    launch after the all-gather that read it, so ``packed`` is at ``EMPTY``
    between blocks."""
    num_rows, num_draft, v_local = base_logits.shape
    assert num_draft <= packed.shape[0] and num_rows <= packed.shape[1]
    world = tp_group.world_size
    rank = markov_w2.shape[1]
    geometry = markov_launch_geometry(num_rows, v_local)
    gathered = None
    for k in range(num_draft):
        base_k = base_logits[:, k]
        mine = packed[k, :num_rows]
        _markov_step_atomic[(geometry.v_tiles, geometry.row_tiles)](
            base_k, anchor_ids, mine if gathered is None else gathered,
            packed[max(k - 1, 0), :num_rows], out[:, max(k - 1, 0)], markov_w1,
            markov_w2, mine, num_rows, v_local, rank, base_k.stride(0),
            anchor_ids.stride(0), out.stride(0), markov_w1.stride(0),
            markov_w2.stride(0), vocab_start, FIRST=k == 0, W=world,
            BLOCK_ROW=geometry.block_row, BLOCK_V=BLOCK_V, BLOCK_K=BLOCK_K,
            num_warps=geometry.num_warps, num_stages=2,
        )  # fmt: skip
        # all_gather takes float tensors: the words cross as fp32 pairs.
        gathered = (
            tp_group.all_gather(
                mine.view(torch.float32).view(num_rows, 2),
                dim=0,
                use_custom=use_custom,
            )
            .view(torch.int64)
            .view(-1)
        )
        # A one-rank group's all_gather hands back its input: the next launch's
        # tile 0 would then reset the words its other tiles still read.
        if gathered.data_ptr() == mine.data_ptr():
            gathered = gathered.clone()
    block_row = min(1024, triton.next_power_of_2(num_rows))
    _markov_last_atomic[(triton.cdiv(num_rows, block_row),)](
        gathered, packed[num_draft - 1, :num_rows], out[:, num_draft - 1],
        num_rows, out.stride(0), W=world, BLOCK_ROW=block_row, num_warps=1,
    )  # fmt: skip


def dspark_markov_block_argmax_tp(
    base_logits: torch.Tensor,
    anchor_ids: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    out: torch.Tensor,
    vocab_start: int,
    tp_group,
    packed: torch.Tensor,
    use_custom: bool = True,
    persistent=None,
) -> None:
    """The greedy Markov block over a TP-sharded vocab: ``out[:, k]`` is
    `dspark_markov_argmax_tp` of position ``k`` chained from ``anchor_ids``,
    the same ids as the whole-vocab op.

    Up to `MARKOV_ATOMIC_MAX_ROWS` rows it runs the atomic fold (one launch per
    position, the ranks exchange one packed ``(value, id)`` word per row); above
    it, `dspark_markov_argmax_tp` per position.

    Args:
        base_logits: [B, T, V / tp] this rank's shard of the LM head, vocab
                     ids ``vocab_start ..``; rows may be strided, the vocab
                     axis contiguous.
        anchor_ids:  [B] the token each row's block starts from.
        markov_w1, markov_w2: the whole [V, r] tables
                     (`markov_weights_unsupported` is None for them).
        out:         [B, T] int32 or int64, where the ids land.
        packed:      `markov_block_packed(T, max_rows)`, kept across blocks;
                     only the atomic fold reads it.
        persistent:  a `dspark_markov_persistent.MarkovPersistent` of the
                     group, or None: where it fits the block, the whole block
                     is its one launch per rank (the same ids).

    No ``W1[prev]`` rows come back: a confidence head needs the per-position
    `dspark_markov_argmax_tp` with ``embed_out``, which is why DeepSeek-V4.1's
    sharded block (its confidence head always runs) still calls that one.
    """
    num_rows, num_draft, _ = base_logits.shape
    if num_rows == 0:
        return
    if persistent is not None and persistent.fits(base_logits, markov_w2):
        persistent.run(base_logits, anchor_ids, markov_w1, markov_w2, out, vocab_start)
        return
    if markov_atomic_fits(num_rows):
        _markov_block_atomic(
            base_logits, anchor_ids, markov_w1, markov_w2, out, vocab_start,
            tp_group, packed, use_custom,
        )  # fmt: skip
        return
    for k in range(num_draft):
        dspark_markov_argmax_tp(
            base_logits[:, k],
            anchor_ids if k == 0 else out[:, k - 1],
            markov_w1,
            markov_w2,
            out[:, k],
            vocab_start,
            tp_group,
            use_custom=use_custom,
        )


# ---- the whole block over the whole vocab (TP 1) ----------------------------

# Counter groups of `dspark_markov_block_argmax_local`: V tile t folds into word
# t % LOCAL_GROUPS of its row, which cuts the same-address atomics a word takes
# (1563 V tiles of 128 at V 200064) by that much.
LOCAL_GROUPS = 8


def markov_block_packed_local(num_draft: int, max_rows: int, device) -> torch.Tensor:
    """The persistent ``[num_draft, LOCAL_GROUPS, min(max_rows,
    MARKOV_ATOMIC_MAX_ROWS)]`` int64 words `dspark_markov_block_argmax_local`
    folds each position's best into. Allocate it once, ahead of graph capture;
    every block leaves it at ``EMPTY``."""
    return torch.full(
        (num_draft, LOCAL_GROUPS, min(max_rows, MARKOV_ATOMIC_MAX_ROWS)),
        EMPTY,
        dtype=torch.int64,
        device=device,
    )


@triton.jit
def _local_best_id(packed_ptr, k, offs_row, row_mask, maxb, S: tl.constexpr):
    """The id of position k's best: the largest of its S packed words a row."""
    best = tl.full(offs_row.shape, EMPTY_K, tl.int64)
    for s in tl.static_range(S):
        best = tl.maximum(
            best,
            tl.load(
                packed_ptr + (k * S + s) * maxb + offs_row, mask=row_mask, other=EMPTY_K
            ),
        )
    return unpack_id(best)


@triton.jit
def _reset_local(packed_ptr, k, offs_row, row_mask, maxb, S: tl.constexpr):
    """Position k's words back to ``EMPTY`` (for the next block)."""
    for s in tl.static_range(S):
        tl.store(
            packed_ptr + (k * S + s) * maxb + offs_row,
            tl.full(offs_row.shape, EMPTY_K, tl.int64),
            mask=row_mask,
        )


@triton.jit
def _markov_step_local(
    base_ptr,  # this position's base logits [B, V], rows strided
    anchor_ptr,  # FIRST: [B] the anchors
    packed_ptr,  # [T, S, maxb] int64, EMPTY between blocks
    out_ptr,  # [B, T] ids (strides given)
    w1_ptr,
    w2_ptr,
    k,  # this position
    num_rows,
    vocab_size,
    rank,
    maxb,
    stride_base_row,
    stride_anchor,
    stride_out_row,
    stride_out_pos,
    stride_w1_vocab,
    stride_w2_vocab,
    FIRST: tl.constexpr,
    S: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Block position k over the whole vocab in one launch: the previous
    position's winner from its packed words (tile 0 also writes it into its
    column and resets position k - 2's words, which the previous launch read),
    the bias GEMV of `markov_logits_tile_of`, and each tile's (max, lowest id)
    folded into its row's word ``tile % S`` by ``atomic_max`` in place of stage
    2: `_markov_step_atomic` on one rank, whose words a kernel boundary orders."""
    tile = tl.program_id(0)
    offs_row = tl.program_id(1) * BLOCK_ROW + tl.arange(0, BLOCK_ROW)
    offs_v = tile * BLOCK_V + tl.arange(0, BLOCK_V)
    row_mask = offs_row < num_rows
    v_mask = offs_v < vocab_size
    if FIRST:
        prev = tl.load(anchor_ptr + offs_row * stride_anchor, mask=row_mask, other=0)
    else:
        prev = _local_best_id(packed_ptr, k - 1, offs_row, row_mask, maxb, S)
        if tile == 0:
            tl.store(
                out_ptr + offs_row * stride_out_row + (k - 1) * stride_out_pos,
                prev,
                mask=row_mask,
            )
            if k >= 2:
                _reset_local(packed_ptr, k - 2, offs_row, row_mask, maxb, S)
    vals = markov_logits_tile_of(
        prev, base_ptr, w1_ptr, w2_ptr, base_ptr, tile, offs_row, offs_v, row_mask,
        v_mask, rank, stride_base_row, stride_w1_vocab, 0, stride_w2_vocab, 0,
        BLOCK_ROW, BLOCK_V, BLOCK_K, False,
    )  # fmt: skip
    tile_max, tile_idx = argmax_lowest_id(
        vals, offs_v[None, :], v_mask[None, :], 2147483647
    )
    hit = tile_idx != 2147483647
    tl.atomic_max(
        packed_ptr + (k * S + tile % S) * maxb + offs_row,
        pack_max_id(tile_max, tile_idx),
        mask=row_mask & hit,
        sem="relaxed",
    )


@triton.jit
def _markov_last_local(
    packed_ptr,
    out_ptr,
    T,
    num_rows,
    maxb,
    stride_out_row,
    stride_out_pos,
    S: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
):
    """The last position's winner into its column; its words and the one
    before's back to ``EMPTY``."""
    offs_row = tl.program_id(0) * BLOCK_ROW + tl.arange(0, BLOCK_ROW)
    row_mask = offs_row < num_rows
    best_id = _local_best_id(packed_ptr, T - 1, offs_row, row_mask, maxb, S)
    tl.store(
        out_ptr + offs_row * stride_out_row + (T - 1) * stride_out_pos,
        best_id,
        mask=row_mask,
    )
    _reset_local(packed_ptr, T - 1, offs_row, row_mask, maxb, S)
    if T >= 2:
        _reset_local(packed_ptr, T - 2, offs_row, row_mask, maxb, S)


def markov_block_local_fits(num_rows: int, packed: torch.Tensor | None) -> bool:
    """Whether `dspark_markov_block_argmax_local` takes a ``num_rows`` block."""
    return packed is not None and 0 < num_rows <= packed.shape[2]


def dspark_markov_block_argmax_local(
    base_logits: torch.Tensor,
    anchor_ids: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    out: torch.Tensor,
    packed: torch.Tensor,
) -> None:
    """The greedy Markov block over the whole vocab (TP 1): ``out[:, k]`` is
    `dspark_markov_argmax` of position ``k`` chained from ``anchor_ids`` (the
    same ids: the same GEMV values, and the packed words' order is
    `argmax_of_tiles`' -- largest value, lowest id), in T + 1 launches instead
    of 2T: each position's tiles fold their bests by ``atomic_max``
    (`_markov_step_local`) and the next launch reads them.

    Args:
        base_logits: [B, T, V] the block's base logits (vocab contiguous).
        anchor_ids:  [B] the token each row's block starts from.
        markov_w1, markov_w2: the [V, r] tables (`markov_weights_unsupported`
                     is None for them).
        out:         [B, T] int32 or int64, where the ids land.
        packed:      `markov_block_packed_local(T, max_rows)`, kept across
                     blocks (``markov_block_local_fits``).

    No ``W1[prev]`` rows come back (the confidence head's input), as with the
    sharded block.
    """
    num_rows, num_draft, vocab_size = base_logits.shape
    assert markov_block_local_fits(num_rows, packed) and num_draft <= packed.shape[0]
    assert packed.shape[1] == LOCAL_GROUPS and base_logits.stride(2) == 1
    rank = markov_w2.shape[1]
    maxb = packed.shape[2]
    geometry = markov_launch_geometry(num_rows, vocab_size)
    for k in range(num_draft):
        base_k = base_logits[:, k]
        _markov_step_local[(geometry.v_tiles, geometry.row_tiles)](
            base_k, anchor_ids, packed, out, markov_w1, markov_w2, k, num_rows,
            vocab_size, rank, maxb, base_k.stride(0), anchor_ids.stride(0),
            out.stride(0), out.stride(1), markov_w1.stride(0), markov_w2.stride(0),
            FIRST=k == 0, S=LOCAL_GROUPS, BLOCK_ROW=geometry.block_row,
            BLOCK_V=BLOCK_V, BLOCK_K=BLOCK_K, num_warps=geometry.num_warps,
            num_stages=2,
        )  # fmt: skip
    block_row = min(1024, triton.next_power_of_2(num_rows))
    _markov_last_local[(triton.cdiv(num_rows, block_row),)](
        packed, out, num_draft, num_rows, maxb, out.stride(0), out.stride(1),
        S=LOCAL_GROUPS, BLOCK_ROW=block_row, num_warps=1,
    )  # fmt: skip
