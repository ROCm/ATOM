# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The greedy DSpark Markov block of a whole vocab in one launch a position (Triton).

`dspark_markov_argmax` takes two: the bias GEMV with each vocab tile's (max, lowest id),
then the pick among the tiles. Here a tile folds its pair into one of its row's 64-bit
words with an atomic max, as `dspark_markov_block_argmax_tp` does for a sharded vocab, and
the next position's programs read their token from the largest of them. The GEMV and the
tie rule are the same functions, so the ids are the same. A closing launch writes the
block's ids and empties the words.

A row has ``FOLD`` words, each on a cache line of its own XCD's: with one, the 1280 tiles
of a whole vocab took 47 us a position, 20 of them waiting for the line."""

import torch
import triton
import triton.language as tl

from atom.model_ops.dspark_markov_argmax import (
    MARKOV_ATOMIC_MAX_ROWS,
    markov_weights_unsupported,
)
from atom.model_ops.dspark_markov_stage1 import (
    BLOCK_K,
    BLOCK_V,
    markov_launch_geometry,
    markov_logits_tile_of,
)
from atom.model_ops.packed_argmax import EMPTY, EMPTY_K, pack_max_id, unpack_id
from atom.model_ops.tile_argmax import argmax_lowest_id

FOLD = 8  # the XCDs: workgroups go round them in turn


@triton.jit
def _position_kernel(
    base_ptr,
    anchors_ptr,
    previous_ptr,
    words_ptr,
    w1_ptr,
    w2_ptr,
    num_rows,
    vocab_size,
    rank,
    stride_base,
    stride_fold,
    FIRST: tl.constexpr,
    FOLD: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    tile = tl.program_id(0)
    rows = tl.program_id(1) * BLOCK_ROW + tl.arange(0, BLOCK_ROW)
    ids = tile * BLOCK_V + tl.arange(0, BLOCK_V)
    row_mask = rows < num_rows
    v_mask = ids < vocab_size
    if FIRST:
        token = tl.load(anchors_ptr + rows, mask=row_mask, other=0)
    else:
        folds = tl.arange(0, FOLD)[:, None] * stride_fold + rows[None, :]
        words = tl.load(previous_ptr + folds, mask=row_mask[None, :], other=EMPTY_K)
        token = unpack_id(tl.max(words, axis=0))
    vals = markov_logits_tile_of(
        token,
        base_ptr,
        w1_ptr,
        w2_ptr,
        base_ptr,
        tile,
        rows,
        ids,
        row_mask,
        v_mask,
        rank,
        stride_base,
        rank,
        0,
        rank,
        0,
        BLOCK_ROW,
        BLOCK_V,
        BLOCK_K,
        False,
    )
    best, idx = argmax_lowest_id(vals, ids[None, :], v_mask[None, :], 2147483647)
    tl.atomic_max(
        words_ptr + (tile % FOLD) * stride_fold + rows,
        pack_max_id(best, idx),
        mask=row_mask & (idx != 2147483647),
        sem="relaxed",
    )


@triton.jit
def _close_kernel(
    words_ptr,
    out_ptr,
    stride_position,
    stride_fold,
    T: tl.constexpr,
    TP: tl.constexpr,
    FOLD: tl.constexpr,
):
    row = tl.program_id(0)
    k = tl.arange(0, TP)
    folds = tl.arange(0, FOLD)[None, :] * stride_fold + row
    words = words_ptr + k[:, None] * stride_position + folds
    live = (k < T)[:, None] & (folds >= 0)
    ids = unpack_id(tl.max(tl.load(words, mask=live, other=EMPTY_K), axis=1))
    tl.store(out_ptr + row * T + k, ids.to(out_ptr.dtype.element_ty), mask=k < T)
    tl.store(words, tl.full([TP, FOLD], EMPTY_K, tl.int64), mask=live)


class MarkovBlock:
    """The blocks of up to ``max_rows`` requests of ``num_draft`` positions over one pair
    of tables. Make it outside a graph capture: a recording holds its words' address."""

    def __init__(
        self, w1: torch.Tensor, w2: torch.Tensor, num_draft: int, max_rows: int
    ):
        self.w1, self.w2 = w1, w2
        self.max_rows = min(max_rows, MARKOV_ATOMIC_MAX_ROWS)
        # Its own storage, so a replay hands the ids out without a copy (`DraftGraph.run`);
        # the runner has read a step's ids before the next block writes them
        # (`tokenIDProcessor.await_draft_ids_copy`).
        self.ids = torch.zeros(
            self.max_rows, num_draft, dtype=torch.int32, device=w1.device
        )
        line = -(-self.max_rows // 16) * 16
        self.words = torch.full(
            (num_draft, FOLD, line), EMPTY, dtype=torch.int64, device=w1.device
        )

    @staticmethod
    def refusal(w1: torch.Tensor, w2: torch.Tensor) -> str | None:
        why = markov_weights_unsupported(w1, w2)
        if why is None and not (w1.is_contiguous() and w2.is_contiguous()):
            why = "Markov tables that are not contiguous"
        return why

    def serves(self, base_logits: torch.Tensor, anchor_ids: torch.Tensor) -> bool:
        rows, num_draft, vocab_size = base_logits.shape
        return (
            0 < rows <= self.max_rows
            and num_draft == self.words.shape[0]
            and vocab_size == self.w2.shape[0]
            and base_logits.stride(2) == 1
            and anchor_ids.is_contiguous()
            and anchor_ids.dtype == torch.int32
        )

    def sample(self, base_logits, anchor_ids: torch.Tensor) -> torch.Tensor:
        """The drafts ``[B, T]`` (`DSparkMarkovHead.sample_block`, greedy)."""
        rows, num_draft, vocab_size = base_logits.shape
        geometry = markov_launch_geometry(rows, vocab_size)
        for k in range(num_draft):
            _position_kernel[(geometry.v_tiles, geometry.row_tiles)](
                base_logits[:, k],
                anchor_ids,
                self.words[max(k - 1, 0)],
                self.words[k],
                self.w1,
                self.w2,
                rows,
                vocab_size,
                self.w2.shape[1],
                base_logits.stride(0),
                self.words.stride(1),
                FIRST=k == 0,
                FOLD=FOLD,
                BLOCK_ROW=geometry.block_row,
                BLOCK_V=BLOCK_V,
                BLOCK_K=BLOCK_K,
                num_warps=geometry.num_warps,
                num_stages=2,
            )
        out = self.ids[:rows]
        _close_kernel[(rows,)](
            self.words,
            out,
            self.words.stride(0),
            self.words.stride(1),
            T=num_draft,
            TP=triton.next_power_of_2(num_draft),
            FOLD=FOLD,
            num_warps=1,
        )
        return out
