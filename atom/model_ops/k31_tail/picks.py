# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The verify of an all-greedy step from its logits in two launches (Triton): every
row's lowest-id argmax, then each request's verify on the picks.

`RejectionSampler` copies the draft rows and the bonus rows out of the logits, reduces
each copy in two launches and verifies in one more: eight launches with the uniforms of
a forced acceptance, 46 us at 63 rows of 163840 ids. Here a vocab tile folds its best
(value, id) into the row's 64-bit word with one atomic max (`packed_argmax`), and the
verify reads the words where the rows are.
"""

import torch
import triton
import triton.language as tl

from atom.model_ops.packed_argmax import EMPTY, EMPTY_K, pack_max_id, unpack_id
from atom.model_ops.tile_argmax import argmax_lowest_id
from atom.model_ops.verify_kernels import _finish_request

TILE = 4096


@triton.jit
def _row_picks_kernel(logits_ptr, picks_ptr, stride, vocab_size, TILE: tl.constexpr):
    row = tl.program_id(0)
    ids = tl.program_id(1) * TILE + tl.arange(0, TILE)
    mask = ids < vocab_size
    vals = tl.load(
        logits_ptr + row.to(tl.int64) * stride + ids, mask=mask, other=float("-inf")
    ).to(tl.float32)
    best, idx = argmax_lowest_id(vals, ids, mask, 2147483647)
    # a tile of NaNs has no pick: it leaves the word as it is
    if idx != 2147483647:
        tl.atomic_max(picks_ptr + row, pack_max_id(best, idx), sem="relaxed")


@triton.jit
def _verify_picks_kernel(
    out_ptr,
    outcome_ptr,
    next_ptr,
    cu_ptr,
    input_ids_ptr,
    target_rows_ptr,
    bonus_rows_ptr,
    picks_ptr,
    uniform_ptr,
    cond_rates_ptr,
    num_spec_steps,
    SP: tl.constexpr,
    SYNTHETIC: tl.constexpr,
):
    """Request ``b``: `rejection_greedy_sample_kernel` / `rejection_synthetic_sample_kernel`
    on the packed picks, whose words it leaves `EMPTY` for the next step."""
    b = tl.program_id(0)
    start = tl.where(b == 0, 0, tl.load(cu_ptr + tl.maximum(b - 1, 0)))
    n = tl.load(cu_ptr + b) - start
    p = tl.arange(0, SP)
    live = p < n
    rows = tl.load(target_rows_ptr + start + p, mask=live, other=0)
    target = unpack_id(tl.load(picks_ptr + rows, mask=live, other=EMPTY_K))
    draft = tl.load(input_ids_ptr + rows + 1, mask=live, other=0).to(tl.int32)
    if SYNTHETIC:
        u = tl.load(uniform_ptr + start + p, mask=live, other=0.0)
        kept = u < tl.load(cond_rates_ptr + p, mask=live, other=0.0)
    else:
        kept = draft == target
    first_rejected = tl.min(tl.where(live & (kept == 0), p, n), axis=0)
    rejected = first_rejected < n
    ids = tl.where(p < first_rejected, draft, tl.where(p == first_rejected, target, -1))
    tl.store(out_ptr + b * (num_spec_steps + 1) + p, ids, mask=live)
    bonus_row = tl.load(bonus_rows_ptr + b)
    bonus = unpack_id(tl.load(picks_ptr + bonus_row))
    tl.store(picks_ptr + rows, tl.full([SP], EMPTY_K, tl.int64), mask=live)
    tl.store(picks_ptr + bonus_row, tl.full((), EMPTY_K, tl.int64))
    last = tl.max(tl.where(p == first_rejected, target, -1), axis=0)
    tl.store(next_ptr + b, tl.where(rejected, last, bonus))
    # `_finish_request` loads the bonus from memory: put it where it belongs first
    row = out_ptr + b * (num_spec_steps + 1)
    tl.store(row + n, bonus)
    _finish_request(
        out_ptr,
        outcome_ptr,
        row + n - b,
        bonus_rows_ptr,
        b,
        n,
        tl.where(rejected, first_rejected, n - 1),
        rejected,
        num_spec_steps,
    )


class Picks:
    """The words of up to ``max_rows`` rows, `EMPTY` between steps."""

    def __init__(self, max_rows: int, device):
        self.words = torch.full((max_rows,), EMPTY, dtype=torch.int64, device=device)

    def serves(self, metadata, logits: torch.Tensor) -> bool:
        rows = metadata.target_logits_indices.shape[0]
        rows += metadata.bonus_logits_indices.shape[0]
        return (
            logits.dim() == 2
            and logits.shape[1] > 1  # not the ids of an argmax-mode LM head
            and logits.is_cuda
            and logits.stride(1) == 1
            and rows <= min(logits.shape[0], self.words.shape[0])
            and metadata.target_logits_indices.is_contiguous()
            and metadata.bonus_logits_indices.is_contiguous()
            and metadata.input_ids.is_contiguous()
        )

    def verify(
        self,
        metadata,
        logits: torch.Tensor,
        uniform: torch.Tensor | None,  # [drafts], with cond_rates: forced acceptance
        cond_rates: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(output_token_ids, verify_outcome)`` as `rejection_sample` lays them out,
        and each request's last emitted id ``[batch_size]``."""
        batch_size = metadata.cu_num_draft_tokens.shape[0]
        steps = metadata.num_spec_steps
        # A step's rows are its requests' drafts and bonuses, from row 0 on; rows past
        # them pad the batch, and nobody would empty their words.
        rows = metadata.target_logits_indices.shape[0] + batch_size
        i32 = {"dtype": torch.int32, "device": logits.device}
        out = torch.empty((batch_size, steps + 1), **i32)
        outcome = torch.empty((3, batch_size), **i32)
        next_ids = torch.empty(batch_size, **i32)
        vocab_size = logits.shape[1]
        _row_picks_kernel[(rows, triton.cdiv(vocab_size, TILE))](
            logits, self.words, logits.stride(0), vocab_size, TILE=TILE, num_warps=4
        )
        synthetic = uniform is not None
        _verify_picks_kernel[(batch_size,)](
            out,
            outcome,
            next_ids,
            metadata.cu_num_draft_tokens,
            metadata.input_ids,
            metadata.target_logits_indices,
            metadata.bonus_logits_indices,
            self.words,
            uniform if synthetic else self.words,
            cond_rates if synthetic else self.words,
            steps,
            SP=triton.next_power_of_2(steps + 1),
            SYNTHETIC=synthetic,
            num_warps=1,
        )
        return out, outcome, next_ids
