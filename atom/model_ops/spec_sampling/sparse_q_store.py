# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The sparse draft q a probability-ratio verify reads.

A drafter that samples its tokens keeps, for each draft token, the top of the
distribution q it sampled from, and the verify (`ratio_verify`) tests the
draft token against that q. The store (`SparseQStore`), per draft token
q_row = q_row_base[req_idx] + position:
  ids   [q_row, :n]  vocab ids, strictly ascending (so distinct: each id's q
                     and p_f counted once): the verify finds q(x) by a scan
                     for x, which no order changes, but its residual sample
                     takes the first entry past its target mass as the
                     lowest id past it (`residual_inverse_cdf_sampling`),
                     the same entry only in ascending order;
  probs [q_row, :n]  their q, >= 0 (a kept entry's weight may round to 0)
                     and summing to 1 in one fixed-order reduction;
  meta  [q_row]      (n, xslot): how many are stored, and the slot of the
                     token the draft emitted. Slots >= n are never read.
q is 0 for every id not stored. The sampled DSpark draft
(`draft.dspark_markov_sample`) writes it.

The verify kernels read a q row through `q_words` and `q_or_zero_if_invalid`;
the chain reads its sample position's q row whole (`load_q_candidate_row`), a
thread only where it holds entries of the q row (`load_q_row_words_if_owned`).
"""

from typing import NamedTuple

import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Float32, Int32, Int64, T

from atom.model_ops.spec_sampling.verify.layout import q_ragged
from atom.mono.device.ops import rsrc, traced

# How many entries of each draft token's q the store keeps. The draft samples
# from exactly the stored entries, renormalized, so any count is exact; a
# smaller one only gives up q's tail mass, i.e. some acceptance. A drafter
# clamps it to the vocab size, which stores everything samplable: the full-q
# baseline for acceptance-length studies, not for throughput, since one program
# per token normalizes and samples from the stored entries.
NUM_Q_CANDIDATES = 1024


def q_or_zero_if_invalid(prob):
    """A stored q as every verify kernel reads it (a device value with
    comparisons and ``select``): ``prob`` where it is a probability, 0 for
    anything else (NaN, negative, past 1), so the accept test and the
    residual sample see the same q."""
    return ((prob >= 0.0) & (prob <= 1.0)).select(prob, type(prob)(0.0))


def word_runs(count: int):
    """``(first, words)`` of ``count`` consecutive words moved in accesses of
    4, 2 and 1 words: a thread's share of a q row or of a pending record's
    logits, read (`q_words`) or stored (the renorm's pending queue)."""
    e = 0
    while e < count:
        words = 4 if count - e >= 4 else (2 if count - e >= 2 else 1)
        yield e, words
        e += words


def q_words(ptr, first, q_entries_per_thread: int, nbytes=None, ragged: bool = False):
    """``q_entries_per_thread`` consecutive words from word ``first``, as a
    verify kernel reads a thread's share of a q row or of a pending record's
    logits (``nbytes`` the resource's bytes, reads past it 0; None:
    unbounded), in loads of 4, 2 and 1 words (`word_runs`). ``ragged``: the
    share may run past the resource's end, so a word a load, each past it 0
    and each before it read."""
    r = rsrc(ptr, nbytes)
    if const_expr(ragged):
        return [
            Int32(bo.buffer_load(r, first + e, vec_width=1, dtype=T.i32))
            for e in range_constexpr(q_entries_per_thread)
        ]
    words = []
    for e, words_per_load in word_runs(q_entries_per_thread):
        word_offset = first if e == 0 else first + e
        v = bo.buffer_load(r, word_offset, vec_width=words_per_load, dtype=T.i32)
        if const_expr(words_per_load == 1):
            words.append(Int32(v))
        else:
            v = fx.Vector(v)
            words += [Int32(v[k]) for k in range_constexpr(words_per_load)]
    return words


def load_q_row_words_if_owned(q_row_ptr, first, thread_has_entries, q_row_geometry):
    """``q_entries_per_thread`` consecutive words of a q row of
    ``num_q_candidates`` entries from ``first`` (``q_row_geometry``:
    ``(q_entries_per_thread, num_q_candidates)``, `q_words`), read only by a
    thread ``thread_has_entries`` of it: any other thread's offset lies past
    the q row's resource, so its load returns 0 without an access, and every
    q row's loads go out together; so do a share's words past the q row's end
    (`layout.q_ragged`)."""
    q_entries_per_thread, num_q_candidates = q_row_geometry
    word_offset = thread_has_entries.select(first, Int32(num_q_candidates))
    return q_words(
        q_row_ptr,
        word_offset,
        q_entries_per_thread,
        num_q_candidates * 4,
        q_ragged(num_q_candidates),
    )


def words_as_f32(words):
    return [w.bitcast(Float32) for w in words]


@traced
def load_q_candidate_row(q_store_ptrs, q_row, slot, thread_has_entries, ctx):
    """The sample position's stored q as loaded, a thread
    ``q_entries_per_thread`` consecutive entries over the store's
    ``num_q_candidates``: ``(ids, q, p_f at the ids)``; read only by a thread
    ``thread_has_entries`` of a q row (`load_q_row_words_if_owned`; past the
    count the chain's `mask_q_candidates_past_count` masks them)."""
    q_ids, q_probs, p_at_ptr = q_store_ptrs
    tid, q_entries_per_thread, num_q_candidates = ctx
    first = tid * q_entries_per_thread
    q_row_geometry = (q_entries_per_thread, num_q_candidates)
    q_row_byte_offset = Int64(q_row) * (num_q_candidates * 4)
    ids = load_q_row_words_if_owned(
        q_ids + q_row_byte_offset, first, thread_has_entries, q_row_geometry
    )
    q = words_as_f32(
        load_q_row_words_if_owned(
            q_probs + q_row_byte_offset, first, thread_has_entries, q_row_geometry
        )
    )
    p_at = words_as_f32(
        load_q_row_words_if_owned(
            p_at_ptr + Int64(slot) * (num_q_candidates * 4),
            first,
            thread_has_entries,
            q_row_geometry,
        )
    )
    return ids, q, p_at


def num_q_candidates_for(vocab_size: int) -> int:
    """Entries per stored q row for a draft over ``vocab_size`` ids:
    `NUM_Q_CANDIDATES`, never more than the vocab. The store and the verify's
    warmup both size by it."""
    return min(NUM_Q_CANDIDATES, vocab_size)


class SparseQStore(NamedTuple):
    """The persistent draft q, ``num_draft_tokens`` q rows of up to
    ``num_q_candidates`` entries; see the module notes for the contract."""

    ids: torch.Tensor  # [num_draft_tokens, num_q_candidates] int32
    probs: torch.Tensor  # [num_draft_tokens, num_q_candidates] fp32
    meta: torch.Tensor  # [num_draft_tokens, 2] int32: (n, xslot)

    @classmethod
    def allocate(
        cls, num_draft_tokens: int, num_q_candidates: int, device
    ) -> "SparseQStore":
        return cls(
            torch.empty(
                (num_draft_tokens, num_q_candidates), dtype=torch.int32, device=device
            ),
            torch.empty(
                (num_draft_tokens, num_q_candidates),
                dtype=torch.float32,
                device=device,
            ),
            torch.empty((num_draft_tokens, 2), dtype=torch.int32, device=device),
        )

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self)
