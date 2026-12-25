# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2025-2026 ATOM Project Contributors

"""Sampled DSpark Markov step (`dspark_markov_sample`, the lossless draft).

``x_k`` sampled from the top of ``softmax(logits_k / T)``, ``logits_k = base
+ W1[x_{k-1}] @ W2^T``, and stored as q (`sparse_q_store`), by FlyDSL
launches: `markov_logits_and_tile_stats` (the GEMV, each id's bf16 order key
and the low half of its fp32 logit, each tile's max, lowest id at it and sum
of exponentials) and the sampling (the token's n largest keys within reach, cut
by top-k and top-p, q over their exact fp32 weights, the sampling; the steps of
`q_select_and_sample`). q is 0 off the stored set, so the store's width
costs acceptance, never exactness (`NUM_Q_CANDIDATES`).

The ops register and check their inputs here. `markov_sample_plan` defines
the sampling rules. `markov_sample_launch` owns the work buffers and launches
(`dspark_markov_sample_work`, `logits_and_sample`).

Integer counts and fixed-order float sums, no float atomics: TP ranks store
and sample alike. CUDA-graph safe: seed, row bases and filters are device
tensors; position and noise offset are static host ints; no data-dependent
grid. Philox key high word 0; the verify's samples use other words
(`ratio_verify`).

`dspark_markov_sample_tp` is the same op over a TP-sharded LM head: each rank
writes its shard's planes. The sampling launch sends heads and candidates
to each token's owner, which returns the q row to all ranks. For a small
batch (`replicated_launch_cap`) it sends them to all ranks instead. Each
rank then samples every token locally and stores the same q row.
A drafter runs either through `sample_position`.
"""

from typing import TYPE_CHECKING

import torch
from aiter.jit.utils.torch_guard import torch_compile_guard

from atom.model_ops.dspark_markov_argmax import (
    check_markov_inputs,
    markov_weights_unsupported,
)
from atom.model_ops.spec_sampling.draft.markov_sample_launch import (
    QSampleWork,
    logits_and_sample,
)
from atom.model_ops.spec_sampling.draft.markov_sample_plan import QSampleInputs
from atom.model_ops.spec_sampling.draft.markov_tile_gemv import LOGIT_DTYPES

if TYPE_CHECKING:
    from atom.models.dspark_draft import DraftSampling, VocabShard


def _dspark_markov_sample_fake(
    base_logits: torch.Tensor,
    prev_ids: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    out: torch.Tensor,
    q_ids: torch.Tensor,
    q_probs: torch.Tensor,
    q_meta: torch.Tensor,
    q_row_base: torch.Tensor,
    position: int,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    seed: torch.Tensor,
    noise_offset: int,
    planes: torch.Tensor,
    run_max_keys: torch.Tensor,
    stats: torch.Tensor,
    heads_and_floors: torch.Tensor,
    candidate_tiles: torch.Tensor,
    survivor_records: torch.Tensor,
    staging: torch.Tensor,
    counts: torch.Tensor,
    sample_bytes: torch.Tensor,
    sample_peer_bases: torch.Tensor,
    sample_launch_counts: torch.Tensor,
) -> None:
    return None


def sampled_weights_unsupported(
    markov_w1: torch.Tensor, markov_w2: torch.Tensor
) -> str | None:
    """Why the sampled op cannot run these Markov tables, or None: the one
    check the op and lossless sampling's arming ask."""
    return markov_weights_unsupported(markov_w1, markov_w2)


def _check_store(q_ids, q_probs, q_meta):
    store_num_tokens, num_q_candidates = q_ids.shape if q_ids.dim() == 2 else (0, 0)
    if (
        num_q_candidates < 1
        or q_ids.dtype is not torch.int32
        or q_probs.shape != q_ids.shape
        or q_probs.dtype is not torch.float32
        or q_meta.shape != (store_num_tokens, 2)
        or q_meta.dtype is not torch.int32
        or not (q_ids.is_contiguous() and q_probs.is_contiguous())
        or not q_meta.is_contiguous()
    ):
        raise ValueError(
            f"q_ids {tuple(q_ids.shape)} {q_ids.dtype}, q_probs "
            f"{tuple(q_probs.shape)} {q_probs.dtype}, q_meta "
            f"{tuple(q_meta.shape)} {q_meta.dtype} are not a contiguous "
            "[N, K] int32 / [N, K] fp32 / [N, 2] int32 SparseQStore"
        )


def _check_tokens(name, tensor, num_tokens, dtype):
    if (
        tensor.shape != (num_tokens,)
        or tensor.dtype is not dtype
        or tensor.stride(0) != 1
    ):
        raise ValueError(
            f"{name} {tuple(tensor.shape)} {tensor.dtype} is not a contiguous "
            f"[{num_tokens}] {dtype}"
        )


def _check_sampled(op, base_logits, markov_w1, markov_w2, store, filters):
    """The checks both ops share past the id columns: the store, the per-token
    filters, the logits' layout and the weights."""
    num_tokens = base_logits.shape[0]
    _check_store(*store)
    for name, tensor, dtype in zip(
        ("temperatures", "top_k", "top_p", "q_row_base"),
        filters,
        (torch.float32, torch.int32, torch.float32, torch.int32),
    ):
        _check_tokens(name, tensor, num_tokens, dtype)
    if base_logits.dtype not in LOGIT_DTYPES or base_logits.stride(1) != 1:
        raise ValueError(
            f"{op}: base_logits {base_logits.dtype} must be one of "
            f"{tuple(LOGIT_DTYPES)} and contiguous over the vocab axis"
        )
    why = sampled_weights_unsupported(markov_w1, markov_w2)
    if why is not None:
        raise ValueError(f"{op} cannot run: {why}")


def _checked_logits_and_sample(
    op, markov_inputs: tuple, inputs: QSampleInputs, work: QSampleWork, tp_rank
):
    """Both ops' tail past their id columns: `_check_sampled`, then, for a
    batch of any tokens, `markov_sample_launch.logits_and_sample`."""
    base_logits, _, markov_w1, markov_w2 = markov_inputs
    _check_sampled(
        op, base_logits, markov_w1, markov_w2, inputs.store, inputs.filters[:4]
    )
    if base_logits.shape[0] > 0:
        logits_and_sample(markov_inputs, inputs, work, tp_rank)


@torch_compile_guard(
    gen_fake=_dspark_markov_sample_fake,
    mutates_args=[
        "out",
        "q_ids",
        "q_probs",
        "q_meta",
        "planes",
        "run_max_keys",
        "stats",
        "heads_and_floors",
        "candidate_tiles",
        "survivor_records",
        "staging",
        "counts",
        "sample_bytes",
        "sample_launch_counts",
    ],
)
def dspark_markov_sample(
    base_logits: torch.Tensor,
    prev_ids: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    out: torch.Tensor,
    q_ids: torch.Tensor,
    q_probs: torch.Tensor,
    q_meta: torch.Tensor,
    q_row_base: torch.Tensor,
    position: int,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    seed: torch.Tensor,
    noise_offset: int,
    planes: torch.Tensor,
    run_max_keys: torch.Tensor,
    stats: torch.Tensor,
    heads_and_floors: torch.Tensor,
    candidate_tiles: torch.Tensor,
    survivor_records: torch.Tensor,
    staging: torch.Tensor,
    counts: torch.Tensor,
    sample_bytes: torch.Tensor,
    sample_peer_bases: torch.Tensor,
    sample_launch_counts: torch.Tensor,
) -> None:
    """Sample ``x_k`` from the top of ``softmax((base_logits + W1[prev_ids] @
    W2^T) / T)`` and publish exactly the q it was sampled from.

    Args:
        base_logits:  [num_tokens, vocab_size]
                              bf16, fp16 or fp32, this block position's base
                              logits, rows at any stride.
        prev_ids:     [num_tokens]
                              ids of the previously sampled token x_{k-1}.
        markov_w1:    [vocab_size, markov_rank]
                              bf16 or fp16, the table the bias row is
                              gathered from.
        markov_w2:    [vocab_size, markov_rank]
                              W1's dtype, the shared projection table.
        out:          [num_tokens]
                              int32/int64 destination for the ids. A strided
                              view is fine -- that is how the caller's own
                              `[num_tokens, num_draft + 1]` block becomes the
                              destination.
        q_ids, q_probs, q_meta:
                              a `SparseQStore`'s three tensors; row
                              ``q_row_base[token_idx] + position`` receives
                              token token_idx's q. Their width
                              num_q_candidates bounds how many ids a token
                              stores.
        q_row_base:   [num_tokens]
                              int32; negative writes nothing.
        position:             host int, this block position.
        temperatures: [num_tokens]
                              fp32, clamped to ``SAMPLER_EPS`` from below as
                              `ModelRunner.prepare_sample` clamps it; a token
                              at ``SAMPLER_EPS`` is greedy (`is_greedy`)
                              and drafts its argmax. The kernels take each
                              token's exp2 scale from it
                              (`sampling_request.exp2_scale`).
        top_k:        [num_tokens]
                              int32, the request's top-k; 0 or -1 is off.
        top_p:        [num_tokens]
                              fp32, the request's top-p; 1.0 is off.
        seed:         [1]     int32 device scalar. Must hold the same value on
                              every TP rank: each rank runs this op over the
                              full vocab and must sample, and store, the same
                              ids.
        noise_offset:         host int, the Philox counter base for this block
                              position. Static (position * max_num_tokens *
                              vocab_size), so it does not make the launch
                              data-dependent.
        planes, run_max_keys, stats, heads_and_floors, candidate_tiles,
        survivor_records, staging, counts, sample_bytes,
        sample_peer_bases, sample_launch_counts:
                              a ``tp_size`` 1
                              `markov_sample_launch.dspark_markov_sample_work`'s,
                              of at least num_tokens tokens: a TP group's
                              work is the sharded op's
                              (`dspark_markov_sample_tp`) and raises here.

    Raises rather than falling back: an eager fallback would sample from the
    global RNG, which TP ranks do not share, and the drafts would fork.
    """
    check_markov_inputs(
        "dspark_markov_sample", base_logits, prev_ids, markov_w1, markov_w2, out
    )
    if sample_peer_bases.numel() != 1:
        raise ValueError(
            f"dspark_markov_sample: its work is a {sample_peer_bases.numel()}-rank "
            "group's, the op's over a sharded vocab (dspark_markov_sample_tp)"
        )
    _checked_logits_and_sample(
        "dspark_markov_sample",
        (base_logits, prev_ids, markov_w1, markov_w2),
        QSampleInputs(
            *planes,
            run_max_keys,
            stats,
            heads_and_floors,
            candidate_tiles,
            survivor_records,
            (temperatures, top_k, top_p, q_row_base, seed),
            (q_ids, q_probs, q_meta),
            out,
            position,
            noise_offset,
            base_logits.shape[1],
            0,
        ),
        QSampleWork(
            staging, counts, sample_bytes, sample_peer_bases, sample_launch_counts
        ),
        0,
    )


def dspark_markov_sample_tp(
    base_logits: torch.Tensor,
    prev_ids: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    out: torch.Tensor,
    q_ids: torch.Tensor,
    q_probs: torch.Tensor,
    q_meta: torch.Tensor,
    q_row_base: torch.Tensor,
    position: int,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    seed: torch.Tensor,
    noise_offset: int,
    planes: torch.Tensor,
    run_max_keys: torch.Tensor,
    stats: torch.Tensor,
    heads_and_floors: torch.Tensor,
    candidate_tiles: torch.Tensor,
    survivor_records: torch.Tensor,
    staging: torch.Tensor,
    counts: torch.Tensor,
    sample_bytes: torch.Tensor,
    sample_peer_bases: torch.Tensor,
    sample_launch_counts: torch.Tensor,
    vocab_start: int,
    tp_rank: int,
) -> None:
    """`dspark_markov_sample` over a TP-sharded vocab, without gathering the
    logits: every rank stores and samples alike, bit for bit, and a token's
    result does not depend on the rest of the batch.

    ``base_logits`` is this ``tp_rank``'s ``[num_tokens, vocab_size /
    tp_size]`` slice of the LM head, ids ``vocab_start`` on; the Markov
    tables are whole, and so are the store and the noise counters
    (``noise_offset`` is the whole-vocab op's). The work buffers are a
    `markov_sample_launch.dspark_markov_sample_work` for this TP degree, every
    rank's sample peer buffer one group's (``sample_peer_bases`` its ranks).
    Each rank writes its slice's planes and tile statistics; its blocks'
    heads of them reach the token's owner with its candidates, so the
    token's max, Z and argmax are the whole token's, and the selection
    crosses ranks as `markov_sample_across_ranks` describes. Every column's
    logit is the same ``markov_rank``-term dot product in the same K order
    whichever rank holds it, so it is the whole-vocab op's value; so are the
    token's max, argmax and reach. Where each shard starts on a tile boundary
    (`markov_tile_gemv.tile_ids`) the tile statistics are the
    unsharded op's too, and so is everything it stores and samples. Where a
    boundary tile is split over two ranks, its two halves' statistics make Z
    round otherwise than the unsharded op's, and a token's top-p cut may keep
    or drop the one key group at its edge otherwise.
    """
    if base_logits.dim() != 2 or markov_w1.dim() != 2 or markov_w2.dim() != 2:
        raise ValueError("dspark_markov_sample_tp expects 2-D base_logits/w1/w2")
    num_tokens, vocab_shard_size = base_logits.shape
    tp_size = sample_peer_bases.numel()
    vocab_size = markov_w2.shape[0]
    if vocab_shard_size * tp_size != vocab_size or markov_w1.shape != markov_w2.shape:
        raise ValueError(
            f"base_logits holds {vocab_shard_size} of {vocab_size} ids on each of "
            f"{tp_size} ranks, or markov_w1 {tuple(markov_w1.shape)} does "
            f"not match markov_w2 {tuple(markov_w2.shape)}"
        )
    for name, ids in (("prev_ids", prev_ids), ("out", out)):
        if ids.shape != (num_tokens,) or ids.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError(
                f"{name} {tuple(ids.shape)} {ids.dtype} is not a [{num_tokens}] "
                "int32 or int64 id column"
            )
    _checked_logits_and_sample(
        "dspark_markov_sample_tp",
        (base_logits, prev_ids, markov_w1, markov_w2),
        QSampleInputs(
            *planes,
            run_max_keys,
            stats,
            heads_and_floors,
            candidate_tiles,
            survivor_records,
            (temperatures, top_k, top_p, q_row_base, seed),
            (q_ids, q_probs, q_meta),
            out,
            position,
            noise_offset,
            vocab_size,
            vocab_start,
        ),
        QSampleWork(
            staging, counts, sample_bytes, sample_peer_bases, sample_launch_counts
        ),
        tp_rank,
    )


def sample_position(
    base_logits: torch.Tensor,
    prev_ids: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    out: torch.Tensor,
    sampling: "DraftSampling",
    position: int,
    noise_offset: int,
    shard: "VocabShard | None" = None,
) -> None:
    """A drafter's block position ``position`` of its batch (``base_logits``'
    tokens, the leading rows of ``sampling``'s per-token inputs): the sampled
    op with ``sampling``'s store, filters, seed and work, over the whole
    vocab, or over ``shard``'s slice of a sharded LM head
    (`dspark_markov_sample_tp`)."""
    num_tokens = base_logits.shape[0]
    args = (
        base_logits,
        prev_ids,
        markov_w1,
        markov_w2,
        out,
        *sampling.q_store,
        sampling.q_row_base[:num_tokens],
        position,
        sampling.temperatures[:num_tokens],
        sampling.top_k[:num_tokens],
        sampling.top_p[:num_tokens],
        sampling.seed,
        noise_offset,
        *sampling.work,
    )
    if shard is None:
        dspark_markov_sample(*args)
    else:
        dspark_markov_sample_tp(*args, shard.vocab_start_idx, shard.tp_rank)
