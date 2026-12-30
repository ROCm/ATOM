# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Host rules for the sampled DSpark Markov step. The launch module
supplies the GPU limits and owns every buffer and kernel invocation.

A one-GPU batch must meet the same width, layout and target requirements
during allocation, precompilation and dispatch. The launch additionally
checks the actual hand-off capacity and the base tensor's strides.
"""

from collections.abc import Iterator
from typing import NamedTuple

import torch

from atom.model_ops.spec_sampling.draft.markov_logits_and_tile_stats import (
    RUN_IDS,
)
from atom.model_ops.spec_sampling.draft.markov_survivors import (
    survivors_batch_unsupported,
)
from atom.model_ops.spec_sampling.draft.q_sample_device import (
    FUSED_SEGMENT_KEYS,
    MAX_BLOCKS,
    head_block_limit,
    head_block_tiles,
)
from atom.model_ops.spec_sampling.draft.q_select_and_sample import (
    fits_one_launch,
)
from atom.model_ops.spec_sampling.draft.sample_peer_buffer import (
    MAX_NUM_Q_CANDIDATES,
    SamplePeerLayout,
    sample_peer_layout,
)
from atom.model_ops.spec_sampling.draft.unit_plan import (
    keys_per_thread,
)

#: The fewest tokens of a one-GPU batch the ``survivors`` form takes, by the
#: Markov rank (`is_survivors_batch`), whatever the logits' dtype: its first
#: launch stores no planes, and a third recomputes each token's candidate
#: tiles' logits alone, a GEMV whose work grows with the rank. A rank not
#: listed never takes it.
SURVIVORS_MIN_TOKENS = {256: 2048}


def is_survivors_batch(num_tokens: int, markov_rank: int) -> bool:
    """Whether a one-GPU batch of ``num_tokens`` tokens at this Markov rank
    is wide enough for the ``survivors`` form (`SURVIVORS_MIN_TOKENS`)."""
    min_tokens = SURVIVORS_MIN_TOKENS.get(markov_rank)
    return min_tokens is not None and num_tokens >= min_tokens


def batch_takes_survivors(
    num_tokens: int,
    vocab_size: int,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    logits_dtype: torch.dtype,
    num_compute_units: int,
) -> bool:
    """Whether a one-GPU batch of ``num_tokens`` tokens of ``vocab_size``
    ids over the tables ``markov_w1`` / ``markov_w2``, its base logits
    ``logits_dtype``, on a GPU of ``num_compute_units`` CUs, takes the
    ``survivors`` form as far as its shape, tables and target decide: wide
    enough (`is_survivors_batch`) and a batch the form's launches take
    (`survivors_batch_unsupported`). Allocation, warmup and dispatch share this
    rule."""
    return (
        is_survivors_batch(num_tokens, markov_w2.shape[1])
        and survivors_batch_unsupported(
            num_tokens,
            vocab_size,
            markov_w1,
            markov_w2,
            logits_dtype,
            num_compute_units,
        )
        is None
    )


def survivors_widths(
    max_num_tokens: int,
    vocab_size: int,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    logits_dtype: torch.dtype,
    num_compute_units: int,
) -> Iterator[int]:
    """Yield eligible one-GPU batch widths up to max_num_tokens, inclusive."""
    for num_tokens in range(1, max_num_tokens + 1):
        if batch_takes_survivors(
            num_tokens,
            vocab_size,
            markov_w1,
            markov_w2,
            logits_dtype,
            num_compute_units,
        ):
            yield num_tokens


def survivors_max_num_tokens(
    max_num_tokens: int,
    vocab_size: int,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    logits_dtype: torch.dtype,
    num_compute_units: int,
) -> int:
    """The tokens the ``survivors`` form's hand-offs hold rows for, of a
    work of ``max_num_tokens`` tokens of ``vocab_size`` ids over the tables
    ``markov_w1`` / ``markov_w2``, base logits ``logits_dtype``, over
    one GPU of ``num_compute_units`` CUs: ``max_num_tokens`` where a
    one-GPU batch of any number of tokens up to them takes the form
    (`batch_takes_survivors`, asked at each: whether its CTAs share rows
    follows the batch's grid, `cta_grid`, not monotone in the tokens), else
    none."""
    takes_form = any(
        survivors_widths(
            max_num_tokens,
            vocab_size,
            markov_w1,
            markov_w2,
            logits_dtype,
            num_compute_units,
        )
    )
    return max_num_tokens if takes_form else 0


class QSampleInputs(NamedTuple):
    """What a batch's sampling reads: the planes and statistics of
    `markov_logits_and_tile_stats` (``keys`` / ``lows``
    ``[max_num_tokens, plane_ids]`` int16, ``run_max_keys`` ``[max_num_tokens,
    plane_ids / RUN_IDS]`` int16, a ``fused`` launch's alone, ``stats``
    ``[max_num_tokens, num_tiles, 4]``, this rank's, their leading
    ``num_tokens`` rows read), the ``survivors`` form's hand-offs (one GPU's,
    `survivors_max_num_tokens` rows: ``heads_and_floors`` ``[max_num_tokens,
    HEAD_AND_FLOOR_WORDS]``, ``candidate_tiles`` ``[num_tile_words,
    max_num_tokens]``, ``survivor_records`` ``[max_num_tokens, num_tiles,
    SURVIVOR_RECORD_WORDS]``, int32), the request filters (temperatures,
    top_k, top_p, q_row_base, seed), the `SparseQStore` (ids, probs, meta),
    ``out`` ``[num_tokens]`` int32 or int64 (a strided view is fine), the
    block position, the Philox counter base, the whole vocabulary and the
    planes' first id."""

    keys: torch.Tensor
    lows: torch.Tensor
    run_max_keys: torch.Tensor
    stats: torch.Tensor
    heads_and_floors: torch.Tensor
    candidate_tiles: torch.Tensor
    survivor_records: torch.Tensor
    filters: tuple
    store: tuple
    out: torch.Tensor
    position: int
    noise_offset: int
    vocab_size: int
    vocab_start: int


def check_inputs(inputs: QSampleInputs) -> None:
    assert inputs.store[0].shape[1] <= MAX_NUM_Q_CANDIDATES
    assert inputs.keys.shape == inputs.lows.shape and inputs.keys.dtype == torch.int16
    assert inputs.out.dtype in (torch.int32, torch.int64)


def unit_keys(inputs: QSampleInputs, plane_shard_bits: int) -> int:
    """The keys a thread of a token's unit: its rank's plane row over
    2^``plane_shard_bits`` shards."""
    check_inputs(inputs)
    num_tiles = inputs.stats.shape[-2]
    keys = keys_per_thread(-(-inputs.keys.shape[1] >> plane_shard_bits))
    # a lane a head block of the token (`merge_heads`), its rank's tiles all
    # in its units' blocks
    assert num_tiles <= ((keys // 8) << plane_shard_bits) * head_block_tiles()
    return keys


def _fused_build(inputs: QSampleInputs) -> tuple[int, int]:
    """A ``fused`` launch's (keys a thread, ``max_head_blocks``): its token's
    head blocks rounded up to `MAX_BLOCKS` (`head_block_limit`); within
    `MAX_BLOCKS` its run maxima held, a thread's share of them, past it read
    `FUSED_SEGMENT_KEYS` a thread a segment
    (`top_k_radix_select.PlaneSegments`)."""
    check_inputs(inputs)
    num_runs = inputs.keys.shape[1] // RUN_IDS
    assert inputs.run_max_keys.shape[1] == num_runs
    max_head_blocks = head_block_limit(inputs.stats.shape[-2])
    if max_head_blocks == MAX_BLOCKS:
        return keys_per_thread(num_runs), max_head_blocks
    return FUSED_SEGMENT_KEYS, max_head_blocks


def sample_layout(
    max_num_tokens: int, plane_ids: int, tp_size: int
) -> SamplePeerLayout:
    """The sample peer buffer's layout (`sample_peer_buffer`) for any
    sampling of up to ``max_num_tokens`` tokens over ``tp_size`` ranks' plane
    rows of ``plane_ids`` ids (a rank's plane row one unit,
    `across_ranks_args`); on one rank every region empty. The one layout its
    allocation and every launch take."""
    if tp_size == 1:
        return SamplePeerLayout(0, 0, 0, 0, 0, 0, 0)
    num_rank_blocks = keys_per_thread(plane_ids) // 8
    return sample_peer_layout(max_num_tokens, num_rank_blocks, tp_size)


def stage_build(inputs: QSampleInputs, plane_shard_bits: int) -> tuple[int, int] | None:
    """Keys per thread and head blocks for a fused or split stage.
    A split exceeding LDS has no build and returns None."""
    if not plane_shard_bits:
        return _fused_build(inputs)
    keys = unit_keys(inputs, plane_shard_bits)
    if not fits_one_launch(1 << plane_shard_bits, (keys // 8) << plane_shard_bits):
        return None
    return keys, MAX_BLOCKS


def candidate_regions(
    layout: SamplePeerLayout, num_tokens: int, replicated_cap: int
) -> tuple[bool, int, int]:
    """Replication choice and its matching flag and row offsets."""
    if num_tokens <= replicated_cap:
        return True, layout.replicated_flags_offset, layout.replicated_rows_offset
    return False, layout.q_row_flags_offset, layout.q_rows_offset
