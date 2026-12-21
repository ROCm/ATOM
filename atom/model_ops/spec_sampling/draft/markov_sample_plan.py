# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The sampled DSpark Markov step's plan (`dspark_markov_sample`'s host
side): which form a batch's tokens take, the buffers each form hands over,
and each form's launches and their arguments.

A token runs in one CTA (``fused``) or split over units -- C shards of its
plane row on one GPU (`shard_bits`: at least as many as hold the token's
keys, `MAX_KEYS` a thread), a CTA a unit. On one GPU a split token is one
launch of `q_select_and_sample` (``split``) where its units fit one
(`fits_one_launch`) and are all resident (`resident_ctas`, for speed alone),
its units handing each pass's histograms over as arrival-count words in the
token's own buffer (`QSampleWork.counts`); where that launch cannot hold the
tokens, or a unit would hold more than `MAX_SPLIT_KEYS` keys a thread
(`shard_bits` 0), a CTA a token (``fused``), which selects from the run maxima
`markov_logits_and_tile_stats` stores for it (`MarkovWork.run_max_keys`) and
the candidate runs' keys alone, any vocabulary: past `MAX_BLOCKS` head
blocks its heads merged and its run maxima read a segment a trip
(`_fused_build`). A one-GPU batch wide enough at its Markov rank
(``survivors``, `is_survivors_batch`), over inputs its launches take
(`markov_survivors.survivors_unsupported`), stores no planes in its first
launch: `markov_candidate_tiles` takes each token's head, floor and
candidate tiles, `markov_survivors` recomputes those tiles' logits and
records the keys at or above the floor, and `survivor_select_and_sample`
selects and samples from them (`survivors_args`): the same bits. The form
is taken before the first launch, `markov_logits_and_tile_stats`
(`sample_args`, `logits_and_sample`), which stores the run maxima for a
fused sampling alone and the planes for every form but ``survivors``. Over
TP ranks it is one launch of `markov_sample_across_ranks`
(`across_ranks_args`): every rank sends a token's owner rank its own n
largest keys and head blocks' heads, the owner selects and samples the
token once and sends every rank its q row. For a replicated batch, every
rank receives all candidates and samples every token locally. Both use
the sampling's peer buffer (`sample_peer_buffer`, `QSampleWork.sample_bytes`)
and at most as many CTAs as the GPU holds at once, each taking the tokens
a grid apart. The result
is the same bits for every C, form and TP degree whose shards start on
statistics tiles.

The work buffers (`dspark_markov_sample_work`) are allocated once, when the
draft binds (`DSparkLossless.bind_target`), for the max batch and for the one
op the draft calls, max_num_tokens outer: a call of num_tokens tokens uses the
leading rows of each, so no call carves or allocates.
"""

from typing import NamedTuple

import torch
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from atom.model_ops.spec_sampling.draft.markov_candidate_tiles import (
    HEAD_AND_FLOOR_WORDS,
    num_tile_words,
)
from atom.model_ops.spec_sampling.draft.markov_candidate_tiles import (
    launch_args as candidate_tiles_launch_args,
)
from atom.model_ops.spec_sampling.draft.markov_logits_and_tile_stats import (
    RUN_IDS,
    STAT_WORDS,
    markov_logits_and_tile_stats,
    plane_ids,
    tile_count,
)
from atom.model_ops.spec_sampling.draft.markov_sample_across_ranks import (
    build_across_ranks,
)
from atom.model_ops.spec_sampling.draft.markov_survivors import (
    SURVIVOR_RECORD_WORDS,
    survivors_batch_unsupported,
    survivors_unsupported,
)
from atom.model_ops.spec_sampling.draft.markov_survivors import (
    launch_args as survivors_launch_args,
)
from atom.model_ops.spec_sampling.draft.q_sample_device import (
    FUSED_SEGMENT_KEYS,
    MAX_BLOCKS,
    head_block_limit,
    head_block_tiles,
    stats_tail_words,
)
from atom.model_ops.spec_sampling.draft.q_select_and_sample import (
    ARRIVAL_TOKEN_WORDS,
    PAIRS_PER_STAGED_ENTRY,
    build_stage,
    fits_one_launch,
)
from atom.model_ops.spec_sampling.draft.sample_peer_buffer import (
    MAX_NUM_Q_CANDIDATES,
    SamplePeerLayout,
    open_sample_peers,
    replicated_launch_cap,
    sample_peer_layout,
)
from atom.model_ops.spec_sampling.draft.survivor_select_and_sample import (
    launch_args as survivor_sample_launch_args,
)
from atom.model_ops.spec_sampling.draft.unit_plan import (
    keys_per_thread,
    least_shard_bits,
    shard_bits,
)
from atom.model_ops.spec_sampling.sparse_q_store import num_q_candidates_for
from atom.mono.runtime.code_objects import compute_units, launcher_ctas_per_cu

#: The most token units (tokens x shards) of a ``split`` launch: its tokens'
#: arrival counters (`QSampleWork.counts`) hold half as many tokens, two
#: units a token at least.
MAX_SPLIT_UNITS = 1024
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


def _batch_takes_survivors(
    num_tokens: int,
    vocab_size: int,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    logits_dtype: torch.dtype,
    device_index: int | None,
) -> bool:
    """Whether a one-GPU batch of ``num_tokens`` tokens of ``vocab_size``
    ids over the tables ``markov_w1`` / ``markov_w2``, its base logits
    ``logits_dtype``, on GPU ``device_index``, takes the ``survivors`` form
    as far as its shape, tables and target decide: wide enough
    (`is_survivors_batch`) and a batch the form's launches take
    (`survivors_batch_unsupported`). The hand-offs' allocation's rule
    (`survivors_max_num_tokens`), the dispatch's (`_takes_survivors`) as far
    as the batch decides."""
    return (
        is_survivors_batch(num_tokens, markov_w2.shape[1])
        and survivors_batch_unsupported(
            num_tokens,
            vocab_size,
            markov_w1,
            markov_w2,
            logits_dtype,
            compute_units(device_index),
        )
        is None
    )


def survivors_max_num_tokens(
    max_num_tokens: int,
    vocab_size: int,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    logits_dtype: torch.dtype,
    tp_size: int,
    device_index: int | None,
) -> int:
    """The tokens the ``survivors`` form's hand-offs hold rows for, of a
    work of ``max_num_tokens`` tokens of ``vocab_size`` ids over the tables
    ``markov_w1`` / ``markov_w2``, base logits ``logits_dtype``, over
    ``tp_size`` ranks on GPU ``device_index``: ``max_num_tokens`` where a
    one-GPU batch of any number of tokens up to them takes the form
    (`_batch_takes_survivors`, asked at each: whether its CTAs share rows
    follows the batch's grid, `cta_grid`, not monotone in the tokens), else
    none."""
    takes_form = tp_size == 1 and any(
        _batch_takes_survivors(
            num_tokens, vocab_size, markov_w1, markov_w2, logits_dtype, device_index
        )
        for num_tokens in range(1, max_num_tokens + 1)
    )
    return max_num_tokens if takes_form else 0


def resident_ctas(args, device_index: int) -> int:
    """CTAs of the build of a launch's arguments (`stage_args`,
    `across_ranks_args`) the GPU holds at once
    (`code_objects.launcher_ctas_per_cu` on every CU). A launch's CTAs wait
    on each other only for work a running CTA holds, a waiting CTA claiming
    and running any work no CTA holds (`q_select_and_sample`,
    `markov_sample_across_ranks`): a launch past it finishes too, the late
    CTAs' work run by the waiting ones, so the forms keep within it for
    speed alone."""
    launch, *launch_args = args
    ctas_per_cu = launcher_ctas_per_cu(
        launch, (*launch_args, torch.cuda.current_stream())
    )
    return compute_units(device_index) * ctas_per_cu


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


def _check_inputs(inputs: QSampleInputs) -> None:
    assert inputs.store[0].shape[1] <= MAX_NUM_Q_CANDIDATES
    assert inputs.keys.shape == inputs.lows.shape and inputs.keys.dtype == torch.int16
    assert inputs.out.dtype in (torch.int32, torch.int64)


def _unit_keys(inputs: QSampleInputs, plane_shard_bits: int) -> int:
    """The keys a thread of a token's unit: its rank's plane row over
    2^``plane_shard_bits`` shards."""
    _check_inputs(inputs)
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
    _check_inputs(inputs)
    num_runs = inputs.keys.shape[1] // RUN_IDS
    assert inputs.run_max_keys.shape[1] == num_runs
    max_head_blocks = head_block_limit(inputs.stats.shape[-2])
    if max_head_blocks == MAX_BLOCKS:
        return keys_per_thread(num_runs), max_head_blocks
    return FUSED_SEGMENT_KEYS, max_head_blocks


def _plane_args(inputs: QSampleInputs) -> tuple:
    """A sampling launch's leading arguments: this rank's planes and
    statistics."""
    return (
        inputs.keys.data_ptr(),
        inputs.lows.data_ptr(),
        inputs.keys.shape[1],
        inputs.stats.data_ptr(),
        inputs.stats.shape[-2],
    )


def _token_args(inputs: QSampleInputs) -> tuple:
    """A sampling launch's arguments past its buffers: the filters, the ids'
    destination, the store, the position, the noise and the vocabulary."""
    temperatures, top_k, top_p, q_row_base, seed = inputs.filters
    q_ids, q_probs, q_meta = inputs.store
    return (
        temperatures.data_ptr(),
        top_k.data_ptr(),
        top_p.data_ptr(),
        q_row_base.data_ptr(),
        seed.data_ptr(),
        inputs.out.data_ptr(),
        inputs.out.stride(0),
        q_ids.data_ptr(),
        q_probs.data_ptr(),
        q_meta.data_ptr(),
        q_ids.shape[1],
        inputs.position,
        inputs.noise_offset,
        inputs.vocab_size,
        inputs.vocab_start,
    )


def stage_args(stage, inputs: QSampleInputs, plane_shard_bits=0, buffers=(0,) * 2):
    """``stage``'s (`kernel_symbols.STAGES`) launcher and its arguments but
    the stream, on one GPU: the host side alone. ``plane_shard_bits``
    `unit_plan.shard_bits` (a ``fused`` launch's 0); ``buffers`` a ``split``
    launch's staging rows and arrival-count words (`QSampleWork`)."""
    if stage == "split":
        keys = _unit_keys(inputs, plane_shard_bits)
        assert fits_one_launch(
            1 << plane_shard_bits, (keys // 8) << plane_shard_bits
        ), (keys, plane_shard_bits)
        max_head_blocks = MAX_BLOCKS
        run_max_keys = 0
    else:
        assert plane_shard_bits == 0, plane_shard_bits
        keys, max_head_blocks = _fused_build(inputs)
        run_max_keys = inputs.run_max_keys.data_ptr()
    return (
        build_stage(stage, inputs.out.dtype == torch.int64, keys, max_head_blocks),
        *_plane_args(inputs),
        run_max_keys,
        inputs.out.shape[0],
        plane_shard_bits,
        *(int(buffer) for buffer in buffers),
        *_token_args(inputs),
    )


def survivors_args(markov_inputs: tuple, inputs: QSampleInputs) -> tuple:
    """The ``survivors`` form's launches past the first (a
    `markov_logits_and_tile_stats` build storing no planes), each launcher
    and its arguments but the stream, on one GPU: `markov_candidate_tiles`
    (each token's head, floor and candidate tiles), `markov_survivors` over
    ``markov_inputs`` (base logits, previous ids, W1, W2: each candidate
    tile's survivors) and `survivor_select_and_sample`."""
    _check_inputs(inputs)
    temperatures, top_k, _, q_row_base, _ = inputs.filters
    hand_offs = (inputs.heads_and_floors, inputs.candidate_tiles)
    candidate_tiles = candidate_tiles_launch_args(
        inputs.stats,
        temperatures,
        top_k,
        q_row_base,
        inputs.store[0].shape[1],
        *hand_offs,
    )
    survivors = survivors_launch_args(
        *markov_inputs,
        *hand_offs,
        inputs.keys,
        inputs.lows,
        inputs.survivor_records,
        inputs.vocab_start,
    )
    select_and_sample = survivor_sample_launch_args(
        (inputs.keys, inputs.lows),
        *hand_offs,
        inputs.survivor_records,
        inputs.out.dtype == torch.int64,
        _token_args(inputs),
        inputs.out.shape[0],
    )
    return candidate_tiles, survivors, select_and_sample


def _run(args):
    _run_compiled(*args, torch.cuda.current_stream())


class QSampleWork(NamedTuple):
    """A sampling's own buffers, each one format and its readers': the split
    launch's staging rows (``[max_num_tokens, num_q_candidates, 2 *
    PAIRS_PER_STAGED_ENTRY]`` int32: an entry's `sync.Mailbox` pairs, zero at
    allocation, never zeroed again -- each launch's carry its own tag) and
    arrival-count words (``[min(max_num_tokens, MAX_SPLIT_UNITS // 2),
    ARRIVAL_TOKEN_WORDS]`` int32: a token's counter and staging tag, its
    units' `top_k_radix_select.hist_arrive` words, then its units' claims),
    zero between launches but the tag: zero at allocation; of a token it
    samples, the last CTA to finish zeroes the counter, the `hist_arrive`
    words and the claims and moves the tag on; of a token it does not
    sample, each CTA gives its claim back. Over TP ranks no launch reads
    either: no staging entries (``[max_num_tokens, 0, 2 *
    PAIRS_PER_STAGED_ENTRY]``,
    its rows the batch bound `across_ranks_args` lays the peer buffer out
    by) and no arrival-count words. Then the sample peer buffer of
    `markov_sample_across_ranks` (`sample_peer_buffer.SamplePeers`: this
    rank's bytes, every rank's base, the launch count), its layout
    `sample_layout`'s; on one rank no bytes."""

    staging: torch.Tensor
    counts: torch.Tensor
    sample_bytes: torch.Tensor
    sample_peer_bases: torch.Tensor
    sample_launch_counts: torch.Tensor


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


def q_sample_work(
    owner,
    max_num_tokens: int,
    num_q_candidates: int,
    plane_ids: int,
    group,
    tp_rank: int,
    tp_size: int,
    device,
) -> QSampleWork:
    """`QSampleWork` for any batch of up to ``max_num_tokens`` tokens over a
    rank's ``plane_ids``-id plane rows at ``tp_size`` ranks (this one
    ``tp_rank`` of ``group``, its CPU group; None at one rank), the sample
    peer buffer ``owner``'s (`sample_peer_buffer.open_sample_peers`,
    collective over ``group``); a split launch's tokens two units at least,
    so at most half `MAX_SPLIT_UNITS` of them. Over TP ranks neither the
    staging entries nor the arrival-count words (no split launch there)."""
    one_gpu = tp_size == 1
    staged_entries = num_q_candidates if one_gpu else 0
    counted = min(max_num_tokens, MAX_SPLIT_UNITS // 2) if one_gpu else 0
    i32 = torch.int32
    staging = torch.zeros(
        max_num_tokens,
        staged_entries,
        2 * PAIRS_PER_STAGED_ENTRY,
        dtype=i32,
        device=device,
    )
    counts = torch.zeros(counted, ARRIVAL_TOKEN_WORDS, dtype=i32, device=device)
    layout = sample_layout(max_num_tokens, plane_ids, tp_size)
    peers = open_sample_peers(owner, layout.nbytes, group, tp_rank, tp_size, device)
    return QSampleWork(staging, counts, *peers)


def _split_args(inputs, work, plane_shard_bits):
    """The ``split`` launch's `stage_args` -- its staging and arrival-count
    words ``work``'s -- where its tokens fit one launch: each token's
    (`fits_one_launch`) and every unit resident (`resident_ctas`, for
    speed: past it the units claim each other's work); else None."""
    num_tokens = inputs.out.shape[0]
    num_units = num_tokens << plane_shard_bits
    keys = _unit_keys(inputs, plane_shard_bits)
    if not fits_one_launch(1 << plane_shard_bits, (keys // 8) << plane_shard_bits):
        return None
    buffers = (work.staging.data_ptr(), work.counts.data_ptr())
    args = stage_args("split", inputs, plane_shard_bits, buffers)
    if num_units > resident_ctas(args, inputs.keys.device.index):
        return None
    assert num_tokens <= work.counts.shape[0] and num_tokens <= work.staging.shape[0], (
        num_tokens,
        plane_shard_bits,
    )
    return args


def _takes_survivors(markov_inputs: tuple, inputs: QSampleInputs) -> bool:
    """Whether a one-GPU batch takes the ``survivors`` form: wide enough
    (`is_survivors_batch`), over inputs and hand-offs the form's launches
    take (`survivors_unsupported`, which asks `survivors_batch_unsupported`
    first, as `_batch_takes_survivors` does)."""
    base_logits, _, markov_w1, markov_w2 = markov_inputs
    return (
        is_survivors_batch(base_logits.shape[0], markov_w2.shape[1])
        and survivors_unsupported(
            base_logits,
            markov_w1,
            markov_w2,
            (inputs.heads_and_floors, inputs.candidate_tiles, inputs.survivor_records),
        )
        is None
    )


def one_gpu_sample_args(markov_inputs: tuple, inputs: QSampleInputs, work: QSampleWork):
    """The batch's sampling on one GPU, (its form, its launches past the
    first, each launcher and its arguments but the stream): the
    ``survivors`` form's three where the batch takes it (`_takes_survivors`,
    `survivors_args`: the first launch stores no planes); else the tokens
    split over C shards (`shard_bits`) in one ``split`` launch where it
    holds them (`_split_args`), else a CTA a token (``fused``), which reads
    ``inputs.run_max_keys`` (`stage_args`)."""
    if _takes_survivors(markov_inputs, inputs):
        return "survivors", survivors_args(markov_inputs, inputs)
    num_tokens, num_plane_ids = inputs.out.shape[0], inputs.keys.shape[1]
    plane_shard_bits = shard_bits(
        num_tokens, num_plane_ids, compute_units(inputs.keys.device.index)
    )
    if plane_shard_bits > 0:
        args = _split_args(inputs, work, plane_shard_bits)
        if args is not None:
            return "split", (args,)
    return "fused", (stage_args("fused", inputs),)


def across_ranks_args(inputs: QSampleInputs, work: QSampleWork, tp_rank: int):
    """`markov_sample_across_ranks`' launcher and its arguments but the
    stream: the tokens on this ``tp_rank`` of the sample peer buffer's ranks
    (more than one), a rank's plane row of a token one CTA's keys, handing
    off through ``work``'s buffer; its CTAs a token each, at most what the GPU
    holds at once (`resident_ctas`, for speed alone). Up to
    `replicated_launch_cap` tokens every rank samples every token from the
    replicated regions. Larger batches use one owner per token."""
    tp_size = work.sample_peer_bases.numel()
    assert tp_size > 1, tp_size
    num_plane_ids = inputs.keys.shape[1]
    assert least_shard_bits(num_plane_ids) == 0, num_plane_ids
    keys = _unit_keys(inputs, 0)
    num_tokens = inputs.out.shape[0]
    max_num_tokens = work.staging.shape[0]
    assert num_tokens <= max_num_tokens, num_tokens
    layout = sample_layout(max_num_tokens, num_plane_ids, tp_size)
    replicated = num_tokens <= replicated_launch_cap()
    if replicated:
        flags_offset = layout.replicated_flags_offset
        rows_offset = layout.replicated_rows_offset
    else:
        flags_offset, rows_offset = layout.q_row_flags_offset, layout.q_rows_offset
    args = (
        build_across_ranks(inputs.out.dtype == torch.int64, keys, tp_size, replicated),
        *_plane_args(inputs),
        num_tokens,
        *_token_args(inputs),
        work.sample_bytes.data_ptr(),
        work.sample_peer_bases.data_ptr(),
        tp_rank,
        work.sample_launch_counts.data_ptr(),
        flags_offset,
        layout.candidates_offset,
        rows_offset,
        layout.claims_offset,
    )
    held = resident_ctas((*args, num_tokens), inputs.keys.device.index)
    return (*args, min(num_tokens, held))


def sample_args(
    markov_inputs: tuple,
    inputs: QSampleInputs,
    work: QSampleWork,
    tp_rank: int = 0,
) -> tuple[str, tuple]:
    """The batch's sampling, (its form, its launches past the first, each
    launcher and its arguments but the stream), on this ``tp_rank`` of the
    sample peer buffer's ranks (``inputs`` this rank's planes and
    statistics, ``markov_inputs`` the first launch's): the same q and
    sampled ids on every rank. On one GPU `one_gpu_sample_args`; over TP
    ranks one ``across_ranks`` launch (`across_ranks_args`), each token
    sampled on its owner rank."""
    if work.sample_peer_bases.numel() == 1:
        return one_gpu_sample_args(markov_inputs, inputs, work)
    return "across_ranks", (across_ranks_args(inputs, work, tp_rank),)


def logits_and_sample(markov_inputs: tuple, inputs: QSampleInputs, work, tp_rank):
    """The op's launches: `markov_logits_and_tile_stats` over
    ``markov_inputs`` (base logits, previous ids, W1, W2) into ``inputs``'
    statistics -- its planes unless the sampling's form (`sample_args`,
    taken first) is ``survivors``, its run maxima where it is ``fused`` --
    then the sampling's."""
    form, launches = sample_args(markov_inputs, inputs, work, tp_rank)
    has_planes = form != "survivors"
    markov_logits_and_tile_stats(
        *markov_inputs,
        inputs.filters[0],
        inputs.keys if has_planes else None,
        inputs.lows if has_planes else None,
        inputs.run_max_keys if form == "fused" else None,
        inputs.stats,
        inputs.vocab_start,
    )
    for args in launches:
        _run(args)


class MarkovWork(NamedTuple):
    """The sampled op's work buffers, max_num_tokens outer: ``planes``
    ``[2, max_num_tokens, plane_ids]`` int16 (the order keys and the low
    halves) of this rank's shard, ``run_max_keys`` ``[max_num_tokens,
    plane_ids / RUN_IDS]`` int16 (each run's largest key, a one-GPU
    ``fused`` sampling's; no tokens over TP ranks), ``stats``
    ``[max_num_tokens, num_tiles, 4]`` fp32 (a view: its allocation holds
    the `q_sample_device.stats_tail_words` words past the last token's that
    `block_stats` may read), the one-GPU ``survivors``
    form's hand-offs (`QSampleInputs`' ``heads_and_floors``,
    ``candidate_tiles`` and ``survivor_records``; `survivors_max_num_tokens`
    tokens, none over TP ranks), and the sampling's own (`QSampleWork`: the
    split launch's staging and arrival-count words, the sample peer
    buffer)."""

    planes: torch.Tensor
    run_max_keys: torch.Tensor
    stats: torch.Tensor
    heads_and_floors: torch.Tensor
    candidate_tiles: torch.Tensor
    survivor_records: torch.Tensor
    staging: torch.Tensor
    counts: torch.Tensor
    sample_bytes: torch.Tensor
    sample_peer_bases: torch.Tensor
    sample_launch_counts: torch.Tensor


def dspark_markov_sample_work(
    owner,
    max_num_tokens: int,
    vocab_size: int,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    logits_dtype: torch.dtype,
    device,
    group=None,
    tp_rank: int = 0,
    tp_size: int = 1,
) -> MarkovWork:
    """The work buffers of one op's calls of up to ``max_num_tokens`` tokens
    over the Markov tables ``markov_w1`` / ``markov_w2`` and base logits of
    ``logits_dtype`` (the op's own: the tables and the dtype its calls take):
    at ``tp_size`` 1 (no ``group``) `dspark_markov_sample`'s over the whole
    vocab; past it `dspark_markov_sample_tp`'s over ``tp_size`` shards, this
    ``tp_rank`` of ``group``, the TP CPU group, and collective over it. Each
    op refuses the other's work, so a caller allocates for the op it calls
    (`DSparkDraftModel.lossless_sample_shard`). The ``survivors`` form's
    hand-offs hold `survivors_max_num_tokens` tokens' rows. Allocated once,
    the sample peer buffer ``owner``'s. One call runs at a time, so a
    block's positions share them."""
    vocab_shard_size = -(-vocab_size // tp_size)
    planes = torch.empty(
        2,
        max_num_tokens,
        plane_ids(vocab_shard_size),
        dtype=torch.int16,
        device=device,
    )
    run_max_keys = torch.empty(
        max_num_tokens if tp_size == 1 else 0,
        planes.shape[-1] // RUN_IDS,
        dtype=torch.int16,
        device=device,
    )
    num_tiles = tile_count(vocab_shard_size)
    # the tokens' statistics, the allocation past them holding what
    # `block_stats` may read past the last token's (`stats_tail_words`)
    stats_words = max_num_tokens * num_tiles * STAT_WORDS
    stats = torch.empty(
        stats_words + stats_tail_words(), dtype=torch.float32, device=device
    )[:stats_words].view(max_num_tokens, num_tiles, STAT_WORDS)
    num_survivor_tokens = survivors_max_num_tokens(
        max_num_tokens,
        vocab_size,
        markov_w1,
        markov_w2,
        logits_dtype,
        tp_size,
        torch.device(device).index,
    )
    heads_and_floors = torch.empty(
        num_survivor_tokens, HEAD_AND_FLOOR_WORDS, dtype=torch.int32, device=device
    )
    candidate_tiles = torch.empty(
        num_tile_words(num_tiles),
        num_survivor_tokens,
        dtype=torch.int32,
        device=device,
    )
    survivor_records = torch.empty(
        num_survivor_tokens,
        num_tiles,
        SURVIVOR_RECORD_WORDS,
        dtype=torch.int32,
        device=device,
    )
    num_q_candidates = num_q_candidates_for(vocab_size)
    sample_work = q_sample_work(
        owner,
        max_num_tokens,
        num_q_candidates,
        planes.shape[-1],
        group,
        tp_rank,
        tp_size,
        device,
    )
    return MarkovWork(
        planes,
        run_max_keys,
        stats,
        heads_and_floors,
        candidate_tiles,
        survivor_records,
        *sample_work,
    )
