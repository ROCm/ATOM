# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Launch the sampled DSpark Markov step from markov_sample_plan's rules.

The work buffers (`dspark_markov_sample_work`) are allocated once, when the
draft binds (`DSparkLossless.bind_target`), for the max batch and for the one
op the draft calls, max_num_tokens outer: a call of num_tokens tokens uses the
leading rows of each, so no call carves or allocates.
"""

import logging
from typing import NamedTuple

import torch
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from atom.model_ops.spec_sampling.draft import markov_logits_and_tile_stats as planes
from atom.model_ops.spec_sampling.draft import markov_sample_plan as plan
from atom.model_ops.spec_sampling.draft.markov_candidate_tiles import (
    HEAD_AND_FLOOR_WORDS,
    candidate_tiles_launcher,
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
from atom.model_ops.spec_sampling.draft.markov_sample_plan import QSampleInputs
from atom.model_ops.spec_sampling.draft.markov_survivors import (
    SURVIVOR_RECORD_WORDS,
    survivor_buffers_unsupported,
    survivors_launcher,
)
from atom.model_ops.spec_sampling.draft.markov_survivors import (
    launch_args as survivors_launch_args,
)
from atom.model_ops.spec_sampling.draft.q_sample_device import (
    stats_tail_words,
)
from atom.model_ops.spec_sampling.draft.q_select_and_sample import (
    ARRIVAL_TOKEN_WORDS,
    PAIRS_PER_STAGED_ENTRY,
    build_stage,
)
from atom.model_ops.spec_sampling.draft.sample_peer_buffer import (
    replicated_launch_cap,
)
from atom.model_ops.spec_sampling.draft.survivor_select_and_sample import (
    launch_args as survivor_sample_launch_args,
)
from atom.model_ops.spec_sampling.draft.survivor_select_and_sample import (
    survivor_sample_launcher,
)
from atom.model_ops.spec_sampling.draft.unit_plan import (
    least_shard_bits,
    shard_bits,
)
from atom.model_ops.spec_sampling.peer_buffer import open_sample_peers
from atom.model_ops.spec_sampling.sparse_q_store import num_q_candidates_for
from atom.model_ops.spec_sampling.verify.layout import logit_format
from atom.mono.runtime.abi import KernelAbi
from atom.mono.runtime.code_objects import (
    compile_gated,
    compiled_ctas_per_cu,
    compute_units,
    launcher_ctas_per_cu,
)
from atom.mono.runtime.consensus import MonoUnsupported

#: The most token units (tokens x shards) of a ``split`` launch: its tokens'
#: arrival counters (`QSampleWork.counts`) hold half as many tokens, two
#: units a token at least.
MAX_SPLIT_UNITS = 1024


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


def stage_args(stage, inputs: QSampleInputs, plane_shard_bits=0, buffers=(0,) * 3):
    """``stage``'s (`kernel_symbols.STAGES`) launcher and its arguments but
    the stream, on one GPU: the host side alone. ``plane_shard_bits``
    `unit_plan.shard_bits` (a ``fused`` launch's 0); ``buffers`` a ``split``
    launch's staging rows and arrival-count words (`QSampleWork`). Return
    None if the split would exceed a token's LDS capacity."""
    assert (stage == "split") == (plane_shard_bits > 0), (stage, plane_shard_bits)
    build = plan.stage_build(inputs, plane_shard_bits)
    if build is None:
        return None
    keys, max_head_blocks = build
    run_max_keys = 0 if plane_shard_bits else inputs.run_max_keys.data_ptr()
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
    plan.check_inputs(inputs)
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
        inputs.out.dtype,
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
    `markov_sample_across_ranks` (`peer_buffer.SamplePeers`: this
    rank's bytes, every rank's base, the launch count), its layout
    `sample_layout`'s; on one rank no sampling bytes."""

    staging: torch.Tensor
    counts: torch.Tensor
    sample_bytes: torch.Tensor
    sample_peer_bases: torch.Tensor
    sample_launch_counts: torch.Tensor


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
    peer buffer ``owner``'s (`peer_buffer.open_sample_peers`,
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
    layout = plan.sample_layout(max_num_tokens, plane_ids, tp_size)
    peers = open_sample_peers(owner, layout.nbytes, group, tp_rank, tp_size, device)
    return QSampleWork(staging, counts, *peers)


def _split_args(inputs, work, plane_shard_bits):
    """The ``split`` launch's `stage_args` -- its staging and arrival-count
    words ``work``'s -- where its tokens fit one launch: each token's
    (`fits_one_launch`) and every unit resident (`resident_ctas`, for
    speed: past it the units claim each other's work); else None."""
    num_tokens = inputs.out.shape[0]
    num_units = num_tokens << plane_shard_bits
    buffers = (work.staging.data_ptr(), work.staging.shape[1], work.counts.data_ptr())
    args = stage_args("split", inputs, plane_shard_bits, buffers)
    if args is None or num_units > resident_ctas(args, inputs.keys.device.index):
        return None
    # Tags persist per token. Changing the store K must not move staging rows.
    assert work.staging.dtype == work.counts.dtype == torch.int32
    assert work.staging.is_contiguous() and work.staging.shape[0] >= num_tokens
    assert work.staging.shape[1] >= inputs.store[0].shape[1]
    assert work.staging.shape[2:] == (2 * PAIRS_PER_STAGED_ENTRY,)
    assert (
        work.counts.is_contiguous()
        and work.counts.numel() >= num_tokens * ARRIVAL_TOKEN_WORDS
    )
    return args


def _takes_survivors(markov_inputs: tuple, inputs: QSampleInputs) -> bool:
    """Check the measured batch range and the actual input and work layouts."""
    base_logits, _, markov_w1, markov_w2 = markov_inputs
    if not inputs.heads_and_floors.shape[0]:
        return False
    return (
        plan.batch_takes_survivors(
            *base_logits.shape,
            markov_w1,
            markov_w2,
            base_logits.dtype,
            compute_units(base_logits.device.index),
        )
        and survivor_buffers_unsupported(
            base_logits,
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
    keys = plan.unit_keys(inputs, 0)
    num_tokens = inputs.out.shape[0]
    max_num_tokens = work.staging.shape[0]
    assert num_tokens <= max_num_tokens, num_tokens
    layout = plan.sample_layout(max_num_tokens, num_plane_ids, tp_size)
    replicated, flags_offset, rows_offset = plan.candidate_regions(
        layout, num_tokens, replicated_launch_cap()
    )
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
    ranks one ``across_ranks`` launch (`across_ranks_args`), replicated
    for small batches or partitioned by token owner."""
    if work.sample_peer_bases.numel() == 1:
        return one_gpu_sample_args(markov_inputs, inputs, work)
    return "across_ranks", (across_ranks_args(inputs, work, tp_rank),)


def logits_and_sample(markov_inputs: tuple, inputs: QSampleInputs, work, tp_rank):
    """The op's launches: `markov_logits_and_tile_stats` over
    ``markov_inputs`` (base logits, previous ids, W1, W2) into ``inputs``'
    statistics -- its planes unless the sampling's form (`sample_args`,
    taken first) is ``survivors``, its run maxima where it is ``fused`` --
    then the sampling's."""
    # Statistics and survivor recomputation must bind the same previous-ID view.
    base, prev_ids, markov_w1, markov_w2 = markov_inputs
    live_id_bytes = (
        (base.shape[0] - 1) * prev_ids.stride(0) + 1
    ) * prev_ids.element_size()
    if live_id_bytes >= planes.PREVIOUS_ID_BUFFER_BYTES:
        markov_inputs = (base, prev_ids.contiguous(), markov_w1, markov_w2)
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
    ``candidate_tiles`` and ``survivor_records``; `device_survivors_max_num_tokens`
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


def device_survivors_max_num_tokens(
    max_num_tokens: int,
    vocab_size: int,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    logits_dtype: torch.dtype,
    tp_size: int,
    device_index: int | None,
) -> int:
    """Return max_num_tokens if any width can use survivors, otherwise zero.

    Query the CU count only for a potentially eligible one-GPU allocation.
    """
    if tp_size != 1 or not plan.is_survivors_batch(max_num_tokens, markov_w2.shape[1]):
        return 0
    return plan.survivors_max_num_tokens(
        max_num_tokens,
        vocab_size,
        markov_w1,
        markov_w2,
        logits_dtype,
        compute_units(device_index),
    )


def warmup_survivors(
    max_num_tokens, vocab_size, markov_w1, markov_w2, logits_dtype, num_compute_units
):
    """Compile the serving block's int32-id launches before draft capture.

    A survivors batch has contiguous tables with 32-bit offsets. Statistics
    may also query a narrower CTA's occupancy. Warm those keys with the
    same grid planner that the launch uses, without issuing a device launch.
    """
    markov_rank = markov_w2.shape[1]
    num_tiles = tile_count(vocab_size)
    logits = logit_format(logits_dtype)
    layout = planes.row_layout(markov_rank, markov_w1.stride(0), markov_w2.stride(0))
    prev_id_dtype, out_dtype = torch.int32, torch.int32
    ready = set()

    def prepare(kernel):
        if kernel not in ready:
            compile_gated(kernel, KernelAbi.of_launcher(kernel))
            ready.add(kernel)
        return kernel

    def stats(num_waves):
        return prepare(
            planes.tile_stats_launcher(
                markov_w1,
                markov_w2,
                prev_id_dtype,
                logits,
                num_waves,
                has_run_maxima=False,
                has_planes=False,
            )
        )

    occupancy = {}

    def resident(num_waves):
        if num_waves not in occupancy:
            occupancy[num_waves] = compiled_ctas_per_cu(stats(num_waves))
        return occupancy[num_waves]

    for num_tokens in plan.survivors_widths(
        max_num_tokens,
        vocab_size,
        markov_w1,
        markov_w2,
        logits_dtype,
        num_compute_units,
    ):
        shape = (num_tokens, num_tiles, markov_rank, num_compute_units, logits, layout)
        stats(planes.balanced_cta_grid(*shape, resident)[1])
        num_waves = planes.cta_grid(*shape)[1]
        prepare(survivors_launcher(markov_w2, prev_id_dtype, logits, num_waves))
    if ready:
        prepare(candidate_tiles_launcher(num_tiles))
        prepare(survivor_sample_launcher(num_tiles, out_dtype))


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
    hand-offs hold `device_survivors_max_num_tokens` tokens' rows. Allocated once,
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
    num_survivor_tokens = device_survivors_max_num_tokens(
        max_num_tokens,
        vocab_size,
        markov_w1,
        markov_w2,
        logits_dtype,
        tp_size,
        torch.device(device).index,
    )
    if num_survivor_tokens:
        try:
            warmup_survivors(
                num_survivor_tokens,
                vocab_size,
                markov_w1,
                markov_w2,
                logits_dtype,
                compute_units(torch.device(device).index),
            )
        except MonoUnsupported as why:
            # No survivor work means every subsequent launch takes planes.
            logging.getLogger("atom").info(
                "Survivors unavailable, using planes: %s", why
            )
            num_survivor_tokens = 0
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
