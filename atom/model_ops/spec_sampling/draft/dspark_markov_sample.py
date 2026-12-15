# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2025-2026 ATOM Project Contributors
# Copyright (c) 2026 ATOM Project Contributors

"""Sampled DSpark Markov step (`dspark_markov_sample`, the lossless draft).

``x_k`` sampled from the top of ``softmax(logits_k / T)``, ``logits_k = base
+ W1[x_{k-1}] @ W2^T``, and stored as q (`sparse_q_store`), by FlyDSL
launches: `markov_logits_and_tile_stats` (the GEMV, each id's bf16 order key
and the low half of its fp32 logit, each tile's max, lowest id at it and sum
of exponentials) and the sampling (the token's n largest keys within reach, cut
by top-k and top-p, q over their exact fp32 weights, the sampling; the steps of
`q_select_and_sample`). q is 0 off the stored set, so the store's width
costs acceptance, never exactness (`NUM_Q_CANDIDATES`).

The sampling's host side: which form a batch's tokens take, the buffers each
form hands over, and each form's arguments. A token runs in one CTA (``fused``) or
split over units -- C shards of each TP rank's plane row (`shard_bits`: at
least as many as hold the token's keys, `MAX_KEYS` a thread), a CTA a unit.
On one GPU a split token is one launch of `q_select_and_sample` (``split``)
where its units fit one (`ONE_LAUNCH_LIMITS`) and are all resident
(`resident_ctas`), its units handing each pass's histograms over as
arrival-count words in the token's own buffer (`QSampleWork.counts`); where
that launch cannot hold the tokens, a CTA a token (``fused``), which selects
from the run maxima `markov_logits_and_tile_stats` stores for it
(`MarkovWork.run_max_keys`) and the candidate runs' keys alone, any
vocabulary: past `ONE_LAUNCH_LIMITS` its heads merged and its run maxima
read a segment a trip (`_fused_build`). The form is
taken before the planes' launch (`sample_args`, `_planes_and_sample`),
which stores the run maxima for a fused sampling alone. Over TP ranks it is
one launch of `markov_sample_across_ranks` (`across_ranks_args`): every rank sends a
token's owner rank its own n largest keys and head blocks' heads, the owner
selects and samples the token once and sends every rank its q row, through
the sampling's peer buffer (`sample_peer_buffer`,
`QSampleWork.sample_bytes`), its CTAs at most what the GPU holds at once,
each taking the tokens a grid apart. The result is the same bits for every
C, form and TP degree whose shards start on statistics tiles.

Integer counts and fixed-order float sums, no float atomics: TP ranks store
and sample alike. CUDA-graph safe: seed, row bases and filters are device
tensors; position and noise offset are static host ints; no data-dependent
grid. Philox key high word 0; the verify's samples use other words
(`ratio_verify`).

The work buffers (`dspark_markov_sample_work`) are allocated once at arm time
for the max batch, max_num_tokens outer: a call of num_tokens tokens uses the
leading rows of each, so no call carves or allocates.

`dspark_markov_sample_tp` is the same op over a TP-sharded LM head: each rank
writes its shard's planes, and its blocks' heads and candidates go to each
token's owner, the owner's q row back to every rank, inside the sampling's
launch instead of the logits.
A drafter runs either through `sample_position`.
"""

from typing import TYPE_CHECKING, NamedTuple

import torch
from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from atom.model_ops.dspark_markov_argmax import (
    check_markov_inputs,
    markov_weights_unsupported,
)
from atom.model_ops.spec_sampling.draft.markov_logits_and_tile_stats import (
    LOGIT_DTYPES,
    RUN_IDS,
    STAT_WORDS,
    markov_logits_and_tile_stats,
    plane_ids,
    tile_count,
)
from atom.model_ops.spec_sampling.draft.markov_sample_across_ranks import (
    build_across_ranks,
)
from atom.model_ops.spec_sampling.draft.q_sample_device import (
    head_block_tiles,
)
from atom.model_ops.spec_sampling.draft.q_select_and_sample import (
    ARRIVAL_TOKEN_WORDS,
    FUSED_SEGMENT_KEYS,
    ONE_LAUNCH_LIMITS,
    TokenLimits,
    build_stage,
    staging_header_entries,
    token_limits,
)
from atom.model_ops.spec_sampling.draft.sample_peer_buffer import (
    MAX_NUM_Q_CANDIDATES,
    SamplePeerLayout,
    open_sample_peers,
    sample_peer_layout,
)
from atom.model_ops.spec_sampling.draft.top_k_radix_select import (
    keys_per_thread,
)
from atom.model_ops.spec_sampling.draft.unit_plan import least_shard_bits, shard_bits
from atom.model_ops.spec_sampling.sparse_q_store import num_q_candidates_for
from atom.mono.runtime.code_objects import compute_units, launcher_ctas_per_cu

if TYPE_CHECKING:
    from atom.models.dspark_draft import DraftSampling, VocabShard

#: The most token units (tokens x shards) of a ``split`` launch, every one
#: resident (`resident_ctas`): its tokens' arrival counters
#: (`QSampleWork.counts`) hold half as many tokens, two units a token at least.
MAX_SPLIT_UNITS = 1024


def resident_ctas(args, device_index: int) -> int:
    """CTAs of the build of a launch's arguments (`stage_args`,
    `across_ranks_args`) the GPU holds at once
    (`code_objects.launcher_ctas_per_cu` on every CU). A launch's units wait
    on each other, so every CTA must be resident."""
    launch, *launch_args = args
    ctas_per_cu = launcher_ctas_per_cu(
        launch, (*launch_args, torch.cuda.current_stream())
    )
    return compute_units(device_index) * ctas_per_cu


class QSampleInputs(NamedTuple):
    """What a batch's sampling reads: the planes and statistics of
    `markov_logits_and_tile_stats` (``keys`` / ``lows``
    ``[num_tokens, plane_ids]`` int16, ``run_max_keys`` ``[num_tokens,
    plane_ids / RUN_IDS]`` int16, a ``fused`` launch's alone, ``stats``
    ``[num_tokens, num_tiles, 4]``, this rank's), the request filters (temperatures, top_k, top_p,
    q_row_base, seed), the `SparseQStore` (ids, probs, meta), ``out``
    ``[num_tokens]`` int32 or int64 (a strided view is fine), the block
    position, the Philox counter base, the whole vocabulary and the planes'
    first id."""

    keys: torch.Tensor
    lows: torch.Tensor
    run_max_keys: torch.Tensor
    stats: torch.Tensor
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


def _token_build(inputs: QSampleInputs, tp_size: int, plane_shard_bits: int):
    """(keys a thread, `TokenLimits`) of the tokens' units over ``tp_size``
    ranks' planes, 2^``plane_shard_bits`` shards each."""
    _check_inputs(inputs)
    num_plane_ids = inputs.keys.shape[1]
    num_tiles = inputs.stats.shape[-2]
    keys = keys_per_thread(-(-num_plane_ids >> plane_shard_bits))
    # a lane a head block of the token (`merge_heads`), its rank's tiles all
    # in its units' blocks
    assert num_tiles <= ((keys // 8) << plane_shard_bits) * head_block_tiles()
    num_units = tp_size << plane_shard_bits
    return keys, token_limits(tp_size, num_units, num_units * (keys // 8))


def _fused_build(inputs: QSampleInputs) -> tuple[int, TokenLimits]:
    """A ``fused`` launch's (keys a thread, `TokenLimits`): its token's head
    blocks rounded up to `MAX_BLOCKS` (`merge_heads`); within
    `ONE_LAUNCH_LIMITS` its run maxima held, a thread's share of them, past
    them read `FUSED_SEGMENT_KEYS` a thread a segment
    (`top_k_radix_select.PlaneSegments`)."""
    _check_inputs(inputs)
    num_runs = inputs.keys.shape[1] // RUN_IDS
    assert inputs.run_max_keys.shape[1] == num_runs
    limits = token_limits(1, 1, -(-inputs.stats.shape[-2] // head_block_tiles()))
    if limits == ONE_LAUNCH_LIMITS:
        return keys_per_thread(num_runs), limits
    return FUSED_SEGMENT_KEYS, limits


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


def stage_args(
    stage, inputs: QSampleInputs, plane_shard_bits=0, buffers=(0,) * 3, stamps=0
):
    """``stage``'s (`kernel_symbols.STAGES`) launcher and its arguments but
    the stream, on one GPU: the host side alone. ``plane_shard_bits``
    `unit_plan.shard_bits` (a ``fused`` launch's 0); ``buffers`` a ``split``
    launch's staging, its own staging rows and arrival-count words
    (`QSampleWork`); ``stamps``: a timeline build's ``[CTAs,
    TIMELINE_STAMPS]`` int64 record (0: none)."""
    if stage == "split":
        keys, limits = _token_build(inputs, 1, plane_shard_bits)
        assert limits == ONE_LAUNCH_LIMITS, limits
        run_max_keys = 0
    else:
        assert plane_shard_bits == 0, plane_shard_bits
        keys, limits = _fused_build(inputs)
        run_max_keys = inputs.run_max_keys.data_ptr()
    return (
        build_stage(stage, inputs.out.dtype == torch.int64, keys, stamps != 0, limits),
        *_plane_args(inputs),
        run_max_keys,
        1,
        0,
        inputs.out.shape[0],
        plane_shard_bits,
        *(int(buffer) for buffer in buffers),
        *_token_args(inputs),
        stamps,
    )


def _run(args):
    _run_compiled(*args, torch.cuda.current_stream())


class QSampleWork(NamedTuple):
    """A sampling's own buffers, each one format and its readers': the split
    launch's and the ranks' staging rows (``[max_num_tokens, staging_header_entries +
    num_q_candidates, 2]`` int32) and arrival-count words (``[min(max_num_tokens,
    MAX_SPLIT_UNITS // 2), ARRIVAL_TOKEN_WORDS]`` int32: a token's counter,
    then its units' `top_k_radix_select.hist_arrive` words), zero between
    launches: zero at allocation, and the last unit of each token it samples
    zeroes the token's own; a token it does not sample writes none of them.
    Then the sample peer buffer of `markov_sample_across_ranks`
    (`sample_peer_buffer.SamplePeers`: this rank's bytes, every rank's base,
    the launch count), its layout `sample_layout`'s; on one rank no bytes."""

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
        return SamplePeerLayout(0, 0, 0, 0)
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
    so at most half `MAX_SPLIT_UNITS` of them."""
    header = staging_header_entries(token_limits(tp_size, 1, 1).max_tp_size)
    counted = min(max_num_tokens, MAX_SPLIT_UNITS // 2)
    i32 = torch.int32
    staging = torch.empty(
        max_num_tokens, header + num_q_candidates, 2, dtype=i32, device=device
    )
    counts = torch.zeros(counted, ARRIVAL_TOKEN_WORDS, dtype=i32, device=device)
    layout = sample_layout(max_num_tokens, plane_ids, tp_size)
    peers = open_sample_peers(owner, layout.nbytes, group, tp_rank, tp_size, device)
    return QSampleWork(staging, counts, *peers)


def _split_args(inputs, work, plane_shard_bits, stamps):
    """The ``split`` launch's `stage_args` -- its staging and arrival-count
    words ``work``'s -- where its tokens fit one launch: their limits
    `ONE_LAUNCH_LIMITS` and every unit resident (`resident_ctas`); else
    None."""
    num_tokens = inputs.out.shape[0]
    num_units = num_tokens << plane_shard_bits
    keys = keys_per_thread(-(-inputs.keys.shape[1] >> plane_shard_bits))
    if (
        token_limits(1, 1 << plane_shard_bits, (keys // 8) << plane_shard_bits)
        != ONE_LAUNCH_LIMITS
    ):
        return None
    staging = work.staging.data_ptr()
    buffers = (staging, staging, work.counts.data_ptr())
    stamp_address = (stamps or {}).get("split", 0)
    args = stage_args("split", inputs, plane_shard_bits, buffers, stamp_address)
    if num_units > resident_ctas(args, inputs.keys.device.index):
        return None
    assert num_tokens <= work.counts.shape[0] and num_tokens <= work.staging.shape[0], (
        num_tokens,
        plane_shard_bits,
    )
    return args


def one_gpu_sample_args(inputs: QSampleInputs, work: QSampleWork, stamps=None):
    """The batch's sampling on one GPU, (its form, its `stage_args`): the
    tokens split over C shards (`shard_bits`) in one ``split`` launch where
    it holds them (`_split_args`), else a CTA a token (``fused``), which
    reads ``inputs.run_max_keys``. ``stamps``: a timeline build's record a
    `kernel_symbols.STAGES` form (``{stage: address}``)."""
    num_tokens, num_plane_ids = inputs.out.shape[0], inputs.keys.shape[1]
    plane_shard_bits = shard_bits(
        num_tokens, num_plane_ids, 1, compute_units(inputs.keys.device.index)
    )
    if plane_shard_bits > 0:
        args = _split_args(inputs, work, plane_shard_bits, stamps)
        if args is not None:
            return "split", args
    stamp_address = (stamps or {}).get("fused", 0)
    return "fused", stage_args("fused", inputs, stamps=stamp_address)


def across_ranks_args(inputs: QSampleInputs, work: QSampleWork, tp_rank: int):
    """`markov_sample_across_ranks`' launcher and its arguments but the
    stream: the tokens on this ``tp_rank`` of the sample peer buffer's ranks
    (more than one), a rank's plane row of a token one CTA's keys, handing
    off through ``work``'s buffer; its CTAs a token each, at most what the GPU
    holds at once (`resident_ctas`)."""
    tp_size = work.sample_peer_bases.numel()
    assert tp_size > 1, tp_size
    num_plane_ids = inputs.keys.shape[1]
    keys, _ = _token_build(inputs, tp_size, least_shard_bits(num_plane_ids))
    assert least_shard_bits(num_plane_ids) == 0, num_plane_ids
    num_tokens = inputs.out.shape[0]
    max_num_tokens = work.staging.shape[0]
    assert num_tokens <= max_num_tokens, num_tokens
    layout = sample_layout(max_num_tokens, num_plane_ids, tp_size)
    args = (
        build_across_ranks(inputs.out.dtype == torch.int64, keys, tp_size),
        *_plane_args(inputs),
        num_tokens,
        *_token_args(inputs),
        work.sample_bytes.data_ptr(),
        work.sample_peer_bases.data_ptr(),
        tp_rank,
        work.sample_launch_counts.data_ptr(),
        layout.q_row_flags_offset,
        layout.candidates_offset,
        layout.q_rows_offset,
    )
    held = resident_ctas((*args, num_tokens), inputs.keys.device.index)
    return (*args, min(num_tokens, held))


def sample_args(
    inputs: QSampleInputs,
    work: QSampleWork,
    tp_rank: int = 0,
    stamps=None,
) -> tuple[str, tuple]:
    """The batch's sampling, (its form, its launcher and arguments but the
    stream), on this ``tp_rank`` of the sample peer buffer's ranks
    (``inputs`` this rank's planes and statistics): the same q and sampled
    ids on every rank. On one GPU one `q_select_and_sample` launch
    (`one_gpu_sample_args`); over TP ranks, ``across_ranks``
    (`across_ranks_args`), each token sampled on its owner rank.
    ``stamps``: a one-GPU timeline build's record a `kernel_symbols.STAGES`
    form (``{stage: address}``)."""
    if work.sample_peer_bases.numel() == 1:
        return one_gpu_sample_args(inputs, work, stamps)
    return "across_ranks", across_ranks_args(inputs, work, tp_rank)


def _planes_and_sample(markov_inputs: tuple, inputs: QSampleInputs, work, tp_rank):
    """The op's two launches: `markov_logits_and_tile_stats` over
    ``markov_inputs`` (base logits, previous ids, W1, W2) into ``inputs``'
    planes and statistics -- and its run maxima where the sampling's form
    (`sample_args`, taken first) is ``fused`` -- then the sampling."""
    form, args = sample_args(inputs, work, tp_rank)
    markov_logits_and_tile_stats(
        *markov_inputs,
        inputs.filters[0],
        inputs.keys,
        inputs.lows,
        inputs.run_max_keys if form == "fused" else None,
        inputs.stats,
        inputs.vocab_start,
    )
    _run(args)


class MarkovWork(NamedTuple):
    """The sampled op's work buffers, max_num_tokens outer: ``planes``
    ``[2, max_num_tokens, plane_ids]`` int16 (the order keys and the low
    halves) of this rank's shard, ``run_max_keys`` ``[max_num_tokens,
    plane_ids / RUN_IDS]`` int16 (each run's largest key, a one-GPU
    ``fused`` sampling's; no tokens over TP ranks), ``stats``
    ``[max_num_tokens, num_tiles, 4]`` fp32, and the sampling's own
    (`QSampleWork`: the split launch's staging and arrival-count words, the
    sample peer buffer)."""

    planes: torch.Tensor
    run_max_keys: torch.Tensor
    stats: torch.Tensor
    staging: torch.Tensor
    counts: torch.Tensor
    sample_bytes: torch.Tensor
    sample_peer_bases: torch.Tensor
    sample_launch_counts: torch.Tensor


def dspark_markov_sample_work(
    owner,
    max_num_tokens: int,
    vocab_size: int,
    device,
    group=None,
    tp_rank: int = 0,
    tp_size: int = 1,
) -> MarkovWork:
    """The work buffers of any `dspark_markov_sample` call of up to
    ``max_num_tokens`` tokens (with ``tp_size`` > 1, any
    `dspark_markov_sample_tp` call over that many shards, this ``tp_rank`` of
    ``group``, the TP CPU group), allocated once, the sample peer buffer
    ``owner``'s; collective over ``group``. One call runs at a time, so a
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
    stats = torch.empty(
        max_num_tokens,
        tile_count(vocab_shard_size),
        STAT_WORDS,
        dtype=torch.float32,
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
    return MarkovWork(planes, run_max_keys, stats, *sample_work)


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
    why = markov_weights_unsupported(markov_w1, markov_w2)
    if why is not None:
        return why
    return None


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
        planes, run_max_keys, stats, staging, counts, sample_bytes,
        sample_peer_bases, sample_launch_counts:
                              a `dspark_markov_sample_work`'s of one rank, of
                              at least num_tokens tokens.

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
    num_tokens, vocab_size = base_logits.shape
    filters = (temperatures, top_k, top_p, q_row_base)
    store = (q_ids, q_probs, q_meta)
    _check_sampled(
        "dspark_markov_sample", base_logits, markov_w1, markov_w2, store, filters
    )
    if num_tokens == 0:
        return
    order_keys, low_halves = planes
    inputs = QSampleInputs(
        order_keys,
        low_halves,
        run_max_keys,
        stats,
        (*filters, seed),
        store,
        out,
        position,
        noise_offset,
        vocab_size,
        0,
    )
    work = QSampleWork(
        staging, counts, sample_bytes, sample_peer_bases, sample_launch_counts
    )
    _planes_and_sample((base_logits, prev_ids, markov_w1, markov_w2), inputs, work, 0)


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
    `dspark_markov_sample_work` for this TP degree, every rank's sample peer
    buffer one group's (``sample_peer_bases`` its ranks). Each rank writes
    its slice's planes and tile statistics; its blocks' heads of them reach
    the token's owner with its candidates, so the token's max, Z and argmax
    are the whole token's, and the selection crosses ranks as
    `markov_sample_across_ranks` describes. Every column's logit is the same
    ``markov_rank``-term dot product in the same K order whichever rank holds
    it, so it is the whole-vocab op's value; so are the token's max, argmax
    and reach. Where each shard starts on a tile boundary
    (`markov_logits_and_tile_stats.tile_ids`) the tile statistics are the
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
    filters = (temperatures, top_k, top_p, q_row_base)
    store = (q_ids, q_probs, q_meta)
    _check_sampled(
        "dspark_markov_sample_tp", base_logits, markov_w1, markov_w2, store, filters
    )
    if num_tokens == 0:
        return
    order_keys, low_halves = planes
    inputs = QSampleInputs(
        order_keys,
        low_halves,
        run_max_keys,
        stats[:num_tokens],
        (*filters, seed),
        store,
        out,
        position,
        noise_offset,
        vocab_size,
        vocab_start,
    )
    work = QSampleWork(
        staging, counts, sample_bytes, sample_peer_bases, sample_launch_counts
    )
    _planes_and_sample(
        (base_logits, prev_ids, markov_w1, markov_w2), inputs, work, tp_rank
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
