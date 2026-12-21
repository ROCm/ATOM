# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The probability-ratio verify: lossless acceptance of sampled drafts.

Accept draft x iff ``u * q(x) < p_f(x)``; on the first rejection sample from
``relu(p_f - q)``; with every draft accepted, sample the bonus from p_f. p_f is
the target's ``softmax(logits / T)`` cut to `Sampler`'s top-k / top-p floor
(`sampling_filter`); q is the distribution the draft sampled x from, sparse
(`SparseQStore`) and 0 off its set. Greedy requests take exact match against
the lowest-id argmax.

Three launches, the draft tokens and the bonus token of every request
together, read straight from the step's logits at the tokens the drafter
lays a verify's out at (`logits.verify_token_index`):

- `softmax_tile_stats_from_logits`, one CTA a (token, tiles): the logits
  read once, into each tile's max, its id, its ``sum exp`` and, where the
  request filters, the counts of the logits' keys just below its max.
- `top_k_top_p_renorm_from_tile_stats`, one CTA a token: its p_f from its
  tiles' (max, argmax, the top-k / top-p floor, 1 / Z_f, each tile's
  survivors' mass), p_f and q at its draft, and p_f at its stored q ids.
  With a filter, a token whose floor lies below the keys the statistics
  counted is pending: it is handed on to the chain launch.
- `chain_speculative_sampling_from_renorm`, one CTA a request: the
  verdict, and the request's one sample, by inverse CDF, at the token it
  stops at; only that token's chosen tile is read again. Filtered, its
  CTAs -- the helper CTAs past the requests', and the request CTAs past
  their requests -- count all the keys of the pending tokens
  (`renorm.pending_floor_helper_ctas`) and finish them from those counts; a
  request with a pending token is verified by whichever CTA closes its
  last, its own or the finisher's, none waiting (`pending_floor_queue`).

All of them, the chain too, run from a `VerifyPlan` (`launch_replay`):
recorded on a form's first step, checked on its second, then fired with
each step's own values (`_step_arg_values`, by `launch_keys.VerifyArg`),
keyed by all else they read (`_launch_plan_key`). Of the key, only the
batch's request count, its filters' variant, how many of them bound, the
logits' type (a peer buffer's or a tensor, `peer_logits`) and a push's half
change from step to step (with the sync set, two a key): the request count
sizes the grids and the helpers, and with the bound count picks the
statistics' share (`slices_per_tile`), so both stay in the key, and a
scratch's plans (`VerifyScratch.plans`, the verifier's, kept as long as it
is) are as many as the (request count, filter variant, bound count, logits
type, push half) forms its steps bring. Each form costs its two recordings and two checks once;
every later step of it is a fire. The inputs' layout (contiguity, dtypes)
is checked where a step records, not on a fire: a fire's key holds the
dtypes and strides it was recorded with.

Over the TP ranks' peer buffers with a statistics push (`logits.StatsPush`,
`peer_logits`), each rank's statistics launch takes its own shard's tiles
and stores them into every rank's push regions, and the ranks' flag wait
runs between it and the renorm (a plan of two parts, `VerifyPlan.between`);
the renorm and the chain then read the push's regions. Each parity's
regions are their own plans (`_launch_plan_key`).

p is never materialized, and the kernels' work lies in the scratch, carved
once; the caller hands the outputs. Logits are bf16, fp16 or fp32
(`layout.logit_format`), each read in its own build: a key a logit value,
so equal keys are equal p and a token's p_f is its key counts and its floor.
A drafter takes bf16 logits alone (`supports_logits_dtype`): a tile's window
(`layout.WINDOW`) counts keys, which span four of bf16's binades
but half of fp16's, so nearly every filtered fp16 token's floor falls past
it and the token goes pending; and the floor counts resolve 16-bit keys
(`floor_bin_counts.COUNTED_KEY_BITS`), so a filtered verify of
fp32 logits has no build. Both wait on keys counted at a format's coarse
width and a floor resolved digit by digit. Every
kernel divides a request's temperature into its exp2 scale
itself (`sampling_request.exp2_scale`).

With ``RatioVerifyInputs.block`` a sampled request with q is verified as one
block instead (Sun et al. 2024): the first ``tau`` drafts are kept by the
block rule, and position ``tau`` is resampled from ``relu(w_tau p_f - q)``.

Under forced acceptance (``RatioVerifyInputs.synthetic_rates``) the same
verify runs and only its decision changes: every request, greedy or sampled,
with q or without, by the token or the block rule, keeps its drafts while its
accept uniform at each position is below that position's conditional rate,
and the first one it does not keep is corrected (greedy: the argmax) or
resampled (``relu(w p_f - q)``, w the block rule's weight there, else 1) as
above.

Compiling every build serving can launch, before it does
(`warmup_ratio_verify`, the statistics at every share): the verify runs
eagerly and only on a step that scores drafts, which no warmup or capture
forward is.
"""

from typing import NamedTuple

import torch

from atom.model_ops.spec_sampling.sampling_filter import (
    RequestFilters,
    request_filters,
)
from atom.model_ops.spec_sampling.sparse_q_store import (
    SparseQStore,
    num_q_candidates_for,
)
from atom.model_ops.spec_sampling.verify.chain_speculative_sampling_from_renorm import (
    chain_speculative_sampling_from_renorm,
    step_as_int32,
)
from atom.model_ops.spec_sampling.verify.floor_bin_counts import (
    FloorWork,
    floor_work,
)
from atom.model_ops.spec_sampling.verify.launch_keys import (
    StepValues,
    VerifyArg,
    index_entry_words,
)
from atom.model_ops.spec_sampling.verify.layout import (
    TILE,
    carve_scratch_regions,
    scratch_buffer,
)
from atom.model_ops.spec_sampling.verify.logits import (
    LogitLayout,
    LogitShards,
    logit_layout,
    logit_shards,
    vocab_shard_stride,
)
from atom.model_ops.spec_sampling.verify.pending_floor_queue import (
    UNFILTERED_LAUNCH,
    FilteredLaunchCount,
    FloorSync,
    floor_sync,
    zero_floor_sync,
)
from atom.model_ops.spec_sampling.verify.renorm.top_k_top_p_renorm_from_tile_stats import (
    RenormBuild,
    RenormedProbs,
    RenormRegions,
    renormed_probs,
    top_k_top_p_renorm_from_tile_stats,
)
from atom.model_ops.spec_sampling.verify.softmax_tile_stats_from_logits import (
    TileStats,
    active_bound_count,
    softmax_tile_stats_from_logits,
    tile_stats_layout,
    warmup_every_share,
)
from atom.mono.device import target
from atom.mono.runtime import launch_replay


class VerifyWork(NamedTuple):
    """A verify's work regions: the tile statistics, the renormed
    probabilities, the pending slots' floor work and the renorm launch's
    sync words. Every per-slot region is slot-major (slot
    ``req_idx * slots_per_req + slot_in_req`` first), so a verify of fewer
    slots uses each region's leading ones."""

    stats: TileStats
    renorm: RenormedProbs
    floor: FloorWork
    sync: FloorSync


class VerifyScratch(NamedTuple):
    """A verifier's scratch: its work regions, carved once, the host's
    count of its filtered launches (each one's sync set and tag), and the
    verify plans over these regions (`VerifyPlan`, by `_launch_plan_key`)."""

    work: VerifyWork
    filtered_launches: FilteredLaunchCount
    plans: dict


class VerifyPlan(NamedTuple):
    """A verify's FlyDSL launches as recorded (`launch_replay`), and whether
    a fire of them was checked against a second recording. Where each TP
    rank's statistics are its own shard's (`logits.StatsPush`), the
    statistics' launch alone, then ``between`` (the ranks' flag wait, a
    Triton launch), then ``rest`` (the renorm and the chain)."""

    launches: launch_replay.LaunchPlan
    checked: bool
    rest: launch_replay.LaunchPlan | None = None
    between: object = None

    def fire(self, step_values) -> None:
        self.launches.fire(step_values)
        if self.rest is not None:
            self.between()
            self.rest.fire(step_values)

    def check(self, recorded: "VerifyPlan", step_values) -> None:
        """`launch_replay.LaunchPlan.check` of each part."""
        self.launches.check(recorded.launches, step_values)
        if (self.rest is None) != (recorded.rest is None):
            raise RuntimeError("ratio_verify: a plan's parts differ")
        if self.rest is not None:
            self.rest.check(recorded.rest, step_values)


class RatioVerifyInputs(NamedTuple):
    """What a drafter hands one probability-ratio verify."""

    #: The q each draft token was sampled from.
    q_store: SparseQStore
    #: (batch_size,) int32, contiguous: each request's first q row, or < 0
    #: for no live q.
    q_row_base: torch.Tensor
    #: The Philox step this forward staged, < 2**32: the same on every TP
    #: rank, it keys the accept and the sample uniforms.
    step: int
    #: (batch_size,) int64, contiguous: each request's noise stream id, the
    #: request's own id (its `Sequence.id`), unique among the live requests.
    #: All 64 bits enter its uniforms' Philox counter with the position
    #: (`chain_speculative_sampling_from_renorm.philox_uniform`), so every
    #: request of a step samples on uniforms of its own, whatever its place
    #: in the batch.
    noise_stream_ids: torch.Tensor
    #: (batch_size,) fp32, contiguous, pre-clamped: p is
    #: softmax(target_logits / T).
    temperatures: torch.Tensor
    #: `Sampler`'s filters for the batch, so the verify targets the same p_f.
    top_ks: int | torch.Tensor | None
    top_ps: float | torch.Tensor | None
    #: The work regions, allocated and carved once, and the filtered
    #: launches' count (`ratio_verify_scratch`). The verifier's, not the drafter's:
    #: `RejectionSampler` fills it in.
    scratch: VerifyScratch | None = None
    #: Verify each sampled request with q as one block (Sun et al. 2024)
    #: rather than token by token (`DSparkDraftModel.lossless_block_verify`).
    block: bool = False
    #: Forced acceptance (``--spec-decode-acceptance-length`` / ``-rate``):
    #: each draft position's conditional rate, fp32-rounded
    #: (`rejection_sampler.synthetic_cond_rates`), or None. The verify runs
    #: whole and only its accept decision follows them (module doc). The
    #: verifier's, not the drafter's: `RejectionSampler` fills it in.
    synthetic_rates: tuple[float, ...] | None = None


def num_vocab_tiles(vocab_size: int, num_vocab_shards: int) -> int:
    """Tiles a token's ``vocab_size`` logits cut, laid as
    ``num_vocab_shards`` vocab shards (`LogitShards.num_tiles`)."""
    assert vocab_size % num_vocab_shards == 0, (vocab_size, num_vocab_shards)
    return LogitShards(num_vocab_shards, vocab_size // num_vocab_shards, TILE).num_tiles


def _verify_work(
    num_slots: int, vocab_size: int, num_tiles: int, wave_size: int
) -> VerifyWork:
    """The regions of ``num_slots`` slots of ``num_tiles`` tiles a token
    over a ``vocab_size`` vocab, for kernels traced for a target of
    ``wave_size`` lanes (the floor queue's parts,
    `pending_floor_queue.queue_parts`)."""
    num_q_candidates = num_q_candidates_for(vocab_size)
    return VerifyWork(
        tile_stats_layout(num_slots * num_tiles),
        renormed_probs(num_slots, num_tiles, num_q_candidates),
        floor_work(num_slots, num_q_candidates, wave_size),
        floor_sync(wave_size, num_slots, num_tiles),
    )


def ratio_verify_scratch(
    max_bs: int,
    num_spec_steps: int,
    vocab_size: int,
    device,
    vocab_shard_counts: tuple[int, ...] = (1,),
) -> VerifyScratch:
    """The scratch of any ratio verify of up to ``max_bs`` requests of
    ``num_spec_steps`` drafts each over ``vocab_size`` ids, a token's logits
    laid as any of ``vocab_shard_counts`` vocab shards (`logits.LogitShards`):
    its work regions allocated and carved once for the most tiles a token's
    logits cut (a smaller verify uses each region's leading slots, `VerifyWork`,
    so no step carves), the sync words zeroed, and the filtered launches'
    count."""
    num_tiles = max(num_vocab_tiles(vocab_size, n) for n in vocab_shard_counts)
    num_slots = max_bs * (num_spec_steps + 1)
    spec = _verify_work(num_slots, vocab_size, num_tiles, target.wave_size())
    work = carve_scratch_regions(scratch_buffer(spec, device), spec)
    zero_floor_sync(work.sync)
    return VerifyScratch(work, FilteredLaunchCount(), {})


def supports_logits_dtype(dtype: torch.dtype) -> bool:
    """Does a drafter's verify take logits of ``dtype``? bf16 only (module
    doc)."""
    return dtype == torch.bfloat16


class _VerifyBatch(NamedTuple):
    """A verify's per-batch tensors and values, as `ratio_verify` takes
    them: its outputs, the batch's structure and the drafter's inputs."""

    output_token_ids: torch.Tensor
    verify_outcome: torch.Tensor
    cu_num_draft_tokens: torch.Tensor
    input_ids: torch.Tensor
    filters: RequestFilters
    ratio: RatioVerifyInputs


def ratio_verify(
    output_token_ids: torch.Tensor,  # (batch_size, num_spec_steps + 1) out
    verify_outcome: torch.Tensor,  # (3, batch_size) out
    cu_num_draft_tokens: torch.Tensor,  # (batch_size,)
    # the step's input ids, the verify tokens' positions: draft slot_in_req
    # of request req_idx is ``input_ids[verify_token_index(slot_in_req,
    # req_idx, ...) + 1]`` (`logits.verify_token_index`)
    input_ids: torch.Tensor,
    # ``(num_tokens, num_vocab_shards, vocab_shard_size)`` as the LM head
    # lays them (`logits.LogitShards`), the tokens as the drafter lays a
    # verify's (`drafter.verify_logits_indices`): each request's drafts, then
    # its bonus
    logits: torch.Tensor,
    ratio: RatioVerifyInputs,
    num_spec_steps: int,
) -> None:
    """Verify a batch's drafts and sample each request's next id (module doc),
    into ``output_token_ids`` (accepted drafts, the sample, a -1 tail) and
    ``verify_outcome`` (accepted drafts, rejected, anchor token), the
    rejection sampler's contract."""
    batch_size = cu_num_draft_tokens.shape[0]
    slots_per_req = num_spec_steps + 1
    filters = request_filters(ratio.top_ks, ratio.top_ps, batch_size)
    filtered_launch = (
        ratio.scratch.filtered_launches.take()
        if filters.filtered
        else UNFILTERED_LAUNCH
    )
    batch = _VerifyBatch(
        output_token_ids, verify_outcome, cu_num_draft_tokens, input_ids, filters, ratio
    )
    launch = (
        slots_per_req,
        filtered_launch.sync_set,
        ratio.block,
        ratio.synthetic_rates,
    )
    step_values = _step_arg_values(logits, batch, filtered_launch.launch_tag)
    key = _launch_plan_key(logits, batch, launch)
    plans = ratio.scratch.plans
    plan = plans.get(key)
    if plan is not None and plan.checked:
        plan.fire(step_values)
        return
    _check_inputs(logits, batch, slots_per_req)
    recorded = _record_verify(logits, batch, step_values, launch)
    if plan is None:
        plans[key] = recorded
    else:
        plan.check(recorded, step_values)
        plans[key] = plan._replace(checked=True)


def _record_verify(logits, batch: _VerifyBatch, values: StepValues, launch):
    """The verify's launches, run and recorded as a `VerifyPlan` (unchecked):
    in one part, or where each rank's statistics are its own shard's
    (`logits.StatsPush`) the statistics, the ranks' flag wait, then the
    rest, the rest reading the statistics in the push's regions."""
    work = batch.ratio.scratch.work
    layout: LogitLayout = logit_layout(logits, TILE)
    push = layout.push
    if push is None:
        with launch_replay.recording() as recorded:
            _launch_stats(layout, batch, values, launch, work)
            _launch_rest(layout, batch, values, launch, work)
        return VerifyPlan(recorded.plan(), False)
    work = work._replace(stats=push.stats)
    with launch_replay.recording() as stats_recorded:
        _launch_stats(layout, batch, values, launch, work)
    push.sync()
    with launch_replay.recording() as rest_recorded:
        _launch_rest(layout, batch, values, launch, work)
    return VerifyPlan(stats_recorded.plan(), False, rest_recorded.plan(), push.sync)


def _check_inputs(
    logits: torch.Tensor, batch: _VerifyBatch, slots_per_req: int
) -> None:
    """What the kernels read through raw pointers at unit stride, checked
    where a step records (module doc): a strided view would verify, and
    emit, other tokens' ids."""
    geometry = logit_shards(logits, TILE)
    ratio = batch.ratio
    tensors = (
        batch.cu_num_draft_tokens,
        batch.input_ids,
        ratio.q_row_base,
        ratio.temperatures,
        ratio.noise_stream_ids,
        *ratio.q_store,
    )
    assert all(tensor.is_contiguous() for tensor in tensors)
    assert ratio.temperatures.dtype == torch.float32
    assert ratio.noise_stream_ids.dtype == torch.int64
    work = ratio.scratch.work
    # A token's tiles lie densely, slot-major: the regions hold as many.
    assert work.renorm.survivor_mass.shape[1] >= geometry.num_tiles
    num_slots = batch.cu_num_draft_tokens.shape[0] * slots_per_req
    assert num_slots <= work.renorm.row_max.shape[0]
    assert ratio.q_store.ids.shape[1] <= work.renorm.p_at_q_candidates.shape[1]


def _step_arg_values(
    logits: torch.Tensor, batch: _VerifyBatch, launch_tag: int
) -> StepValues:
    """Every argument of the verify's launches its caller's step sets
    (`VerifyArg`): the tensors' addresses (0: an absent one), the logits'
    shard stride (the all2all's receive buffer's peers lie the step's padded
    tokens apart), the batch's top-k / top-p values, the Philox step and
    the launch's tag (``launch_tag``, `pending_floor_queue.FilteredLaunch`);
    what a `VerifyPlan` takes again each step, the rest of its arguments
    keyed (`_launch_plan_key`)."""
    top_k_ptr, top_k_val, top_p_ptr, top_p_val = batch.filters.kernel_args
    ratio = batch.ratio
    arg = VerifyArg
    tensors = {
        arg.OUTPUT_TOKEN_IDS: batch.output_token_ids,
        arg.VERIFY_OUTCOME: batch.verify_outcome,
        arg.LOGITS: logits,
        arg.CU_NUM_DRAFT_TOKENS: batch.cu_num_draft_tokens,
        arg.INPUT_IDS: batch.input_ids,
        arg.TEMPERATURES: ratio.temperatures,
        arg.TOP_K_PTR: top_k_ptr,
        arg.TOP_P_PTR: top_p_ptr,
        arg.Q_IDS: ratio.q_store.ids,
        arg.Q_PROBS: ratio.q_store.probs,
        arg.Q_META: ratio.q_store.meta,
        arg.Q_ROW_BASE: ratio.q_row_base,
        arg.NOISE_STREAM_IDS: ratio.noise_stream_ids,
    }
    step = {
        name: 0 if tensor is None else tensor.data_ptr()
        for name, tensor in tensors.items()
    }
    step[arg.VOCAB_SHARD_STRIDE] = vocab_shard_stride(logits)
    step[arg.TOP_K_VAL] = top_k_val
    step[arg.TOP_P_VAL] = top_p_val
    step[arg.STEP] = step_as_int32(ratio.step)
    step[arg.LAUNCH_TAG] = launch_tag
    return step


def _launch_plan_key(logits: torch.Tensor, batch: _VerifyBatch, launch):
    """All the verify's launches read but the step's arguments
    (`_step_arg_values`): the batch's structure, which filters it has and how
    many of them bound (`active_bound_count`, which with the width picks the
    statistics' share, `slices_per_tile`), ``launch`` (slots_per_req, sync
    set, block, forced acceptance's rates) and the stream. The filters' values are step arguments.
    """
    return (
        batch.cu_num_draft_tokens.shape[0],
        # a peer buffer's shards and a tensor's of one shape are other builds;
        # a push's statistics lie in its half's regions (`logits.StatsPush`)
        (logits.dtype, logits.shape[1:], logits.stride(0), type(logits)),
        _push_half(logits),
        batch.input_ids.dtype,
        filter_variant(batch.filters),
        active_bound_count(batch.filters),
        batch.ratio.q_store.ids.shape[1],
        launch,
        torch.cuda.current_stream(),
    )


def _launch_stats(
    layout: LogitLayout, batch: _VerifyBatch, values: StepValues, launch, work
):
    """The verify's first launch (module doc), the tile statistics into
    ``work.stats``; every launch reads the logits as ``layout`` says
    (`logits.logit_layout`); ``launch``: slots_per_req, sync set, block and
    forced acceptance's rates."""
    slots_per_req = launch[0]
    num_slots = batch.cu_num_draft_tokens.shape[0] * slots_per_req
    softmax_tile_stats_from_logits(
        layout, values, batch.filters, work.stats, num_slots, slots_per_req
    )


def _launch_rest(
    layout: LogitLayout, batch: _VerifyBatch, values: StepValues, launch, work
):
    """The verify's launches past the statistics (module doc): the renorm
    and the chain, over ``work`` (`_launch_stats`)."""
    slots_per_req, sync_set, block, synthetic_rates = launch
    batch_size = batch.cu_num_draft_tokens.shape[0]
    num_slots = batch_size * slots_per_req
    num_q_candidates = batch.ratio.q_store.ids.shape[1]
    build = RenormBuild(
        batch.filters,
        index_entry_words(batch.input_ids),
        num_q_candidates,
        slots_per_req,
    )
    regions = RenormRegions(work.stats, work.renorm, work.floor, work.sync, sync_set)
    top_k_top_p_renorm_from_tile_stats(layout, values, build, regions, num_slots)
    chain_speculative_sampling_from_renorm(
        layout,
        values,
        build,
        regions,
        batch_size,
        block,
        synthetic_rates=synthetic_rates,
    )


def _push_half(logits) -> int | None:
    """The verify parity whose regions a push's statistics take
    (`logits.StatsPush.half`), None without a push."""
    push = getattr(logits, "push", None)
    return None if push is None else push.half


def filter_variant(filters: RequestFilters) -> RequestFilters:
    """What the verify kernels specialize on in a batch's filters: all of
    `request_filters`' answer but the values."""
    return filters._replace(kernel_args=None)


def warmup_forms(batch_size: int, device) -> list[tuple]:
    """One ``(top_ks, top_ps)`` of ``batch_size`` requests per filter variant
    a verify can launch: every kind of top-k a caller can hand over (none;
    one for the batch; one per request) beside every kind of top-p (none;
    one for the batch; one per request), kept where `request_filters` makes
    a new variant of them."""

    def per_req(value, dtype):
        return torch.full((batch_size,), value, dtype=dtype, device=device)

    top_k_kinds = [None, 20, per_req(20, torch.int32)]
    top_p_kinds = [None, 0.9, per_req(0.9, torch.float32)]
    forms, seen = [], set()
    for top_ks in top_k_kinds:
        for top_ps in top_p_kinds:
            variant = filter_variant(request_filters(top_ks, top_ps, batch_size))
            if variant not in seen:
                seen.add(variant)
                forms.append((top_ks, top_ps))
    return forms


def warmup_ratio_verify(
    num_spec_steps: int,
    vocab_size: int,
    num_q_candidates: int,
    logits_dtype: torch.dtype,
    scratch: VerifyScratch,
    block: bool = False,
    vocab_shard_counts: tuple[int, ...] = (1,),
    synthetic_rates: tuple[float, ...] | None = None,
    peer_logits=None,
) -> None:
    """Compile every ratio verify build serving can launch, before it does.
    ``peer_logits`` (a `peer_logits.PeerVerifyLogits`): its verifies' builds
    too, over its own buffer: their statistics are pushed into every rank's
    regions and each verify waits on every rank's flags, so with it every TP
    rank runs the warmup together.

    On an empty cache each build would otherwise compile inside the first
    serving step that needs it, seconds per rank, with DP peers waiting in
    the collective. A verify's builds are keyed by its filter variant and
    its tokens' vocab shards (`logits.LogitShards`), and the statistics' by
    the share a batch's width and bounds pick (`slices_per_tile`); the
    chain's grid is a launch argument, no build. So this verifies a dummy
    batch of one request once per filter variant (`warmup_forms`) and each
    of ``vocab_shard_counts`` the LM head lays a token's logits in, its
    statistics launched at every share first (`warmup_every_share`). The
    chain is built with ``synthetic_rates``, the forced acceptance the
    verifies will take if any (`RatioVerifyInputs.synthetic_rates`), as they
    are a build constant of it.

    It touches no state: the uniforms use step 0, the store is its own and
    never read (the q row base is -1), and ``scratch`` holds nothing across a
    verify. Without a peer buffer it has no collective; it takes no input
    from the device, so every rank runs it alike.
    """
    device = scratch.work.renorm.row_max.device
    for num_vocab_shards in vocab_shard_counts:
        for form in warmup_forms(1, device):
            _warmup_batch(
                1,
                num_spec_steps,
                vocab_size,
                num_vocab_shards,
                num_q_candidates,
                logits_dtype,
                scratch,
                block,
                form,
                synthetic_rates,
            )
    if peer_logits is not None:
        for form in warmup_forms(1, device):
            _warmup_batch(
                1,
                num_spec_steps,
                vocab_size,
                peer_logits.tp_size,
                num_q_candidates,
                logits_dtype,
                scratch,
                block,
                form,
                synthetic_rates,
                peer_logits.warmup_logits(num_spec_steps + 1),
            )


def _warmup_batch(
    batch_size: int,
    num_spec_steps: int,
    vocab_size: int,
    num_vocab_shards: int,
    num_q_candidates: int,
    logits_dtype: torch.dtype,
    scratch: VerifyScratch,
    block: bool,
    form: tuple,
    synthetic_rates: tuple[float, ...] | None = None,
    logits=None,
) -> None:
    """`warmup_ratio_verify`'s verify of ``batch_size`` requests in one
    filter ``form`` (`warmup_forms`), its statistics launched at every share
    first (`warmup_every_share`), each token's logits ``num_vocab_shards``
    vocab shards laid as the DP-sharded head's all2all lays them
    (`ParallelLMHead._dp_sharded_logits`), or ``logits`` where given."""
    device = scratch.work.renorm.row_max.device
    num_tokens = batch_size * num_spec_steps
    store = SparseQStore.allocate(num_tokens, num_q_candidates, device)
    if logits is None:
        logits = torch.zeros(
            (
                num_vocab_shards,
                num_tokens + batch_size,
                vocab_size // num_vocab_shards,
            ),
            dtype=logits_dtype,
            device=device,
        ).permute(1, 0, 2)
    req_ordinals = torch.arange(1, batch_size + 1, dtype=torch.int32, device=device)
    top_ks, top_ps = form
    inputs = RatioVerifyInputs(
        q_store=store,
        q_row_base=torch.full((batch_size,), -1, dtype=torch.int32, device=device),
        step=0,
        noise_stream_ids=torch.zeros(batch_size, dtype=torch.int64, device=device),
        temperatures=torch.ones(batch_size, dtype=torch.float32, device=device),
        top_ks=top_ks,
        top_ps=top_ps,
        scratch=scratch,
        block=block,
        synthetic_rates=synthetic_rates,
    )
    batch = _VerifyBatch(
        torch.empty((batch_size, num_spec_steps + 1), dtype=torch.int32, device=device),
        torch.empty((3, batch_size), dtype=torch.int32, device=device),
        req_ordinals * num_spec_steps,
        torch.zeros(num_tokens + batch_size, dtype=torch.int32, device=device),
        request_filters(top_ks, top_ps, batch_size),
        inputs,
    )
    slots_per_req = num_spec_steps + 1
    layout = logit_layout(logits, TILE)
    warmup_every_share(
        layout,
        _step_arg_values(logits, batch, UNFILTERED_LAUNCH.launch_tag),
        batch.filters,
        # a push stores into its regions in every rank's buffer, never the
        # scratch's (`_record_verify`)
        scratch.work.stats if layout.push is None else layout.push.stats,
        batch_size * slots_per_req,
        slots_per_req,
    )
    ratio_verify(
        batch.output_token_ids,
        batch.verify_outcome,
        batch.cu_num_draft_tokens,
        batch.input_ids,
        logits,
        inputs,
        num_spec_steps,
    )
