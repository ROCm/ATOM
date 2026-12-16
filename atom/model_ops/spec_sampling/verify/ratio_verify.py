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
  helper CTAs past the requests' count all the keys of the pending tokens
  (`renorm.pending_floor_helper_ctas`) and finish them from those counts, a
  request reading a pending token once it is finished.

All of them, the chain too, run from a `VerifyPlan` (`launch_replay`):
recorded on a form's first step, checked on its second, then fired with
each step's own values (`_step_arg_values`, by `launch_keys.VerifyArg`),
keyed by all else they read (`_launch_plan_key`). Of the key, only the
batch's request count and its filters' variant change from step to step
(with the sync set, two a key): the request count sizes the grids and the
helpers, so it stays in the key, and a scratch's plans
(`VerifyScratch.plans`, the verifier's, kept as long as it is) are as many
as the (request count, filter variant) forms its steps bring. Each form
costs its two recordings and two checks once; every later step of it is a
fire. The inputs' layout (contiguity, dtypes) is checked where a step
records, not on a fire: a fire's key holds the dtypes and strides it was
recorded with.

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

Compiling every build serving can launch, before it does
(`warmup_ratio_verify`): the verify runs eagerly and only on a step that
scores drafts, which no warmup or capture forward is.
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
    FloorSync,
    LaunchParity,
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
    softmax_tile_stats_from_logits,
    tile_stats_layout,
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
    parity of the renorm launch's sync sets, and the verify plans over
    these regions (`VerifyPlan`, by `_launch_plan_key`)."""

    work: VerifyWork
    parity: LaunchParity
    plans: dict


class VerifyPlan(NamedTuple):
    """A verify's FlyDSL launches as recorded (`launch_replay`), and whether
    a fire of them was checked against a second recording."""

    launches: launch_replay.LaunchPlan
    checked: bool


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
    #: (batch_size,) int32: each request's noise stream id
    #: (`chain_speculative_sampling_from_renorm.NOISE_STREAM_STRIDE`), its
    #: fan-out sibling index: requests on one stream share a step's
    #: uniforms, so siblings, alike in all else, sample apart only on streams
    #: apart.
    noise_stream_ids: torch.Tensor
    #: (batch_size,) fp32, contiguous, pre-clamped: p is
    #: softmax(target_logits / T).
    temperatures: torch.Tensor
    #: `Sampler`'s filters for the batch, so the verify targets the same p_f.
    top_ks: int | torch.Tensor | None
    top_ps: float | torch.Tensor | None
    #: The work regions, allocated and carved once, and the sync parity
    #: (`ratio_verify_scratch`). The verifier's, not the drafter's:
    #: `RejectionSampler` fills it in.
    scratch: VerifyScratch | None = None
    #: Verify each sampled request with q as one block (Sun et al. 2024)
    #: rather than token by token (`DSparkDraftModel.lossless_block_verify`).
    block: bool = False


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
        floor_sync(wave_size),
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
    so no step carves), the sync words zeroed, and the sync parity."""
    num_tiles = max(num_vocab_tiles(vocab_size, n) for n in vocab_shard_counts)
    num_slots = max_bs * (num_spec_steps + 1)
    spec = _verify_work(num_slots, vocab_size, num_tiles, target.wave_size())
    work = carve_scratch_regions(scratch_buffer(spec, device), spec)
    zero_floor_sync(work.sync)
    return VerifyScratch(work, LaunchParity(), {})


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
    sync_set = ratio.scratch.parity.take() if filters.filtered else 0
    batch = _VerifyBatch(
        output_token_ids, verify_outcome, cu_num_draft_tokens, input_ids, filters, ratio
    )
    launch = (slots_per_req, sync_set, ratio.block)
    step_values = _step_arg_values(logits, batch)
    key = _launch_plan_key(logits, batch, launch)
    plans = ratio.scratch.plans
    plan = plans.get(key)
    if plan is not None and plan.checked:
        plan.launches.fire(step_values)
        return
    _check_inputs(logits, batch, slots_per_req)
    with launch_replay.recording() as recorded:
        _launch_verify(logits, batch, step_values, launch)
    if plan is None:
        plans[key] = VerifyPlan(recorded.plan(), False)
    else:
        plan.launches.check(recorded.plan(), step_values)
        plans[key] = plan._replace(checked=True)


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
    assert ratio.noise_stream_ids.dtype == torch.int32
    work = ratio.scratch.work
    # A token's tiles lie densely, slot-major: the regions hold as many.
    assert work.renorm.survivor_mass.shape[1] >= geometry.num_tiles
    num_slots = batch.cu_num_draft_tokens.shape[0] * slots_per_req
    assert num_slots <= work.renorm.row_max.shape[0]
    assert ratio.q_store.ids.shape[1] <= work.renorm.p_at_q_candidates.shape[1]


def _step_arg_values(logits: torch.Tensor, batch: _VerifyBatch) -> StepValues:
    """Every argument of the verify's launches its caller's step sets
    (`VerifyArg`): the tensors' addresses (0: an absent one), the logits'
    shard stride (the all2all's receive buffer's peers lie the step's padded
    tokens apart), the batch's top-k / top-p values and the Philox step; what
    a `VerifyPlan` takes again each step, the rest of its arguments keyed
    (`_launch_plan_key`)."""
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
    return step


def _launch_plan_key(logits: torch.Tensor, batch: _VerifyBatch, launch):
    """All the verify's launches read but the step's arguments
    (`_step_arg_values`): the batch's structure, which filters it has (none
    of their values), ``launch`` (slots_per_req, sync set, block) and the
    stream."""
    return (
        batch.cu_num_draft_tokens.shape[0],
        (logits.dtype, logits.shape[1:], logits.stride(0)),
        batch.input_ids.dtype,
        filter_variant(batch.filters),
        batch.ratio.q_store.ids.shape[1],
        launch,
        torch.cuda.current_stream(),
    )


def _launch_verify(
    logits: torch.Tensor, batch: _VerifyBatch, values: StepValues, launch
):
    """The verify's FlyDSL launches (module doc), the tile statistics
    through the chain; ``launch``: slots_per_req, sync set and block."""
    slots_per_req, sync_set, block = launch
    work = batch.ratio.scratch.work
    # Every launch reads the logits as `logits.logit_shards` says.
    layout: LogitLayout = logit_layout(logits, TILE)
    batch_size = batch.cu_num_draft_tokens.shape[0]
    num_slots = batch_size * slots_per_req
    num_q_candidates = batch.ratio.q_store.ids.shape[1]
    softmax_tile_stats_from_logits(
        layout, values, batch.filters, work.stats, num_slots, slots_per_req
    )
    build = RenormBuild(
        batch.filters,
        index_entry_words(batch.input_ids),
        num_q_candidates,
        slots_per_req,
    )
    regions = RenormRegions(work.stats, work.renorm, work.floor, work.sync, sync_set)
    top_k_top_p_renorm_from_tile_stats(layout, values, build, regions, num_slots)
    chain_speculative_sampling_from_renorm(
        layout, values, build, regions, batch_size, block
    )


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
) -> None:
    """Compile every ratio verify variant serving can launch, before it does.

    On an empty cache each build would otherwise compile inside the first
    serving step that needs it, seconds per rank, with DP peers waiting in
    the collective. A verify's builds are keyed by its filter variant and
    its tokens' vocab shards (`logits.LogitShards`), not its batch, so this
    verifies a dummy batch of one request once per filter variant
    (`warmup_forms`) and each of ``vocab_shard_counts`` the LM head lays a
    token's logits in.

    It touches no state: the uniforms use step 0, the store is its own and
    never read (the q row base is -1), and ``scratch`` holds nothing across a
    verify. It has no collective and takes no input from the device, so
    every rank runs it alike.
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
) -> None:
    """`warmup_ratio_verify`'s verify of ``batch_size`` requests in one
    filter ``form`` (`warmup_forms`), each token's logits ``num_vocab_shards`` vocab shards laid
    as the
    DP-sharded head's all2all lays them
    (`ParallelLMHead._dp_sharded_logits`)."""
    device = scratch.work.renorm.row_max.device
    num_tokens = batch_size * num_spec_steps
    store = SparseQStore.allocate(num_tokens, num_q_candidates, device)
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
        noise_stream_ids=torch.zeros(batch_size, dtype=torch.int32, device=device),
        temperatures=torch.ones(batch_size, dtype=torch.float32, device=device),
        top_ks=top_ks,
        top_ps=top_ps,
        scratch=scratch,
        block=block,
    )
    ratio_verify(
        torch.empty((batch_size, num_spec_steps + 1), dtype=torch.int32, device=device),
        torch.empty((3, batch_size), dtype=torch.int32, device=device),
        req_ordinals * num_spec_steps,
        torch.zeros(num_tokens + batch_size, dtype=torch.int32, device=device),
        logits,
        inputs,
        num_spec_steps,
    )
