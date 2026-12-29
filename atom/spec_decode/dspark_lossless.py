# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Lossless speculative sampling (ATOM_SPEC_LOSSLESS_SAMPLING) for `DSparkProposer`,
and for `EagleProposer` with an MTP draft that samples (`SerialDraftLossless`).

`DSparkLossless.arm` returns None, and the greedy pair stays, unless the flag
is set, the flavor has a sampled entry point and the engine can run it
(`lossless_unsupported_reason`). Armed, it owns the draft's q store and staged
inputs and, once the runner binds the loaded draft (`bind_target`), the
sampled op's work buffers. It is the drafter's ``lossless``: the runner binds,
stages and reads it directly.
"""

import logging
from dataclasses import replace
from functools import partial

import torch
from aiter.dist.parallel_state import get_tp_group
from aiter.jit.utils.chip_info import get_gfx_runtime

from atom.distributed.pcp_utils import get_pcp_world_size
from atom.kv_transfer.disaggregation import kv_config_has_producer
from atom.model_ops.rejection_sampler import StepSampling, synthetic_cond_rates
from atom.model_ops.sampler import AITER_TOPK_TOPP_AVAILABLE
from atom.model_ops.spec_sampling.draft.dspark_markov_sample import (
    sampled_weights_unsupported,
)
from atom.model_ops.spec_sampling.draft.markov_sample_launch import (
    dspark_markov_sample_work,
)
from atom.model_ops.spec_sampling.draft.race_sample import (
    race_custom_gather,
    race_disabled_reason,
    race_max_rows,
    race_work,
)
from atom.model_ops.spec_sampling.sparse_q_store import (
    SparseQStore,
    num_q_candidates_for,
)
from atom.model_ops.spec_sampling.targets import (
    IMPLEMENTED_ARCHS,
)
from atom.model_ops.spec_sampling.verify.race_plan import race_unsupported_reason
from atom.model_ops.spec_sampling.verify.race_verify import (
    RaceVerify,
    RaceVerifyWork,
    race_verify_warmup,
)
from atom.model_ops.spec_sampling.verify.ratio_verify import (
    RatioVerifyInputs,
    RatioVerifySpec,
    supports_logits_dtype,
)
from atom.model_ops.spec_sampling.verify.verify_step import VerifyStep
from atom.models.dspark_draft import DraftSampling
from atom.models.sampled_mtp import SampledMTPDraft
from atom.mono.runtime.consensus import MonoUnsupported, bind_agreed
from atom.mono.runtime.deployment import first_refusal, resident_stream_refusals
from atom.spec_decode.draft_graph import DraftGraph
from atom.spec_decode.draft_q_slots import DraftQSlots
from atom.spec_decode.draft_q_staging import DraftQStaging
from atom.spec_decode.dspark_verify import require_ell_from_older_drafts
from atom.utils import CpuGpuBuffer, envs

logger = logging.getLogger("atom")

#: Persistent q slots, as a multiple of `max_num_seqs`; one slot holds one
#: request's block of `mtp_k` q rows. Slots are reclaimed by expiry (`DraftQSlots`), and
#: the headroom above the live set is what makes the expired entry usually a
#: finished request rather than a running one.
_Q_SLOT_OVERSUBSCRIBE = 2
#: The race draft's slots, as a multiple of the rows a block races: a slot
#: holds one raced request's dense q rows from its draft until its verify, and
#: expires as a q slot does (`DraftQSlots`), its request then verified with no
#: q (`DraftQStaging`). 9.9 MiB a rank on DeepSeek-V4.1 at TP8, the only
#: shard it arms on (`RACE_REF_SHARD`; TP4 and TP2 use the top-n draft).
_RACE_SLOT_OVERSUBSCRIBE = 2


def _draft_rows_per_seq(drafter) -> int:
    """Rows one request's q block holds: `mtp_k`, the verify's horizon."""
    return int(drafter.mtp_k)


def lossless_unsupported_reason(drafter) -> str | None:
    """Why this engine cannot arm the feature it was asked for, or None.

    The text completes "ATOM_SPEC_LOSSLESS_SAMPLING ..."; the caller warns
    with it and keeps the greedy pair.
    """
    config = drafter.config
    if drafter.draft_tokens_per_seq != drafter.mtp_k and drafter.is_block_drafter:
        # The block fills `draft_tokens_per_seq` q rows of a slot but the verify
        # walks `mtp_k`: a narrower draft would leave it rows of no draft.
        return (
            "needs the draft block to be as wide as the verify "
            f"(draft_tokens_per_seq={drafter.draft_tokens_per_seq}, "
            f"mtp_k={drafter.mtp_k}): the verify would read q rows past each "
            "request's slot."
        )
    if not AITER_TOPK_TOPP_AVAILABLE:
        # A prefill's next id is still `Sampler`'s sample: its native fallback
        # would sample it from another p_f than the verify's.
        return (
            "needs aiter's top-k/top-p sampling ops, which this build "
            "lacks: the ratio verify filters as they do, and Sampler's "
            "native fallback, which samples a prefill's next id, filters "
            "differently."
        )
    if not supports_logits_dtype(config.torch_dtype):
        return f"verifies bf16 logits only; the LM head emits {config.torch_dtype}."
    arch = get_gfx_runtime()
    if arch not in IMPLEMENTED_ARCHS:
        return (
            f"has kernels for {', '.join(IMPLEMENTED_ARCHS)} only; this GPU is "
            f"{arch}."
        )
    head = drafter.model.markov_head
    weights = [head.markov_w1.weight, head.markov_w2.weight]
    if weights[0].is_meta:
        # Built ahead of its weights, which then land on the drafter's device:
        # ask about weights like them there.
        weights = [
            torch.empty(0, *w.shape[1:], dtype=w.dtype, device=drafter.device)
            for w in weights
        ]
    unsupported = sampled_weights_unsupported(*weights)
    if unsupported is not None:
        # Checked once here so the sampled op never has to fail mid-serve.
        return f"cannot run the fused sampled draft ({unsupported})."
    if _verifies_nothing(config):
        # A P/D producer drafts only for handoff and never verifies; the
        # consumer has no q for a handed-off request.
        return (
            "is not used on a P/D producer (prefill) engine: it drafts for "
            "handoff and verifies nothing. The decode engine still arms."
        )
    if config.pipeline_parallel_size > 1:
        # PP rings `forward_vars` (one slot per stage in flight), while
        # `bind_target` binds the draft to one slot's temperatures and filters.
        return (
            "is not implemented under pipeline parallelism "
            f"(pp={config.pipeline_parallel_size}): the runner rings its "
            "sampling buffers per in-flight step, and the draft reads one "
            "slot's."
        )
    if get_pcp_world_size() > 1:
        # PCP broadcasts the draft ids across ranks but not their q, so
        # rank > 0 would test q(x) for an x it did not sample.
        return (
            f"is not implemented under PCP (pcp={get_pcp_world_size()}): "
            "the draft ids are broadcast across PCP ranks but the "
            "distribution they were sampled from is not."
        )
    return None


def _verifies_nothing(config) -> bool:
    """A P/D producer (prefill) engine, which drafts only for handoff."""
    return kv_config_has_producer(config.kv_transfer_config) or (
        config.enable_rapidserve and not config.disagg_is_decode
    )


def _refuse_greedy_fallback_under_forced_acceptance(drafter, reason: str) -> None:
    """Under forced acceptance the engine admits requests with their own
    sampling only because the flag promises the sampled draft
    (`SpeculativeConfig.synthetic_forces_greedy`); a drafter that falls back
    to the greedy pair would verify those sampled requests by exact match,
    a step neither forced run measures. Refuse instead of falling back."""
    if drafter.speculative_config.synthetic_acceptance_rates is None:
        return
    if _verifies_nothing(drafter.config):
        # A P/D producer drafts for handoff only: no verify to misjudge.
        return
    raise ValueError(
        "ATOM_SPEC_LOSSLESS_SAMPLING with --spec-decode-acceptance-length "
        f"needs the sampled draft, but lossless sampling {reason} Unset "
        "ATOM_SPEC_LOSSLESS_SAMPLING to force acceptance on the greedy pair "
        "(requests admitted greedy)."
    )


def _sampling_buffer(
    num_entries: int,
    device,
    idle: int | None = None,
    dtype: torch.dtype = torch.int32,
) -> CpuGpuBuffer:
    """A ``dtype`` member of the runner's `sampling` publication, its
    unpublished entries at ``idle``."""
    buf = CpuGpuBuffer(
        num_entries,
        dtype=dtype,
        device=device,
        pin_memory=torch.device(device).type != "cpu",
        publication_group="sampling",
    )
    if idle is not None:
        buf.np[:] = idle
        buf.gpu.fill_(idle)
    return buf


class DSparkLossless:
    """An armed drafter's lossless state: the draft's q store, work
    buffers and `DraftSampling`, and its host `DraftQStaging`. The verify's
    own state is `RejectionSampler`'s."""

    # Bound once the loaded head determines the draft's sampling op.
    ratio_spec: RatioVerifySpec | None = None

    @classmethod
    def arm(cls, drafter) -> "DSparkLossless | None":
        """Arm lossless sampling for ``drafter`` (allocate its q store and
        staged inputs; the runner binds the loaded draft model with
        `bind_target`), or return None and keep the greedy pair. See
        `ATOM_SPEC_LOSSLESS_SAMPLING` in `docs/model_ops_guide.md`."""
        if not envs.ATOM_SPEC_LOSSLESS_SAMPLING:
            return None
        if not drafter.model.supports_lossless_draft:
            # Not ported to this flavor yet, which is not an operator error.
            _refuse_greedy_fallback_under_forced_acceptance(
                drafter,
                f"is not available: {type(drafter.model).__name__} has no "
                "sampled draft.",
            )
            logger.warning(
                "ATOM_SPEC_LOSSLESS_SAMPLING is set but %s has no sampled "
                "draft. Keeping greedy proposal with exact-match acceptance.",
                type(drafter.model).__name__,
            )
            return None
        reason = lossless_unsupported_reason(drafter)
        if reason is not None:
            _refuse_greedy_fallback_under_forced_acceptance(drafter, reason)
            logger.warning(
                "ATOM_SPEC_LOSSLESS_SAMPLING %s Falling back to greedy proposal "
                "with exact-match acceptance.",
                reason,
            )
            return None
        if drafter.config.enable_mixed_prefill_decode:
            raise ValueError(
                "Cannot arm lossless draft sampling with mixed prefill/decode: "
                "mixed draft staging does not support the probability-ratio path."
            )
        # A confidence-scheduled verify takes its length from the confidence
        # head, which reads the sampled drafts: lossless only if that length
        # comes from older drafts than the ones it verifies.
        require_ell_from_older_drafts()
        if envs.ATOM_ENABLE_RELAXED_MTP:
            # Relaxed top-N accepts tokens the target would not have sampled.
            raise ValueError(
                "ATOM_SPEC_LOSSLESS_SAMPLING and ATOM_ENABLE_RELAXED_MTP are "
                "mutually exclusive: relaxed top-N acceptance is approximate "
                "by construction and the probability-ratio rule is exact, so "
                "there is no defensible way to apply both. Turn one off."
            )
        # Forced acceptance (``synthetic_acceptance_rates``) arms too: the
        # sampled draft and the whole ratio verify run, only its accept
        # decision following the rates (`RejectionSampler.verify`).
        return cls(drafter)

    def __init__(self, drafter):
        """Allocate the draft's q store and staged inputs once, before the KV
        cache is sized, so the budget and the profiling run see them and no
        step allocates. The sampled op's work waits for `bind_target`: which
        op the block calls depends on the head the draft shares with its
        target, bound at load."""
        max_bs = drafter.config.max_num_seqs
        rows_per_slot = _draft_rows_per_seq(drafter)
        vocab_size = int(drafter.model.vocab_size)
        device = drafter.device
        q_slots = _Q_SLOT_OVERSUBSCRIBE * max_bs
        # One q row block per live request, not per batch slot: the verify
        # reads it a step later, after the batch may have been reordered.
        self.q_store = SparseQStore.allocate(
            q_slots * rows_per_slot, num_q_candidates_for(vocab_size), device
        )
        # Members of the runner's `sampling` publication, uploaded by the H2D
        # `prepare_sample` issues; its `begin()` waits out the previous upload.
        # The Philox key, the first q row each batch row drafts into, and the
        # first q row each request's drafts were sampled into (-1: none). Rows
        # past the staged batch are never published, so they hold -1 already.
        self.seed = _sampling_buffer(1, device)
        self.q_row_base = _sampling_buffer(max_bs, device, idle=-1)
        self.verify_q_row_base = _sampling_buffer(max_bs, device, idle=-1)
        # Each request's noise stream id, its request id, published on a
        # verified step (`stage`).
        self.verify_noise_stream_ids = _sampling_buffer(
            max_bs, device, dtype=torch.int64
        )
        # The race draft's rows (`race_sample`): the first race row each batch
        # row drafts into and each request's verify reads (-1: none); published
        # only where the race arms (`bind_target`).
        self.race_row_base = _sampling_buffer(max_bs, device, idle=-1)
        self.verify_race_row_base = _sampling_buffer(max_bs, device, idle=-1)
        drafter.metadata_buffers.update(
            {
                "draft_seed": self.seed,
                "draft_q_row_base": self.q_row_base,
                "draft_verify_q_row_base": self.verify_q_row_base,
                "draft_verify_noise_stream_ids": self.verify_noise_stream_ids,
                "draft_race_row_base": self.race_row_base,
                "draft_verify_race_row_base": self.verify_race_row_base,
            }
        )
        self.race_work = None
        self.race_verify = None
        self.staging = DraftQStaging(
            DraftQSlots(q_slots, rows_per_slot),
            seed=self.seed.np,
            q_row_base=self.q_row_base.np,
            verify_q_row_base=self.verify_q_row_base.np,
        )

    def _arm_race(self, drafter, vocab_size: int, shard) -> None:
        """The race draft's work and slot map and its verify's work, this
        rank's vocab shard; the verify's peer buffer opened over the TP group
        (collective)."""
        max_bs = drafter.config.max_num_seqs
        steps = _draft_rows_per_seq(drafter)
        vocab_shard_size = vocab_size // shard.tp_size
        race_rows = race_max_rows()
        race_slots = _RACE_SLOT_OVERSUBSCRIBE * race_rows
        group = get_tp_group()

        # A build refusal on one rank must precede every peer rendezvous
        # and every mutation of the draft's slot map.
        def prepare():
            arch = get_gfx_runtime()
            reason = race_unsupported_reason(
                shard.tp_size, drafter.uses_confidence_schedule, arch, steps, vocab_size
            )
            reason = reason or race_disabled_reason(arch)
            if reason:
                raise MonoUnsupported(reason)
            reason = first_refusal(resident_stream_refusals(drafter.config))
            if reason:
                raise MonoUnsupported(reason)
            work = RaceVerifyWork(
                max_bs * (steps + 1),
                steps,
                vocab_shard_size,
                drafter.device,
                shard.tp_rank,
                shard.tp_size,
            )
            race_verify_warmup(
                work, self.ratio_spec.block, self.ratio_spec.synthetic_rates is not None
            )

            return work

        try:
            work = bind_agreed(prepare, group.cpu_group)
        except MonoUnsupported as why:
            logger.info("Race verify unavailable, using the top-n draft: %s", why)
            return
        work.open_peers(group.cpu_group)
        self.race_work = race_work(
            steps,
            race_rows,
            race_slots * steps,
            vocab_shard_size,
            self.race_row_base.gpu,
            drafter.device,
            custom_all_gather=race_custom_gather(group, race_rows),
        )
        # The host races a block on the work's own bound, the one the draft
        # head reads (`race_takes_block`).
        self.staging.arm_race(
            DraftQSlots(race_slots, steps),
            self.race_work.race_rows,
            self.race_row_base.np,
            self.verify_race_row_base.np,
        )

        self.race_verify = RaceVerify(
            self.race_work.store,
            self.verify_race_row_base.gpu,
            work,
        )
        store = self.race_work.store
        mib = sum(t.numel() * t.element_size() for t in store) / 2**20
        if shard.tp_rank == 0:
            logger.info(
                "ATOM_SPEC_LOSSLESS_RACE: race draft armed for blocks of up to "
                "%d rows; its dense q store holds %d race slots x %d rows x %d "
                "vocab (%.1f MiB a rank; records by %s all-gather)",
                race_rows,
                race_slots,
                steps,
                vocab_shard_size,
                mib,
                "aiter's custom" if self.race_work.custom_all_gather else "RCCL",
            )

    def bind_target(self, forward_vars, drafter) -> None:
        """Bind ``drafter``'s loaded model to its `DraftSampling`: the work of
        the op it samples its block with, allocated here
        (`DSparkDraftModel.lossless_sample_shard` picks the op), these
        buffers, and the target's own temperatures, top-k and top-p
        (`ModelRunner.forward_vars`, which `prepare_sample` publishes every
        row of while this is armed). Called once, after load (the head the
        draft shares with its target decides the op) and before any warmup,
        capture or KV cache sizing, so the recorded block reads them and the
        budget sees the work."""
        model = drafter.model
        vocab_size = int(model.vocab_size)
        shard = model.lossless_sample_shard()
        # Only the sharded op distributes the owner's q rows to all ranks.
        self.ratio_spec = RatioVerifySpec(
            block=bool(model.lossless_block_verify),
            ids_agree=shard is not None,
            synthetic_rates=synthetic_cond_rates(
                drafter.speculative_config.synthetic_acceptance_rates
            ),
        )
        # The draft's own work: the verify reads q from the store, not from it.
        # Sized for the tables and the logits' dtype `sample_block` hands the op.
        head = model.markov_head
        args = (
            self,
            drafter.config.max_num_seqs,
            vocab_size,
            head.markov_w1.weight,
            head.markov_w2.weight,
            drafter.config.torch_dtype,
            drafter.device,
        )
        if shard is None:
            work = dspark_markov_sample_work(*args)
        else:
            # The sample peer buffer is collective over the TP group: every
            # rank's draft shares the same sharded head, so every rank
            # allocates here.
            work = dspark_markov_sample_work(
                *args, get_tp_group().cpu_group, shard.tp_rank, shard.tp_size
            )
        # The race draft (architecture default, ``ATOM_SPEC_LOSSLESS_RACE``): q
        # dense, its store this rank's shard of each raced row's logits, by
        # the race's own slot map; the verify reads it (`race_verify`).
        self.race_work = None
        self.race_verify = None
        if shard is not None:
            self._arm_race(drafter, vocab_size, shard)
            self.ratio_spec = self.ratio_spec._replace(
                race_armed=self.race_verify is not None
            )
        model.draft_sampling = DraftSampling(
            q_store=self.q_store,
            q_row_base=self.q_row_base.gpu,
            seed=self.seed.gpu,
            position_stride=self.q_row_base.gpu.shape[0] * vocab_size,
            work=work,
            temperatures=forward_vars["temperatures"].gpu,
            top_k=forward_vars["top_ks"].gpu,
            top_p=forward_vars["top_ps"].gpu,
            race=self.race_work,
        )
        if drafter.runner.rank == 0:
            num_draft_tokens, num_q_candidates = self.q_store.ids.shape
            rows_per_slot = _draft_rows_per_seq(drafter)
            logger.info(
                "Lossless speculative sampling armed: draft q store %d slots x "
                "[%d, top %d of %d] (%.1f MiB) + %.1f MiB draft work buffers "
                "(%s)",
                num_draft_tokens // rows_per_slot,
                rows_per_slot,
                num_q_candidates,
                vocab_size,
                self.q_store.nbytes() / 2**20,
                sum(buffer.nbytes for buffer in work) / 2**20,
                (
                    "whole vocab"
                    if shard is None
                    else f"1 of {shard.tp_size} vocab shards"
                ),
            )
            if self.ratio_spec.synthetic_rates is not None:
                # Forced acceptance keeps the sampled draft and the whole
                # probability-ratio verify; only the accept decision follows
                # the rates (`chain_speculative_sampling_from_renorm`).
                logger.info(
                    "Lossless speculative sampling under forced acceptance: "
                    "requests keep their sampling, the draft samples and the "
                    "ratio verify runs; the accepted count follows the "
                    "configured rates."
                )

    def stage(
        self,
        batch,
        bs: int,
        group,
        *,
        drafts_verifiable: bool,
        verifies: bool,
        running_bs: int,
    ) -> None:
        """Stage this step's draft inputs, both q row bases (and, with the
        race armed, both race row bases) and, on a verified step, each
        request's noise stream id (its request id, `batch.req_ids`:
        `RatioVerifyInputs.noise_stream_ids`) into the host buffers, and claim
        their counts in ``group``, the `sampling` publication. The q policy
        is `DraftQStaging.stage`'s; ``running_bs`` (required) the rows the
        step's draft block runs, which the race decides on
        (`race_takes_block`)."""
        staged = self.staging.stage(
            batch,
            bs,
            drafts_verifiable=drafts_verifiable,
            verifies=verifies,
            running_bs=running_bs,
        )
        num_noise_streams = None
        if verifies:
            self.verify_noise_stream_ids.np[:bs] = batch.req_ids[:bs]
            num_noise_streams = bs
        group.set_counts(
            {
                "draft_seed": staged.seed,
                "draft_q_row_base": staged.q_row_base,
                "draft_verify_q_row_base": staged.verify_q_row_base,
                "draft_verify_noise_stream_ids": num_noise_streams,
                "draft_race_row_base": staged.race_row_base,
                "draft_verify_race_row_base": staged.verify_race_row_base,
            }
        )

    def verify_inputs(self, bs: int, sampling: StepSampling) -> VerifyStep:
        """The probability-ratio verify's inputs for ``bs`` requests: the q
        store, each request's first q row (-1: none), the Philox step and the
        noise stream ids this forward staged, with the batch's temperatures and
        filters as `Sampler` took them (a uniform filter is a scalar). The
        scratch is the verifier's (`RejectionSampler.arm_ratio`; a verify
        head's ratio verify, `VerifyHead.verify_step`, works in its
        own). Only for a forward staged with ``verifies``: any other
        publishes no q rows. All ranks must stage the same verify_races decision
        before taking the optional dense path."""
        ratio = RatioVerifyInputs(
            q_store=self.q_store,
            q_row_base=self.verify_q_row_base.gpu[:bs],
            step=int(self.seed.np[0]),
            noise_stream_ids=self.verify_noise_stream_ids.gpu[:bs],
            temperatures=sampling.temperatures,
            top_ks=sampling.top_ks,
            top_ps=sampling.top_ps,
            block=self.ratio_spec.block,
            synthetic_rates=self.ratio_spec.synthetic_rates,
        )
        return VerifyStep(
            ratio, self.race_verify if self.staging.verify_races else None
        )

    def clear_destinations(self) -> None:
        """Point every draft row at no q row, on the host and the device (on
        the current stream, the one the warmup that follows runs on)."""
        self.staging.clear_destinations()
        self.q_row_base.gpu.fill_(-1)
        self.race_row_base.gpu.fill_(-1)


class SerialDraftLossless(DSparkLossless):
    """`DSparkLossless` for a drafter that runs a pass a draft (`EagleProposer`)
    of a `SampledMTPDraft`: also the draft steps' sampled passes and heads."""

    @classmethod
    def arm(cls, drafter) -> "SerialDraftLossless | None":
        """`DSparkLossless.arm`. A draft model without a sampled head keeps its
        greedy drafts under forced acceptance too: its requests are admitted
        greedy (`SpeculativeConfig.synthetic_forces_greedy`)."""
        if not envs.ATOM_SPEC_LOSSLESS_SAMPLING:
            return None
        model = drafter.model
        if not isinstance(model, SampledMTPDraft):
            logger.warning(
                "ATOM_SPEC_LOSSLESS_SAMPLING is set but %s has no sampled draft. "
                "Keeping greedy proposal with exact-match acceptance.",
                type(model).__name__,
            )
            return None
        model.build_zero_tables(drafter.config.max_num_seqs, drafter.device)
        lossless = super().arm(drafter)
        if lossless is None:  # refused, its reason logged
            model.drop_zero_tables()
        return lossless

    def __init__(self, drafter):
        super().__init__(drafter)
        self._model = drafter.model
        self._logits_dtype = drafter.config.torch_dtype
        # Under DP no step takes the greedy head: whether a request samples is
        # this rank's own fact, while the greedy head may exchange vocab shards
        # with the DP peers. The sampled head exchanges none, and drafts the
        # argmax for a request without a q.
        self._always_samples = drafter.config.parallel_config.data_parallel_size > 1
        self._sampled_passes: tuple[DraftGraph, ...] = ()

    def step_passes(self, greedy: DraftGraph) -> tuple[DraftGraph, ...]:
        """The passes to declare for draft steps 1+ in place of ``greedy``, the
        first the one whose buffers all stage into: ``greedy`` unless no step
        takes it, and a sampled one a step, as a recording bakes which q row it
        writes and its noise offset."""
        owner = None if self._always_samples else greedy
        self._sampled_passes = ()
        for i in range(1, self.staging.slots.rows_per_slot):
            sampled = replace(
                greedy,
                epilogue=partial(self._sampled_head, i),
                variant=f"sampled{i}",
                buffers_of=owner,
            )
            owner = owner or sampled
            self._sampled_passes += (sampled,)
        if self._always_samples:
            return self._sampled_passes
        return (greedy, *self._sampled_passes)

    def _sampled_head(
        self, position, fwd_out, running_bs, *, input_ids, hidden_states, **_
    ):
        """`EagleProposer._step_head`, its ids sampled from draft
        ``position``'s q."""
        hidden_states.copy_(fwd_out[:running_bs])
        self._model.sample_draft_ids(hidden_states, position, out=input_ids)
        return hidden_states, input_ids

    def step_choice(self, i: int):
        """`EagleProposer._step_choice` of the staged propose, or None where it
        drafts greedily: no request samples a q. One answer for all its steps."""
        if not (self._always_samples or self.staging.samples_q):
            return None
        sampled_pass = (
            self._sampled_passes[i - 1] if i and self._sampled_passes else None
        )
        return sampled_pass, partial(self._model.sample_draft_ids, position=i)

    def warmup_heads(self, capture_sizes) -> None:
        """Build the sampler's kernels where no declared pass's warmup did: one
        draft a step declares none."""
        if self._sampled_passes:
            return
        for bs in sorted(capture_sizes):
            self._model.warmup_sampler(bs, self._logits_dtype)
