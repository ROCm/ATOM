# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Lossless speculative sampling for `DSparkProposer` (ATOM_SPEC_LOSSLESS_SAMPLING).

`DSparkLossless.arm` returns None, and the greedy pair stays, unless the flag
is set, the flavor has a sampled entry point and the engine can run it
(`lossless_unsupported_reason`). Armed, it owns the draft's q store and staged
inputs and, once the runner binds the loaded draft (`bind_target`), the
sampled op's work buffers. It is the drafter's ``lossless``: the runner binds,
stages and reads it directly.
"""

import logging

import torch
from aiter.dist.parallel_state import get_tp_group
from aiter.jit.utils.chip_info import get_gfx_runtime

from atom.distributed.pcp_utils import get_pcp_world_size
from atom.kv_transfer.disaggregation import kv_config_has_producer
from atom.model_engine.token_constraints import has_constraints
from atom.model_ops.rejection_sampler import RejectionSampler, VerifySampling
from atom.model_ops.sampler import AITER_TOPK_TOPP_AVAILABLE
from atom.model_ops.spec_sampling.draft.dspark_markov_sample import (
    dspark_markov_sample_work,
    sampled_weights_unsupported,
)
from atom.model_ops.spec_sampling.draft.race_sample import (
    RACE_ARCHS,
    RACE_REF_SHARD,
    race_custom_gather,
    race_enabled,
    race_max_rows,
    race_work,
)
from atom.model_ops.spec_sampling.sparse_q_store import (
    SparseQStore,
    num_q_candidates_for,
)
from atom.model_ops.spec_sampling.targets import IMPLEMENTED_ARCHS
from atom.model_ops.spec_sampling.verify.peer_logits import (
    PeerVerifyLogits,
    peer_verify_max_tokens,
    peer_verify_unsupported_reason,
)
from atom.model_ops.spec_sampling.verify.race_verify import SLOTS as RACE_VERIFY_SLOTS
from atom.model_ops.spec_sampling.verify.race_verify import (
    RaceVerifyWork,
    race_verify_fixup,
    race_verify_warmup,
)
from atom.model_ops.spec_sampling.verify.ratio_verify import (
    RatioVerifyInputs,
    supports_logits_dtype,
)
from atom.models.dspark_draft import DraftSampling
from atom.spec_decode.draft_q_slots import DraftQSlots
from atom.spec_decode.draft_q_staging import DraftQStaging
from atom.spec_decode.dspark_verify import require_ell_from_older_drafts
from atom.utils import CpuGpuBuffer, envs

logger = logging.getLogger("atom")

#: Persistent q slots, as a multiple of `max_num_seqs`; one slot holds one
#: request's block of `draft_tokens_per_seq` q rows. Slots are reclaimed by expiry (`DraftQSlots`), and
#: the headroom above the live set is what makes the expired entry usually a
#: finished request rather than a running one.
_Q_SLOT_OVERSUBSCRIBE = 2
#: The race draft's slots, as a multiple of the rows a block races: a slot
#: holds one raced request's dense q rows from its draft until its verify, and
#: expires as a q slot does (`DraftQSlots`), its request then verified with no
#: q (`DraftQStaging`). 9.9 MiB a rank on DeepSeek-V4.1 at TP8, the only
#: shard it arms on (`RACE_REF_SHARD`; TP4 and TP2 use the top-n draft).
_RACE_SLOT_OVERSUBSCRIBE = 2


def lossless_unsupported_reason(drafter) -> str | None:
    """Why this engine cannot arm the feature it was asked for, or None.

    The text completes "ATOM_SPEC_LOSSLESS_SAMPLING ..."; the caller warns
    with it and keeps the greedy pair.
    """
    config = drafter.config
    if drafter.draft_tokens_per_seq != drafter.mtp_k:
        # The store holds `draft_tokens_per_seq` q rows per slot but the verify
        # walks `mtp_k`: a narrower draft would read into the next slot.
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
    """An armed DSpark drafter's lossless state: the draft's q store, work
    buffers and `DraftSampling`, and its host `DraftQStaging`. The verify's
    own state is `RejectionSampler`'s."""

    #: Whether every TP rank stores the same q rows and draws the same ids:
    #: a draft sampled through the vocab-sharded op (`dspark_markov_sample_tp`,
    #: its cross-rank launch hands every rank the owner's q row), set by
    #: `bind_target`. A draft that samples gathered logits on each rank is not
    #: shown to agree, so its verified ids are broadcast.
    ids_agree = False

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
        draft_tokens_per_seq = drafter.draft_tokens_per_seq
        vocab_size = int(drafter.model.vocab_size)
        device = drafter.device
        q_slots = _Q_SLOT_OVERSUBSCRIBE * max_bs
        # One q row block per live request, not per batch slot: the verify
        # reads it a step later, after the batch may have been reordered.
        self.q_store = SparseQStore.allocate(
            q_slots * draft_tokens_per_seq, num_q_candidates_for(vocab_size), device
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
        # Verify a sampled request's drafts as one block, where the flavor
        # says so (`DSparkDraftModel.lossless_block_verify`).
        self.block_verify = bool(drafter.model.lossless_block_verify)
        self.race_work = None
        self.race_verify_work = None
        self.race_tp = None
        # The verify's logits left in the ranks' peer buffers (`_arm_race`).
        self.peer_logits = None
        self.staging = DraftQStaging(
            DraftQSlots(q_slots, draft_tokens_per_seq),
            seed=self.seed.np,
            q_row_base=self.q_row_base.np,
            verify_q_row_base=self.verify_q_row_base.np,
        )

    @staticmethod
    def race_unsupported_reason(
        shard,
        confidence_schedule: bool,
        arch: str | None,
        num_spec_steps: int,
        vocab_size: int,
    ) -> str | None:
        """Why the race draft cannot arm here (None: it can). Its verify
        reads the logits of a TP head the draft keeps sharded (each rank's
        shard in place, `peer_logits`, or the gathered ``(num_tokens, 1,
        vocab_size)`` logits), every request verifying all its drafts, at
        most ``RACE_VERIFY_SLOTS`` slots (drafts + bonus) a request; it pays
        only on a vocab shard no wider than `RACE_REF_SHARD` ids
        (DeepSeek-V4.1 at TP8: at TP4 and TP2 its c1 ITL was level or slower
        than the top-n draft's); and it runs on the GPUs it was validated on
        (`RACE_ARCHS`, ``arch`` this one)."""
        if shard is None:
            return "a draft that does not keep its LM head TP-sharded"
        vocab_shard = vocab_size // shard.tp_size
        if vocab_shard > RACE_REF_SHARD:
            return (
                f"a {vocab_shard}-id vocab shard: it pays on shards of at most "
                f"{RACE_REF_SHARD} ids"
            )
        if confidence_schedule:
            return "the DSpark confidence scheduler"
        if num_spec_steps + 1 > RACE_VERIFY_SLOTS:
            return (
                f"{num_spec_steps} drafts a request: its verify takes at most "
                f"{RACE_VERIFY_SLOTS - 1}"
            )
        if arch not in RACE_ARCHS:
            return (
                f"this GPU ({arch}): it is validated on "
                f"{', '.join(RACE_ARCHS)} only"
            )
        return None

    def _arm_race(self, drafter, vocab_size: int, shard) -> None:
        """The race draft's work and slot map and its verify's work, this
        rank's vocab shard; the verify's peer buffer opened over the TP group
        (collective)."""
        max_bs = drafter.config.max_num_seqs
        steps = drafter.draft_tokens_per_seq
        vocab_shard = vocab_size // shard.tp_size
        race_rows = race_max_rows()
        race_slots = _RACE_SLOT_OVERSUBSCRIBE * race_rows
        group = get_tp_group()
        self.race_work = race_work(
            steps,
            race_rows,
            race_slots * steps,
            vocab_shard,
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
        self.race_tp = (shard.tp_rank, shard.tp_size)
        # A verify can hold raced requests at any batch size (a small block
        # after a prefill, a batch that grew since its draft).
        self.race_verify_work = RaceVerifyWork(
            max_bs * (steps + 1), steps, vocab_shard, drafter.device
        )
        # The verify's records cross ranks in its own launches (the draft's
        # by an all-gather a position).
        self.race_verify_work.open_peers(group.cpu_group, shard.tp_rank, shard.tp_size)
        # A verify of a race-sized batch, up to the peer verify's token cap,
        # reads the ranks' LM-head shards in place (`peer_logits`), every
        # rank's buffer opened here (collective).
        self.peer_logits = None
        race_tokens = self.race_work.race_rows * (steps + 1)
        peer_tokens = peer_verify_max_tokens(race_tokens, steps + 1)
        cap = envs.ATOM_SPEC_LOSSLESS_PEER_VERIFY_MAX_TOKENS
        if cap is not None and cap > race_tokens and shard.tp_rank == 0:
            logger.warning(
                "ATOM_SPEC_LOSSLESS_PEER_VERIFY_MAX_TOKENS=%d exceeds the race's "
                "largest verify (%d race rows x %d tokens = %d): the peer "
                "buffer holds %d tokens, and a larger verify all-gathers",
                cap,
                self.race_work.race_rows,
                steps + 1,
                race_tokens,
                race_tokens,
            )
        wanted = envs.ATOM_SPEC_LOSSLESS_PEER_VERIFY and shard.tp_size > 1
        # Every rank reads the same GPU kind and env, so all open or none.
        unsupported = peer_verify_unsupported_reason(get_gfx_runtime())
        if wanted and peer_tokens and unsupported is not None:
            if shard.tp_rank == 0:
                logger.info(
                    "ATOM_SPEC_LOSSLESS_PEER_VERIFY: %s; the verify all-gathers "
                    "its logits (the same bits)",
                    unsupported,
                )
        elif wanted and peer_tokens:
            self.peer_logits = PeerVerifyLogits(
                peer_tokens,
                vocab_shard,
                shard.tp_rank,
                shard.tp_size,
                group.cpu_group,
                drafter.device,
                drafter.config.torch_dtype,
            )
        race_verify_warmup(
            self.race_verify_work,
            self.race_work.store,
            shard.tp_rank,
            shard.tp_size,
            self.block_verify,
            drafter.device,
            peer_logits=self.peer_logits,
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
                vocab_shard,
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
        self.ids_agree = shard is not None
        # The draft's own work: the verify reads q from the store, not from it.
        args = (self, drafter.config.max_num_seqs, vocab_size, drafter.device)
        if shard is None:
            work = dspark_markov_sample_work(*args)
        else:
            # The sample peer buffer is collective over the TP group: every
            # rank's draft shares the same sharded head, so every rank
            # allocates here.
            work = dspark_markov_sample_work(
                *args, get_tp_group().cpu_group, shard.tp_rank, shard.tp_size
            )
        # The race draft (on by default, ``ATOM_SPEC_LOSSLESS_RACE``): q
        # dense, its store this rank's shard of each raced row's logits, by
        # the race's own slot map; the verify reads it (`race_verify`).
        self.race_work = None
        if race_enabled():
            # Only where its verify reads the layout it was built for: a TP
            # head the draft keeps sharded (the verify reads its shards,
            # in place or gathered), every request verifying all its drafts (no
            # confidence schedule: q buckets and ragged verifies shorten them).
            unsupported = self.race_unsupported_reason(
                shard,
                drafter.uses_confidence_schedule,
                get_gfx_runtime(),
                drafter.draft_tokens_per_seq,
                vocab_size,
            )
            if unsupported is not None:
                # Not an operator error: the default draft for this layout.
                if drafter.runner.rank == 0:
                    logger.info(
                        "ATOM_SPEC_LOSSLESS_RACE: the race draft does not "
                        "apply with %s; the top-n lossless draft runs",
                        unsupported,
                    )
            else:
                self._arm_race(drafter, vocab_size, shard)
        model.draft_sampling = DraftSampling(
            q_store=self.q_store,
            q_row_base=self.q_row_base.gpu,
            seed=self.seed.gpu,
            work=work,
            temperatures=forward_vars["temperatures"].gpu,
            top_k=forward_vars["top_ks"].gpu,
            top_p=forward_vars["top_ps"].gpu,
            race=self.race_work,
        )
        if drafter.runner.rank == 0:
            num_draft_tokens, num_q_candidates = self.q_store.ids.shape
            draft_tokens_per_seq = drafter.draft_tokens_per_seq
            logger.info(
                "Lossless speculative sampling armed: draft q store %d slots x "
                "[%d, top %d of %d] (%.1f MiB) + %.1f MiB draft work buffers "
                "(%s)",
                num_draft_tokens // draft_tokens_per_seq,
                draft_tokens_per_seq,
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
            if drafter.speculative_config.synthetic_acceptance_rates is not None:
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

    def verify_inputs(self, bs: int, sampling: VerifySampling) -> RatioVerifyInputs:
        """The probability-ratio verify's inputs for ``bs`` requests: the q
        store, each request's first q row (-1: none), the Philox step and the
        noise stream ids this forward staged, with the batch's temperatures and
        filters as `Sampler` took them (a uniform filter is a scalar). The
        scratch is the verifier's (`RejectionSampler.arm_ratio`). Only for a
        forward staged with ``verifies``: any other publishes no q rows."""
        return RatioVerifyInputs(
            q_store=self.q_store,
            q_row_base=self.verify_q_row_base.gpu[:bs],
            step=int(self.seed.np[0]),
            noise_stream_ids=self.verify_noise_stream_ids.gpu[:bs],
            temperatures=sampling.temperatures,
            top_ks=sampling.top_ks,
            top_ps=sampling.top_ps,
            block=self.block_verify,
        )

    def lm_head_peer_logits(
        self, batch, num_tokens: int, all_greedy: bool, spec_decode_metadata
    ) -> "PeerVerifyLogits | None":
        """The peer buffer (`peer_logits`) this step's LM head leaves each
        rank's logits in for the verify to read in place, else None: a step
        verified by the probability ratio (`RejectionSampler.verifies_by_ratio`)
        of at most the buffer's tokens, its logits read by nothing but the
        verify (no logprobs, no constraints, no mixed prefill). Read off the
        scheduled batch alone, so every TP rank answers alike (each waits on
        the others' flags). `ModelRunner.run_lm_head` asks it before the
        head runs."""
        peer = self.peer_logits
        if (
            peer is None
            or not RejectionSampler.verifies_by_ratio(all_greedy, self)
            or spec_decode_metadata is None
            or batch.is_mixed
            or batch.any_logprobs
            or has_constraints(batch)
            or not peer.fits(num_tokens)
        ):
            return None
        return peer

    def after_ratio_verify(
        self,
        metadata,
        logits,  # the head's: gathered, or the peer verify's PeerShardLogits
        ratio: RatioVerifyInputs,
        scratch,
        synthetic_rates,
        output_token_ids: torch.Tensor,
        verify_outcome: torch.Tensor,
    ) -> None:
        """After `ratio_verify` (`RejectionSampler._verify_by_ratio`), the
        race draft's requests re-decided from its dense q (`race_verify_fixup`:
        their stop and token, every TP rank alike), in place in
        ``output_token_ids`` / ``verify_outcome``. Nothing where the race is
        not armed, or where no request of this verify was raced (the host's
        staging, `DraftQStaging.verify_races`, the same on every rank). A
        verify of any size can hold raced requests (a small block after a
        prefill, a batch that grew since its draft) beside the top-n draft's;
        each request's staged race row (-1: not raced), not the batch, says
        which it is. ``scratch`` and ``synthetic_rates`` are the verifier's
        (`RejectionSampler.arm_ratio`)."""
        if self.race_work is None or not self.staging.verify_races:
            return
        batch_size, slots_per_req = output_token_ids.shape
        # Opened in `_arm_race`, with the draft's, every rank at once.
        work = self.race_verify_work
        assert work.records.shape[0] >= batch_size * slots_per_req
        tp_rank, tp_size = self.race_tp
        race_verify_fixup(
            output_token_ids,
            verify_outcome,
            logits,
            metadata.target_logits_indices,
            metadata.bonus_logits_indices,
            scratch.work.renorm,
            self.race_work.store,
            self.verify_race_row_base.gpu[:batch_size],
            ratio.temperatures,
            ratio.noise_stream_ids,
            ratio.step,
            ratio.block,
            synthetic_rates,
            work,
            tp_rank,
            tp_size,
        )

    def clear_destinations(self) -> None:
        """Point every draft row at no q row, on the host and the device (on
        the current stream, the one the warmup that follows runs on)."""
        self.staging.clear_destinations()
        self.q_row_base.gpu.fill_(-1)
        self.race_row_base.gpu.fill_(-1)
