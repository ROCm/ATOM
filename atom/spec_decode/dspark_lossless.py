# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Lossless speculative sampling for `DSparkProposer` (ATOM_SPEC_LOSSLESS_SAMPLING).

`DSparkLossless.arm` returns None, and the greedy pair stays, unless the flag
is set, the flavor has a sampled entry point and the engine can run it
(`lossless_unsupported_reason`). Armed, it owns the draft's q store, work
buffers and staged inputs, and is the drafter's ``lossless``: the runner binds, stages
and reads it directly.
"""

import logging

import torch
from aiter.dist.parallel_state import get_tp_group
from aiter.jit.utils.chip_info import get_gfx_runtime

from atom.distributed.pcp_utils import get_pcp_world_size
from atom.kv_transfer.disaggregation import kv_config_has_producer
from atom.model_ops.rejection_sampler import VerifySampling
from atom.model_ops.sampler import AITER_TOPK_TOPP_AVAILABLE
from atom.model_ops.spec_sampling.draft.dspark_markov_sample import (
    dspark_markov_sample_work,
    sampled_weights_unsupported,
)
from atom.model_ops.spec_sampling.sparse_q_store import (
    SparseQStore,
    num_q_candidates_for,
)
from atom.model_ops.spec_sampling.targets import IMPLEMENTED_ARCHS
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
    if kv_config_has_producer(config.kv_transfer_config) or (
        config.enable_rapidserve and not config.disagg_is_decode
    ):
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


def _sampling_buffer(num_entries: int, device, idle: int | None = None) -> CpuGpuBuffer:
    """An int32 member of the runner's `sampling` publication, its unpublished
    entries at ``idle``."""
    buf = CpuGpuBuffer(
        num_entries,
        dtype=torch.int32,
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

    @classmethod
    def arm(cls, drafter) -> "DSparkLossless | None":
        """Arm lossless sampling for ``drafter`` (allocate its state; the
        runner binds the draft model with `bind_target`), or return None and
        keep the greedy pair. See `ATOM_SPEC_LOSSLESS_SAMPLING`
        in `docs/model_ops_guide.md`."""
        if not envs.ATOM_SPEC_LOSSLESS_SAMPLING:
            return None
        if not drafter.model.supports_lossless_draft:
            # Not ported to this flavor yet, which is not an operator error.
            logger.warning(
                "ATOM_SPEC_LOSSLESS_SAMPLING is set but %s has no sampled "
                "draft. Keeping greedy proposal with exact-match acceptance.",
                type(drafter.model).__name__,
            )
            return None
        reason = lossless_unsupported_reason(drafter)
        if reason is not None:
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
        if drafter.speculative_config.synthetic_acceptance_rates is not None:
            # The synthetic accept pattern replaces every verify, so the q the
            # sampled draft stores would never be read.
            raise ValueError(
                "ATOM_SPEC_LOSSLESS_SAMPLING and synthetic_acceptance_rates are "
                "mutually exclusive: synthetic acceptance replaces the verify, "
                "so the probability-ratio rule would never run. Turn one off."
            )
        lossless = cls(drafter)
        if drafter.runner.rank == 0:
            store = lossless.q_store
            num_draft_tokens, num_q_candidates = store.ids.shape
            draft_tokens_per_seq = drafter.draft_tokens_per_seq
            logger.info(
                "Lossless speculative sampling armed: draft q store %d slots x "
                "[%d, top %d of %d] (%.1f MiB) + %.1f MiB draft work buffers",
                num_draft_tokens // draft_tokens_per_seq,
                draft_tokens_per_seq,
                num_q_candidates,
                int(drafter.model.vocab_size),
                store.nbytes() / 2**20,
                sum(buffer.nbytes for buffer in lossless.draft_work) / 2**20,
            )
        return lossless

    def __init__(self, drafter):
        """Allocate the draft's q store, work buffers and staged inputs once,
        before the KV cache is sized, so the budget and the profiling run see
        them and no step allocates."""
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
        # The draft's own: the verify reads q from the store, not from here.
        # Its sample peer buffer is collective over the TP group: every rank
        # arms alike.
        tp_size = drafter.config.tensor_parallel_size
        tp = get_tp_group() if tp_size > 1 else None
        self.draft_work = dspark_markov_sample_work(
            self,
            max_bs,
            vocab_size,
            device,
            group=None if tp is None else tp.cpu_group,
            tp_rank=0 if tp is None else tp.rank_in_group,
            tp_size=tp_size,
        )
        # Members of the runner's `sampling` publication, uploaded by the H2D
        # `prepare_sample` issues; its `begin()` waits out the previous upload.
        # The Philox key, the first q row each batch row drafts into, and the
        # first q row each request's drafts were sampled into (-1: none). Rows
        # past the staged batch are never published, so they hold -1 already.
        self.seed = _sampling_buffer(1, device)
        self.q_row_base = _sampling_buffer(max_bs, device, idle=-1)
        self.verify_q_row_base = _sampling_buffer(max_bs, device, idle=-1)
        # Each request's noise lane, its fan-out sibling index, published on a
        # verified step (`stage`).
        self.verify_noise_stream_ids = _sampling_buffer(max_bs, device)
        drafter.metadata_buffers.update(
            {
                "draft_seed": self.seed,
                "draft_q_row_base": self.q_row_base,
                "draft_verify_q_row_base": self.verify_q_row_base,
                "draft_verify_noise_stream_ids": self.verify_noise_stream_ids,
            }
        )
        # Verify a sampled request's drafts as one block, where the flavor
        # says so (`DSparkDraftModel.lossless_block_verify`).
        self.block_verify = bool(drafter.model.lossless_block_verify)
        self.staging = DraftQStaging(
            DraftQSlots(q_slots, draft_tokens_per_seq),
            seed=self.seed.np,
            q_row_base=self.q_row_base.np,
            verify_q_row_base=self.verify_q_row_base.np,
        )

    def bind_target(self, forward_vars, model) -> None:
        """Build the draft's `DraftSampling` around these buffers and the
        target's own temperatures, top-k and top-p (`ModelRunner.forward_vars`,
        which `prepare_sample` publishes every row of while this is armed),
        and bind ``model`` to it. Once, before any warmup or capture, so the
        recorded block reads them."""
        sampling = DraftSampling(
            q_store=self.q_store,
            q_row_base=self.q_row_base.gpu,
            seed=self.seed.gpu,
            work=self.draft_work,
            temperatures=forward_vars["temperatures"].gpu,
            top_k=forward_vars["top_ks"].gpu,
            top_p=forward_vars["top_ps"].gpu,
        )
        model.draft_sampling = sampling

    def stage(
        self,
        batch,
        bs: int,
        group,
        *,
        drafts_verifiable: bool,
        verifies: bool,
    ) -> None:
        """Stage this step's draft inputs, both q row bases and, on a verified
        step, each request's noise lane (its fan-out sibling index:
        `RatioVerifyInputs.noise_stream_ids`) into the host buffers, and claim
        their counts in ``group``, the `sampling` publication. The q policy
        is `DraftQStaging.stage`'s."""
        staged = self.staging.stage(
            batch,
            bs,
            drafts_verifiable=drafts_verifiable,
            verifies=verifies,
        )
        num_noise_streams = None
        if verifies:
            self.verify_noise_stream_ids.np[:bs] = batch.sibling_indices[:bs]
            num_noise_streams = bs
        group.set_counts(
            {
                "draft_seed": staged.seed,
                "draft_q_row_base": staged.q_row_base,
                "draft_verify_q_row_base": staged.verify_q_row_base,
                "draft_verify_noise_stream_ids": num_noise_streams,
            }
        )

    def verify_inputs(self, bs: int, sampling: VerifySampling) -> RatioVerifyInputs:
        """The probability-ratio verify's inputs for ``bs`` requests: the q
        store, each request's first q row (-1: none), the Philox step and the
        noise lanes this forward staged, with the batch's temperatures and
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

    def clear_destinations(self) -> None:
        """Point every draft row at no q row, on the host and the device (on
        the current stream, the one the warmup that follows runs on)."""
        self.staging.clear_destinations()
        self.q_row_base.gpu.fill_(-1)
