# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A verify head: a model's head that picks each token's id itself and
verifies the drafts on them -- or, on a lossless drafter's sampled step,
verifies them by the probability ratio over the logits it makes -- in place
of the logits, the sampler and the rejection sampler.

``VerifyHead`` is what ``ModelRunner`` asks of one, after the forward and
outside its graph. ``ShardedPicks`` is the part every vocab-sharded LM head
shares: each token's id over the TP ranks' shards in a buffer of its own and
the verify on them (``verify_ids``). ``ArgmaxVerifyHead`` is ATOM's Triton
picks for a drafted model whose logits are its ``ParallelLMHead`` of the
final hidden states (``logits_are_head``). The generic mono head accelerates
picks. V4.1 also binds a ratio head for eligible lossless steps.
"""

from typing import NamedTuple

import numpy as np
import torch
from aiter.dist.parallel_state import get_dp_group

from atom.distributed.pcp_utils import get_pcp_world_size
from atom.model_engine.token_constraints import has_constraints
from atom.model_ops.embed_head import ParallelLMHead
from atom.model_ops.rejection_sampler import (
    RELAXED_TOP_N,
    RejectionSampler,
    StepSampling,
)
from atom.model_ops.verify_ids import IdVerifiers, VerifyOutput
from atom.sampling_params import is_greedy
from atom.utils import envs
from atom.utils.forward_context import get_forward_context


class LmHeadOutput(NamedTuple):
    """A step's LM head output (``ModelRunner.run_lm_head``): a verify head's
    ids and spec status where they stand for the step, else the logits (or
    fp32 greedy ids on a decode the DP-sharded head serves under
    `ATOM_DP_LM_HEAD_MODE=argmax`); neither on a step the model ran whole."""

    verified: VerifyOutput | None
    logits: torch.Tensor | None  # or argmax mode's fp32 greedy ids [num_tokens]


def _verify_alone_reads_logits(batch, spec) -> bool:
    """Whether nothing of the step ``batch`` (``spec``: its speculative
    layout) reads its logits but its verify: a verify step without logprobs,
    structured output or required channel, nor prefill context parallelism,
    every request verifying the full draft span."""
    return not (
        spec is None
        or batch.any_logprobs
        or has_constraints(batch)
        or get_pcp_world_size() > 1
        or (np.asarray(spec.num_draft_tokens_np) != spec.num_spec_steps).any()
    )


class VerifyHead:
    """A verify head. ``sample_token_ids(hidden)``: a verify step's (output
    ids [batch_size, num_tokens_per_req], spec status [3, batch_size]) as the
    rejection sampler lays them out, from the forward's final hidden states;
    None where it serves no such step. Its ids stand for a step whose tokens
    are all greedy, or sampled from their temperature (``samples``), within
    their top-p too where it samples so at the step's ``num_tokens``
    (``samples_top_p``); every TP rank's alike (``ids_agree``: the runner
    broadcasts none). Heads that launch after the forward use scheduled
    rows for both rules. A head reading a result captured in the graph
    indexes that result by the original graph width."""

    samples = False
    ids_agree = False
    scheduled_rows_only = False
    # Opt-in: the pick/verify launch is fixed-shape, has no per-step host
    # decisions and uses capturable collectives, so a decode graph may record
    # and replay it. Custom heads keep the eager call.
    supports_lm_head_graph = False

    def sample_token_ids(self, hidden: torch.Tensor):
        raise NotImplementedError

    def samples_top_p(self, num_tokens: int) -> bool:
        """Whether a step of ``num_tokens`` tokens samples within each
        token's top-p."""
        return False

    def verify_step(
        self,
        batch,
        spec,
        hidden: torch.Tensor,
        sampling: StepSampling,
        lossless,
        replay=None,
    ) -> VerifyOutput | None:
        """Verify the scheduled requests, or return None to compute logits."""
        if spec is None:
            return None
        bs = batch.total_seqs_num
        num_tokens = bs * (spec.num_spec_steps + 1)
        if not 0 < num_tokens <= hidden.shape[0]:
            return None
        if self.scheduled_rows_only and num_tokens != hidden.shape[0]:
            hidden = hidden[:num_tokens]
        if RejectionSampler.verifies_by_ratio(sampling.all_greedy, lossless):
            if not _verify_alone_reads_logits(batch, spec):
                return None
            return self._verify_ratio(hidden, bs, sampling, lossless)
        if self.samples_step(batch, spec, hidden.shape[0]):
            if replay is not None:
                replayed = replay(hidden, sampling.all_greedy)
                if replayed is not None:
                    return replayed
            return self.sample_token_ids(hidden)
        return None

    def _verify_ratio(
        self, hidden: torch.Tensor, batch_size: int, sampling: StepSampling, lossless
    ) -> VerifyOutput | None:
        """Only heads with a fused ratio verify may consume the draft's q rows."""
        return None

    def samples_step(self, batch, spec, num_tokens: int) -> bool:
        """Whether its token ids stand for the step ``batch`` of
        ``num_tokens`` forward tokens (``spec``: its speculative layout) in
        place of the logits: a verify that reads nothing of them but each
        token's pick (no logprobs, structured output or required channel;
        exact or forced acceptance; no prefill context parallelism), every
        request verifying the full draft span, its tokens all greedy (forced
        acceptance's always with a greedy draft: the engine admits its
        requests greedy, `SpeculativeConfig.synthetic_forces_greedy`) or all
        sampled the ways it samples. ATOM's verify of a sampled step is
        sample-and-match: a sample a token stands for it."""
        if not _verify_alone_reads_logits(batch, spec) or RELAXED_TOP_N > 1:
            return False
        bs = batch.total_seqs_num
        greedy = is_greedy(batch.temperatures[:bs])
        if greedy.all():
            return True
        noise = getattr(batch, "needs_independent_noise", None)
        return bool(
            self.samples
            and not greedy.any()
            and (batch.top_ks[:bs] <= 0).all()
            and ((batch.top_ps[:bs] >= 1.0).all() or self.samples_top_p(num_tokens))
            and not (noise is not None and noise.any())
        )


class ShardedPicks:
    """A vocab-sharded LM head's picks on a verify step: each token's id
    over every rank, ``max_num_tokens`` entries of the buffer the head writes
    (allocated at bind), and the verifies on the ids
    (``verifiers``; None: no drafter, no picks). ``input_ids()``: the step's
    input ids, the drafts the verify reads."""

    def __init__(
        self, verifiers: IdVerifiers | None, input_ids, max_num_tokens: int, device
    ):
        self.verifiers, self.input_ids = verifiers, input_ids
        self.picked_ids = torch.empty(max_num_tokens, dtype=torch.int32, device=device)

    def picks(self, num_tokens: int) -> bool:
        """Whether a step of ``num_tokens`` tokens picks its ids: whole verify
        requests within the buffers."""
        return (
            self.verifiers is not None
            and num_tokens <= self.picked_ids.shape[0]
            and self.verifiers.serves(num_tokens)
        )

    def verify(self, num_tokens: int):
        """The verify of a step of ``num_tokens`` tokens on the ids the head
        wrote (``picked_ids``): (output ids, spec status)."""
        spec = get_forward_context().spec_decode_metadata
        # the verifiers' request stride is the speculative config's; the step
        # reads drafts at its own
        assert (
            spec is None or spec.num_spec_steps + 1 == self.verifiers.num_tokens_per_req
        ), (
            spec.num_spec_steps,
            self.verifiers.num_tokens_per_req,
        )
        return self.verifiers.of(num_tokens).launch(
            self.picked_ids[:num_tokens], self.input_ids()
        )


def argmax_lm_head(model) -> ParallelLMHead | None:
    """``model``'s LM head (its own, or the language model's it wraps) where
    its logits are that head of its final hidden states (``logits_are_head``), else
    None. Not under pure DP: there the logits may be a DP collective, which
    every DP rank must enter alike, while a rank falls back to them by its
    own batch. Nor over the PCP ranks (context or Ulysses sequence
    parallelism): no step there takes a head's ids."""
    while not hasattr(model, "lm_head") and hasattr(model, "language_model"):
        model = model.language_model
    head = getattr(model, "lm_head", None)
    if not (isinstance(head, ParallelLMHead) and head.logits_are_head):
        return None
    if head.tp_size == 1 and get_dp_group().world_size > 1:
        return None
    if get_pcp_world_size() > 1:
        return None
    return head


class ArgmaxVerifyHead(ShardedPicks, VerifyHead):
    """``lm_head``'s picks on a decode step of whole verify requests: each
    token's id over the vocab shards (``ParallelLMHead.argmax_of_logits``:
    the ranks' bests gathered, not the logits; a token of temperature T > 0
    its sample of softmax(logits / T), ``verify_ids.HeadTemperatureSampling``)
    and the verify on
    them; any other step None."""

    samples = ids_agree = True
    scheduled_rows_only = True
    supports_lm_head_graph = False

    def __init__(
        self, lm_head: ParallelLMHead, verifiers: IdVerifiers, input_ids,
        max_num_tokens: int,
    ):  # fmt: skip
        super().__init__(verifiers, input_ids, max_num_tokens, lm_head.weight.device)
        verifiers.prepare(max_num_tokens)
        self.lm_head = lm_head
        # The TP>1 pick gathers the ranks' packed (value, id) pairs; only the
        # custom all-gather is capturable in this image.
        self.supports_lm_head_graph = bool(
            getattr(lm_head, "tp_size", None) == 1 or envs.ATOM_USE_CUSTOM_ALL_GATHER
        )

    def sample_token_ids(self, hidden: torch.Tensor):
        num_tokens = hidden.shape[0]
        context = get_forward_context().context
        if context is None or context.is_prefill or not self.picks(num_tokens):
            return None
        self.lm_head.argmax_of_logits(
            self.lm_head.local_logits(hidden),
            out=self.picked_ids[:num_tokens],
            sampling=self.verifiers.temperature_sampling(),
        )
        return self.verify(num_tokens)
