# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
import os
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from aiter import topk_select
from aiter.dist.parallel_state import get_tp_group
from torch import nn

from atom.model_ops.spec_sampling.sparse_q_store import num_q_candidates_for
from atom.model_ops.spec_sampling.verify.ratio_verify import (
    ratio_verify,
    ratio_verify_scratch,
    warmup_ratio_verify,
)
from atom.model_ops.verify_kernels import _draft_token, _finish_request
from atom.utils import envs
from atom.utils.forward_context import SpecDecodeMetadata

ATOM_ENABLE_RELAXED_MTP = envs.ATOM_ENABLE_RELAXED_MTP
if ATOM_ENABLE_RELAXED_MTP:
    RELAXED_TOP_N = 10
    RELAXED_DELTA = 0.6
else:
    RELAXED_TOP_N = 1
    RELAXED_DELTA = 0.0

# --- Synthetic (forced) acceptance for spec-decode benchmarking ---
# Enabled via --spec-decode-acceptance-length / --spec-decode-acceptance-rate
# (SpeculativeConfig.synthetic_acceptance_rates, already resolved to per-position
# rates by the config). When set, the rejection sampler ignores the real
# draft/target comparison and force-accepts draft tokens so the measured mean
# acceptance length converges to the configured value. Purely a benchmarking /
# bring-up knob (e.g. while an MTP/EAGLE head is still training, or to replay a
# published acceptance-length curve). Mirrors vLLM's "synthetic"
# rejection_sample_method. See ROCm/ATOM#555. A lossless (sampled) draft's
# verify keeps running in full, and only its accept decision follows the rates
# (`RatioVerifyInputs.synthetic_rates`).
#
# Cache {(rates, device): conditional-rate tensor} — the kernel walks positions
# sequentially, so it needs P(accept i | accepted through i-1) rather than the
# unconditional rates the config carries.
_SYNTHETIC_COND_CACHE: dict[tuple[tuple[float, ...], torch.device], torch.Tensor] = {}
# Base seed for the per-step synthetic RNG. The forced accept/reject sample MUST be
# identical on every TP rank: sampled_tokens is broadcast from rank 0 (unless
# `RejectionSampler.ids_agree` says every rank already holds the same ids) while
# num_bonus_tokens stays local, so a per-rank torch.rand would desync the two and
# make the anchor gather read a rejected (-1) column -> the draft model then
# embeds an invalid id (HSA out-of-bounds). A dedicated device generator re-seeded
# from the step counter gives that: same Philox stream, so bit-identical uniforms
# on every rank, and isolated from whatever else consumes the global RNG.
_SYNTHETIC_RNG_BASE_SEED = 0x5EED
# One generator per device, kept alive so the sampling costs a kernel and nothing
# else.
_SYNTHETIC_GENERATORS: dict[torch.device, torch.Generator] = {}


def _synthetic_generator(device: torch.device) -> torch.Generator:
    generator = _SYNTHETIC_GENERATORS.get(device)
    if generator is None:
        generator = torch.Generator(device=device)
        _SYNTHETIC_GENERATORS[device] = generator
    return generator


def _synthetic_uniform(
    num_tokens: int, step: int, device: torch.device
) -> torch.Tensor:
    """The step's per-draft U(0, 1) samples, alike on every rank."""
    generator = _synthetic_generator(device)
    generator.manual_seed(_SYNTHETIC_RNG_BASE_SEED + int(step))
    return torch.rand(
        num_tokens, dtype=torch.float32, device=device, generator=generator
    )


def acceptance_length_to_rates(length: float, n: int) -> list[float]:
    """Mean acceptance length -> per-position *unconditional* acceptance rates.

    Entry ``i`` is the marginal probability that the first ``i+1`` draft tokens
    are all accepted, so the mean number of accepted draft tokens is the sum of
    the list and the mean acceptance length is ``1 + sum`` (the ``1`` being the
    target's own guaranteed token).

    The schedule is the minimum-variance one: accept ``floor(length - 1)``
    positions outright and the next with the leftover fraction. Any schedule
    summing to ``length - 1`` hits the requested mean, but the spread differs
    wildly between them, and spread is not a free parameter here -- it drives
    ITL tails and how the batch drains. This is the schedule vLLM resolves
    ``synthetic_acceptance_length`` to and the one SGLang's ``match-expected``
    samples, so a forced-length run stays comparable across all three engines.
    """
    num_accepted_drafts = length - 1
    num_full = int(num_accepted_drafts)
    return (
        [1.0] * num_full + [num_accepted_drafts - num_full] + [0.0] * (n - num_full - 1)
    )[:n]


def _get_synthetic_cond_rates(
    rates: tuple[float, ...], device: torch.device
) -> torch.Tensor:
    """Unconditional per-position rates -> conditional, as a device tensor.

    The kernel stops at the first rejection, so at position ``i`` it needs
    ``P(accept i | accepted through i-1) = rates[i] / rates[i-1]``, not the
    unconditional ``rates[i]``.
    """
    key = (rates, device)
    cached = _SYNTHETIC_COND_CACHE.get(key)
    if cached is not None:
        return cached
    tensor = torch.tensor(
        synthetic_cond_rates(rates), dtype=torch.float32, device=device
    )
    _SYNTHETIC_COND_CACHE[key] = tensor
    return tensor


def synthetic_cond_rates(rates: tuple[float, ...]) -> tuple[float, ...]:
    """`_get_synthetic_cond_rates`' conditional rates as host floats, each
    rounded to fp32 as the device tensor holds it: what the probability-ratio
    verify builds its forced accept decision on
    (`RatioVerifyInputs.synthetic_rates`)."""
    cond: list[float] = []
    prev = 1.0
    for rate in rates:
        cond.append(rate / prev if prev > 0.0 else 0.0)
        prev = rate
    return tuple(float(r) for r in torch.tensor(cond, dtype=torch.float32).tolist())


class VerifySampling(NamedTuple):
    """A verified step's sampling parameters, as the runner staged them
    (`ModelRunner.prepare_sample`)."""

    #: [batch_size] fp32, clamped to `SAMPLER_EPS`.
    temperatures: torch.Tensor
    #: Each request's top-k (<= 0: off) and top-p (1.0: off), a uniform one a
    #: scalar, None where no request filters.
    top_ks: int | torch.Tensor | None
    top_ps: float | torch.Tensor | None
    all_greedy: bool
    any_greedy: bool
    #: Whether the batch holds fan-out siblings (``SamplingParams.n > 1``),
    #: which must not share noise.
    needs_independent_noise: bool


class RejectionSampler(nn.Module):
    def __init__(self, synthetic_acceptance_rates: list[float] | None = None):
        super().__init__()
        # Debug/benchmark override: force an acceptance-length curve (see module
        # docstring). None => normal draft/target rejection sampling. The config
        # has already validated and resolved whichever knob the user set into
        # per-position unconditional rates.
        self.synthetic_acceptance_rates = (
            tuple(synthetic_acceptance_rates)
            if synthetic_acceptance_rates is not None
            else None
        )
        # Per-step seed for the synthetic RNG, advanced once per forward. Stays in
        # lockstep across TP ranks (SPMD), so the forced accept/reject pattern is
        # identical on every rank while still varying step to step.
        self._synthetic_step = 0
        # The conditional rates a probability-ratio verify keeps its drafts by
        # under forced acceptance (`RatioVerifyInputs.synthetic_rates`): the
        # whole verify runs and only its accept decision follows them.
        self._ratio_synthetic_rates = (
            synthetic_cond_rates(self.synthetic_acceptance_rates)
            if self.synthetic_acceptance_rates is not None
            else None
        )
        # The probability-ratio verify's preallocated scratch (`arm_ratio`);
        # None while not armed.
        self._ratio_scratch = None
        # The words of an all-greedy verify's picks (``ATOM_K31_TAIL``,
        # `_verify_by_picks`), made on its first step.
        self._picks = None
        # (a step's output ids, each request's last of them) of `_verify_by_picks`
        self._next_ids = None

    def arm_ratio(
        self,
        max_bs: int,
        num_spec_steps: int,
        vocab_size: int,
        logits_dtype: torch.dtype,
        device,
        block: bool = False,
        vocab_shard_counts: tuple[int, ...] = (1,),
    ) -> None:
        """Arm the probability-ratio verify for up to ``max_bs`` requests of
        ``num_spec_steps`` drafts over ``vocab_size`` ids, a token's logits
        laid as any of ``vocab_shard_counts`` vocab shards
        (`embed_head.lm_head_vocab_shard_counts`):
        allocate its scratch before the KV cache is sized, so the budget and
        the profiling run see it and no verify allocates, and compile every
        build a verify of ``logits_dtype`` at the store's ``num_q_candidates``
        can launch (`warmup_ratio_verify`: each filter variant and vocab
        shard count, the statistics at every share). ``block``: the verifies
        will take the block rule (`RatioVerifyInputs.block`); and this
        sampler's forced acceptance, if any
        (`RatioVerifyInputs.synthetic_rates`). No warmup or
        capture forward verifies, so without this the first sampled verify
        would compile.
        Only a drafter whose logits and vocab the verify takes arms
        (`lossless_unsupported_reason`)."""
        if self._ratio_synthetic_rates is not None and envs.ATOM_SPEC_REAL_ACCEPT_FILE:
            # The rates are built into this verify's kernels: the file would be
            # read by the greedy steps alone, and sampled ones stay forced.
            raise ValueError(
                "ATOM_SPEC_REAL_ACCEPT_FILE does not reach the verify of a sampled "
                "draft, whose forced acceptance is fixed at startup; unset it or "
                "ATOM_SPEC_LOSSLESS_SAMPLING"
            )
        self._ratio_scratch = ratio_verify_scratch(
            max_bs, num_spec_steps, vocab_size, device, vocab_shard_counts
        )
        warmup_ratio_verify(
            num_spec_steps,
            vocab_size,
            num_q_candidates_for(vocab_size),
            logits_dtype,
            self._ratio_scratch,
            block,
            vocab_shard_counts,
            self._ratio_synthetic_rates,
        )

    @staticmethod
    def verifies_by_ratio(all_greedy: bool, lossless) -> bool:
        """Does a drafted step verify by the probability ratio: a step of a
        lossless drafter (``lossless``, its `DSparkLossless`, None without
        one) that is not all greedy. The one answer `verify` dispatches on,
        the LM head gives such a step logits on rather than a verify head's
        ids, and the draft publishes the verify's q rows on."""
        return not all_greedy and lossless is not None

    @staticmethod
    def ids_agree(all_greedy: bool, lossless) -> bool:
        """Whether `verify` hands every TP rank the same ids for such a step,
        as a verify head that says so (`VerifyHead.ids_agree`): the runner
        then broadcasts none. A step verified by the probability ratio
        (`verifies_by_ratio`): each rank reads the logits bit for bit (the
        head all-gathers its vocab shards) and the q rows every rank stored
        alike (`dspark_markov_sample_tp`), with the same Philox step and noise
        streams, and the verify's kernels count in integers and sum floats in
        a fixed order -- the reason the spec status is never broadcast. Only
        where the draft says its ranks agree (`DSparkLossless.ids_agree`: the
        sharded op); a draft over gathered logits keeps the broadcast."""
        return RejectionSampler.verifies_by_ratio(all_greedy, lossless) and bool(
            lossless.ids_agree
        )

    def verify(
        self,
        metadata: SpecDecodeMetadata,
        logits: torch.Tensor,
        sampling: VerifySampling,
        sampler,
        lossless,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Verify a step's drafts on its ``logits`` (a constrained step's
        masked in place, `TokenConstraints`) and pick each request's next id:
        ``(output_token_ids, verify_outcome)``, the accepted drafts, the next
        id and a -1 tail ``[batch_size, num_spec_steps + 1]``, and (accepted
        drafts, rejected, anchor row) ``[3, batch_size]``.

        By the probability ratio where `verifies_by_ratio` says, the bonus
        sampled in the verify (``lossless`` the drafter's `DSparkLossless`);
        else by `forward`'s rules, the bonus sampled by ``sampler`` (`Sampler`)."""
        if self.verifies_by_ratio(sampling.all_greedy, lossless):
            return self._verify_by_ratio(metadata, logits, sampling, lossless)
        return self._verify_by_match(metadata, logits, sampling, sampler)

    def _verify_by_ratio(
        self,
        metadata: SpecDecodeMetadata,
        logits: torch.Tensor,
        sampling: VerifySampling,
        lossless,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The probability-ratio verify (`ratio_verify`) on the drafter's
        inputs (`DSparkLossless.verify_inputs`): the draft and bonus tokens'
        logits read in place, where the drafter lays them
        (`verify_logits_indices`), each token's vocab shards where the LM head
        left them. Under forced acceptance the same verify runs, at the same
        cost, and only its accept decision follows the configured rates: a
        sampled draft's rejection is still resampled from the residual."""
        cu_num_draft_tokens = metadata.cu_num_draft_tokens
        batch_size = cu_num_draft_tokens.shape[0]
        output_token_ids = torch.empty(
            (batch_size, metadata.num_spec_steps + 1),
            dtype=torch.int32,
            device=logits.device,
        )
        verify_outcome = torch.empty(
            (3, batch_size), dtype=torch.int32, device=logits.device
        )
        ratio = lossless.verify_inputs(batch_size, sampling)
        ratio_verify(
            output_token_ids,
            verify_outcome,
            cu_num_draft_tokens,
            metadata.input_ids,
            logits,
            # The verify's partials go to the work regions this sampler owns
            # (`arm_ratio`), its accept decision this sampler's forced
            # acceptance where it has one.
            ratio._replace(
                scratch=self._ratio_scratch,
                synthetic_rates=self._ratio_synthetic_rates,
            ),
            metadata.num_spec_steps,
        )
        return output_token_ids, verify_outcome

    def _verify_by_match(
        self,
        metadata: SpecDecodeMetadata,
        logits: torch.Tensor,
        sampling: VerifySampling,
        sampler,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`forward`'s verify: on a sampled batch, against the target's own
        sample, made by ``sampler`` on every TP rank's behalf by rank 0; and the
        bonus sampled by ``sampler``, both in one aiter call where it fuses
        them."""
        target_logits_indices = metadata.target_logits_indices
        bonus_logits_indices = metadata.bonus_logits_indices
        # Each token's logits contiguous: a copy where the head shards them.
        logits = logits.reshape(logits.shape[0], -1)
        if sampling.all_greedy and envs.ATOM_K31_TAIL and RELAXED_TOP_N <= 1:
            verified = self._verify_by_picks(metadata, logits)
            if verified is not None:
                return verified
        target_logits = torch.index_select(logits, 0, target_logits_indices)
        target_token_ids = bonus_token_ids = None
        if not sampling.all_greedy:
            if target_logits_indices.numel() and sampler.fuses_verify_picks(
                sampling.top_ks, sampling.top_ps
            ):
                target_token_ids, bonus_token_ids = sampler.verify_picks(
                    logits,
                    target_logits_indices,
                    bonus_logits_indices,
                    metadata.cu_num_draft_tokens,
                    sampling.temperatures,
                )
            else:
                target_token_ids = sampler.sample_verification_tokens(
                    target_logits,
                    metadata.cu_num_draft_tokens,
                    sampling.temperatures,
                    sampling.top_ks,
                    sampling.top_ps,
                    any_greedy=sampling.any_greedy,
                )
            if target_token_ids.numel() and get_tp_group().world_size > 1:
                target_token_ids = get_tp_group().broadcast(target_token_ids, src=0)
        if bonus_token_ids is None:
            bonus_logits = torch.index_select(logits, 0, bonus_logits_indices)
            bonus_token_ids = sampler(
                logits=bonus_logits,
                temperatures=sampling.temperatures,
                top_ks=sampling.top_ks,
                top_ps=sampling.top_ps,
                all_greedy=sampling.all_greedy,
                needs_independent_noise=sampling.needs_independent_noise
                or not sampling.all_greedy,
                any_greedy=sampling.any_greedy,
            )
        return self.forward(
            metadata, target_logits, bonus_token_ids, target_token_ids=target_token_ids
        )

    def _verify_by_picks(
        self, metadata: SpecDecodeMetadata, logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """`_verify_by_match` of an all-greedy step in two launches
        (`k31_tail.picks`): the same picks, forced acceptance with the same
        uniforms; None for logits it does not take."""
        from atom.model_ops.k31_tail.picks import Picks

        rows = logits.shape[0]
        if self._picks is None or self._picks.words.shape[0] < rows:
            self._picks = Picks(max(rows, 1024), logits.device)
        if not self._picks.serves(metadata, logits):
            return None
        rates = self._synthetic_rates()
        uniform = cond_rates = None
        if rates is not None:
            cond_rates = _get_synthetic_cond_rates(rates, logits.device)
            uniform = _synthetic_uniform(
                metadata.target_logits_indices.shape[0],
                self._synthetic_step,
                logits.device,
            )
        if self.synthetic_acceptance_rates is not None:
            self._synthetic_step += 1
        ids, outcome, next_ids = self._picks.verify(
            metadata, logits, uniform, cond_rates
        )
        self._next_ids = (ids, next_ids)
        return ids, outcome

    def next_ids_of(self, output_token_ids: torch.Tensor) -> torch.Tensor | None:
        """Each request's last emitted id, where the verify that returned this very
        ``output_token_ids`` wrote them too; None: the caller gathers them."""
        ids, next_ids = self._next_ids or (None, None)
        return next_ids if ids is output_token_ids else None

    def _synthetic_rates(self) -> tuple[float, ...] | None:
        """This step's forced acceptance rates; None: verify for real."""
        rates = self.synthetic_acceptance_rates
        if rates is not None and self._real_acceptance_requested():
            return None
        return rates

    def forward(
        self,
        metadata: SpecDecodeMetadata,
        # [num_tokens, vocab_size]
        target_logits: torch.Tensor,
        # [batch_size, 1]
        bonus_token_ids: torch.Tensor,
        *,
        target_token_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Ensure target_logits is contiguous. For greedy sampling, we can use
        # logits directly (argmax is the same for logits and probs), but we
        # need to ensure it's contiguous to satisfy the assertion in rejection_sample.
        target_logits = target_logits.contiguous()
        rates = self._synthetic_rates()
        output_token_ids = rejection_sample(
            metadata.input_ids,
            metadata.target_logits_indices,
            # metadata.num_draft_tokens_np,
            metadata.num_spec_steps,
            metadata.cu_num_draft_tokens,
            target_logits,
            bonus_token_ids,
            metadata.bonus_logits_indices,
            synthetic_acceptance_rates=rates,
            synthetic_step=self._synthetic_step,
            target_token_ids=target_token_ids,
        )
        if self.synthetic_acceptance_rates is not None:
            self._synthetic_step += 1
        return output_token_ids

    @staticmethod
    def _real_acceptance_requested() -> bool:
        """Whether ``ATOM_SPEC_REAL_ACCEPT_FILE`` names a file that exists: a server
        started with a forced acceptance length then verifies drafts for real, so
        one start serves both an accuracy check and a benchmark. Every node of a
        deployment needs the file. Read once a step, host side."""
        path = envs.ATOM_SPEC_REAL_ACCEPT_FILE
        return bool(path) and os.path.exists(path)


def rejection_sample(
    # the step's input ids; draft r is input_ids[target_logits_indices[r] + 1]
    input_ids: torch.Tensor,
    # [num_tokens] -- the index into the step's logits of each target_logits token
    target_logits_indices: torch.Tensor,
    # # [batch_size]
    # num_draft_tokens: list[int],
    num_spec_steps: int,
    # [batch_size]
    cu_num_draft_tokens: torch.Tensor,
    # [num_tokens, vocab_size] raw target logits
    target_logits: torch.Tensor,
    # [batch_size, 1]
    bonus_token_ids: torch.Tensor,
    # [batch_size] -- each request's last token, the one its bonus is sampled at
    bonus_logits_indices: torch.Tensor,
    # Debug override: per-position unconditional acceptance rates, one entry per
    # speculative position (None => normal draft/target path).
    synthetic_acceptance_rates: tuple[float, ...] | None = None,
    # Per-step seed for the (rank-consistent) synthetic RNG; ignored otherwise.
    synthetic_step: int = 0,
    target_token_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert input_ids.ndim == 1 and target_logits_indices.ndim == 1
    assert cu_num_draft_tokens.ndim == 1
    assert target_logits.ndim == 2

    batch_size = len(cu_num_draft_tokens)
    num_tokens = target_logits_indices.shape[0]
    vocab_size = target_logits.shape[-1]
    device = target_logits.device
    assert input_ids.is_contiguous() and target_logits_indices.is_contiguous()
    assert target_logits.is_contiguous()
    assert bonus_token_ids.is_contiguous()
    assert target_logits.shape == (num_tokens, vocab_size)
    if target_token_ids is not None:
        if target_token_ids.shape != target_logits_indices.shape:
            raise ValueError("Sampled target IDs must cover every verification row")
        target_token_ids = target_token_ids.contiguous()

    # Every `topk_select` below passes `tie="low"`, which is the whole reason
    # its answer is the same pick `torch.argmax`/`torch.topk` made. The default
    # promises no direction among equal scores, so a near-tie would resolve
    # differently from one TP rank to the next -- and the accept/reject pattern
    # these feed has to agree across ranks or `num_bonus_tokens` desyncs. It is
    # free at k=1: the reduction that serves k=1 can keep the promise anyway.
    # Indices come back int32, which is what the kernels here load.

    # Create output buffer. Each kernel program writes positions
    # [0 .. num_draft_tokens] for its request and fills the unwritten tail
    # [num_draft_tokens+1 .. num_spec_steps] with the -1 truncation sentinel
    # itself (variable-length verification / DSpark Phase 2), so modify triton kernel
    output_token_ids = torch.empty(
        (batch_size, num_spec_steps + 1),
        dtype=torch.int32,  # Consistent with SamplerOutput.sampled_token_ids.
        device=device,
    )
    # Rows: accepted drafts, rejected drafts (against `num_spec_steps`), and the
    # anchor -- the flat row of the last token emitted. One buffer, so a caller
    # that must align them across ranks broadcasts once.
    verify_outcome = torch.empty((3, batch_size), dtype=torch.int32, device=device)

    if synthetic_acceptance_rates is not None:
        # Synthetic path: force a target acceptance length independent of the
        # real draft/target agreement. Draft tokens are accepted with the
        # configured per-position probability; on the first rejection we emit the
        # target argmax as the correction token and stop (same output layout /
        # num_bonus_tokens semantics as the greedy path).
        cond_rates = _get_synthetic_cond_rates(synthetic_acceptance_rates, device)
        _, target_argmax = topk_select(target_logits, 1, tie="low")
        target_argmax = target_argmax.view(-1)
        # Rank-consistent uniforms: a dedicated device generator re-seeded from the
        # step counter samples the same Philox stream on every TP rank / GPU, so the
        # accept/reject pattern — and hence num_bonus_tokens — matches the
        # broadcast sampled_tokens. A per-rank unseeded torch.rand would desync
        # them and make the anchor gather read a -1 column (draft embeds an
        # invalid id -> crash).
        #
        # These stay on the device on purpose. Sampling on the host and copying in
        # costs a pageable H2D, which PyTorch issues as memcpy + stream sync: the
        # caller then blocks until the whole target forward has drained, right
        # between verify and propose, so the draft model's kernels cannot be
        # dispatched while the target is still running.
        uniform = _synthetic_uniform(num_tokens, synthetic_step, device)
        rejection_synthetic_sample_kernel[(batch_size,)](
            output_token_ids,
            verify_outcome,
            cu_num_draft_tokens,
            input_ids,
            target_logits_indices,
            target_argmax,
            bonus_token_ids,
            bonus_logits_indices,
            uniform,
            cond_rates,
            num_spec_steps,
            num_warps=1,
        )
    elif target_token_ids is not None or RELAXED_TOP_N <= 1:
        # Match the actual target sample for stochastic requests; greedy requests
        # take the target argmax and must match it exactly. The prefix kernel
        # needs only token IDs. `topk_select`, not `.argmax`: the tie rule
        # above is what keeps the accept/reject pattern equal across TP ranks.
        if target_token_ids is None:
            _, target_argmax = topk_select(target_logits, 1, tie="low")
            target_argmax = target_argmax.view(-1)
        else:
            target_argmax = target_token_ids
        rejection_greedy_sample_kernel[(batch_size,)](
            output_token_ids,
            verify_outcome,
            cu_num_draft_tokens,
            input_ids,
            target_logits_indices,
            target_argmax,
            bonus_token_ids,
            bonus_logits_indices,
            num_spec_steps,
            num_warps=1,
        )
    else:
        # Relaxed acceptance path: accept if draft is among top-N
        # candidates with prob >= (top1_prob - delta)
        probs = target_logits.softmax(dim=-1, dtype=torch.float32)
        # `sorted` is what puts the top-1 in slot 0 for `top1_probs` below.
        #
        # Among EQUAL probabilities the slot order is unspecified, here as it
        # was under `torch.topk` -- neither promises one. Measured over
        # 64-256 tokens of three vocabularies: the id set per token is identical
        # every time and the values are bitwise equal, so `valid_mask` and the
        # kernel's membership test are unaffected; slot 0, which the kernel
        # emits as the correction token, moved on 2 tokens of 256 and in both the
        # two ids held the same probability. Rank-consistent either way, since
        # `tie="low"` leaves only backends whose answer is a function of the
        # token's logits.
        topn_probs, topn_ids = topk_select(
            probs, RELAXED_TOP_N, sorted=True, tie="low", return_value=True
        )

        top1_probs = topn_probs[:, 0:1]
        valid_mask = topn_probs >= (top1_probs - RELAXED_DELTA)
        topn_ids[~valid_mask] = -1
        topn_ids = topn_ids.contiguous()

        rejection_relaxed_sample_kernel[(batch_size,)](
            output_token_ids,
            verify_outcome,
            cu_num_draft_tokens,
            input_ids,
            target_logits_indices,
            topn_ids,
            bonus_token_ids,
            bonus_logits_indices,
            num_spec_steps,
            RELAXED_TOP_N,
            num_warps=1,
        )

    return output_token_ids, verify_outcome


@triton.jit(do_not_specialize=["num_spec_steps"])
# TODO use the same sampler as main model
def rejection_greedy_sample_kernel(
    output_token_ids_ptr,  # [batch_size, num_spec_steps + 1]
    verify_outcome_ptr,  # [3, batch_size]: accepted drafts, rejected, anchor row
    cu_num_draft_tokens_ptr,  # [batch_size]
    input_ids_ptr,  # the step's input ids
    target_logits_indices_ptr,  # [num_tokens]
    target_argmax_ptr,  # [num_tokens]
    bonus_token_ids_ptr,  # [batch_size]
    bonus_logits_indices_ptr,  # [batch_size]
    num_spec_steps,
):
    req_idx = tl.program_id(0)

    if req_idx == 0:
        start_idx = 0
    else:
        start_idx = tl.load(cu_num_draft_tokens_ptr + req_idx - 1)
    end_idx = tl.load(cu_num_draft_tokens_ptr + req_idx)
    num_draft_tokens = end_idx - start_idx

    rejected = False
    num_bonus_token = -1
    INVALID_TOKEN: tl.constexpr = -1
    for pos in range(num_draft_tokens):
        if rejected:
            target_argmax_id = INVALID_TOKEN
        else:
            draft_token_id = _draft_token(
                input_ids_ptr, target_logits_indices_ptr, start_idx + pos
            )
            target_argmax_id = tl.load(target_argmax_ptr + start_idx + pos)
            target_argmax_id = tl.cast(target_argmax_id, tl.int32)
            if draft_token_id != target_argmax_id:
                # rejected = False
                rejected = True
            num_bonus_token += 1
        tl.store(
            output_token_ids_ptr + req_idx * (num_spec_steps + 1) + pos,
            target_argmax_id,
        )

    _finish_request(
        output_token_ids_ptr,
        verify_outcome_ptr,
        bonus_token_ids_ptr,
        bonus_logits_indices_ptr,
        req_idx,
        num_draft_tokens,
        num_bonus_token,
        rejected,
        num_spec_steps,
    )


@triton.jit(do_not_specialize=["num_spec_steps"])
def rejection_synthetic_sample_kernel(
    output_token_ids_ptr,  # [batch_size, num_spec_steps + 1]
    verify_outcome_ptr,  # [3, batch_size]: accepted drafts, rejected, anchor row
    cu_num_draft_tokens_ptr,  # [batch_size]
    input_ids_ptr,  # the step's input ids
    target_logits_indices_ptr,  # [num_tokens]
    target_argmax_ptr,  # [num_tokens]
    bonus_token_ids_ptr,  # [batch_size]
    bonus_logits_indices_ptr,  # [batch_size]
    uniform_ptr,  # [num_tokens] — per-position U(0, 1) samples
    cond_rates_ptr,  # [num_spec_steps] — P(accept pos | accepted through pos-1)
    num_spec_steps,
):
    req_idx = tl.program_id(0)

    if req_idx == 0:
        start_idx = 0
    else:
        start_idx = tl.load(cu_num_draft_tokens_ptr + req_idx - 1)
    end_idx = tl.load(cu_num_draft_tokens_ptr + req_idx)
    num_draft_tokens = end_idx - start_idx

    rejected = False
    num_bonus_token = -1
    INVALID_TOKEN: tl.constexpr = -1
    for pos in range(num_draft_tokens):
        if rejected:
            output_id = INVALID_TOKEN
        else:
            u = tl.load(uniform_ptr + start_idx + pos)
            acceptance_rate = tl.load(cond_rates_ptr + pos)
            if u < acceptance_rate:
                # Force-accept: emit the draft's own proposed token.
                output_id = _draft_token(
                    input_ids_ptr, target_logits_indices_ptr, start_idx + pos
                )
                output_id = tl.cast(output_id, tl.int32)
            else:
                # Reject: emit the target correction token and stop accepting.
                output_id = tl.load(target_argmax_ptr + start_idx + pos)
                output_id = tl.cast(output_id, tl.int32)
                rejected = True
            num_bonus_token += 1
        tl.store(
            output_token_ids_ptr + req_idx * (num_spec_steps + 1) + pos,
            output_id,
        )

    _finish_request(
        output_token_ids_ptr,
        verify_outcome_ptr,
        bonus_token_ids_ptr,
        bonus_logits_indices_ptr,
        req_idx,
        num_draft_tokens,
        num_bonus_token,
        rejected,
        num_spec_steps,
    )


@triton.jit(do_not_specialize=["num_spec_steps", "top_n"])
def rejection_relaxed_sample_kernel(
    output_token_ids_ptr,  # [batch_size, num_spec_steps + 1]
    verify_outcome_ptr,  # [3, batch_size]: accepted drafts, rejected, anchor row
    cu_num_draft_tokens_ptr,  # [batch_size]
    input_ids_ptr,  # the step's input ids
    target_logits_indices_ptr,  # [num_tokens]
    topn_ids_ptr,  # [num_tokens, top_n] — candidate token ids, -1 = invalid
    bonus_token_ids_ptr,  # [batch_size]
    bonus_logits_indices_ptr,  # [batch_size]
    num_spec_steps,
    top_n,
):
    req_idx = tl.program_id(0)

    if req_idx == 0:
        start_idx = 0
    else:
        start_idx = tl.load(cu_num_draft_tokens_ptr + req_idx - 1)
    end_idx = tl.load(cu_num_draft_tokens_ptr + req_idx)
    num_draft_tokens = end_idx - start_idx

    rejected = False
    num_bonus_token = -1
    INVALID_TOKEN: tl.constexpr = -1

    for pos in range(num_draft_tokens):
        if rejected:
            output_id = INVALID_TOKEN
        else:
            draft_token_id = _draft_token(
                input_ids_ptr, target_logits_indices_ptr, start_idx + pos
            )

            base_offset = (start_idx + pos) * top_n
            top1_id = tl.load(topn_ids_ptr + base_offset)

            found = False
            for k in range(top_n):
                candidate_id = tl.load(topn_ids_ptr + base_offset + k)
                if candidate_id == draft_token_id:
                    found = True

            if found:
                output_id = draft_token_id
            else:
                output_id = top1_id
                rejected = True

            num_bonus_token += 1

        tl.store(
            output_token_ids_ptr + req_idx * (num_spec_steps + 1) + pos,
            output_id,
        )

    _finish_request(
        output_token_ids_ptr,
        verify_outcome_ptr,
        bonus_token_ids_ptr,
        bonus_logits_indices_ptr,
        req_idx,
        num_draft_tokens,
        num_bonus_token,
        rejected,
        num_spec_steps,
    )
