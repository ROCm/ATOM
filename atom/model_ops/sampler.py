# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import warnings

import torch
from aiter import mixed_sample_outer_exponential, spec_verify_pick, topk_select
from aiter.ops.triton.fusions.fused_mixed_sample import fused_mixed_sample
from aiter.ops.triton.softmax import softmax
from aiter.ops.triton.topk import topk
from torch import nn

# Try to import aiter top-k/top-p sampling ops
try:
    import aiter.ops.sampling  # noqa: F401

    aiter_ops = torch.ops.aiter
    AITER_TOPK_TOPP_AVAILABLE = True
except ImportError:
    AITER_TOPK_TOPP_AVAILABLE = False
    warnings.warn(
        "aiter.ops.sampling not available. Top-k/top-p sampling will use "
        "experimental native PyTorch implementation as fallback.",
        UserWarning,
        stacklevel=1,
    )

# Track whether we've already warned about native sampling being used
_NATIVE_SAMPLING_WARNING_ISSUED = False

# Epsilon value for numerical stability and to prevent division by 0
SAMPLER_EPS = 1e-10


def _apply_greedy_tokens(
    probs: torch.Tensor,
    temperatures: torch.Tensor,
    next_tokens: torch.Tensor,
    any_greedy: bool = True,
) -> torch.Tensor:
    """Keep row selection on the device, with a fixed-size int32 result.

    A Python test of ``greedy_mask.any()`` waits for the GPU. Boolean indexing
    also needs a data-dependent output size. Reduce all rows and select with
    ``where`` so neither operation needs to read the mask back on the CPU.
    ``tie="low"`` preserves argmax's lowest-token-ID tie breaking.

    A greedy row is one at or below ``SAMPLER_EPS``: the runner clamps every
    temperature to it before the sampler sees them (``prepare_sample``), so a
    requested 0 never arrives as 0.

    ``any_greedy`` is the caller's host-side answer to "does any row ask for
    greedy?" (the runner reads it off the scheduled batch's temperatures, which
    are already on the CPU). When no row does, the argmax over the whole
    vocabulary and the select are skipped and the sampled tokens are returned
    as they are; every row would have kept its sampled token anyway.
    """
    if not any_greedy:
        return next_tokens.view(-1).to(torch.int)
    greedy_tokens = topk_select(probs, 1, tie="low")[1].view(-1)
    return torch.where(
        temperatures <= SAMPLER_EPS, greedy_tokens, next_tokens.view(-1).to(torch.int)
    )


def get_per_token_exponential(vocab_size: int, device) -> torch.Tensor:
    """Returns a tensor of shape (1, vocab_size) filled with exponential random values.

    A fresh row is drawn on every call.  The shared-noise temperature path
    broadcasts it with stride 0, so every row sampled in that call uses the
    same values.
    """
    return torch.empty((1, vocab_size), dtype=torch.float, device=device).exponential_(
        1
    )


class Sampler(nn.Module):

    def __init__(self, *, always_independent_noise: bool = False):
        """
        Args:
            always_independent_noise: Use per-row exponential noise for
                unfiltered stochastic sampling even when the caller does not
                request it (``--sampler-independent-noise``). ``forward`` ORs
                it into the per-call request once, so every consumer reads one
                effective value. False preserves the shared-row policy. The
                top-k/top-p path already draws per-row noise, so the option is
                inert there by design (not a gap to close), and all-greedy
                batches never draw noise.
        """
        super().__init__()
        self.eps = SAMPLER_EPS
        self.always_independent_noise = always_independent_noise
        # Keep a tie group at the top-k cut whole (`keep_ties`); off unless
        # lossless sampling arms.
        self.keep_top_k_ties = False
        self._tie_k = None

    def keep_ties(self, per_row_k: torch.Tensor) -> None:
        """Keep a tie group at the top-k cut whole, as every aiter path but
        one does: for a scalar top-k (small k, large vocab) with a top-p,
        aiter's joint op selects exactly k ids first, splitting such a group,
        while the ratio verify's p_f keeps it whole. Called once lossless
        sampling arms (aiter's ops only: it does not arm on the native
        fallback, which keeps exactly k). ``per_row_k`` is the runner's
        published per-row top-k (`ModelRunner.prepare_sample` writes every
        row of it while armed): a uniform k's scalar is read from it, so no
        draw allocates."""
        self.keep_top_k_ties = True
        self._tie_k = per_row_k

        # ATOM_SAMPLER_SPLIT_V: the largest row count the split-vocabulary
        # sampler takes (-1 = off). Read once, at construction.
        from atom.utils import envs

        self._split_v_max_rows = (
            envs.ATOM_SAMPLER_SPLIT_V_MAX_ROWS if envs.ATOM_SAMPLER_SPLIT_V else -1
        )
        self._split_v_max_reqs = envs.ATOM_SAMPLER_SPLIT_V_MAX_REQS

    def sample_verification_tokens(
        self,
        logits: torch.Tensor,
        cu_num_draft_tokens: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: int | torch.Tensor | None,
        top_ps: float | torch.Tensor | None,
        any_greedy: bool = True,
    ) -> torch.Tensor:
        """Sample each draft-conditioned target row with independent noise.

        Accepting a draft when it matches this draw and stopping at the first
        mismatch preserves the target distribution. Sharing noise across rows
        would condition later draws on earlier acceptance decisions.
        """
        rows = logits.shape[0]
        if rows == 0:
            return torch.empty(0, device=logits.device, dtype=torch.int32)
        request_indices = torch.searchsorted(
            cu_num_draft_tokens,
            torch.arange(rows, device=logits.device, dtype=cu_num_draft_tokens.dtype),
            right=True,
        )

        def expand(values):
            if not isinstance(values, torch.Tensor) or values.numel() == 1:
                return values
            return values[request_indices]

        return self(
            logits,
            temperatures[request_indices],
            expand(top_ks),
            expand(top_ps),
            all_greedy=False,
            needs_independent_noise=True,
            any_greedy=any_greedy,
            num_requests=cu_num_draft_tokens.shape[0],
        )

    def fuses_verify_picks(
        self,
        top_ks: int | torch.Tensor | None,
        top_ps: float | torch.Tensor | None,
    ) -> bool:
        """Whether ``verify_picks`` makes a sampled verify step's picks: the
        unfiltered temperature path, which is the only one it implements.
        The caller adds what the sampler cannot see (an all-greedy batch, a
        lossless ratio verify, grammar constraints, no verification rows)."""
        return not self._needs_filtering(top_ks, top_ps)

    def verify_picks(
        self,
        logits: torch.Tensor,
        target_logits_indices: torch.Tensor,
        bonus_logits_indices: torch.Tensor,
        cu_num_draft_tokens: torch.Tensor,
        temperatures: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(target_token_ids, bonus_token_ids)`` of a sampled verify step in
        one ``aiter.spec_verify_pick`` call: what ``sample_verification_tokens``
        and the bonus ``forward`` call return on an unfiltered batch that is not
        all greedy.

        The noise is the two calls' own draws, in their order: one
        ``[verification rows, vocab]`` ``exponential_(1)``, then one
        ``[requests, vocab]``. ``aiter.spec_verify_pick`` reads each row where
        it lies in ``logits`` (no ``index_select``), gives a verification row
        its request's temperature, and picks the lowest-id argmax on rows at or
        below ``SAMPLER_EPS`` and the race of ``mixed_sample_outer_exponential``
        on the others. That race scales by ``1/T`` before subtracting the row
        max, where ``fused_mixed_sample`` subtracts first, so on the same noise
        the two can pick different tokens on a near tie at small ``T``: the
        law sampled is the same, the tokens are not bit for bit those of the
        two-call path.
        """
        rows, requests = target_logits_indices.numel(), bonus_logits_indices.numel()
        vocab_size, device = logits.shape[1], logits.device
        noise_target = torch.empty(
            (rows, vocab_size), dtype=torch.float, device=device
        ).exponential_(1)
        noise_bonus = torch.empty(
            (requests, vocab_size), dtype=torch.float, device=device
        ).exponential_(1)
        target_token_ids = torch.empty(rows, dtype=torch.int32, device=device)
        bonus_token_ids = torch.empty(requests, dtype=torch.int32, device=device)
        spec_verify_pick(
            target_token_ids,
            bonus_token_ids,
            logits,
            noise_target,
            noise_bonus,
            temperatures,
            target_logits_indices,
            bonus_logits_indices,
            cu_num_draft_tokens,
            eps=self.eps,
            greedy_eps=SAMPLER_EPS,
        )
        return target_token_ids, bonus_token_ids

    def forward(
        self,
        logits: torch.Tensor,  # (num_tokens, vocab_size)
        temperatures: torch.Tensor,  # (num_tokens,)
        top_ks: (
            int | torch.Tensor | None
        ) = None,  # (num_tokens,) int32, -1 means disabled
        top_ps: (
            float | torch.Tensor | None
        ) = None,  # (num_tokens,) float32, 1.0 means disabled
        all_greedy: bool = False,  # True if all temperatures are 0 (checked on CPU)
        needs_independent_noise: bool = False,
        any_greedy: bool = True,  # False if no temperature is 0 (checked on CPU)
        num_requests: int | None = None,  # None: one row a request
    ) -> torch.Tensor:  # (num_tokens,)
        """
        Sample tokens from logits using temperature or top-k top-p filtering.

        Args:
            logits: Raw logits from model (num_tokens, vocab_size)
            temperatures: Temperature for each token (num_tokens,), pre-clamped to eps
            top_ks: Uniform CPU scalar or per-token tensor; -1 means disabled
            top_ps: Uniform CPU scalar or per-token tensor; 1.0 means disabled
            all_greedy: True if all requests use greedy sampling (checked on CPU)
            any_greedy: False if no request uses greedy sampling (checked on
                CPU); the greedy-row correction is then skipped. True (the
                default) always applies it, which is correct for any batch.
            needs_independent_noise: True when the batch contains fan-out
                siblings (SamplingParams.n>1). ORed here, once, with the
                sampler policy (``always_independent_noise``), so every
                consumer below reads one effective value and the opt-in also
                reaches callers that do not pass the argument. Adds an
                O(bs * vocab_size) allocation on the unfiltered temperature
                path.

        Returns:
            Sampled token IDs (num_tokens,)
        """
        # A step with no request has no row to sample.
        if logits.shape[0] == 0:
            return torch.empty(0, device=logits.device, dtype=torch.int32)

        # Resolve the engine-wide opt-in once: every consumer below (the
        # shared-row and per-row temperature paths, and the filtered path)
        # reads this value instead of each ORing the policy for itself.
        needs_independent_noise = (
            needs_independent_noise or self.always_independent_noise
        )

        # Every path starts here: an all-greedy batch is an argmax whatever its
        # filters. `tie="low"` is what makes this the pick `torch.argmax` made:
        # the default promises no direction among equal scores, so a tie would
        # resolve differently from one run (or TP rank) to the next. `logits` is
        # bf16 and stays bf16 -- the reduction widens each element as it reads it.
        if all_greedy:
            return topk_select(logits, 1, tie="low")[1].view(-1)

        # No Top-K Top-P parameters, perform temperature-based sampling
        if not self._needs_filtering(top_ks, top_ps):
            if self._split_v_max_rows >= logits.shape[0] and self._split_v_max_reqs >= (
                logits.shape[0] if num_requests is None else num_requests
            ):
                # ATOM_SAMPLER_SPLIT_V: the same draw split over the vocabulary,
                # greedy rows included (no `_apply_greedy_tokens` pass).
                return self._split_v_sample(
                    logits, temperatures, needs_independent_noise
                )
            if needs_independent_noise:
                return self._independent_noise_sample(logits, temperatures)
            sampled = self._temperature_sample(logits, temperatures)
            return _apply_greedy_tokens(logits, temperatures, sampled, any_greedy)

        # Apply top-k/top-p filtering
        return self._topk_topp_sample(
            logits,
            temperatures,
            top_ks,
            top_ps,
            needs_independent_noise=needs_independent_noise,
            any_greedy=any_greedy,
        )

    def _needs_filtering(
        self,
        top_ks: int | torch.Tensor | None,
        top_ps: float | torch.Tensor | None,
    ) -> bool:
        """Check if any request needs top-k or top-p filtering.

        This check is O(1) - the actual filtering check is done on CPU in
        model_runner.prepare_sample(), which passes None if no filtering needed.
        """
        return top_ks is not None or top_ps is not None

    def _temperature_sample(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
    ) -> torch.Tensor:
        """Temperature-based Gumbel-max sampling on one shared noise row.

        One fresh ``(1, vocab_size)`` row is drawn and broadcast with stride
        0, so every row of the call uses the same noise. Batches that need
        independent noise take ``_independent_noise_sample`` instead.

        The noise is materialized in torch and scored with AITER's
        ``mixed_sample_outer_exponential``. AITER's in-kernel ``mixed_sample``
        is not used here, see #2928.
        """
        num_tokens, vocab_size = logits.shape
        sampled_tokens = torch.empty(num_tokens, dtype=torch.int, device=logits.device)
        exponential = get_per_token_exponential(vocab_size, logits.device).expand(
            num_tokens, vocab_size
        )
        mixed_sample_outer_exponential(
            sampled_tokens, logits, exponential, temperatures, eps=self.eps
        )
        return sampled_tokens

    def _split_v_sample(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        needs_independent_noise: bool,
    ) -> torch.Tensor:
        """``_apply_greedy_tokens(logits, T, _temperature_sample(...))`` in two
        launches (ATOM_SAMPLER_SPLIT_V, ``sampler_split.split_sample``): the
        noise is drawn exactly as there, so the torch RNG stream is unchanged."""
        from atom.model_ops.sampler_split import split_sample

        num_tokens, vocab_size = logits.shape
        if needs_independent_noise:
            exponential = torch.empty(
                (num_tokens, vocab_size), dtype=torch.float, device=logits.device
            ).exponential_(1)
        else:
            exponential = get_per_token_exponential(vocab_size, logits.device).expand(
                num_tokens, vocab_size
            )
        if logits.stride(-1) != 1:
            logits = logits.contiguous()
        return split_sample(
            logits, exponential, temperatures, eps=self.eps, greedy_eps=SAMPLER_EPS
        )

    def _independent_noise_sample(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
    ) -> torch.Tensor:
        """Temperature-based Gumbel-max sampling on a fresh noise row per token,
        greedy rows included.

        ``forward`` takes this path for an unfiltered batch whose resolved
        ``needs_independent_noise`` is set: fan-out siblings
        (``SamplingParams.n > 1``), which would otherwise collapse onto one
        token when they share logits, the speculative bonus token and
        verification rows of a non-greedy batch, and every batch under
        ``always_independent_noise`` that is not all greedy.

        The noise is one ``(num_tokens, vocab_size)`` ``exponential_`` draw.
        AITER's ``fused_mixed_sample`` runs the race of
        ``mixed_sample_outer_exponential`` on it and the greedy override of
        ``_apply_greedy_tokens`` (rows at or below ``SAMPLER_EPS`` take the
        lowest-id argmax) in one aiter call.
        """
        num_tokens, vocab_size = logits.shape
        exponential = torch.empty(
            (num_tokens, vocab_size), dtype=torch.float, device=logits.device
        ).exponential_(1)
        return fused_mixed_sample(
            logits, exponential, temperatures, eps=self.eps, greedy_eps=SAMPLER_EPS
        )

    def _topk_topp_sample(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: int | torch.Tensor | None,
        top_ps: float | torch.Tensor | None,
        needs_independent_noise: bool = False,
        any_greedy: bool = True,
    ) -> torch.Tensor:
        """Top-K/Top-P sampling with temperature scaling.

        This path already draws per-row noise: ``torch.multinomial`` over
        ``[n, V]`` probs (the native fallback and the top-k-only branch),
        aiter's ``top_k_top_p_sampling_from_probs`` /
        ``top_p_sampling_from_probs``, or ``random_sample``'s
        ``torch.empty_like(probs).exponential_(1)``. Fan-out siblings
        therefore diverge here already, and the sampler-wide
        ``always_independent_noise`` option has nothing to change. The
        resolved flag arrives only because ``forward`` hands one value to
        every consumer; it is inert here by design, not a gap to close later.
        """
        # Per-row by construction; the resolved flag is not needed here.
        del needs_independent_noise
        # Apply temperature scaling
        # Temperatures are pre-clamped to eps in model_runner.prepare_sample()
        scaled_logits = logits / temperatures.unsqueeze(-1)
        probs = scaled_logits.softmax(dim=-1, dtype=torch.float32).contiguous()

        # model_runner.prepare_sample passes None if filtering not needed for that type
        has_topk = top_ks is not None
        has_topp = top_ps is not None

        if AITER_TOPK_TOPP_AVAILABLE:
            return self._aiter_sample(
                probs, top_ks, top_ps, has_topk, has_topp, temperatures, any_greedy
            )
        else:
            return self._native_sample(probs, top_ks, top_ps, temperatures, any_greedy)

    def _to_tensor_scalar(self, x: float | torch.Tensor | None):
        """Adapt filters to AITER's tensor/scalar arguments.

        The runner supplies uniform filters as CPU scalars, avoiding a device
        readback. Singleton tensors remain supported for existing callers.
        """
        if x is None:
            return (None, 0)
        if not isinstance(x, torch.Tensor):
            return (None, x)
        if x.numel() == 1:
            return (None, x.item())
        return (x, 0)

    def _per_row_k(
        self, top_ks: int | torch.Tensor, rows: int, device: torch.device
    ) -> torch.Tensor:
        """``top_ks`` as one int32 k per row, without a readback: a per-row k
        as is; a uniform one (a scalar, or one value) from the runner's
        published rows (`keep_ties`), which hold that same k."""
        if (
            isinstance(top_ks, torch.Tensor)
            and top_ks.shape == (rows,)
            and top_ks.dtype == torch.int32
        ):
            return top_ks
        return self._tie_k[:rows]

    def _aiter_sample(
        self,
        probs: torch.Tensor,
        top_ks: int | torch.Tensor | None,
        top_ps: float | torch.Tensor | None,
        has_topk: bool,
        has_topp: bool,
        temperatures: torch.Tensor,
        any_greedy: bool = True,
    ) -> torch.Tensor:
        """Use aiter optimized ops for top-k/top-p sampling."""
        # Convert to tensor/scalar format for aiter
        keep_ties = self.keep_top_k_ties and has_topk and has_topp
        if keep_ties:
            # A per-row k never takes the joint op's top-k-first path, which
            # keeps exactly k ids; the fused kernel keeps whole tie groups
            # (see `__init__`).
            k_tensor = self._per_row_k(top_ks, probs.shape[0], probs.device)
            k_scalar = 0
        else:
            k_tensor, k_scalar = self._to_tensor_scalar(top_ks)
        p_tensor, p_scalar = self._to_tensor_scalar(top_ps)

        if has_topk and has_topp:
            # Joint k+p path
            next_tokens = aiter_ops.top_k_top_p_sampling_from_probs(
                probs,
                None,
                k_tensor,
                k_scalar,
                p_tensor,
                p_scalar,
                deterministic=True,
            )
        elif has_topp:
            # Top-p only
            next_tokens = aiter_ops.top_p_sampling_from_probs(
                probs, None, p_tensor, p_scalar, deterministic=True
            )
        elif has_topk:
            # Top-k only: renormalize and multinomial
            renorm_probs = aiter_ops.top_k_renorm_probs(probs, k_tensor, k_scalar)
            next_tokens = torch.multinomial(renorm_probs, num_samples=1)
        else:
            # Neither - just multinomial from probs
            next_tokens = torch.multinomial(probs, num_samples=1)

        return _apply_greedy_tokens(probs, temperatures, next_tokens, any_greedy)

    def _native_sample(
        self,
        probs: torch.Tensor,
        top_ks: int | torch.Tensor | None,
        top_ps: float | torch.Tensor | None,
        temperatures: torch.Tensor,
        any_greedy: bool = True,
    ) -> torch.Tensor:
        """
        EXPERIMENTAL: Native PyTorch fallback for top-k/top-p sampling.

        This implementation has not been thoroughly tested and may produce
        different results compared to the optimized aiter implementation.
        Use aiter.ops.sampling for production workloads.
        """
        global _NATIVE_SAMPLING_WARNING_ISSUED
        if not _NATIVE_SAMPLING_WARNING_ISSUED:
            warnings.warn(
                "Using experimental native top-k/top-p sampling. "
                "Install aiter.ops.sampling for optimized performance.",
                UserWarning,
                stacklevel=2,
            )
            _NATIVE_SAMPLING_WARNING_ISSUED = True

        vocab_size = probs.shape[-1]
        device = probs.device

        # Sort probs descending
        sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
        cumsum_probs = torch.cumsum(sorted_probs, dim=-1)

        # Top-p mask: keep tokens until cumsum exceeds top_p
        # The mask keeps tokens where cumsum - current_prob <= top_p
        # (i.e., before we exceed the threshold)
        if top_ps is not None:
            p = top_ps.unsqueeze(-1) if isinstance(top_ps, torch.Tensor) else top_ps
            topp_mask = (cumsum_probs - sorted_probs) <= p
        else:
            topp_mask = torch.ones_like(sorted_probs, dtype=torch.bool)

        # Top-k mask: keep first k tokens
        if top_ks is not None:
            indices = torch.arange(vocab_size, device=device).unsqueeze(0)
            if isinstance(top_ks, torch.Tensor):
                effective_k = torch.where(top_ks == -1, vocab_size, top_ks).unsqueeze(
                    -1
                )
            else:
                effective_k = vocab_size if top_ks == -1 else top_ks
            topk_mask = indices < effective_k
        else:
            topk_mask = torch.ones_like(sorted_probs, dtype=torch.bool)

        # Combined filtering
        mask = topp_mask & topk_mask
        mask[:, 0] = True  # Always keep at least one token

        filtered_probs = sorted_probs * mask.float()
        filtered_probs = filtered_probs / filtered_probs.sum(
            dim=-1, keepdim=True
        ).clamp(min=self.eps)

        # Sample and map back to original indices
        sampled_idx = torch.multinomial(filtered_probs, num_samples=1).squeeze(-1)
        next_tokens = sorted_indices.gather(1, sampled_idx.unsqueeze(-1)).squeeze(-1)

        return _apply_greedy_tokens(probs, temperatures, next_tokens, any_greedy)

    # Legacy methods kept for reference
    def greedy_sample(
        self, logits: torch.Tensor  # (token_num, vocab_size)
    ) -> torch.Tensor:  # (token_num,)
        _, sampled_tokens = topk(logits, 1)
        return sampled_tokens.view(-1)

    def random_sample(
        self, logits: torch.Tensor  # (token_num, vocab_size)
    ) -> torch.Tensor:  # (token_num,)
        probs = softmax(logits)
        logits = probs.div_(torch.empty_like(probs).exponential_(1) + self.eps)
        _, sampled_tokens = topk(logits, 1)
        return sampled_tokens.view(-1)


def sampler_from_config(config) -> Sampler:
    """Build the runner's sampler under the engine's sampling policy.

    ``--sampler-independent-noise`` lands in ``Config.sampler_independent_noise``
    and is read here, apart from ``ModelRunner.__init__``, so the CPU test gate
    can check the option reaches the sampler without a GPU.
    """
    return Sampler(always_independent_noise=config.sampler_independent_noise)
