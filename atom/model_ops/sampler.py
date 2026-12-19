# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2025 ATOM Project Contributors

import warnings

import torch
from aiter import mixed_sample_outer_exponential, spec_verify_pick, topk_select
from aiter.ops.triton.fusions.fused_mixed_sample import fused_mixed_sample
from aiter.ops.triton.softmax import softmax
from aiter.ops.triton.topk import topk
from torch import nn

from atom.model_ops.v4_kernels.fused_sampler_gfx1250 import (
    can_use_zero_mat_sampler,
    zero_mat_online_softmax_sample,
)
from atom.sampling_params import SAMPLER_EPS, is_greedy
from atom.utils import envs

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    _TRITON_AVAILABLE = False

if _TRITON_AVAILABLE:

    @triton.jit
    def _fused_temp_softmax_fp32_kernel(
        logits_ptr,
        temp_ptr,
        probs_ptr,
        stride_l,
        stride_p,
        V,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        t = tl.load(temp_ptr + row)
        inv_t = 1.0 / t
        m = -float("inf")
        d = 0.0
        for start in range(0, V, BLOCK_V):
            cols = start + tl.arange(0, BLOCK_V)
            mask = cols < V
            x = (
                tl.load(
                    logits_ptr + row * stride_l + cols,
                    mask=mask,
                    other=-float("inf"),
                ).to(tl.float32)
                * inv_t
            )
            m_new = tl.maximum(m, tl.max(x, axis=0))
            scale = tl.where(m == m_new, 1.0, tl.exp(m - m_new))
            p_tile = tl.where(mask & (x > -float("inf")), tl.exp(x - m_new), 0.0)
            d = d * scale + tl.sum(p_tile, axis=0)
            m = m_new
        inv_d = tl.where(d > 0.0, 1.0 / d, 0.0)
        for start in range(0, V, BLOCK_V):
            cols = start + tl.arange(0, BLOCK_V)
            mask = cols < V
            x = (
                tl.load(
                    logits_ptr + row * stride_l + cols,
                    mask=mask,
                    other=-float("inf"),
                ).to(tl.float32)
                * inv_t
            )
            p = tl.where(mask & (x > -float("inf")), tl.exp(x - m) * inv_d, 0.0)
            tl.store(probs_ptr + row * stride_p + cols, p, mask=mask)


def _can_use_fused_temp_softmax(
    logits: torch.Tensor, temperatures: torch.Tensor
) -> bool:
    return (
        _TRITON_AVAILABLE
        and envs.ATOM_FUSED_TEMP_SOFTMAX
        and logits.is_cuda
        and logits.dim() == 2
        and logits.stride(1) == 1
        and logits.dtype == torch.bfloat16
        and temperatures.is_cuda
        and temperatures.dim() == 1
        and temperatures.shape[0] == logits.shape[0]
        and temperatures.is_contiguous()
    )


def _fused_temp_softmax_config(vocab_size: int) -> tuple[int, int, int]:
    """Select (BLOCK_V, num_warps, num_stages) scaled to vocab_size."""
    if vocab_size <= 2048:
        return 2048, 4, 2
    if vocab_size <= 8192:
        return 8192, 8, 2
    return 16384, 16, 2


def _fused_temp_softmax_fp32(
    logits: torch.Tensor, temperatures: torch.Tensor
) -> torch.Tensor:
    probs = torch.empty(logits.shape, dtype=torch.float32, device=logits.device)
    if logits.shape[0] == 0:
        return probs
    block_v, num_warps, num_stages = _fused_temp_softmax_config(logits.shape[1])
    _fused_temp_softmax_fp32_kernel[(logits.shape[0],)](
        logits,
        temperatures,
        probs,
        logits.stride(0),
        probs.stride(0),
        logits.shape[1],
        BLOCK_V=block_v,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return probs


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


def _apply_greedy_tokens(
    probs: torch.Tensor,
    temperatures: torch.Tensor,
    next_tokens: torch.Tensor,
    any_greedy: bool = True,
) -> torch.Tensor:
    """Keep token selection on the device, with a fixed-size int32 result.

    A Python test of ``greedy_mask.any()`` waits for the GPU. Boolean indexing
    also needs a data-dependent output size. Reduce all tokens and select with
    ``where`` so neither operation needs to read the mask back on the CPU.
    ``tie="low"`` preserves argmax's lowest-token-ID tie breaking.

    A greedy token is one at or below ``SAMPLER_EPS``: the runner clamps every
    temperature to it before the sampler sees them (``prepare_sample``), so a
    requested 0 never arrives as 0.

    ``any_greedy`` is the caller's host-side answer to "does any token ask for
    greedy?" (the runner reads it off the scheduled batch's temperatures, which
    are already on the CPU). When no token does, the argmax over the whole
    vocabulary and the select are skipped and the sampled tokens are returned
    as they are; every token would have kept its sampled id anyway.
    """
    if not any_greedy:
        return next_tokens.view(-1).to(torch.int)
    greedy_tokens = topk_select(probs, 1, tie="low")[1].view(-1)
    return torch.where(
        is_greedy(temperatures), greedy_tokens, next_tokens.view(-1).to(torch.int)
    )


def get_per_token_exponential(vocab_size: int, device) -> torch.Tensor:
    """Returns a tensor of shape (1, vocab_size) filled with exponential random values.

    A fresh noise row is sampled on every call.  The shared-noise temperature
    path broadcasts it with stride 0, so every token sampled in that call uses
    the same values.
    """
    return torch.empty((1, vocab_size), dtype=torch.float, device=device).exponential_(
        1
    )


class Sampler(nn.Module):

    def __init__(self, *, always_independent_noise: bool = False):
        """
        Args:
            always_independent_noise: Use per-token exponential noise for
                unfiltered stochastic sampling even when the caller does not
                request it (``--sampler-independent-noise``). ``forward`` ORs
                it into the per-call request once, so every consumer reads one
                effective value. False preserves the shared-noise-row policy.
                The top-k/top-p path already samples per-token noise, so the
                option is
                inert there by design (not a gap to close), and all-greedy
                batches never sample noise.
        """
        super().__init__()
        self.eps = SAMPLER_EPS
        self.always_independent_noise = always_independent_noise
        # Keep a tie group at the top-k cut whole (`keep_ties`); off unless
        # lossless sampling arms.
        self.keep_top_k_ties = False
        self._tie_k = None

    def keep_ties(self, per_token_k: torch.Tensor) -> None:
        """Keep a tie group at the top-k cut whole, as every aiter path but
        one does: for a scalar top-k (small k, large vocab) with a top-p,
        aiter's joint op selects exactly k ids first, splitting such a group,
        while the ratio verify's p_f keeps it whole. Called once lossless
        sampling arms (aiter's ops only: it does not arm on the native
        fallback, which keeps exactly k). ``per_token_k`` is the runner's
        published per-token top-k (`ModelRunner.prepare_sample` writes every
        token of it while armed): a uniform k's scalar is read from it, so no
        sampling allocates."""
        self.keep_top_k_ties = True
        self._tie_k = per_token_k

    def sample_verification_tokens(
        self,
        logits: torch.Tensor,
        cu_num_draft_tokens: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: int | torch.Tensor | None,
        top_ps: float | torch.Tensor | None,
        any_greedy: bool = True,
    ) -> torch.Tensor:
        """Sample each draft-conditioned target token with independent noise.

        Accepting a draft when it matches this sample and stopping at the first
        mismatch preserves the target distribution. Sharing noise across tokens
        would condition later samples on earlier acceptance decisions.
        """
        num_tokens = logits.shape[0]
        if num_tokens == 0:
            return torch.empty(0, device=logits.device, dtype=torch.int32)
        request_indices = torch.searchsorted(
            cu_num_draft_tokens,
            torch.arange(
                num_tokens, device=logits.device, dtype=cu_num_draft_tokens.dtype
            ),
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
        )

    def fuses_verify_picks(
        self,
        top_ks: int | torch.Tensor | None,
        top_ps: float | torch.Tensor | None,
    ) -> bool:
        """Whether ``verify_picks`` makes a sampled verify step's picks: the
        unfiltered temperature path, which is the only one it implements.
        The caller adds what the sampler cannot see (an all-greedy batch, a
        lossless ratio verify, no verification tokens). A constrained step's
        logits are masked in place before it, its picks read them as any
        other step's."""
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

        The noise is the two calls' own samples, in their order: one
        ``(num_tokens, vocab_size)`` ``exponential_(1)`` over the verification
        tokens, then one ``(batch_size, vocab_size)``.
        ``aiter.spec_verify_pick`` reads each token's logits where they lie in
        ``logits`` (no ``index_select``), gives a verification token its
        request's temperature, and picks the lowest-id argmax on tokens at or
        below ``SAMPLER_EPS`` and the race of ``mixed_sample_outer_exponential``
        on the others. That race scales by ``1/T`` before subtracting the
        token's max, where ``fused_mixed_sample`` subtracts first, so on the same noise
        the two can pick different tokens on a near tie at small ``T``: the
        law sampled is the same, the tokens are not bit for bit those of the
        two-call path.
        """
        num_tokens = target_logits_indices.numel()
        batch_size = bonus_logits_indices.numel()
        vocab_size, device = logits.shape[1], logits.device
        noise_target = torch.empty(
            (num_tokens, vocab_size), dtype=torch.float, device=device
        ).exponential_(1)
        noise_bonus = torch.empty(
            (batch_size, vocab_size), dtype=torch.float, device=device
        ).exponential_(1)
        target_token_ids = torch.empty(num_tokens, dtype=torch.int32, device=device)
        bonus_token_ids = torch.empty(batch_size, dtype=torch.int32, device=device)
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
        logits: torch.Tensor,  # (num_tokens, num_vocab_shards, vocab_shard_size)
        temperatures: torch.Tensor,  # (num_tokens,)
        top_ks: (
            int | torch.Tensor | None
        ) = None,  # (num_tokens,) int32, 0 and below mean disabled
        top_ps: (
            float | torch.Tensor | None
        ) = None,  # (num_tokens,) float32, 1.0 means disabled
        all_greedy: bool = False,  # True if all temperatures are 0 (checked on CPU)
        needs_independent_noise: bool = False,
        any_greedy: bool = True,  # False if no temperature is 0 (checked on CPU)
    ) -> torch.Tensor:  # (num_tokens,)
        """
        Sample tokens from logits using temperature or top-k top-p filtering.

        Args:
            logits: Raw logits from model (num_tokens, num_vocab_shards,
                vocab_shard_size), as the LM head lays them
                (`ParallelLMHead.forward`); sampled as (num_tokens,
                vocab_size), a copy where a token's logits are more than one
                vocab shard
            temperatures: Temperature for each token (num_tokens,), pre-clamped to eps
            top_ks: Uniform CPU scalar or per-token tensor; 0 and below mean disabled
            top_ps: Uniform CPU scalar or per-token tensor; 1.0 means disabled
            all_greedy: True if all requests use greedy sampling (checked on CPU)
            any_greedy: False if no request uses greedy sampling (checked on
                CPU); the greedy-token correction is then skipped. True (the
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
        # A step with no request has no token to sample.
        if logits.shape[0] == 0:
            return torch.empty(0, device=logits.device, dtype=torch.int32)
        logits = logits.reshape(logits.shape[0], -1)

        # Resolve the engine-wide opt-in once: every consumer below (the
        # shared-noise and per-token-noise temperature paths, and the filtered
        # path)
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

        One fresh ``(1, vocab_size)`` row is sampled and broadcast with stride
        0, so every token of the call uses the same noise. Batches that need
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

    def _independent_noise_sample(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
    ) -> torch.Tensor:
        """Temperature-based Gumbel-max sampling on a fresh noise row per token,
        greedy tokens included.

        ``forward`` takes this path for an unfiltered batch whose resolved
        ``needs_independent_noise`` is set: fan-out siblings
        (``SamplingParams.n > 1``), which would otherwise collapse onto one
        token when they share logits, the speculative bonus token and
        verification tokens of a non-greedy batch, and every batch under
        ``always_independent_noise`` that is not all greedy.

        The noise is one ``(num_tokens, vocab_size)`` ``exponential_`` sample.
        AITER's ``fused_mixed_sample`` runs the race of
        ``mixed_sample_outer_exponential`` on it and the greedy override of
        ``_apply_greedy_tokens`` (tokens at or below ``SAMPLER_EPS`` take the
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

        This path already samples per-token noise: ``torch.multinomial`` over
        ``(num_tokens, vocab_size)`` probs (the native fallback and the top-k-only branch),
        aiter's ``top_k_top_p_sampling_from_probs`` /
        ``top_p_sampling_from_probs``, or ``random_sample``'s
        ``torch.empty_like(probs).exponential_(1)``. Fan-out siblings
        therefore diverge here already, and the sampler-wide
        ``always_independent_noise`` option has nothing to change. The
        resolved flag arrives only because ``forward`` hands one value to
        every consumer; it is inert here by design, not a gap to close later.
        """
        # Per-token by construction; the resolved flag is not needed here.
        del needs_independent_noise

        # Capability-gated zero-materialization 1-pass online-softmax +
        # Top-K/Top-P sampler (currently gfx1250, V=129280, BF16 contiguous).
        if can_use_zero_mat_sampler(
            logits,
            temperatures,
            top_ks,
            top_ps,
            keep_top_k_ties=self.keep_top_k_ties,
        ):
            sampled = zero_mat_online_softmax_sample(
                logits,
                temperatures,
                top_ks,
                top_ps,
                greedy_eps=self.eps,
            )
            if sampled is not None:
                return sampled

        # Apply temperature scaling + FP32 softmax.
        # Temperatures are pre-clamped to eps in model_runner.prepare_sample().
        if _can_use_fused_temp_softmax(logits, temperatures):
            probs = _fused_temp_softmax_fp32(logits, temperatures.to(torch.float32))
        else:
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

    def _per_token_k(
        self, top_ks: int | torch.Tensor, num_tokens: int, device: torch.device
    ) -> torch.Tensor:
        """``top_ks`` as one int32 k per token, without a readback: a
        per-token k as is; a uniform one (a scalar, or one value) from the
        runner's published per-token k (`keep_ties`), which holds that same
        k."""
        if (
            isinstance(top_ks, torch.Tensor)
            and top_ks.shape == (num_tokens,)
            and top_ks.dtype == torch.int32
        ):
            return top_ks
        return self._tie_k[:num_tokens]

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
            # A per-token k never takes the joint op's top-k-first path, which
            # keeps exactly k ids; the fused kernel keeps whole tie groups
            # (see `__init__`).
            k_tensor = self._per_token_k(top_ks, probs.shape[0], probs.device)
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
                effective_k = torch.where(top_ks <= 0, vocab_size, top_ks).unsqueeze(-1)
            else:
                effective_k = vocab_size if top_ks <= 0 else top_ks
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
