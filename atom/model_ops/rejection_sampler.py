import torch
import triton
import triton.language as tl
from aiter import topk_select
from torch import nn

from atom.model_ops.spec_sampling.ratio_verify import (
    RatioVerifyInputs,
    _ratio_sample,
    ratio_verify_scratch,
    warmup_ratio_verify,
)
from atom.model_ops.spec_sampling.sparse_q_store import store_width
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
# rejection_sample_method. See ROCm/ATOM#555.
#
# Cache {(rates, device): conditional-rate tensor} — the kernel walks positions
# sequentially, so it needs P(accept i | accepted through i-1) rather than the
# unconditional rates the config carries.
_SYNTHETIC_COND_CACHE: dict[tuple[tuple[float, ...], torch.device], torch.Tensor] = {}
# Base seed for the per-step synthetic RNG. The forced accept/reject draw MUST be
# identical on every TP rank: sampled_tokens is broadcast from rank 0 while
# num_bonus_tokens stays local, so a per-rank torch.rand would desync the two and
# make the anchor gather read a rejected (-1) column -> the draft model then
# embeds an invalid id (HSA out-of-bounds). A dedicated device generator re-seeded
# from the step counter gives that: same Philox stream, so bit-identical uniforms
# on every rank, and isolated from whatever else consumes the global RNG.
_SYNTHETIC_RNG_BASE_SEED = 0x5EED
# One generator per device, kept alive so the draw costs a kernel and nothing else.
_SYNTHETIC_GENERATORS: dict[torch.device, torch.Generator] = {}


def _synthetic_generator(device: torch.device) -> torch.Generator:
    generator = _SYNTHETIC_GENERATORS.get(device)
    if generator is None:
        generator = torch.Generator(device=device)
        _SYNTHETIC_GENERATORS[device] = generator
    return generator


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
    draws, so a forced-length run stays comparable across all three engines.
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
    cond: list[float] = []
    prev = 1.0
    for rate in rates:
        cond.append(rate / prev if prev > 0.0 else 0.0)
        prev = rate
    tensor = torch.tensor(cond, dtype=torch.float32, device=device)
    _SYNTHETIC_COND_CACHE[key] = tensor
    return tensor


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
        # The probability-ratio verify's preallocated scratch and the logits
        # dtype it was compiled for (`arm_ratio`); None while not armed.
        self._ratio_scratch = None
        self._ratio_logits_dtype = None

    def arm_ratio(
        self,
        max_bs: int,
        num_spec_steps: int,
        vocab_size: int,
        logits_dtype: torch.dtype,
        device,
        block: bool = False,
    ) -> None:
        """Arm the probability-ratio verify for up to ``max_bs`` requests of
        ``num_spec_steps`` drafts over ``vocab_size`` ids: allocate its scratch
        before the KV cache is sized, so the budget and the profiling run see
        it and no verify allocates, and compile every variant for
        ``logits_dtype`` at the store's width (`warmup_ratio_verify`). ``block``:
        the verifies will take the block rule (`RatioVerifyInputs.block`). No
        warmup or capture forward verifies, so without this the first sampled
        verify would compile; one on logits of another dtype is refused
        (`forward`)."""
        self._ratio_scratch = ratio_verify_scratch(
            max_bs, num_spec_steps, vocab_size, device
        )
        warmup_ratio_verify(
            num_spec_steps,
            vocab_size,
            store_width(vocab_size),
            logits_dtype,
            self._ratio_scratch,
            block,
        )
        self._ratio_logits_dtype = logits_dtype

    def forward(
        self,
        metadata: SpecDecodeMetadata,
        # [num_tokens, vocab_size]
        target_logits: torch.Tensor,
        # [batch_size, 1]
        bonus_token_ids: torch.Tensor,
        *,
        target_token_ids: torch.Tensor | None = None,
        # The drafter's probability-ratio inputs (`DSparkLossless.verify_inputs`);
        # None selects exact match.
        ratio: RatioVerifyInputs | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Ensure target_logits is contiguous. For greedy sampling, we can use
        # logits directly (argmax is the same for logits and probs), but we
        # need to ensure it's contiguous to satisfy the assertion in rejection_sample.
        target_logits = target_logits.contiguous()
        if ratio is not None:
            if target_logits.dtype != self._ratio_logits_dtype:
                # The kernels were compiled for another logits dtype (or not at
                # all); this verify would JIT them mid-serving while the TP/DP
                # peers wait.
                raise RuntimeError(
                    f"ratio verify was warmed up for {self._ratio_logits_dtype} "
                    f"logits but the LM head emits {target_logits.dtype}"
                )
            # The verify carves its partials out of the scratch this sampler
            # owns (`arm_ratio`).
            ratio = ratio._replace(scratch=self._ratio_scratch)

        output_token_ids = rejection_sample(
            metadata.input_ids,
            metadata.target_logits_indices,
            # metadata.num_draft_tokens_np,
            metadata.num_spec_steps,
            metadata.cu_num_draft_tokens,
            ratio,
            target_logits,
            bonus_token_ids,
            metadata.bonus_logits_indices,
            synthetic_acceptance_rates=self.synthetic_acceptance_rates,
            synthetic_step=self._synthetic_step,
            target_token_ids=target_token_ids,
        )
        if self.synthetic_acceptance_rates is not None:
            self._synthetic_step += 1
        return output_token_ids

    def forward_row_ids(
        self, metadata: SpecDecodeMetadata, row_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``forward`` of an all-greedy exact-match (or synthetic) verify from
        the greedy id of every logits row (``row_ids`` [rows] int32): a
        target's argmax and a request's bonus are its row's id, read through
        ``target_logits_indices`` / ``bonus_logits_indices`` -- the ids
        ``forward`` takes off the gathered rows, without the logits."""
        assert RELAXED_TOP_N <= 1
        output_token_ids = rejection_sample(
            metadata.input_ids,
            metadata.target_logits_indices,
            metadata.num_spec_steps,
            metadata.cu_num_draft_tokens,
            None,
            None,
            None,
            metadata.bonus_logits_indices,
            synthetic_acceptance_rates=self.synthetic_acceptance_rates,
            synthetic_step=self._synthetic_step,
            row_ids=row_ids,
        )
        if self.synthetic_acceptance_rates is not None:
            self._synthetic_step += 1
        return output_token_ids


def rejection_sample(
    # the step's input ids; draft r is input_ids[target_logits_indices[r] + 1]
    input_ids: torch.Tensor,
    # [num_tokens] -- the row of the step's logits each target_logits row is
    target_logits_indices: torch.Tensor,
    # # [batch_size]
    # num_draft_tokens: list[int],
    num_spec_steps: int,
    # [batch_size]
    cu_num_draft_tokens: torch.Tensor,
    # The probability-ratio inputs (`ratio_verify.RatioVerifyInputs`), or
    # None, which keeps the exact-match acceptance below.
    ratio: RatioVerifyInputs | None,
    # [num_tokens, vocab_size] raw target logits
    target_logits: torch.Tensor,
    # [batch_size, 1]
    bonus_token_ids: torch.Tensor,
    # [batch_size] -- each request's last row, the one its bonus is sampled at
    bonus_logits_indices: torch.Tensor,
    # Debug override: per-position unconditional acceptance rates, one entry per
    # speculative position (None => normal draft/target path).
    synthetic_acceptance_rates: tuple[float, ...] | None = None,
    # Per-step seed for the (rank-consistent) synthetic RNG; ignored otherwise.
    synthetic_step: int = 0,
    target_token_ids: torch.Tensor | None = None,
    # [rows] int32: the greedy id of every logits row, in place of
    # target_logits and bonus_token_ids (None then): exact match or synthetic
    # only (`RejectionSampler.forward_row_ids`)
    row_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert input_ids.ndim == 1 and target_logits_indices.ndim == 1
    assert cu_num_draft_tokens.ndim == 1

    batch_size = len(cu_num_draft_tokens)
    num_tokens = target_logits_indices.shape[0]
    assert input_ids.is_contiguous() and target_logits_indices.is_contiguous()
    if row_ids is not None:
        assert ratio is None and target_token_ids is None and RELAXED_TOP_N <= 1
        assert row_ids.dtype == torch.int32 and row_ids.is_contiguous()
        assert bonus_logits_indices.is_contiguous()
        device = row_ids.device
        # the kernels read a row's id where they read the gathered argmax
        target_logits = None
        target_argmax = bonus_token_ids = row_ids
    else:
        assert target_logits.ndim == 2
        vocab_size = target_logits.shape[-1]
        device = target_logits.device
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
    verdict = torch.empty((3, batch_size), dtype=torch.int32, device=device)

    if synthetic_acceptance_rates is not None:
        # Synthetic path: force a target acceptance length independent of the
        # real draft/target agreement. Draft tokens are accepted with the
        # configured per-position probability; on the first rejection we emit the
        # target argmax as the correction token and stop (same output layout /
        # num_bonus_tokens semantics as the greedy path).
        cond_rates = _get_synthetic_cond_rates(synthetic_acceptance_rates, device)
        if row_ids is None:
            _, target_argmax = topk_select(target_logits, 1, tie="low")
            target_argmax = target_argmax.view(-1)
        # Rank-consistent uniforms: a dedicated device generator re-seeded from the
        # step counter draws the same Philox stream on every TP rank / GPU, so the
        # accept/reject pattern — and hence num_bonus_tokens — matches the
        # broadcast sampled_tokens. A per-rank unseeded torch.rand would desync
        # them and make the anchor gather read a -1 column (draft embeds an
        # invalid id -> crash).
        #
        # These stay on the device on purpose. Drawing on the host and copying in
        # costs a pageable H2D, which PyTorch issues as memcpy + stream sync: the
        # caller then blocks until the whole target forward has drained, right
        # between verify and propose, so the draft model's kernels cannot be
        # dispatched while the target is still running.
        generator = _synthetic_generator(device)
        generator.manual_seed(_SYNTHETIC_RNG_BASE_SEED + int(synthetic_step))
        uniform = torch.rand(
            num_tokens, dtype=torch.float32, device=device, generator=generator
        )
        rejection_synthetic_sample_kernel[(batch_size,)](
            output_token_ids,
            verdict,
            cu_num_draft_tokens,
            input_ids,
            target_logits_indices,
            target_argmax,
            bonus_token_ids,
            bonus_logits_indices,
            uniform,
            cond_rates,
            num_spec_steps,
            ROW_IDS=row_ids is not None,
            num_warps=1,
        )
    elif ratio is not None:
        # Probability-ratio path: accept with `u * q < p` against the q the
        # draft actually drew from, instead of requiring equality with the
        # target's own draw. Same output distribution, higher acceptance.
        # Its kernels read these through raw pointers at unit stride too: a
        # strided view would verify, and emit, other rows' tokens.
        assert cu_num_draft_tokens.is_contiguous()
        assert bonus_logits_indices.is_contiguous()
        _ratio_sample(
            output_token_ids,
            verdict,
            cu_num_draft_tokens,
            input_ids,
            target_logits_indices,
            target_logits,
            ratio,
            bonus_token_ids,
            bonus_logits_indices,
            num_spec_steps,
        )
    elif target_token_ids is not None or RELAXED_TOP_N <= 1:
        # Match the actual target draw for stochastic requests; greedy requests
        # take the target argmax and must match it exactly. The prefix kernel
        # needs only token IDs. `topk_select`, not `.argmax`: the tie rule
        # above is what keeps the accept/reject pattern equal across TP ranks.
        if target_token_ids is not None:
            target_argmax = target_token_ids
        elif row_ids is None:
            _, target_argmax = topk_select(target_logits, 1, tie="low")
            target_argmax = target_argmax.view(-1)
        rejection_greedy_sample_kernel[(batch_size,)](
            output_token_ids,
            verdict,
            cu_num_draft_tokens,
            input_ids,
            target_logits_indices,
            target_argmax,
            bonus_token_ids,
            bonus_logits_indices,
            num_spec_steps,
            ROW_IDS=row_ids is not None,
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
        # 64-256 rows of three vocabularies: the id set per row is identical
        # every time and the values are bitwise equal, so `valid_mask` and the
        # kernel's membership test are unaffected; slot 0, which the kernel
        # emits as the correction token, moved on 2 rows of 256 and in both the
        # two ids held the same probability. Rank-consistent either way, since
        # `tie="low"` leaves only backends whose answer is a function of the row.
        topn_probs, topn_ids = topk_select(
            probs, RELAXED_TOP_N, sorted=True, tie="low", return_value=True
        )

        top1_probs = topn_probs[:, 0:1]
        valid_mask = topn_probs >= (top1_probs - RELAXED_DELTA)
        topn_ids[~valid_mask] = -1
        topn_ids = topn_ids.contiguous()

        rejection_relaxed_sample_kernel[(batch_size,)](
            output_token_ids,
            verdict,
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

    return output_token_ids, verdict


@triton.jit
def _target_argmax_id(target_argmax_ptr, target_logits_indices_ptr, r, ROW_IDS):
    """Target r's argmax: its own entry, or (``ROW_IDS``) its logits row's id."""
    if ROW_IDS:
        return tl.load(target_argmax_ptr + tl.load(target_logits_indices_ptr + r))
    return tl.load(target_argmax_ptr + r)


@triton.jit
def _bonus_ids_ptr(bonus_token_ids_ptr, bonus_logits_indices_ptr, req_idx, ROW_IDS):
    """Where ``_finish_request`` (reading at ``+ req_idx``) finds request
    req_idx's bonus: its entry, or (``ROW_IDS``) its bonus row's id."""
    if ROW_IDS:
        brow = tl.load(bonus_logits_indices_ptr + req_idx)
        return bonus_token_ids_ptr + brow - req_idx
    return bonus_token_ids_ptr


@triton.jit(do_not_specialize=["num_spec_steps"])
# TODO use the same sampler as main model
def rejection_greedy_sample_kernel(
    output_token_ids_ptr,  # [batch_size, num_spec_steps + 1]
    verdict_ptr,  # [3, batch_size]: accepted drafts, rejected, anchor row
    cu_num_draft_tokens_ptr,  # [batch_size]
    input_ids_ptr,  # the step's input ids
    target_logits_indices_ptr,  # [num_tokens]
    target_argmax_ptr,  # [num_tokens], or (ROW_IDS) every logits row's id
    bonus_token_ids_ptr,  # [batch_size], or (ROW_IDS) every logits row's id
    bonus_logits_indices_ptr,  # [batch_size]
    num_spec_steps,
    ROW_IDS: tl.constexpr = False,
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
            target_argmax_id = _target_argmax_id(
                target_argmax_ptr, target_logits_indices_ptr, start_idx + pos, ROW_IDS
            )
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
        verdict_ptr,
        _bonus_ids_ptr(bonus_token_ids_ptr, bonus_logits_indices_ptr, req_idx, ROW_IDS),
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
    verdict_ptr,  # [3, batch_size]: accepted drafts, rejected, anchor row
    cu_num_draft_tokens_ptr,  # [batch_size]
    input_ids_ptr,  # the step's input ids
    target_logits_indices_ptr,  # [num_tokens]
    target_argmax_ptr,  # [num_tokens], or (ROW_IDS) every logits row's id
    bonus_token_ids_ptr,  # [batch_size], or (ROW_IDS) every logits row's id
    bonus_logits_indices_ptr,  # [batch_size]
    uniform_ptr,  # [num_tokens] — per-position U(0, 1) samples
    cond_rates_ptr,  # [num_spec_steps] — P(accept pos | accepted through pos-1)
    num_spec_steps,
    ROW_IDS: tl.constexpr = False,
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
                output_id = _target_argmax_id(
                    target_argmax_ptr, target_logits_indices_ptr, start_idx + pos,
                    ROW_IDS,
                )  # fmt: skip
                output_id = tl.cast(output_id, tl.int32)
                rejected = True
            num_bonus_token += 1
        tl.store(
            output_token_ids_ptr + req_idx * (num_spec_steps + 1) + pos,
            output_id,
        )

    _finish_request(
        output_token_ids_ptr,
        verdict_ptr,
        _bonus_ids_ptr(bonus_token_ids_ptr, bonus_logits_indices_ptr, req_idx, ROW_IDS),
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
    verdict_ptr,  # [3, batch_size]: accepted drafts, rejected, anchor row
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
        verdict_ptr,
        bonus_token_ids_ptr,
        bonus_logits_indices_ptr,
        req_idx,
        num_draft_tokens,
        num_bonus_token,
        rejected,
        num_spec_steps,
    )
