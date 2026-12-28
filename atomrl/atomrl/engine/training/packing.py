# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Sequence packing for efficient training with AITER flash_attn_varlen_func.

Eliminates padding waste by concatenating actual tokens from multiple sequences
into a single flat tensor and using variable-length flash attention to maintain
correct cross-sequence isolation.

Usage in training step::

    packed = pack_sequences(input_ids, attention_mask)
    with PackingContext(packed.cu_seqlens, packed.max_seqlen):
        outputs = model(input_ids=packed.input_ids,
                        position_ids=packed.position_ids,
                        attention_mask=None)
        logits = outputs.logits.squeeze(0)
        flat_lp = packed_token_log_probs(logits, packed.input_ids.squeeze(0),
                                         packed.cu_seqlens)
        log_probs = unpack_log_probs(flat_lp, packed.cu_seqlens,
                                      packed.seq_lens, input_ids.shape[1])
"""

from __future__ import annotations

import functools
import itertools
import logging
import os
from typing import NamedTuple

import torch
from torch.nn import functional as F
from typing_extensions import Self

logger = logging.getLogger(__name__)

_FP32_PACKED_SEGMENT_WARNING_THRESHOLD = 64
_warned_many_fp32_segments = False


def _warn_if_many_fp32_packed_segments(segment_count: int) -> None:
    global _warned_many_fp32_segments
    if (
        segment_count >= _FP32_PACKED_SEGMENT_WARNING_THRESHOLD
        and not _warned_many_fp32_segments
    ):
        logger.warning(
            "FP32 packed attention is using per-segment SDPA for %d segments; "
            "this preserves numerics but may incur substantial kernel-launch overhead",
            segment_count,
        )
        _warned_many_fp32_segments = True
    elif segment_count >= _FP32_PACKED_SEGMENT_WARNING_THRESHOLD:
        logger.debug(
            "FP32 packed attention continues to use per-segment SDPA for %d segments",
            segment_count,
        )


# ---------------------------------------------------------------------------
# Packing context (module-global, survives gradient checkpointing recompute)
# ---------------------------------------------------------------------------
# PyTorch's non-reentrant gradient checkpointing (use_reentrant=False)
# recomputes forward in a context where threading.local() state is NOT
# visible.  We use plain module globals instead — safe because training
# is single-threaded per process (FSDP2 uses one process per GPU).

_cu_seqlens: torch.Tensor | None = None
_max_seqlen: int = 0
_sequence_boundaries: tuple[int, ...] | None = None


def set_packing_context(cu_seqlens: torch.Tensor, max_seqlen: int) -> None:
    """Store packing metadata (used by attention patch during forward)."""
    global _cu_seqlens, _max_seqlen, _sequence_boundaries
    _cu_seqlens = cu_seqlens
    _max_seqlen = max_seqlen
    # The host copy is a device sync, and only the Qwen3.5 GDN patch reads it:
    # taken on first use, not on every packed micro-batch of every model.
    _sequence_boundaries = None


def _boundaries() -> tuple[int, ...]:
    """The packed sequence boundaries on the host (``cu_seqlens``)."""
    global _sequence_boundaries
    if _sequence_boundaries is None:
        if _cu_seqlens is None:
            return ()
        _sequence_boundaries = tuple(
            int(value) for value in _cu_seqlens.detach().cpu().tolist()
        )
    return _sequence_boundaries


def get_packing_context() -> tuple[torch.Tensor, int] | None:
    """Return (cu_seqlens, max_seqlen) or None if not in a packed forward pass."""
    if _cu_seqlens is None:
        return None
    return _cu_seqlens, _max_seqlen


def clear_packing_context() -> None:
    global _cu_seqlens, _max_seqlen, _sequence_boundaries
    _cu_seqlens = None
    _max_seqlen = 0
    _sequence_boundaries = None


class PackingContext:
    """Context manager that keeps packing metadata alive through backward.

    Must wrap both forward AND backward so that gradient checkpointing
    recomputation can see the packing state.
    """

    def __init__(self, cu_seqlens: torch.Tensor, max_seqlen: int) -> None:
        self.cu_seqlens = cu_seqlens
        self.max_seqlen = max_seqlen

    def __enter__(self) -> Self:
        set_packing_context(self.cu_seqlens, self.max_seqlen)
        return self

    def __exit__(self, *args: object) -> None:
        clear_packing_context()


def patch_qwen35_gdn_for_packing() -> None:
    """Pass packed sequence boundaries into Qwen3.5 recurrent GDN layers."""
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet
    except ImportError:
        # This transformers build has no Qwen3.5: nothing to patch, and every
        # other architecture must still construct its engine.
        return

    original = Qwen3_5GatedDeltaNet.forward
    if getattr(original, "_atomrl_packing_patch", False):
        return

    @functools.wraps(original)
    def packed_forward(self, *args, **kwargs):
        context = get_packing_context()
        if context is None or kwargs.get("cu_seq_lens_q") is not None:
            return original(self, *args, **kwargs)

        if "hidden_states" in kwargs:
            hidden_states = kwargs["hidden_states"]
            positional = False
        elif args:
            hidden_states = args[0]
            positional = True
        else:
            raise TypeError("Qwen3.5 GDN forward requires hidden_states")
        if hidden_states.shape[0] != 1:
            raise ValueError(
                "packed Qwen3.5 GDN expects batch dimension 1, got "
                f"{hidden_states.shape[0]}"
            )

        outputs = []
        for start, end in itertools.pairwise(_boundaries()):
            segment = hidden_states[:, start:end]
            segment_kwargs = dict(kwargs)
            attention_mask = segment_kwargs.get("attention_mask")
            if attention_mask is not None:
                segment_kwargs["attention_mask"] = attention_mask[:, start:end]
            if positional:
                segment_args = (segment, *args[1:])
            else:
                segment_args = args
                segment_kwargs["hidden_states"] = segment
            outputs.append(original(self, *segment_args, **segment_kwargs))
        return torch.cat(outputs, dim=1)

    packed_forward._atomrl_packing_patch = True
    Qwen3_5GatedDeltaNet.forward = packed_forward


# ---------------------------------------------------------------------------
# Pack / unpack utilities
# ---------------------------------------------------------------------------


class PackedBatch(NamedTuple):
    input_ids: torch.Tensor  # (1, total_tokens)
    position_ids: torch.Tensor  # (1, total_tokens)
    cu_seqlens: torch.Tensor  # (B+1,) int32
    seq_lens: torch.Tensor  # (B,) long
    max_seqlen: int


def pack_from_nested(
    input_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    seq_lens: torch.Tensor,
) -> PackedBatch:
    """Create a :class:`PackedBatch` from pre-packed (remove-padding) tensors.

    Unlike :func:`pack_sequences` which takes padded ``(B, S)`` inputs,
    this accepts already-concatenated tokens (e.g. from nested tensors or
    an upstream packing pass).

    Args:
        input_ids: ``(1, total_tokens)`` or ``(total_tokens,)`` already-packed tokens.
        cu_seqlens: ``(B+1,)`` int32 cumulative sequence lengths.
        seq_lens: ``(B,)`` long per-sequence actual lengths.

    Returns:
        A :class:`PackedBatch` ready for model forward + ``PackingContext``.
    """
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    total_tokens = input_ids.shape[-1]
    device = input_ids.device
    max_seqlen = int(seq_lens.max().item())

    position_ids = torch.empty(total_tokens, dtype=torch.long, device=device)
    B = seq_lens.shape[0]
    for i in range(B):
        start = int(cu_seqlens[i].item())
        sl = int(seq_lens[i].item())
        position_ids[start : start + sl] = torch.arange(sl, device=device)

    return PackedBatch(
        input_ids=input_ids,
        position_ids=position_ids.unsqueeze(0),
        cu_seqlens=cu_seqlens,
        seq_lens=seq_lens,
        max_seqlen=max_seqlen,
    )


def pack_sequences(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    tp_align: int = 1,
) -> PackedBatch:
    """Pack left-padded sequences into a contiguous flat tensor.

    Args:
        input_ids: ``(B, S)`` left-padded token IDs.
        attention_mask: ``(B, S)`` where 1 = real token, 0 = pad.
        tp_align: Pad total_tokens to a multiple of this value (TP size)
            so that sequence-parallel reduce_scatter doesn't assert.

    Returns:
        A :class:`PackedBatch` with concatenated tokens, cumulative sequence
        lengths, per-sequence position IDs, and per-sequence actual lengths.
    """
    B, S = input_ids.shape
    device = input_ids.device

    seq_lens = attention_mask.sum(dim=1).long()  # (B,)
    total_tokens = int(seq_lens.sum().item())
    max_seqlen = int(seq_lens.max().item())

    pad_len = (tp_align - total_tokens % tp_align) % tp_align
    total_padded = total_tokens + pad_len

    packed_ids = torch.zeros(total_padded, dtype=input_ids.dtype, device=device)
    position_ids = torch.zeros(total_padded, dtype=torch.long, device=device)

    cu_seqlens = torch.zeros(B + 1, dtype=torch.int32, device=device)
    cu_seqlens[1:] = torch.cumsum(seq_lens.int(), dim=0)

    offset = 0
    for i in range(B):
        sl = int(seq_lens[i].item())
        # Left-padded: actual tokens are at the right end [S-sl, S)
        packed_ids[offset : offset + sl] = input_ids[i, S - sl : S]
        position_ids[offset : offset + sl] = torch.arange(sl, device=device)
        offset += sl

    return PackedBatch(
        input_ids=packed_ids.unsqueeze(0),  # (1, total_padded)
        position_ids=position_ids.unsqueeze(0),  # (1, total_padded)
        cu_seqlens=cu_seqlens,
        seq_lens=seq_lens,
        max_seqlen=max_seqlen,
    )


@functools.cache
def _consistency_env() -> tuple[bool, int]:
    """``(ATOMRL_CONSISTENT, ATOMRL_TRAIN_VOCAB_MASK)``, read once per process.

    The trainer scores every micro-batch and runs every attention layer under one
    setting for the whole run. A test that sets either variable calls
    :func:`reset_env_cache` afterwards.
    """
    return (
        os.environ.get("ATOMRL_CONSISTENT", "0") == "1",
        int(os.environ.get("ATOMRL_TRAIN_VOCAB_MASK", "0") or 0),
    )


def reset_env_cache() -> None:
    """Forget the settings read so far; the next call reads the environment again."""
    _consistency_env.cache_clear()


def configure_sampled_logprob_vocab(vocab_size: int) -> None:
    """Configure the real vocabulary used by sampled-token log-prob scoring."""
    if (
        isinstance(vocab_size, bool)
        or not isinstance(vocab_size, int)
        or vocab_size <= 0
    ):
        raise ValueError("sampled logprob vocabulary must be a positive integer")
    os.environ["ATOMRL_TRAIN_VOCAB_MASK"] = str(vocab_size)
    reset_env_cache()


def _sampled_logprob_settings(logits_width: int) -> tuple[bool, int, bool]:
    consistent, vocab_mask = _consistency_env()
    if vocab_mask < 0 or vocab_mask > logits_width:
        raise ValueError(
            f"sampled logprob vocabulary {vocab_mask} exceeds logits width "
            f"{logits_width}"
        )
    use_masked_scoring = 0 < vocab_mask < logits_width
    return consistent, vocab_mask if use_masked_scoring else 0, use_masked_scoring


def sampled_token_log_softmax(
    logits: torch.Tensor, *, temperature: float = 1.0, owned: bool = False
) -> torch.Tensor:
    """Log-softmax with the same precision and effective vocabulary as rollout.

    ``owned``: ``logits`` is a private buffer the caller no longer needs, so a
    masked run may blank its tail in place instead of cloning it.
    """
    consistent, vocab_mask, use_masked_scoring = _sampled_logprob_settings(
        logits.shape[-1]
    )
    values = logits.float() if consistent or use_masked_scoring else logits
    if temperature != 1.0:
        values = values / temperature
    if use_masked_scoring:
        if values is logits and not owned:  # never blank the caller's logits
            values = values.clone()
        values[..., vocab_mask:] = float("-inf")
    return F.log_softmax(values, dim=-1)


def sampled_vocab_mask_from(logits_width: int) -> int:
    """First blanked column when scoring over ``logits_width`` columns, else 0."""
    return _sampled_logprob_settings(logits_width)[1]


def sampled_token_log_probs(
    logits: torch.Tensor, labels: torch.Tensor, *, temperature: float = 1.0
) -> torch.Tensor:
    """``log_softmax(logits)[labels]`` over the vocabulary rollout sampled from."""
    log_probs = sampled_token_log_softmax(logits, temperature=temperature)
    return log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)


def chunked_sampled_token_log_probs(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float = 1.0,
    chunk_rows: int = 4096,
) -> torch.Tensor:
    """``log_softmax(logits)[labels]`` over the vocabulary rollout sampled from.

    ``logits`` is ``[R, V]`` and ``labels`` ``[R]``. Differentiable (only the
    input and one log-sum-exp per row are saved, the softmax is recomputed per
    chunk in backward); a caller that does not need the gradient runs it under
    ``torch.no_grad()``. The fp32 workspace is ``chunk_rows x V`` at a time,
    where :func:`sampled_token_log_probs` upcasts and normalizes all ``R`` rows
    at once: use this for many rows. A row count up to ``chunk_rows`` is one
    chunk.
    """
    return selected_log_probs(
        logits,
        labels.unsqueeze(-1),
        vocab_size=None,
        temperature=temperature,
        chunk_rows=chunk_rows,
    ).squeeze(-1)


def packed_token_log_probs(
    logits: torch.Tensor,
    packed_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    temperature: float = 1.0,
    consume_logits: bool = False,
) -> torch.Tensor:
    """Compute per-token log-probs from packed (flat) logits.

    Performs the shifted log_softmax + gather per sequence, vectorized.

    Args:
        logits: ``(total_padded, V)`` model output (may include TP-alignment
            padding beyond ``cu_seqlens[-1]``). ``V`` must be the full vocabulary
            on this rank: the fused path calls the cross-entropy with no process
            group, so a vocab-parallel shard would be normalized over its own
            slice and give wrong log-probs without an error. The Megatron engine
            builds its model with ``parallel_output=False`` for this reason.
        packed_ids: ``(total_padded,)`` packed token IDs.
        cu_seqlens: ``(B+1,)`` cumulative sequence lengths.
        temperature: logits are divided by this before ``log_softmax``, matching
            verl's ``logits.div_(temperature)`` in ``_forward_micro_batch`` (so the
            training log-probs reflect the sampling distribution). Must be applied
            consistently to old/train/ref log-probs or the importance ratio drifts.
        consume_logits: allow the fused CUDA kernel to overwrite ``logits`` (it
            stores the gradient in the input buffer during the forward). Pass
            ``True`` only when nothing reads ``logits`` afterwards, e.g. no entropy
            is computed from it. ``False`` costs one vocab-sized copy.

    Returns:
        Flat ``(total_real_tokens - B,)`` float32 tensor of shifted log-probs.
        Each sequence *i* contributes ``sl_i - 1`` values.
    """
    total_real = int(cu_seqlens[-1].item())
    logits = logits[:total_real]
    packed_ids = packed_ids[:total_real]
    total_tokens = total_real
    device = logits.device

    # not_last[j] = True if j is NOT the last token of any sequence
    not_last = torch.ones(total_tokens, dtype=torch.bool, device=device)
    not_last[cu_seqlens[1:].long() - 1] = False

    # ATOM rollout records torch.log_softmax(logits.float()) after blanking the
    # padded lm_head tail (logits[..., true_vocab_size:] = -inf; 151669 of 151936
    # rows on Qwen3-8B). Bit-exact consistency runs take the chunked float32
    # path with the same mask. Otherwise the fused kernel is kept: it rounds
    # about 1e-6 away from the float32 reference, and a masked run blanks the
    # tail in its (private or consumable) input so the denominator matches.
    consistent, vocab_mask, use_masked_scoring = _sampled_logprob_settings(
        logits.shape[-1]
    )

    if logits.is_cuda and not consistent:
        # Fused path: AITER's Triton cross-entropy over the full (total_tokens, V)
        # buffer, the same kernel Lumen's vocab-parallel loss uses. The forward
        # computes the loss and writes dlogits into its input in place, so the
        # input is a private tensor unless the caller allows it to be consumed.
        # No log_softmax tensor is materialized, and the boundary rows are
        # dropped *after* the kernel so no second vocab-sized copy is made
        # either. Their gradient is zero because the selection below routes no
        # upstream grad to them.
        from atomrl.lumen.ops.cross_entropy import parallel_cross_entropy

        if temperature != 1.0:
            # In the logits' dtype, like verl's ``logits.div_(temperature)`` and
            # the chunked path below; already a private copy.
            kernel_input = logits / temperature
        elif consume_logits:
            kernel_input = logits
        else:
            kernel_input = logits.clone()
        if use_masked_scoring:
            kernel_input[:, vocab_mask:] = float("-inf")
        targets = torch.empty_like(packed_ids)
        targets[:-1] = packed_ids[1:]
        targets[-1] = 0  # position is dropped by not_last
        losses = parallel_cross_entropy(
            kernel_input.unsqueeze(0),  # (1, total_tokens, V)
            targets.unsqueeze(0),
            0.0,  # label_smoothing
            False,  # reduce_loss: per-token losses
            None,  # dist_process_group
            -100,  # ignore_idx
        ).squeeze(0)
        return (-losses)[not_last].float()  # (total - B,)

    # Fallback: chunked log_softmax + gather. Needs the shifted copies.
    not_first = torch.ones(total_tokens, dtype=torch.bool, device=device)
    not_first[cu_seqlens[:-1].long()] = False
    shifted_logits = logits[not_last]  # (total - B, V)
    shifted_targets = packed_ids[not_first].unsqueeze(-1)  # (total - B, 1)

    chunk_size = 4096
    lp_parts = []
    for start in range(0, shifted_logits.shape[0], chunk_size):
        end = min(start + chunk_size, shifted_logits.shape[0])
        z = shifted_logits[start:end]
        row_lp = sampled_token_log_softmax(z, temperature=temperature)
        lp_parts.append(row_lp.gather(-1, shifted_targets[start:end]).squeeze(-1))
    return torch.cat(lp_parts, dim=0).float()  # (total - B,)


@torch.no_grad()
def packed_token_entropy(
    logits: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_size: int = 1024,
    temperature: float = 1.0,
    upcast: bool = True,
) -> torch.Tensor:
    """Per-token predictive entropy for packed (flat) logits, shifted.

    Entropy at each non-last position ``H = logsumexp(z) - sum(softmax(z) * z)``,
    chunked to bound peak memory. Detached (metric only).

    Args:
        temperature: logits are divided by this before the entropy computation,
            matching verl's ``logits.div_(temperature)`` prior to
            ``entropy_from_logits`` (so the metric reflects the sampling
            distribution at the rollout temperature).
        upcast: if True (default) compute in float32; set False to compute in the
            logits' native dtype (e.g. bf16) to match verl's ``actor/entropy``,
            which is computed on the bf16 forward logits without upcasting.

    Returns a flat ``(total_tokens - B,)`` tensor aligned with
    :func:`packed_token_log_probs` output.
    """
    total_real = int(cu_seqlens[-1].item())
    logits = logits[:total_real]
    total_tokens = total_real
    device = logits.device
    not_last = torch.ones(total_tokens, dtype=torch.bool, device=device)
    not_last[cu_seqlens[1:].long() - 1] = False

    # Chunk over row slices (views) and drop the boundary rows afterwards, so no
    # vocab-sized copy of the logits is ever materialized.
    parts = []
    for start in range(0, total_tokens, chunk_size):
        end = min(start + chunk_size, total_tokens)
        z = logits[start:end]
        if upcast:
            z = z.float()
        if temperature != 1.0:
            z = z / temperature
        lse = torch.logsumexp(z, dim=-1)
        probs = torch.softmax(z, dim=-1)
        ent = lse - (probs * z).sum(dim=-1)
        parts.append(ent.float())
    if not parts:
        return torch.zeros(0, dtype=torch.float32, device=device)
    return torch.cat(parts, dim=0)[not_last]


class _SelectedLogProbs(torch.autograd.Function):
    """``log_softmax(logits / T).gather(-1, ids)`` with one LSE per row.

    Row-chunked so the fp32 workspace is ``chunk_rows x V`` at a time. Only the
    input logits (no copy) and the per-row LSE are saved; the softmax is
    recomputed per chunk in backward. Duplicate ids in a row accumulate.
    """

    @staticmethod
    def forward(ctx, logits, ids, temperature, chunk_rows, mask_from=0):
        rows = logits.shape[0]
        cdt = torch.promote_types(logits.dtype, torch.float32)
        out = torch.empty(ids.shape, dtype=cdt, device=logits.device)
        lse = torch.empty(rows, dtype=cdt, device=logits.device)
        for start in range(0, rows, chunk_rows):
            end = min(start + chunk_rows, rows)
            z = logits[start:end].to(cdt)
            if temperature != 1.0:
                z = z / temperature
            if mask_from:
                # The padded lm_head tail rollout never sampled from. ``z`` may
                # still be a view of the caller's logits.
                if temperature == 1.0 and logits.dtype == cdt:
                    z = z.clone()
                z[:, mask_from:] = float("-inf")
            lse[start:end] = torch.logsumexp(z, dim=-1)
            out[start:end] = z.gather(-1, ids[start:end]) - lse[start:end, None]
        ctx.save_for_backward(logits, ids, lse)
        ctx.temperature = temperature
        ctx.chunk_rows = chunk_rows
        ctx.mask_from = mask_from
        return out

    @staticmethod
    def backward(ctx, g_out):
        logits, ids, lse = ctx.saved_tensors
        t, chunk_rows, mask_from = ctx.temperature, ctx.chunk_rows, ctx.mask_from
        grad = torch.empty_like(logits)
        rows = logits.shape[0]
        for start in range(0, rows, chunk_rows):
            end = min(start + chunk_rows, rows)
            z = logits[start:end].to(lse.dtype)
            if t != 1.0:
                z = z / t
            if mask_from:
                if t == 1.0 and logits.dtype == lse.dtype:
                    z = z.clone()
                z[:, mask_from:] = float("-inf")
            g = g_out[start:end].to(lse.dtype)
            # d/dz_j sum_m g_m (z_{id_m} - lse) = sum_m g_m 1[j=id_m] - softmax_j sum_m g_m
            # One chunk-sized buffer: reuse z when it is already a private copy.
            owns_z = t != 1.0 or logits.dtype != lse.dtype
            gz = z.sub_(lse[start:end, None]) if owns_z else z - lse[start:end, None]
            gz.exp_().mul_(-g.sum(-1, keepdim=True))
            gz.scatter_add_(-1, ids[start:end], g)
            if t != 1.0:
                gz.div_(t)
            grad[start:end] = gz.to(grad.dtype)
        return grad, None, None, None, None


def selected_log_probs(
    logits: torch.Tensor,
    ids: torch.Tensor,
    *,
    vocab_size: int | None,
    temperature: float = 1.0,
    chunk_rows: int = 4096,
) -> torch.Tensor:
    """Log-probs ``[R, m]`` at ``ids [R, m]`` under ``softmax(logits [R, V] / T)``.

    Computed and returned in ``promote(logits.dtype, float32)`` (float32 for
    bf16/fp32 logits); the gradient has the logits dtype.

    ``ids`` are global vocab ids, so this op needs full-vocab logits -- which is why
    every Megatron engine builds ``GPTModel(parallel_output=False)``. Were one flipped
    to ``parallel_output=True``, ids would index a vocab-parallel shard and the
    log-probs would be silently wrong. ``vocab_size`` (the model's, unpadded) rules
    that out exactly: a full head is at least that wide, since Megatron pads up to a
    TP multiple, while a shard is narrower. Pass ``None`` only for a head that is
    never vocab-sharded (a Hugging Face model's).
    """
    if vocab_size is not None and logits.shape[-1] < int(vocab_size):
        raise RuntimeError(
            f"selected_log_probs got {logits.shape[-1]} logit columns for a "
            f"{int(vocab_size)}-token vocab: these logits are not full-vocab "
            "(parallel_output=True?)."
        )
    # The same effective vocabulary rollout sampled from as the other scoring
    # paths (the padded tail is blanked), whatever ``vocab_size`` checks.
    _, mask_from, _ = _sampled_logprob_settings(logits.shape[-1])
    return _SelectedLogProbs.apply(
        logits, ids.long(), float(temperature), int(chunk_rows), mask_from
    )


def pack_shifted(x: torch.Tensor, seq_lens: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`unpack_log_probs`: left-padded ``[B, S-1, ...]`` to flat
    ``(sum(seq_lens) - B, ...)`` in the packed shifted order."""
    S_m1 = x.shape[1]
    parts = [
        x[i, S_m1 - (int(sl) - 1) :] for i, sl in enumerate(seq_lens.tolist()) if sl > 1
    ]
    if not parts:
        return x.new_zeros(0, *x.shape[2:])
    return torch.cat(parts, dim=0)


def packed_selected_log_probs(
    logits: torch.Tensor,
    packed_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    head_ids: torch.Tensor,
    *,
    vocab_size: int | None,
    temperature: float = 1.0,
    chunk_rows: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sampled-token and head log-probs from packed logits, for score centering.

    Scores ``[y, H]`` against one log-sum-exp per row, so ``p_y`` and ``p_H``
    are consistent. Use this *instead of* :func:`packed_token_log_probs` when
    the head is needed: the fused cross-entropy there overwrites the logits
    buffer in backward (``inplace_backward=True``), which this op re-reads.

    Args:
        logits: ``(total_padded, V)``; rows past ``cu_seqlens[-1]`` are TP pad.
        packed_ids: ``(total_padded,)`` packed token ids.
        cu_seqlens: ``(B+1,)`` cumulative sequence lengths.
        head_ids: ``(total_real - B, k)`` head ids in packed shifted order
            (see :func:`pack_shifted`).

    Returns:
        ``(token_lp (total_real - B,), head_lp (total_real - B, k))`` (float32
        for bf16/fp32 logits), aligned with :func:`packed_token_log_probs`.
    """
    total_real = int(cu_seqlens[-1].item())
    device = logits.device
    not_last = torch.ones(total_real, dtype=torch.bool, device=device)
    not_last[cu_seqlens[1:].long() - 1] = False

    # Score every real row (a view, no vocab-sized copy) and drop each
    # sequence's last row afterwards; dropped rows get zero gradient.
    k = head_ids.shape[-1]
    ids = torch.zeros(total_real, k + 1, dtype=torch.long, device=device)
    ids[:-1, 0] = packed_ids[1:total_real]
    ids[not_last, 1:] = head_ids.to(device=device, dtype=torch.long)
    out = selected_log_probs(
        logits[:total_real],
        ids,
        temperature=temperature,
        chunk_rows=chunk_rows,
        vocab_size=vocab_size,
    )[not_last]
    return out[:, 0], out[:, 1:]


def unpack_log_probs(
    flat_lp: torch.Tensor,
    cu_seqlens: torch.Tensor,
    seq_lens: torch.Tensor,
    padded_seq_len: int,
) -> torch.Tensor:
    """Scatter packed log-probs back into left-padded ``[B, S-1]`` format.

    Args:
        flat_lp: ``(total_tokens - B,)`` from :func:`packed_token_log_probs`.
        cu_seqlens: ``(B+1,)`` cumulative sequence lengths.
        seq_lens: ``(B,)`` per-sequence actual lengths.
        padded_seq_len: ``S`` — the original padded sequence dimension.

    Returns:
        ``[B, S-1]`` tensor with log-probs placed at the correct positions
        for left-padded sequences.  Padding positions are zero.
    """
    B = seq_lens.shape[0]
    S_m1 = padded_seq_len - 1
    # Trailing dims (e.g. the score-centering head ``[.., k]``) ride along.
    result = flat_lp.new_zeros(B, S_m1, *flat_lp.shape[1:])

    # Shifted cu_seqlens: cumulative (sl - 1) for indexing into flat_lp
    shifted_lens = seq_lens - 1
    shifted_cu = torch.zeros(B + 1, dtype=torch.long, device=flat_lp.device)
    shifted_cu[1:] = torch.cumsum(shifted_lens, dim=0)

    for i in range(B):
        sl = int(seq_lens[i].item())
        if sl <= 1:
            continue
        src_start = int(shifted_cu[i].item())
        src_end = int(shifted_cu[i + 1].item())
        # Left-padded: shifted positions are [S-sl, S-1)
        dst_start = S_m1 - (sl - 1)
        result[i, dst_start : dst_start + (sl - 1)] = flat_lp[src_start:src_end]

    return result


# ---------------------------------------------------------------------------
# Varlen attention patch
# ---------------------------------------------------------------------------

_original_attn_fn = None  # saved reference to the previous sdpa function

_chunk_meta_cache: tuple | None = None
_warned_split_backward = False


def _chunk_meta(cu_seqlens: torch.Tensor, total: int):
    """Chunked causal index tensors for ``cu_seqlens``, shared by all layers of a forward.

    The key is the tensor object and its ``_version``, not its values.
    ``PackingContext`` hands every layer of a forward the same ``cu_seqlens``,
    so layers after the first hit and a new forward builds the meta once (one
    ``tolist`` sync). An in-place write bumps ``_version`` and rebuilds, with
    no device compare; comparing the values would sync every layer.
    """
    from atomrl.engine.alignment.qlen1_kernels import causal_chunk_meta

    global _chunk_meta_cache
    cached = _chunk_meta_cache
    version = cu_seqlens._version
    if (
        cached is not None
        and cached[0] is cu_seqlens
        and cached[1] == total
        and cached[3] == version
    ):
        return cached[2]
    bounds = cu_seqlens.tolist()
    meta = causal_chunk_meta(bounds, bounds, total, cu_seqlens.device)
    # Holding the tensor keeps its id unique while it is the cache key.
    _chunk_meta_cache = (cu_seqlens, total, meta, version)
    return meta


class _RowwiseAttention(torch.autograd.Function):
    """Packed causal attention with ATOM decode's q_len=1 arithmetic per row.

    The forward is ``chunked_causal_attention``, the values ATOM decode computes
    for each token over its own KV prefix. Overlapping key ranges of its chunks
    rule out the varlen backward on that launch, so the backward differentiates
    the ordinary causal varlen call on the same Q, K and V. Both compute the
    same causal softmax attention; they round differently, and rows past
    ``SPLIT_KEYS`` keys add the forward's split-KV merge to that difference.
    So the gradient is that of an equal function in exact arithmetic, not
    bit for bit the gradient of the values the forward returned.

    How far that reaches, measured on Qwen3-8B BF16 (one packed sequence per
    length, the whole parameter gradient, gfx950): against the same model on the
    standard varlen forward and backward, the relative L2 difference is 2.1%
    (cosine 0.99978) at 800 tokens and 4.6% (cosine 0.99894) at 3000 tokens, past
    ``SPLIT_KEYS``. The standard path differs from an fp32 reference by 3.2% and
    5.4% at those lengths, this one by 3.7% and 6.6%, so the extra error is
    about the size of the rounding the standard path already carries. A second
    run of the standard path is bit identical to the first at 800 tokens and
    differs by 0.5% at 3000. The forward values, and so the logprobs, are
    unaffected.

    Cost: the backward runs the ordinary varlen forward again to get the
    softmax statistics, so one attention layer does about two forwards and one
    backward. Measured on gfx950 (32 query heads, 8 KV heads, head dim 128,
    forward plus backward against plain ``flash_attn_varlen_func``): 1.1x for
    8 x 512 tokens, 1.7x for 4 x 4096, 1.9x for 2 x 8192. It applies only with
    ``ATOMRL_CONSISTENT=1``.
    """

    @staticmethod
    def forward(ctx, q, k, v, cu_seqlens, max_seqlen, softmax_scale):
        from atomrl.engine.alignment.qlen1_kernels import (
            SPLIT_KEYS,
            chunked_causal_attention,
        )

        global _warned_split_backward
        if not _warned_split_backward and int(max_seqlen) > SPLIT_KEYS:
            _warned_split_backward = True
            logger.warning(
                "ATOMRL_CONSISTENT=1 attention: a sequence of %d tokens exceeds "
                "SPLIT_KEYS=%d. The forward merges split-KV blocks as ATOM decode "
                "does; the backward differentiates standard causal varlen "
                "attention, the same function with different rounding (logged once)",
                int(max_seqlen),
                SPLIT_KEYS,
            )
        meta = _chunk_meta(cu_seqlens, q.shape[0])
        out = chunked_causal_attention(q, k, v, meta, softmax_scale)
        ctx.save_for_backward(q, k, v, cu_seqlens)
        ctx.max_seqlen = max_seqlen
        ctx.softmax_scale = softmax_scale
        return out

    @staticmethod
    def backward(ctx, grad_out):
        from aiter.ops.mha import flash_attn_varlen_func

        # Not a derivative of chunked_causal_attention: the gradient of the same
        # attention through the standard kernel (see the class docstring).
        q, k, v, cu_seqlens = ctx.saved_tensors
        with torch.enable_grad():
            q_ = q.detach().requires_grad_()
            k_ = k.detach().requires_grad_()
            v_ = v.detach().requires_grad_()
            result = flash_attn_varlen_func(
                q_,
                k_,
                v_,
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_k=cu_seqlens,
                max_seqlen_q=ctx.max_seqlen,
                max_seqlen_k=ctx.max_seqlen,
                dropout_p=0.0,
                softmax_scale=ctx.softmax_scale,
                causal=True,
                # aiter's FlashAttnVarlenFunc asserts return_lse whenever it
                # records a graph for backward, and saves the lse for it.
                return_lse=True,
            )
            out = result[0] if isinstance(result, tuple) else result
            torch.autograd.backward(out, grad_out)
        return q_.grad, k_.grad, v_.grad, None, None, None


def _varlen_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """AITER varlen flash attention wrapper for HF's attention interface.

    When a packing context is active, uses ``flash_attn_varlen_func`` with
    ``cu_seqlens`` for correct cross-sequence isolation.  Otherwise delegates
    to the original attention function (Lumen's ``flash_attn_func`` path).
    """
    ctx = get_packing_context()
    if ctx is None:
        # Not in a packed forward — use original attention path
        return _original_attn_fn(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            is_causal=is_causal,
            **kwargs,
        )

    cu_seqlens, max_seqlen = ctx

    # HF RoPE computes frequencies in FP32 and some transformers releases
    # leave Q/K/V promoted even when the model weights and residual stream are
    # BF16. AITER varlen MHA accepts FP16/BF16/FP8, not FP32. Restore the
    # projection compute dtype rather than selecting a different attention
    # implementation; casts remain differentiable and the output matches the
    # model's mixed-precision residual dtype.
    projection_weight = getattr(getattr(module, "q_proj", None), "weight", None)
    projection_dtype = getattr(projection_weight, "dtype", None)
    configured_dtype = getattr(
        getattr(module, "config", None),
        "_pre_quantization_dtype",
        None,
    ) or getattr(getattr(module, "config", None), "torch_dtype", None)
    use_torch_fp32 = False
    if query.dtype == torch.float32:
        target_dtype = (
            projection_dtype
            if projection_dtype in (torch.float16, torch.bfloat16)
            else (
                configured_dtype
                if projection_dtype is None
                and configured_dtype in (torch.float16, torch.bfloat16)
                else None
            )
        )
        if target_dtype is None:
            use_torch_fp32 = True
        else:
            query = query.to(target_dtype)
            key = key.to(target_dtype)
            value = value.to(target_dtype)

    # HF passes QKV as (B, H, S, D) where B=1 for packed input
    # Transpose to (B, S, H, D) then flatten to (total_tokens, H, D)
    B_dim, H_q, S_dim, D = query.shape
    H_k = key.shape[1]

    q = query.transpose(1, 2).reshape(-1, H_q, D)  # (total_tokens, H_q, D)
    k = key.transpose(1, 2).reshape(-1, H_k, D)  # (total_tokens, H_k, D)
    v = value.transpose(1, 2).reshape(-1, H_k, D)  # (total_tokens, H_k, D)

    softmax_scale = scaling if scaling is not None else D ** (-0.5)
    needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in [q, k, v])

    if use_torch_fp32:
        # AITER varlen MHA has no FP32 kernel. Preserve sequence boundaries by
        # applying torch SDPA to each packed segment independently instead of
        # silently mixing samples or downcasting a genuinely FP32 model.
        boundaries = cu_seqlens.detach().cpu().tolist()
        _warn_if_many_fp32_packed_segments(len(boundaries) - 1)
        pieces = []
        for start, end in itertools.pairwise(boundaries):
            q_segment = q[start:end].transpose(0, 1).unsqueeze(0)
            k_segment = k[start:end].transpose(0, 1).unsqueeze(0)
            v_segment = v[start:end].transpose(0, 1).unsqueeze(0)
            # Call the native ATen operator directly: Lumen may replace
            # ``torch.nn.functional.scaled_dot_product_attention`` process-wide,
            # which would recurse into the same unsupported FP32 AITER route.
            segment = torch.ops.aten.scaled_dot_product_attention.default(
                q_segment,
                k_segment,
                v_segment,
                None,
                dropout_p=dropout,
                is_causal=True,
                scale=softmax_scale,
                enable_gqa=H_q != H_k,
            )
            pieces.append(segment.squeeze(0).transpose(0, 1))
        attn_output = torch.cat(pieces, dim=0)
    elif _consistency_env()[0]:
        if dropout != 0.0:
            raise ValueError("ATOMRL_CONSISTENT=1 needs attention dropout 0")
        # Intentional approximation: the forward values are decode's, but the
        # backward differentiates the standard causal varlen call, an equal
        # function with different rounding, not the exact gradient of the forward
        # (see the _RowwiseAttention docstring for the measured gap).
        attn_output = _RowwiseAttention.apply(
            q, k, v, cu_seqlens, max_seqlen, softmax_scale
        )
    else:
        from aiter.ops.mha import flash_attn_varlen_func

        result = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            dropout_p=dropout,
            softmax_scale=softmax_scale,
            causal=True,
            return_lse=needs_grad,
        )
        attn_output = result[0] if isinstance(result, tuple) else result
    # Reshape back to (B, S, H_q, D) for HF
    attn_output = attn_output.view(B_dim, S_dim, H_q, D).contiguous()
    return attn_output, None


def patch_attention_for_packing() -> bool:
    """Install varlen-aware attention as the HF ``sdpa`` backend.

    Must be called AFTER Lumen's ``patch_hf_sdpa()`` so that the original
    Lumen attention function is captured and used as the fallback.

    Returns True if the patch was applied, False otherwise.
    """
    global _original_attn_fn

    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    except ImportError:
        logger.warning(
            "Cannot import ALL_ATTENTION_FUNCTIONS; packing attention patch skipped."
        )
        return False

    # Save the current sdpa function (should be Lumen's _lumen_aiter_attention_forward)
    current = ALL_ATTENTION_FUNCTIONS.get("sdpa")
    if current is _varlen_attention_forward:
        return False
    _original_attn_fn = current
    if _original_attn_fn is None:
        logger.warning(
            "No 'sdpa' attention function registered; packing patch skipped."
        )
        return False

    ALL_ATTENTION_FUNCTIONS["sdpa"] = _varlen_attention_forward
    logger.info(
        "Packing: HF sdpa attention patched -> varlen-aware (AITER flash_attn_varlen_func)"
    )
    return True
