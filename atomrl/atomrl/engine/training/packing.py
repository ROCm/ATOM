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

import itertools
import logging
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


# Flash-Attention's Triton cross-entropy, the same kernel verl reaches through
# `logprobs_from_logits`. It fuses log_softmax + gather and supports an in-place
# backward, so per-token log-probs cost no extra vocab-sized allocation.
try:
    from flash_attn.ops.triton.cross_entropy import (
        cross_entropy_loss as _FUSED_CROSS_ENTROPY,
    )
except ImportError:  # fall back to chunked log_softmax + gather
    _FUSED_CROSS_ENTROPY = None

# ---------------------------------------------------------------------------
# Packing context (module-global, survives gradient checkpointing recompute)
# ---------------------------------------------------------------------------
# PyTorch's non-reentrant gradient checkpointing (use_reentrant=False)
# recomputes forward in a context where threading.local() state is NOT
# visible.  We use plain module globals instead — safe because training
# is single-threaded per process (FSDP2 uses one process per GPU).

_cu_seqlens: torch.Tensor | None = None
_max_seqlen: int = 0


def set_packing_context(cu_seqlens: torch.Tensor, max_seqlen: int) -> None:
    """Store packing metadata (used by attention patch during forward)."""
    global _cu_seqlens, _max_seqlen
    _cu_seqlens = cu_seqlens
    _max_seqlen = max_seqlen


def get_packing_context() -> tuple[torch.Tensor, int] | None:
    """Return (cu_seqlens, max_seqlen) or None if not in a packed forward pass."""
    if _cu_seqlens is None:
        return None
    return _cu_seqlens, _max_seqlen


def clear_packing_context() -> None:
    global _cu_seqlens, _max_seqlen
    _cu_seqlens = None
    _max_seqlen = 0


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


def packed_token_log_probs(
    logits: torch.Tensor,
    packed_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Compute per-token log-probs from packed (flat) logits.

    Performs the shifted log_softmax + gather per sequence, vectorized.

    Args:
        logits: ``(total_padded, V)`` model output (may include TP-alignment
            padding beyond ``cu_seqlens[-1]``).
        packed_ids: ``(total_padded,)`` packed token IDs.
        cu_seqlens: ``(B+1,)`` cumulative sequence lengths.
        temperature: logits are divided by this before ``log_softmax``, matching
            verl's ``logits.div_(temperature)`` in ``_forward_micro_batch`` (so the
            training log-probs reflect the sampling distribution). Must be applied
            consistently to old/train/ref log-probs or the importance ratio drifts.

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

    if _FUSED_CROSS_ENTROPY is not None and logits.is_cuda:
        # Fused path: one Triton kernel over the full (total_tokens, V) buffer,
        # with the backward writing dlogits in place. Never materializes a
        # log_softmax tensor, and the boundary rows are dropped *after* the
        # kernel so no second vocab-sized copy is made either. Their gradient is
        # zero because the selection below routes no upstream grad to them.
        targets = torch.empty_like(packed_ids)
        targets[:-1] = packed_ids[1:]
        targets[-1] = 0  # position is dropped by not_last
        losses, _ = _FUSED_CROSS_ENTROPY(
            logits if logits.is_contiguous() else logits.contiguous(),
            targets,
            logit_scale=(1.0 / temperature) if temperature != 1.0 else 1.0,
            inplace_backward=True,
        )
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
        if temperature != 1.0:
            z = z / temperature
        row_lp = F.log_softmax(z, dim=-1)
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
    def forward(ctx, logits, ids, temperature, chunk_rows):
        rows = logits.shape[0]
        cdt = torch.promote_types(logits.dtype, torch.float32)
        out = torch.empty(ids.shape, dtype=cdt, device=logits.device)
        lse = torch.empty(rows, dtype=cdt, device=logits.device)
        for start in range(0, rows, chunk_rows):
            end = min(start + chunk_rows, rows)
            z = logits[start:end].to(cdt)
            if temperature != 1.0:
                z = z / temperature
            lse[start:end] = torch.logsumexp(z, dim=-1)
            out[start:end] = z.gather(-1, ids[start:end]) - lse[start:end, None]
        ctx.save_for_backward(logits, ids, lse)
        ctx.temperature = temperature
        ctx.chunk_rows = chunk_rows
        return out

    @staticmethod
    def backward(ctx, g_out):
        logits, ids, lse = ctx.saved_tensors
        t, chunk_rows = ctx.temperature, ctx.chunk_rows
        grad = torch.empty_like(logits)
        rows = logits.shape[0]
        for start in range(0, rows, chunk_rows):
            end = min(start + chunk_rows, rows)
            z = logits[start:end].to(lse.dtype)
            if t != 1.0:
                z = z / t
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
        return grad, None, None, None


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
    return _SelectedLogProbs.apply(
        logits, ids.long(), float(temperature), int(chunk_rows)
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
    _original_attn_fn = ALL_ATTENTION_FUNCTIONS.get("sdpa")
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
