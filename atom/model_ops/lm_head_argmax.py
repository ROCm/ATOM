# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
import torch
import triton
import triton.language as tl
from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.ops.triton.utils.fast_launch import fast_launch

# Cap the vector width; larger vocabularies stream through multiple tiles.
_MAX_BLOCK_M = 131072


@triton.jit
def _gumbel_scores(
    vals,
    temperature,
    key,
    token_idx,
    vocab_size,
    vocab_start_idx,
    offsets,
    is_sampling_token,
):
    """``vals`` as a sampling token's Gumbel-max scores, logit / T -
    log(-log U), U uniform under ``key`` at token ``token_idx``'s counters
    (``vocab_size`` a token, ``offsets`` past the shard's first id); another
    token's ``vals`` as they are."""
    if is_sampling_token:
        u = tl.rand(key, token_idx * vocab_size + vocab_start_idx + offsets)
        vals = vals / temperature - tl.log(-tl.log(u))
    return vals


@triton.jit
def _lm_head_argmax_pack_kernel(
    logits_ptr,
    packed_ptr,
    vocab_start_idx,
    temps_ptr,
    tag_ptr,
    seed,
    num_tokens_per_req,
    vocab_size,
    greedy_eps,
    M: tl.constexpr,
    stride_logits_n: tl.constexpr,
    stride_logits_m: tl.constexpr,
    stride_packed_n: tl.constexpr,
    BLOCK_M: tl.constexpr,
    SAMPLE: tl.constexpr,
):
    """Token ``token_idx``'s best (value, global id) of this shard;
    ``SAMPLE`` (``verify_ids.HeadTemperatureSampling``): a token of
    temperature T > ``greedy_eps`` by its Gumbel-max scores
    (``_gumbel_scores``), U uniform under ``seed`` + the step's tag at offset
    ``token_idx * vocab_size`` + id."""
    token_idx = tl.program_id(0)
    block_offs = tl.arange(0, BLOCK_M)
    best_val = tl.full((), -float("inf"), dtype=tl.float32)
    invalid_idx = tl.full((), M, dtype=tl.int64)
    best_idx = invalid_idx
    if SAMPLE:
        temperature = tl.load(temps_ptr + token_idx // num_tokens_per_req)
        is_sampling_token = temperature > greedy_eps
        key = seed + tl.load(tag_ptr)

    for block_start in tl.range(0, M, BLOCK_M):
        offsets = block_start + block_offs
        mask = offsets < M
        vals = tl.load(
            logits_ptr + token_idx * stride_logits_n + offsets * stride_logits_m,
            mask=mask,
            other=-float("inf"),
        ).to(tl.float32)
        if SAMPLE:
            vals = _gumbel_scores(
                vals,
                temperature,
                key,
                token_idx,
                vocab_size,
                vocab_start_idx,
                offsets,
                is_sampling_token,
            )

        block_max = tl.max(vals, axis=0)
        idxs = offsets.to(tl.int64)
        block_idx = tl.min(
            tl.where((vals == block_max) & mask, idxs, invalid_idx), axis=0
        )
        take_block = (block_max > best_val) | (
            (block_max == best_val) & (block_idx < best_idx)
        )
        best_val = tl.where(take_block, block_max, best_val)
        best_idx = tl.where(take_block, block_idx, best_idx)

    global_idx = best_idx + vocab_start_idx
    tl.store(packed_ptr + token_idx * stride_packed_n, best_val)
    tl.store(packed_ptr + token_idx * stride_packed_n + 1, global_idx.to(tl.float32))


def _lm_head_argmax_pack_fake(
    logits: torch.Tensor,
    vocab_start_idx: int,
) -> torch.Tensor:
    return torch.empty((logits.shape[0], 2), dtype=torch.float32, device=logits.device)


@torch_compile_guard(gen_fake=_lm_head_argmax_pack_fake)
def lm_head_argmax_pack(logits: torch.Tensor, vocab_start_idx: int) -> torch.Tensor:
    """Reduce and fp32-pack local LM-head argmax in one Triton launch."""
    return _pack(logits, vocab_start_idx, None, 0)


def lm_head_sample_pack(
    logits: torch.Tensor, vocab_start_idx: int, sampling, vocab_size: int
) -> torch.Tensor:
    """``lm_head_argmax_pack`` with ``sampling``'s tokens
    (``verify_ids.HeadTemperatureSampling``) by their sampling scores over a
    vocab of ``vocab_size`` ids."""
    return _pack(logits, vocab_start_idx, sampling, vocab_size)


def _pack(logits, vocab_start_idx: int, sampling, vocab_size: int) -> torch.Tensor:
    if logits.dim() != 2:
        raise ValueError("lm_head_argmax_pack expects a 2-D logits tensor")

    N, M = logits.shape
    if N == 0:
        return torch.empty((0, 2), dtype=torch.float32, device=logits.device)
    if M == 0:
        raise ValueError("lm_head_argmax_pack requires a non-empty vocabulary")

    packed = torch.empty((N, 2), dtype=torch.float32, device=logits.device)
    block_m = min(_MAX_BLOCK_M, triton.next_power_of_2(M))
    num_warps = 8 if block_m >= 2048 else 4

    _lm_head_argmax_pack_kernel[(N,)](
        logits,
        packed,
        vocab_start_idx,
        packed if sampling is None else sampling.temperatures,
        packed if sampling is None else sampling.tag,
        0 if sampling is None else sampling.seed,
        1 if sampling is None else sampling.num_tokens_per_req,
        vocab_size,
        0.0 if sampling is None else sampling.greedy_eps,
        M=M,
        stride_logits_n=logits.stride(0),
        stride_logits_m=logits.stride(1),
        stride_packed_n=packed.stride(0),
        BLOCK_M=block_m,
        SAMPLE=sampling is not None,
        num_warps=num_warps,
        num_stages=2,
    )
    return packed


# One wavefront a program, one row a lane: a launch of up to 64 rows is the one
# program it was, a larger one spreads over (num_rows + 63) // 64 programs.
# Fixed, like the warp count, so the launch never recompiles for a row count.
_ARGMAX_GATHER_BLOCK_ROW = 64


@triton.jit
def _is_nan_fp32(x):
    """NaN test on fp32 by its bits: exponent all ones, mantissa non-zero."""
    return (x.to(tl.int32, bitcast=True) & 0x7FFFFFFF) > 0x7F800000


# `num_rows` only bounds the mask and scales the offsets: one compile serves
# every row count, so a serving step at a new batch size compiles nothing.
@triton.jit(do_not_specialize=["num_rows"])
def _argmax_gather_kernel(
    pairs_ptr,
    out_ptr,
    num_rows,
    stride_out,
    NUM_J: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
):
    """``out[i] = ids[argmax_j vals[j, i], i]`` over ``pairs`` ``[J, N, 2]``
    fp32 ``(val, id)``: ``torch.argmax`` over ``j``, the gather of the ids at
    the winner and the copy into a strided, integer ``out`` in one launch.

    The same pick as ``torch.argmax``: the lowest ``j`` among equal values,
    and the first NaN if any (``torch.argmax`` takes NaN as the max).
    """
    rows = tl.program_id(0) * BLOCK_ROW + tl.arange(0, BLOCK_ROW)
    mask = rows < num_rows
    best = tl.load(pairs_ptr + rows * 2, mask=mask, other=0.0)
    best_id = tl.load(pairs_ptr + rows * 2 + 1, mask=mask, other=0.0)
    best_nan = _is_nan_fp32(best)
    for j in tl.static_range(1, NUM_J):
        base = pairs_ptr + (j * num_rows + rows) * 2
        val = tl.load(base, mask=mask, other=0.0)
        idx = tl.load(base + 1, mask=mask, other=0.0)
        val_nan = _is_nan_fp32(val)
        # strict `>`: an equal value keeps the lower j
        take = (~best_nan) & (val_nan | (val > best))
        best = tl.where(take, val, best)
        best_id = tl.where(take, idx, best_id)
        best_nan = best_nan | val_nan
    tl.store(
        out_ptr + rows * stride_out,
        best_id.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


# Every LM head pick at TP > 1 and DSpark's per-position picks launch this once
# a step: a key compiled before skips Triton's per-call dispatch.
_argmax_gather_launch = fast_launch(_argmax_gather_kernel, by_specialization=True)


def argmax_gather(pairs: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out[i] = pairs[argmax_j pairs[j, i, 0], i, 1]`` for fp32 ``pairs``
    ``[J, N, 2]`` of ``(value, id)``, written into integer ``out`` ``[N]``
    (strided is fine); see ``_argmax_gather_kernel``."""
    num_j, num_rows = pairs.shape[0], pairs.shape[1]
    if pairs.shape != (num_j, num_rows, 2) or pairs.dtype != torch.float32:
        raise ValueError(
            f"pairs {tuple(pairs.shape)} {pairs.dtype} is not [J, N, 2] fp32"
        )
    if out.shape != (num_rows,):
        raise ValueError(f"out {tuple(out.shape)} is not [{num_rows}]")
    if num_rows:
        pairs = pairs if pairs.is_contiguous() else pairs.contiguous()
        block_row = _ARGMAX_GATHER_BLOCK_ROW
        _argmax_gather_launch[((num_rows + block_row - 1) // block_row,)](
            pairs,
            out,
            num_rows,
            out.stride(0),
            NUM_J=num_j,
            BLOCK_ROW=block_row,
            num_warps=1,
        )
    return out
