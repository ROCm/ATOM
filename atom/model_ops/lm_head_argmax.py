# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
import torch
import triton
import triton.language as tl
from aiter.jit.utils.torch_guard import torch_compile_guard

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


# `N` (the rows) only scales the offsets: one compile for every row count,
# none on a first serving step at a new one.
@triton.jit(do_not_specialize=["N"])
def _pick_of_ranks_kernel(
    gathered_ptr,
    out_ptr,
    N,
    TP: tl.constexpr,
):
    """Row r's id of the ranks' packed bests ``gathered`` [TP * N, 2] (rank
    major, (value, id) fp32): the largest value, the lowest rank on a tie --
    ``argmax`` over the ranks, then the winner's id -- as int32 into ``out``."""
    row = tl.program_id(0)
    best_val = tl.load(gathered_ptr + row * 2)
    best_idx = tl.load(gathered_ptr + row * 2 + 1)
    for rank in tl.static_range(1, TP):
        val = tl.load(gathered_ptr + (rank * N + row) * 2)
        idx = tl.load(gathered_ptr + (rank * N + row) * 2 + 1)
        take = val > best_val
        best_val = tl.where(take, val, best_val)
        best_idx = tl.where(take, idx, best_idx)
    tl.store(out_ptr + row, best_idx.to(tl.int32))


def pick_of_ranks(gathered: torch.Tensor, tp: int, out: torch.Tensor) -> torch.Tensor:
    """``out`` [N] (int32) <- the ids ``ParallelLMHead._best_of_ranks`` picks
    from ``gathered`` [tp * N, 2], in one launch instead of its argmax, gather
    and the int32 copy. A NaN value never wins here (``argmax`` would take
    it); a finite head's logits have none."""
    n = out.shape[0]
    gathered = gathered.contiguous()
    assert gathered.shape == (tp * n, 2), (tuple(gathered.shape), tp, n)
    assert out.dtype == torch.int32 and out.is_contiguous()
    if n:
        _pick_of_ranks_kernel[(n,)](gathered, out, n, TP=tp, num_warps=1)
    return out
