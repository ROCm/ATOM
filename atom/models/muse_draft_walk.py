# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""One-kernel candidate-lattice walk for the DFlash2 draft (CandidateSelector.greedy_path).

The reference walk is a Python loop over the T block positions: per position it gathers the predecessor row,
multiplies it with the projected hidden state (bf16 product, rounded), gathers the k candidates' successor rows,
does a fp32 einsum, adds the unary logits, argmaxes and gathers the chosen token -- about 12 tiny kernels per
position (~85 graph nodes per draft step).  Here one program per sequence walks all T positions
(the walk of different sequences is independent), the per-position hidden projections are one GEMM done by the caller.

Semantics kept: ctx = bf16(pred_row * proj) (rounded like the bf16 tensor product), score = unary + sum_r(ctx * succ_row)
accumulated in fp32, the best score wins; an exact tie goes to the larger unary logit, then the smaller id (the candidates are not
required to be sorted: for sorted-descending input this is torch.argmax's lowest index, up to ties inside the unary values).
Only the fp32 summation order of the 256-term dot product differs from the bmm of the reference.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _walk_kernel(
    cand_ptr,
    unary_ptr,
    proj_ptr,
    pred_cb_ptr,
    succ_cb_ptr,
    anchor_ptr,
    out_ptr,
    T: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
):
    b = tl.program_id(0)
    offs_r = tl.arange(0, R)
    offs_k = tl.arange(0, K)
    pred = tl.load(anchor_ptr + b).to(tl.int64)
    for t in range(T):
        base = (b * T + t) * K
        cid = tl.load(cand_ptr + base + offs_k).to(tl.int64)  # [K]
        unary = tl.load(unary_ptr + base + offs_k).to(tl.float32)  # [K]
        prow = tl.load(pred_cb_ptr + pred * R + offs_r)  # bf16 [R]
        proj = tl.load(proj_ptr + (b * T + t) * R + offs_r)  # bf16 [R]
        ctx = (
            (prow.to(tl.float32) * proj.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        )  # bf16 product, rounded
        succ = tl.load(succ_cb_ptr + cid[:, None] * R + offs_r[None, :]).to(
            tl.float32
        )  # [K, R]
        score = unary + tl.sum(succ * ctx[None, :], axis=1)
        # the candidates arrive unsorted (per-shard top-k merge): the best score wins, an exact tie goes to the larger unary logit
        # (= the earlier one in a descending sort), then to the smaller token id
        best = tl.max(score, axis=0)
        tied = score == best
        top_u = tl.max(tl.where(tied, unary, float("-inf")), axis=0)
        tied = tied & (unary == top_u)
        pred = tl.min(
            tl.where(tied, cid, 0x7FFFFFFFFFFFFFFF), axis=0
        )  # chosen candidate id
        tl.store(out_ptr + b * T + t, pred)


def candidate_walk(
    candidate_ids,
    unary_logits,
    projected_hidden,
    predecessor_codebook,
    successor_codebook,
    anchor_token_ids,
):
    """candidate_ids [B,T,K] int, unary_logits [B,T,K] fp32, projected_hidden [B,T,R] bf16 (= hidden_projection(hidden)),
    codebooks [V,R] bf16, anchor_token_ids [B] -> [B,T] int64 (same dtype as candidate_ids).
    """
    B, T, K = candidate_ids.shape
    R = predecessor_codebook.shape[1]
    assert unary_logits.shape == (B, T, K) and projected_hidden.shape == (B, T, R)
    assert (
        predecessor_codebook.dtype
        == successor_codebook.dtype
        == projected_hidden.dtype
        == torch.bfloat16
    )
    assert predecessor_codebook.is_contiguous() and successor_codebook.is_contiguous()
    assert (K & (K - 1)) == 0 and (R & (R - 1)) == 0, "K and R must be powers of two"
    cand = candidate_ids.contiguous()
    unary = unary_logits.contiguous()
    proj = projected_hidden.contiguous()
    out = torch.empty((B, T), dtype=torch.int64, device=candidate_ids.device)
    _walk_kernel[(B,)](
        cand,
        unary,
        proj,
        predecessor_codebook,
        successor_codebook,
        anchor_token_ids.contiguous(),
        out,
        T=T,
        K=K,
        R=R,
        num_warps=4,
    )
    return out
