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

The sampled walk (``candidate_walk(..., sampling=)``, the lossless draft, SGLang's ``_selector_walk_kernel``): a sampling
row draws position t from q = softmax(score / max(T, 1e-5)) over its K candidates by inverse CDF -- the first candidate
whose running sum exceeds a Philox uniform, the last if none does -- and publishes that q to the store, ids ascending
(`SparseQStore`). A row samples when it has a q destination (`DraftQStaging` gives greedy rows none), T > `SAMPLER_EPS`
and top-k is not 1; any other row takes the greedy pick, and with a destination stores the delta on it.
"""

import torch
import triton
import triton.language as tl

from atom.sampling_params import SAMPLER_EPS

#: The draft temperature floor of a sampled row, SGLang's (`clamp_min(1e-5)`
#: before its selector walk). A row at or below `SAMPLER_EPS` never samples.
DRAFT_MIN_TEMPERATURE = 1e-5


@triton.jit
def _walk_kernel(
    cand_ptr,
    unary_ptr,
    proj_ptr,
    pred_cb_ptr,
    succ_cb_ptr,
    anchor_ptr,
    out_ptr,
    temperatures_ptr,
    top_ks_ptr,
    q_row_base_ptr,
    seed_ptr,
    q_ids_ptr,
    q_probs_ptr,
    q_meta_ptr,
    num_q_candidates,
    noise_stride,
    greedy_temperature,
    min_temperature,
    T: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    SAMPLED: tl.constexpr,
):
    b = tl.program_id(0)
    offs_r = tl.arange(0, R)
    offs_k = tl.arange(0, K)
    pred = tl.load(anchor_ptr + b).to(tl.int64)
    if SAMPLED:
        q_base = tl.load(q_row_base_ptr + b)
        has_q = q_base >= 0
        temperature = tl.load(temperatures_ptr + b).to(tl.float32)
        top_k = tl.load(top_ks_ptr + b)
        sampled = has_q & (temperature > greedy_temperature) & (top_k != 1)
        inv_temperature = 1.0 / tl.maximum(temperature, min_temperature)
        # The Philox key: the step counter every TP rank stages alike, high
        # word 0 (the draft's stream; `ratio_verify` keys its own words).
        seed = tl.load(seed_ptr)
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
        greedy_id = tl.min(
            tl.where(tied, cid, 0x7FFFFFFFFFFFFFFF), axis=0
        )  # chosen candidate id
        if SAMPLED:
            z = score * inv_temperature
            e = tl.exp(z - tl.max(z, axis=0))
            q = e / tl.sum(e, axis=0)
            u = tl.rand(seed, t * noise_stride + b)
            drawn = tl.sum((u >= tl.cumsum(q, axis=0)).to(tl.int32), axis=0)
            drawn = tl.minimum(drawn, K - 1)
            sampled_id = tl.sum(tl.where(offs_k == drawn, cid, 0), axis=0)
            pred = tl.where(sampled, sampled_id, greedy_id)
            # Candidates are distinct ids (one global top-K), so each one's
            # rank among them is its slot in the ascending store.
            rank = tl.sum((cid[None, :] < cid[:, None]).to(tl.int32), axis=1)
            q_row = (tl.where(has_q, q_base, 0) + t).to(tl.int64)
            dest = q_row * num_q_candidates
            tl.store(q_ids_ptr + dest + rank, cid.to(tl.int32), mask=sampled)
            tl.store(q_probs_ptr + dest + rank, q, mask=sampled)
            # A destination row that did not sample stores the delta on its pick.
            delta = has_q & (sampled == 0)
            tl.store(q_ids_ptr + dest, pred.to(tl.int32), mask=delta)
            tl.store(q_probs_ptr + dest, 1.0, mask=delta)
            tl.store(q_meta_ptr + q_row * 2, tl.where(sampled, K, 1), mask=has_q)
            pick_slot = tl.sum(tl.where(cid == pred, rank, 0), axis=0)
            tl.store(
                q_meta_ptr + q_row * 2 + 1,
                tl.where(sampled, pick_slot, 0),
                mask=has_q,
            )
        else:
            pred = greedy_id
        tl.store(out_ptr + b * T + t, pred)


def candidate_walk(
    candidate_ids,
    unary_logits,
    projected_hidden,
    predecessor_codebook,
    successor_codebook,
    anchor_token_ids,
    sampling=None,
):
    """candidate_ids [B,T,K] int, unary_logits [B,T,K] fp32, projected_hidden [B,T,R] bf16 (= hidden_projection(hidden)),
    codebooks [V,R] bf16, anchor_token_ids [B] -> [B,T] int64: the greedy path, or with ``sampling`` (a
    `DraftSampling`) each sampling row's draw, its q published to ``sampling.q_store`` (q row
    ``q_row_base[b] + t``).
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
    if sampling is None:
        # Unread when SAMPLED is off; any device tensor will do.
        temperatures = top_ks = q_row_base = seed = q_ids = q_probs = q_meta = cand
        num_q_candidates = noise_stride = 0
    else:
        q_ids, q_probs, q_meta = sampling.q_store
        num_q_candidates = q_ids.shape[1]
        if num_q_candidates < K:
            raise ValueError(
                f"the draft q store keeps {num_q_candidates} entries per row, "
                f"fewer than the selector's {K} candidates"
            )
        temperatures = sampling.temperatures[:B]
        top_ks = sampling.top_k[:B]
        q_row_base = sampling.q_row_base[:B]
        seed = sampling.seed
        # The buffers' max batch, not this step's, so the uniform a
        # (position, row) draws does not move with the batch.
        noise_stride = sampling.q_row_base.shape[0]
    _walk_kernel[(B,)](
        cand,
        unary,
        proj,
        predecessor_codebook,
        successor_codebook,
        anchor_token_ids.contiguous(),
        out,
        temperatures,
        top_ks,
        q_row_base,
        seed,
        q_ids,
        q_probs,
        q_meta,
        num_q_candidates,
        noise_stride,
        SAMPLER_EPS,
        DRAFT_MIN_TEMPERATURE,
        T=T,
        K=K,
        R=R,
        SAMPLED=sampling is not None,
        num_warps=4,
    )
    return out
