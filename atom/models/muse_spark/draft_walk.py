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

from atom.sampling_params import SAMPLER_EPS

#: A row's greedy test (temperature at or below it; `sampling_params.is_greedy`).
_EPS = tl.constexpr(SAMPLER_EPS)

# Philox4x32-10 constants, as Triton's `tl.rand` runs them (random.py).
_PHILOX_ROUND = (0xD2511F53, 0xCD9E8D57)
_PHILOX_BUMP = (0x9E3779B9, 0xBB67AE85)
_PHILOX_ROUNDS = 10
_U32 = 0xFFFFFFFF
#: `triton.language.random.uint_to_uniform_float`'s fp32 scale.
_RAND_SCALE = 4.6566127342e-10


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
    codebooks [V,R] bf16, anchor_token_ids [B] -> [B,T] int64.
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


@triton.jit
def _walk_sampled_kernel(
    cand_ptr,
    unary_ptr,
    proj_ptr,
    pred_cb_ptr,
    succ_cb_ptr,
    anchor_ptr,
    out_ptr,
    q_ids_ptr,
    q_probs_ptr,
    q_meta_ptr,
    q_row_base_ptr,
    temps_ptr,
    seed_ptr,
    T: tl.constexpr,
    T_POW2: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    NUM_Q_CANDIDATES: tl.constexpr,
):
    """`candidate_walk`'s transition scores, then per block position: a
    probabilistic row (``temperature > SAMPLER_EPS`` and a staged q row)
    samples from ``softmax(score / T)`` over the K candidates sorted ascending
    by id and writes its stored q (`ids`, `probs`, `(K, xslot)`) into the
    row's `SparseQStore` slot; a greedy / un-staged row takes the exact argmax
    and writes nothing. Fixed grid, no autotune, no host read: HIP-graph safe.
    """
    b = tl.program_id(0)
    offs_r = tl.arange(0, R)
    offs_k = tl.arange(0, K)
    offs_m = tl.arange(0, 2)
    offs_t = tl.arange(0, T_POW2)
    pred = tl.load(anchor_ptr + b).to(tl.int64)
    q_base = tl.load(q_row_base_ptr + b)
    temp = tl.load(temps_ptr + b)
    sampled = (temp > _EPS) & (q_base >= 0)
    seed = tl.load(seed_ptr)
    # 1D vector offset matches every other Triton Philox call in ATOM and
    # draws all T uniforms in one Philox4x32-10 pass per request.
    u_vec = tl.rand(seed, b * T + offs_t)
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
        # Greedy row: the same argmax / tie rule as `_walk_kernel`.
        best = tl.max(score, axis=0)
        tied = score == best
        top_u = tl.max(tl.where(tied, unary, float("-inf")), axis=0)
        tied = tied & (unary == top_u)
        greedy_pred = tl.min(tl.where(tied, cid, 0x7FFFFFFFFFFFFFFF), axis=0)
        # Sort the candidates ascending by id with a K x K rank permutation:
        # the rank of candidate j is how many (cid, slot) pairs order before
        # it (smaller id, or equal id at a smaller slot), strictly ascending
        # and unique even for duplicate ids. Row i of `match` holds the one
        # candidate of rank i, so its id and score copy exactly.
        before = (cid[:, None] > cid[None, :]) | (
            (cid[:, None] == cid[None, :]) & (offs_k[:, None] > offs_k[None, :])
        )
        rank = tl.sum(before.to(tl.int32), axis=1)  # [K]
        match = rank[None, :] == offs_k[:, None]  # [K, K]: row i, slot j
        s_cid = tl.max(tl.where(match, cid[None, :], 0), axis=1)  # int64 [K]
        s_score = tl.max(
            tl.where(match, score[None, :], float("-inf")), axis=1
        )  # fp32 [K]
        # Numerically stable fp32 softmax over the sorted candidates. A
        # non-sampled row divides by 1 (its result is never selected).
        temp_safe = tl.where(sampled, temp, 1.0)
        scaled = s_score / temp_safe
        row_max = tl.max(scaled, axis=0)
        w = tl.exp(scaled - row_max)
        z = tl.sum(w, axis=0)
        sound = (z > 0.0) & (z < float("inf"))
        # Degenerate softmax (NaN / zero mass): one-hot at the best score,
        # lowest id first (slot order is ascending id).
        best_s = tl.max(s_score, axis=0)
        top_slot = K - tl.max(tl.where(s_score == best_s, K - offs_k, 0), axis=0)
        top_slot = tl.where(top_slot < K, top_slot, 0)
        one_hot = (offs_k == top_slot).to(tl.float32)
        q = tl.where(sound, w / z, one_hot)
        # Inverse CDF with a zero-mass guard: the first positive-q slot whose
        # cdf passes the uniform, else the last positive-q slot -- a q == 0
        # slot is never chosen even if the cdf rounds just below 1.
        cdf = tl.cumsum(q, axis=0)
        u = tl.sum(tl.where(offs_t == t, u_vec, 0.0), axis=0)
        has_mass = q > 0.0
        first_pass = tl.min(tl.where((cdf > u) & has_mass, offs_k, K), axis=0)
        last_mass = tl.max(tl.where(has_mass, offs_k, 0), axis=0)
        chosen_slot = tl.where(first_pass < K, first_pass, last_mass)
        sampled_cid = tl.max(
            tl.where(offs_k == chosen_slot, s_cid, 0), axis=0
        )  # int64 scalar
        pred_sampled = sampled_cid.to(tl.int64)
        pred = tl.where(sampled, pred_sampled, greedy_pred)
        q_row = tl.where(sampled, q_base + t, 0)
        q_mask_k = (offs_k >= 0) & sampled
        tl.store(
            q_ids_ptr + q_row * NUM_Q_CANDIDATES + offs_k,
            s_cid.to(tl.int32),
            mask=q_mask_k,
        )
        tl.store(q_probs_ptr + q_row * NUM_Q_CANDIDATES + offs_k, q, mask=q_mask_k)
        q_mask_m = (offs_m >= 0) & sampled
        meta = tl.where(offs_m == 0, K, chosen_slot)
        tl.store(q_meta_ptr + q_row * 2 + offs_m, meta, mask=q_mask_m)
        tl.store(out_ptr + b * T + t, pred)


def _philox_mul_hi_lo(a, b):
    """``(hi, lo)`` 32-bit words of ``a * b`` for uint32 values held in
    int64 tensors, split at 16 bits so no product leaves int64."""
    low = a * (b & 0xFFFF)
    high = a * (b >> 16) + (low >> 16)
    return high >> 16, ((high & 0xFFFF) << 16) | (low & 0xFFFF)


def _philox4x32_10(counter, key):
    """The four output words of Philox4x32-10 (Random123) at ``counter``
    (4 words) under ``key`` (2 words), each a uint32 held in an int64 tensor."""
    c0, c1, c2, c3 = counter
    k0, k1 = key
    for _ in range(_PHILOX_ROUNDS):
        hi_a, lo_a = _philox_mul_hi_lo(c0, _PHILOX_ROUND[0])
        hi_b, lo_b = _philox_mul_hi_lo(c2, _PHILOX_ROUND[1])
        c0, c1, c2, c3 = (
            (hi_b ^ c1 ^ k0) & _U32,
            lo_b,
            (hi_a ^ c3 ^ k1) & _U32,
            lo_a,
        )
        k0 = (k0 + _PHILOX_BUMP[0]) & _U32
        k1 = (k1 + _PHILOX_BUMP[1]) & _U32
    return c0, c1, c2, c3


def philox_uniform(seed: int, offsets, device=None) -> torch.Tensor:
    """``tl.rand(seed, offsets)``: the uniform in [0, 1) of the first
    Philox4x32-10 word at counter ``(offset low, offset high, 0, 0)`` under
    key ``(seed, 0)`` (Triton's ``rand`` / ``uint_to_uniform_float``). The
    eager walk draws the same uniforms as `_walk_sampled_kernel`."""
    offsets = torch.as_tensor(offsets, dtype=torch.int64, device=device)
    zero = torch.zeros_like(offsets)
    counter = (offsets & _U32, (offsets >> 32) & _U32, zero, zero)
    key = (
        torch.full_like(offsets, seed & _U32),
        torch.full_like(offsets, (seed >> 32) & _U32),
    )
    word = _philox4x32_10(counter, key)[0]
    signed = torch.where(word >= (1 << 31), word - (1 << 32), word)
    magnitude = torch.where(signed < 0, -signed - 1, signed)
    scale = torch.tensor(_RAND_SCALE, dtype=torch.float32, device=offsets.device)
    return magnitude.to(torch.float32) * scale


def candidate_walk_sampled(
    candidate_ids,
    unary_logits,
    projected_hidden,
    predecessor_codebook,
    successor_codebook,
    anchor_token_ids,
    q_store,
    q_row_base,
    temperatures,
    seed,
):
    """`candidate_walk` with probabilistic sampling and q publication.

    Shapes as `candidate_walk`; ``q_store`` a `SparseQStore` whose rows
    ``q_row_base[b] + t`` (non-negative; a negative base or a temperature at
    or below `SAMPLER_EPS` is a greedy row and writes no q), ``q_row_base``
    [>=B] int32, ``temperatures`` [>=B] fp32, ``seed`` [1] int32 (the step's
    Philox key). Returns the drafted ids [B, T] int64.
    """
    if (
        q_store.ids.dtype != torch.int32
        or q_store.probs.dtype != torch.float32
        or q_store.meta.dtype != torch.int32
    ):
        raise ValueError("q_store must be int32 ids/meta and fp32 probs")
    if not (
        q_store.ids.is_contiguous()
        and q_store.probs.is_contiguous()
        and q_store.meta.is_contiguous()
    ):
        raise ValueError("q_store tensors must be contiguous")
    if q_store.meta.shape != (q_store.ids.shape[0], 2):
        raise ValueError(f"q_store meta shape {tuple(q_store.meta.shape)}")
    B, T, K = candidate_ids.shape
    R = predecessor_codebook.shape[1]
    num_q_candidates = int(q_store.ids.shape[1])
    T_POW2 = 1 << max(0, T - 1).bit_length()
    if num_q_candidates < K:
        raise ValueError(f"q_store width {num_q_candidates} cannot hold {K} candidates")
    if q_store.probs.shape[1] != num_q_candidates:
        raise ValueError(
            f"q_store probs width {q_store.probs.shape[1]} != ids width "
            f"{num_q_candidates}"
        )
    assert unary_logits.shape == (B, T, K) and projected_hidden.shape == (B, T, R)
    assert (
        predecessor_codebook.dtype
        == successor_codebook.dtype
        == projected_hidden.dtype
        == torch.bfloat16
    )
    assert predecessor_codebook.is_contiguous() and successor_codebook.is_contiguous()
    assert (K & (K - 1)) == 0 and (R & (R - 1)) == 0, "K and R must be powers of two"
    assert q_row_base.numel() >= B and temperatures.numel() >= B
    assert seed.numel() >= 1
    assert (
        q_row_base.is_contiguous()
        and temperatures.is_contiguous()
        and seed.is_contiguous()
    )
    cand = candidate_ids.contiguous()
    unary = unary_logits.contiguous()
    proj = projected_hidden.contiguous()
    out = torch.empty((B, T), dtype=torch.int64, device=candidate_ids.device)
    _walk_sampled_kernel[(B,)](
        cand,
        unary,
        proj,
        predecessor_codebook,
        successor_codebook,
        anchor_token_ids.contiguous(),
        out,
        q_store.ids,
        q_store.probs,
        q_store.meta,
        q_row_base[:B],
        temperatures[:B],
        seed,
        T=T,
        T_POW2=T_POW2,
        K=K,
        R=R,
        NUM_Q_CANDIDATES=num_q_candidates,
        num_warps=4,
    )
    return out
