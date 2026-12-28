# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Renormalized softmax top-k routing, one Triton program per token,
bit-identical to AITER's ``topk_softmax`` (with ``renormalize=True``).

When ``renormalize=False`` the softmax denominator is the sum over all N
experts, not just the K winners.  This is used by Qwen3.5 / Qwen3-Next. The
ids then match AITER's and the weights agree within the fp32 rounding of the
denominator: AITER sums the winners and then the rest, this kernel every
expert at once."""

import torch
import triton
import triton.language as tl
from triton.language.extra.hip import libdevice


@triton.jit
def _flush_positive_subnormal(value):
    # Integer classification also works when FP comparisons flush their inputs.
    return tl.where(value.to(tl.uint32, bitcast=True) < 0x00800000, 0.0, value)


@triton.jit
def _topk_softmax_kernel(
    logits_ptr,
    w_ptr,
    ids_ptr,
    num_valid_rows_ptr,
    stride_l,
    stride_w,
    stride_i,
    E: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    NSH: tl.constexpr,
    HAS_NUM_VALID_ROWS: tl.constexpr,
    RENORMALIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, E)
    x = tl.load(logits_ptr + row * stride_l + offs).to(tl.float32)
    # A NaN logit counts as -inf, as AITER loads it.
    nan = (x.to(tl.int32, bitcast=True) & 0x7FFFFFFF) > 0x7F800000
    x = tl.where(nan, float("-inf"), x)
    # High word: the float bits made order-preserving as int32 (-0.0 folded
    # into +0.0, which compare equal). Low word: E - 1 - index, so equal
    # values resolve to the lowest expert id.
    bits = x.to(tl.int32, bitcast=True)
    b = tl.where(x == 0.0, 0, bits)
    b = b ^ ((b >> 31) & 0x7FFFFFFF)
    low = (E - 1 - offs).to(tl.int64)
    key = b.to(tl.int64) * 4294967296 + low
    # A pick is cleared below -inf, so once the finite logits run out the
    # -inf experts left are picked in index order: k distinct ids.
    cleared = -2147483648 * 4294967296 + low
    kk = tl.arange(0, KP)
    wv = tl.zeros((KP,), dtype=tl.float32)
    iv = tl.zeros((KP,), dtype=tl.int32)
    total = 0.0
    for k in tl.static_range(K):
        best = tl.max(key, 0)
        idx = (E - 1 - (best & 0xFFFFFFFF)).to(tl.int32)
        hi = (best >> 32).to(tl.int32)
        v = (hi ^ ((hi >> 31) & 0x7FFFFFFF)).to(tl.float32, bitcast=True)
        if k == 0:
            row_max = v
        e = libdevice.exp(v - row_max)
        wv = tl.where(kk == k, e, wv)
        iv = tl.where(kk == k, idx, iv)
        total += e
        key = tl.where(offs == idx, cleared, key)
    if RENORMALIZE:
        wv = wv * (1.0 / total)
    else:
        full_denom = tl.sum(libdevice.exp(x - row_max), axis=0)
        wv = wv * (1.0 / full_denom)
    # A row with no finite logit routes nowhere: weight 0 on its k ids.
    wv = tl.where(row_max == float("-inf"), 0.0, wv)
    if HAS_NUM_VALID_ROWS:
        pad = row >= tl.load(num_valid_rows_ptr)
        wv = tl.where(pad, 0.0, wv)
        iv = tl.where(pad, -1, iv)
    # AITER builds module_moe_asm with flush-to-zero on every architecture.
    wv = _flush_positive_subnormal(wv)
    tl.store(w_ptr + row * stride_w + kk, wv, mask=kk < K)
    tl.store(ids_ptr + row * stride_i + kk, iv, mask=kk < K)
    if NSH > 0:
        sh = tl.arange(0, NSH)
        lg = tl.load(logits_ptr + row * stride_l + E + sh).to(tl.float32)
        score = 1.0 / (1.0 + libdevice.exp(-lg))
        score = _flush_positive_subnormal(score)
        tl.store(w_ptr + row * stride_w + K + sh, score)


def triton_topk_softmax(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    gating_output: torch.Tensor,
    num_shared_experts: int = 0,
    num_valid_rows: torch.Tensor | None = None,
    *,
    renormalize: bool = True,
) -> None:
    """`topk_softmax(topk_weights, topk_ids, _, gating_output, True,
    num_shared_experts, "sigmoid", num_valid_rows)` as in AITER, with
    k = `topk_ids.shape[1]` and the shared columns sigmoid-scored.

    When *renormalize* is False the softmax denominator covers all N experts,
    not just the K winners; the ids match AITER's and the weights agree within
    the fp32 rounding of that sum.

    A NaN logit counts as -inf (ROCm/aiter#8385): a row short of finite
    logits fills its last slots with the lowest -inf ids left, at weight 0, so
    its k ids stay distinct; a row with none gets weight 0 on all k."""
    tokens, width = gating_output.shape
    k = topk_ids.shape[1]
    assert (
        gating_output.stride(-1) == topk_weights.stride(-1) == topk_ids.stride(-1) == 1
    ), "the logits and both outputs must have a unit last stride"
    _topk_softmax_kernel[(tokens,)](
        gating_output,
        topk_weights,
        topk_ids,
        num_valid_rows,
        gating_output.stride(0),
        topk_weights.stride(0),
        topk_ids.stride(0),
        E=width - num_shared_experts,
        K=k,
        KP=triton.next_power_of_2(k),
        NSH=num_shared_experts,
        HAS_NUM_VALID_ROWS=num_valid_rows is not None,
        RENORMALIZE=renormalize,
        num_warps=1,
        # The weights match AITER bit for bit only without FMA contraction.
        enable_fp_fusion=False,
    )
