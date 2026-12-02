# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Ergo's routed experts: MXFP4 weights, MXFP8 activations, non-gated ReLU^2,
and a learned RMSNorm per expert applied to each route before the weighted sum.

The two GEMMs are AITER's Triton ``moe_gemm_a8w4`` (MXFP8 x MXFP4); GEMM2 runs
without its scatter reduction, so it leaves one unweighted row per (token,
route), and ``expert_rmsnorm_weighted_sum`` replaces the top-k combine:

    out[t] = sum_k w[t, k] * bf16(rmsnorm_fp32(row(t, k)) * scale[e(t, k)])

The finalize kernel is adapted from vLLM's
``vllm/models/ergo/nvidia/ops/moe.py`` (Apache-2.0, Copyright contributors to
the vLLM project): it reads its rows through the scatter index of AITER's
routing instead of vLLM's permute map, and skips the routes another expert
parallel rank owns through the routing's gate-valid mask.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# OCP MX E2M1 values by code (bit 3 the sign); two codes a byte, low nibble first.
_E2M1_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
MX_BLOCK = 32
FP8_E4M3_MAX = 448.0


# --------------------------------------------------------------------------
# Plain-PyTorch transcriptions (the tests' and the truncated check's reference)
# --------------------------------------------------------------------------


def mxfp4_dequant(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Exact FP32 values of MXFP4 ``packed`` [..., K/2] (uint8, low nibble the
    even element) with E8M0 ``scale`` [..., K/32] (uint8)."""
    table = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=packed.device)
    packed = packed.view(torch.uint8)
    lo = table[(packed & 0x0F).long()]
    hi = table[(packed >> 4).long()]
    values = torch.stack((lo, hi), dim=-1).flatten(-2)
    s = torch.exp2(scale.view(torch.uint8).float() - 127.0)
    values = values.unflatten(-1, (-1, MX_BLOCK)) * s.unsqueeze(-1)
    return values.flatten(-2)


def mxfp8_quant_dequant(x: torch.Tensor) -> torch.Tensor:
    """``x`` rounded to MXFP8 (E4M3 values, one E8M0 scale per 32 along the
    last dim, the scale rounded up: 2^ceil(log2(amax / 448))), in FP32."""
    xf = x.float().unflatten(-1, (-1, MX_BLOCK))
    amax = xf.abs().amax(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    exp = torch.ceil(torch.log2(amax / FP8_E4M3_MAX)).clamp(-127.0, 127.0)
    q = (xf * torch.exp2(-exp)).to(torch.float8_e4m3fn).float()
    return (q * torch.exp2(exp)).flatten(-2)


def ergo_route_torch(
    router_logits: torch.Tensor,
    correction_bias: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sigmoid top-k routing with the score-correction bias, renormalised and
    scaled, the weights rounded to bf16 as the reference does. Returns
    (weights fp32 [T, k], expert ids int32 [T, k])."""
    scores = router_logits.float().sigmoid()
    ids = (scores + correction_bias.float()).topk(top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, ids)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    weights = weights * routed_scaling_factor
    return weights.to(torch.bfloat16).float(), ids.to(torch.int32)


def expert_rmsnorm_weighted_sum_torch(
    route_rows: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    norm_scale: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """``route_rows`` [T, k, H] -> [T, H] fp32: each route RMS-normed in fp32
    with its expert's scale, rounded to bf16, weighted and summed in fp32.
    ``topk_ids`` index ``norm_scale``; a negative id drops the route."""
    rows = route_rows.float()
    normed = torch.nn.functional.rms_norm(rows, (rows.shape[-1],), eps=eps)
    valid = topk_ids >= 0
    scale = norm_scale[topk_ids.clamp_min(0).long()]
    normed = (normed * scale).to(torch.bfloat16).float()
    w = torch.where(valid, topk_weights.float(), 0.0)
    return (normed * w.unsqueeze(-1)).sum(1)


def ergo_experts_torch(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    norm_scale: torch.Tensor,
    eps: float,
    first_expert: int = 0,
) -> torch.Tensor:
    """Plain-PyTorch Ergo experts: MXFP8 activations, exactly dequantized MXFP4
    weights ``w1`` [E, I, H/2] / ``w2`` [E, H, I/2] (scales [E, *, K/32]), the
    ReLU^2 in fp32 (rounded to bf16), the per-route norm and weighted fp32 sum. Experts
    ``first_expert`` .. ``first_expert + E - 1``; routes to others are dropped."""
    T, k = topk_ids.shape
    H = x.shape[-1]
    num_local = w1.shape[0]
    xq = mxfp8_quant_dequant(x.to(torch.bfloat16))
    rows = torch.zeros(T, k, H, dtype=torch.float32, device=x.device)
    local = topk_ids.long() - first_expert
    for e in torch.unique(local).tolist():
        if e < 0 or e >= num_local:
            continue
        tok, slot = torch.nonzero(local == e, as_tuple=True)
        w1e = mxfp4_dequant(w1[e], w1_scale[e])
        w2e = mxfp4_dequant(w2[e], w2_scale[e])
        h = (xq[tok] @ w1e.t()).to(torch.bfloat16)
        h = torch.relu(h.float()).square().to(torch.bfloat16)
        h = mxfp8_quant_dequant(h)
        rows[tok, slot] = (h @ w2e.t()).to(torch.bfloat16).float()
    in_range = (local >= 0) & (local < num_local)
    ids = torch.where(in_range, local, -1)
    return expert_rmsnorm_weighted_sum_torch(rows, topk_weights, ids, norm_scale, eps)


# --------------------------------------------------------------------------
# GPU path
# --------------------------------------------------------------------------


@triton.jit
def _expert_rmsnorm_weighted_sum_kernel(
    rows_ptr,
    rows_stride,
    row_index_ptr,
    valid_ptr,
    topk_ids_ptr,
    expert_map_ptr,
    weights_ptr,
    scales_ptr,
    scales_stride,
    out_ptr,
    out_stride,
    hidden_size,
    eps,
    TOP_K: tl.constexpr,
    HAS_VALID: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden_size
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for slot in range(TOP_K):
        gate = token * TOP_K + slot
        live = True
        if HAS_VALID:
            live = tl.load(valid_ptr + gate) != 0
        if live:
            row = tl.load(row_index_ptr + gate).to(tl.int64)
            expert = tl.load(topk_ids_ptr + gate)
            if HAS_EXPERT_MAP:
                expert = tl.load(expert_map_ptr + expert)
            expert = expert.to(tl.int64)
            x = tl.load(rows_ptr + row * rows_stride + cols, mask=mask, other=0.0).to(
                tl.float32
            )
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden_size + eps)
            scale = tl.load(scales_ptr + expert * scales_stride + cols, mask=mask)
            normed = (x * rstd * scale).to(tl.bfloat16).to(tl.float32)
            weight = tl.load(weights_ptr + gate).to(tl.float32)
            acc += normed * weight
    tl.store(out_ptr + token * out_stride + cols, acc, mask=mask)


def expert_rmsnorm_weighted_sum(
    rows: torch.Tensor,
    row_index: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    scales: torch.Tensor,
    eps: float,
    *,
    gate_valid: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``out[t] = sum_k w[t,k] * bf16(rmsnorm(rows[row_index[t,k]]) * scales[e])``
    in fp32 [T, H], where ``e`` is ``expert_map[topk_ids[t,k]]`` (or the id
    itself without a map) and a route with ``gate_valid`` 0 is skipped.

    ``rows`` [R, H] (bf16), ``row_index`` / ``gate_valid`` / ``topk_ids`` /
    ``topk_weights`` flat in gate order (``t * k + slot``), ``scales`` [E_local,
    H] fp32."""
    T, top_k = topk_ids.shape
    H = rows.shape[-1]
    if out is None:
        out = torch.empty(T, H, dtype=torch.float32, device=rows.device)
    if T == 0:
        return out
    assert rows.stride(-1) == 1 and scales.stride(-1) == 1 and out.stride(-1) == 1
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.float().contiguous()
    _expert_rmsnorm_weighted_sum_kernel[(T,)](
        rows,
        rows.stride(0),
        row_index,
        gate_valid if gate_valid is not None else row_index,
        topk_ids,
        expert_map if expert_map is not None else topk_ids,
        topk_weights,
        scales,
        scales.stride(0),
        out,
        out.stride(0),
        H,
        eps,
        TOP_K=top_k,
        HAS_VALID=gate_valid is not None,
        HAS_EXPERT_MAP=expert_map is not None,
        BLOCK=triton.next_power_of_2(H),
        num_warps=8,
    )
    return out


def ergo_experts(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    expert_map: torch.Tensor,
    norm_scale: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """This rank's share of Ergo's routed experts, fp32 [T, H].

    ``x`` bf16 [T, H]; ``topk_*`` [T, k] with global expert ids; ``w1`` [E_l,
    I, H/2] / ``w2`` [E_l, H, I/2] packed MXFP4 (uint8) with E8M0 scales [E_l,
    I, H/32] / [E_l, H, I/32], as the checkpoint stores them; ``expert_map``
    int32 [E + 1]: global id -> local slot, -1 where another rank owns it (the
    trailing entry the sentinel); ``norm_scale`` [E_l, H] fp32. Routes to
    other ranks' experts are left out: the caller sums the ranks' outputs."""
    from aiter.ops.triton.moe.moe_op_gemm_a8w4 import moe_gemm_a8w4
    from aiter.ops.triton.moe.quant_moe import downcast_to_mxfp

    from atom.model_ops.fused_moe_triton import routing_from_dispatched

    T = x.shape[0]
    H = x.shape[-1]
    num_local = w1.shape[0]
    if T == 0:
        return torch.zeros(0, H, dtype=torch.float32, device=x.device)
    routing_data, gather_idx, scatter_idx, gate_valid, _ = routing_from_dispatched(
        topk_weights, topk_ids, expert_map, num_local, None
    )
    xq, x_scale = downcast_to_mxfp(x.contiguous(), torch.float8_e4m3fn, axis=-1)
    # GEMM1: one bf16 row per route, in expert-sorted order.
    h = moe_gemm_a8w4(
        xq,
        w1.transpose(-2, -1),
        x_scale,
        w1_scale.transpose(-2, -1),
        routing_data=routing_data,
        gather_indx=gather_idx,
        out_dtype=torch.bfloat16,
    )
    # ReLU^2 in fp32, rounded to bf16 (as the reference's experts), then MXFP8.
    h = torch.relu(h.float()).square_().to(torch.bfloat16)
    hq, h_scale = downcast_to_mxfp(h, torch.float8_e4m3fn, axis=-1)
    # GEMM2 without the scatter reduction: the route rows stay sorted.
    y = moe_gemm_a8w4(
        hq,
        w2.transpose(-2, -1),
        h_scale,
        w2_scale.transpose(-2, -1),
        routing_data=routing_data,
        out_dtype=torch.bfloat16,
    )
    return expert_rmsnorm_weighted_sum(
        y,
        scatter_idx,
        topk_ids,
        topk_weights,
        norm_scale,
        eps,
        gate_valid=gate_valid,
        expert_map=expert_map,
    )


def make_expert_map(
    num_experts: int, first_local: int, num_local: int, device
) -> torch.Tensor:
    """int32 [E + 1]: global expert id -> local slot (-1 off this rank), and the
    trailing -1 sentinel ``routing_from_dispatched`` expects."""
    expert_map = torch.full((num_experts + 1,), -1, dtype=torch.int32)
    expert_map[first_local : first_local + num_local] = torch.arange(
        num_local, dtype=torch.int32
    )
    return expert_map.to(device)
