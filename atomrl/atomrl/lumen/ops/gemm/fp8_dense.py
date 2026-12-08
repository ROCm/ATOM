# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Blockwise FP8 dense linears with ATOM rollout's ``per_block_fp8`` arithmetic.

The weight is quantized with ATOM's 128x128 function once per optimizer step
and reused by every forward and DGrad until the next ``optimizer.step()``; a
global optimizer post-step hook bumps the generation and frees the cache.

Forward and DGrad run aiter's blockscale bpreshuffle GEMM on the (16, 16)-
shuffled weight with kernels from ``configs/gemm/qwen3_fp8_blockscale_bpreshuffle_gemm_gfx950.csv``.
Every forward-shape row is a CK bpreshuffle or cktile 192x256x128_4x2x1
kernel, which give the same bits at any M; ATOM rollout reads the same table
(ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE=1,
AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE), so a training row equals the
row rollout computed. WGrad is BF16.

Weights: this module quantizes the 2-D dense linears (``_quant_weights``, ATOM's
``quantize_weight_to_fp8_128x128_blockscale``); the 3-D MoE experts are quantized in
``atomrl.moe.batch_invariant_fp8_experts.quant_weight_atom`` (ATOM's
``quant_weight_online``), so no weight goes through both. The kernels round
differently in form (this one rounds to the e4m3 grid in fp32 first, that one casts
directly) and write the same bytes: ``test_dense_and_expert_fp8_weight_quantizers_agree``.

Memory: each owner holds two FP8 copies of its weights until the next optimizer step,
the forward weight ``q`` and its transpose ``t`` for DGrad, so about 2 bytes per
parameter (Qwen3-8B: 6.9 B dense linear parameters, about 14 GB for the unsharded
weights, estimated from the parameter count, not measured). The
transpose is also referenced from the autograd node (``ctx.t``), so
``saved_tensors_hooks`` offload does not move it, and it would not free memory if it
did: the per-owner cache keeps the same tensors until the step.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from atomrl.lumen.ops.gemm.weight_generation import WeightGeneration

_WEIGHTS = WeightGeneration("_lumen_fp8_dense_w")
# Invalidate every cached FP8 weight and free it after an optimizer step.
bump_generation = _WEIGHTS.bump


def _fp8():
    from aiter import dtypes

    return dtypes.fp8


def _act_quant(x2):
    from aiter import QuantType, get_hip_quant

    return get_hip_quant(QuantType.per_1x128)(
        x2, quant_dtype=_fp8(), transpose_scale=False
    )


@triton.jit
def _store_tile(P, tile, row0, col0, width):
    """Store a 128x128 FP8 tile at (row0, col0) of a [*, width] matrix in
    aiter's shuffle_weight(layout=(16, 16)) order.

    In the shuffle each 16-row group of a 128-column span is one contiguous
    2048-byte run, so the tile is permuted in registers and stored as 8 runs.
    """
    runs = tl.reshape(
        tl.permute(tl.reshape(tile, (8, 16, 4, 2, 16)), (0, 2, 3, 1, 4)), (8, 2048)
    )
    g16 = row0 // 16 + tl.arange(0, 8)
    off = (g16[:, None] * (width // 32) + col0 // 32) * 512 + tl.arange(0, 2048)[
        None, :
    ]
    tl.store(P + off, runs)


@triton.jit
def _round_e4m3(x):
    """Round fp32 (|x| <= 448) to the nearest-even e4m3fn value, in fp32, so the
    following cast is exact (a direct cast rounds twice)."""
    e = ((x.to(tl.uint32, bitcast=True) >> 23) & 0xFF).to(tl.int32) - 127
    e = tl.maximum(e, -6) - 3
    step = ((e + 127) << 23).to(tl.uint32).to(tl.float32, bitcast=True)
    inv_step = ((127 - e) << 23).to(tl.uint32).to(tl.float32, bitcast=True)
    return libdevice.nearbyint(x * inv_step) * step


@triton.jit
def _quant_w128_kernel(W, Q, T, S, ST, stride_w, K, NT, row_off):
    """ATOM's quantize_weight_to_fp8_128x128_blockscale on one 128x128 tile of
    one piece of a row-stacked weight, bit for bit: ``amax / 448`` is torch's
    multiply by the fp32 reciprocal, ``w / scale`` an IEEE division, then the
    clamp and a round-to-nearest-even cast.

    Writes the shuffled FP8 tile and its shuffled transpose, and both scale
    layouts.
    """
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    r = pid_n * 128 + tl.arange(0, 128)
    c = pid_k * 128 + tl.arange(0, 128)
    w = tl.load(W + r[:, None] * stride_w + c[None, :]).to(tl.float32)
    amax = tl.max(tl.max(tl.abs(w), axis=1), axis=0)
    s = tl.maximum(amax * tl.math.div_rn(1.0, 448.0), 1.1754943508222875e-38)
    q = _round_e4m3(tl.clamp(tl.math.div_rn(w, s), -448.0, 448.0)).to(
        Q.dtype.element_ty
    )
    row0 = row_off + pid_n * 128
    _store_tile(Q, q, row0, pid_k * 128, K)
    _store_tile(T, tl.trans(q), pid_k * 128, row0, NT)
    nb = row0 // 128
    tl.store(S + nb * (K // 128) + pid_k, s)
    tl.store(ST + pid_k * (NT // 128) + nb, s)


def _quant_weights(weights):
    """(q, s, t, t_s) of the row-stacked weights, q [N, K] and t = q^T [K, N] shuffled."""
    k = weights[0].shape[1]
    nt = sum(w.shape[0] for w in weights)
    dev = weights[0].device
    fp8 = _fp8()
    q = torch.empty(nt, k, dtype=fp8, device=dev)
    t = torch.empty(k, nt, dtype=fp8, device=dev)
    s = torch.empty(nt // 128, k // 128, dtype=torch.float32, device=dev)
    t_s = torch.empty(k // 128, nt // 128, dtype=torch.float32, device=dev)
    off = 0
    for w in weights:
        n = w.shape[0]
        if n % 128 or k % 128 or w.stride(1) != 1:
            raise RuntimeError(
                f"FP8 dense weight quant needs 128-aligned, row-major pieces, got {tuple(w.shape)}"
            )
        _quant_w128_kernel[(n // 128, k // 128)](
            w, q, t, s, t_s, w.stride(0), k, nt, off, num_warps=8
        )
        off += n
    return q, s, t, t_s


def _weight_entry(owner, weights):
    generation = _WEIGHTS.value
    entry = owner.__dict__.get("_lumen_fp8_dense_w")
    if entry is None or entry[0] != generation:
        with torch.no_grad():
            entry = (generation, *_quant_weights([w.detach() for w in weights]))
        owner.__dict__["_lumen_fp8_dense_w"] = entry
        _WEIGHTS.track(owner)
    return entry


_BPRESHUFFLE = {}
_TABLE_PATH = (
    Path(__file__).resolve().parent.parent
    / "configs"
    / "qwen3_fp8_blockscale_bpreshuffle_gemm_gfx950.csv"
)


@functools.cache
def _builtin_tables() -> bool:
    """``ATOMRL_FP8_GEMM_TABLE=default``, read once per process.

    Trainer and rollout must pick the same tables for the whole run, so a later change
    to ``os.environ`` must not switch them. A test that sets the variable calls
    :func:`reset_env_cache` afterwards.
    """
    return os.environ.get("ATOMRL_FP8_GEMM_TABLE", "tuned") == "default"


def reset_env_cache() -> None:
    """Forget the table switch read so far; the next call reads the environment again."""
    _builtin_tables.cache_clear()


def _bpreshuffle_config(m, n, k):
    """Kernel row of Lumen's table (Qwen3-8B and Qwen3-30B-A3B shapes), or None for aiter's choice.

    ``ATOMRL_FP8_GEMM_TABLE=default`` returns None on the trainer too, matching the rollout
    side, which then reads aiter's built-in tables.

    The switch is read once per process (:func:`_builtin_tables`). The table file is
    fixed, and each (m, n, k) row is looked up once per process and kept in
    ``_BPRESHUFFLE``; a test that needs a different table starts a new process or
    clears that dict.
    """
    if _builtin_tables():
        return None
    key = (m, n, k)
    if key not in _BPRESHUFFLE:
        if not _TABLE_PATH.is_file():
            raise FileNotFoundError(
                f"FP8 bpreshuffle tile table missing: {_TABLE_PATH} "
                "(set ATOMRL_FP8_GEMM_TABLE=default to use aiter's tables)"
            )
        from aiter.ops.gemm_op_a8w8 import get_CKGEMM_config

        config = get_CKGEMM_config(m, n, k, str(_TABLE_PATH))
        if config is not None and config["libtype"] not in ("cktile", "ck", "asm"):
            config = None
        _BPRESHUFFLE[key] = config
    return _BPRESHUFFLE[key]


def _gemm(a_q, a_s, b, b_s):
    """Y[M, N] = A[M, K] @ B[N, K]^T with 1x128 A scales and 128x128 B scales."""
    import aiter

    # The kernels read the (M, K // 128) activation scale from a K-major buffer:
    # the memory of the transposed scale, presented under the logical shape.
    # This is intentionally not a reshape of the same matrix; aiter's own tests
    # build the activation scale of these bpreshuffle kernels the same way
    # (op_tests/test_gemm_a8w8_blockscale_bpreshuffle_out.py:
    # ``(...).t().contiguous().view(m, -1)``). For a per-token scale of shape
    # (M, 1) it is the identity.
    a_s_kmajor = a_s.t().contiguous().view(*a_s.shape)
    m, n, k = a_q.shape[0], b.shape[0], a_q.shape[1]
    config = _bpreshuffle_config(m, n, k)
    if config is None:
        return aiter.gemm_a8w8_blockscale_bpreshuffle(
            a_q, b, a_s_kmajor, b_s, torch.bfloat16
        )
    from aiter.ops import gemm_op_a8w8 as ops

    y = torch.empty(m, n, dtype=torch.bfloat16, device=a_q.device)
    lib, name = config["libtype"], str(config["kernelName"])
    if lib == "cktile":
        return ops.gemm_a8w8_blockscale_bpreshuffle_cktile(
            a_q, b, a_s_kmajor, b_s, y, kernelName=name
        )
    if lib == "ck":
        return ops.gemm_a8w8_blockscale_bpreshuffle_ck(
            a_q, b, a_s_kmajor, b_s, y, kernelName=name
        )
    return ops.gemm_a8w8_blockscale_bpreshuffle_asm(
        a_q, b, y, a_s_kmajor, b_s, splitK=int(config["splitK"]), kernelName=name
    )


class _FP8DenseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, owner, *weights):
        k = x.shape[-1]
        x2 = x.reshape(-1, k)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        _gen, q, s, t, t_s = _weight_entry(owner, weights)
        x_q, x_s = _act_quant(x2)
        y = _gemm(x_q, x_s, q, s)
        ctx.save_for_backward(x2)
        # t and t_s are neither inputs nor outputs of this Function; they are
        # copies made by _quant_weights, not views of the weights or of FSDP's
        # unsharded buffers. Holding them on ctx keeps them alive until this
        # node's backward has run, even after bump_generation drops the cache
        # entry; save_for_backward is for inputs and outputs.
        ctx.t = (t, t_s)
        ctx.sizes = tuple(w.shape[0] for w in weights)
        ctx.x_shape = x.shape
        ctx.w_dtype = weights[0].dtype
        return y.view(*x.shape[:-1], y.shape[-1])

    @staticmethod
    def backward(ctx, grad_out):
        (x2,) = ctx.saved_tensors
        g2 = grad_out.reshape(-1, grad_out.shape[-1])
        if not g2.is_contiguous():
            g2 = g2.contiguous()
        if g2.dtype != torch.bfloat16:
            g2 = g2.bfloat16()
        g_q, g_s = _act_quant(g2)
        dx = _gemm(g_q, g_s, *ctx.t).view(ctx.x_shape)
        dw = g2.t().mm(x2)
        if dw.dtype != ctx.w_dtype:
            dw = dw.to(ctx.w_dtype)
        grads = dw.split(ctx.sizes, dim=0) if len(ctx.sizes) > 1 else (dw,)
        return (dx, None, *grads)


def fp8_dense(x, owner, *weights):
    """``x @ cat(weights).T`` in blockwise FP8; ``owner`` holds the weight cache."""
    _WEIGHTS.ensure_hook()
    return _FP8DenseFn.apply(x, owner, *weights)
