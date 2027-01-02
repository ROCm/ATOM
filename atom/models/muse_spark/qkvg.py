# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Muse attention input projection (qkv + output gate, N = 4608) with the FP8 small-M window decided where the row count is known.

TokenSpeed runs this projection through an FP8 GEMM (per-row E4M3 activations, per-output-channel E4M3 weights, BF16 output) for decode / verify
forwards of 33..512 rows and in BF16 otherwise.  ``MuseSparkAttention.forward_heads`` used to take that decision in Python inside the model forward,
which Dynamo evaluates once, while tracing, with whichever batch it traces first (the prefill warm-up: 24,576 rows, is_prefill), so the compiled
decode graphs never contained the FP8 branch for the serving configuration.  The decision is moved into the body of one opaque custom op: the body
runs eagerly, so every captured decode graph records the branch of its own row count (graph capture runs the body once per captured size),
and prefill batches (is_prefill) run it eagerly at their own row count.  Nothing here reads an environment variable.

Determinism: ``_encode_rows`` (one program per row, no atomics), the Triton a8w8 GEMM (``gemm_a8w8``: a fixed config per shape, K-split 1 at every row count of
the window, so no split-K reduction), the FlyDSL preshuffle a8w8 GEMM (tuned split-K=1 rows through the public ``gemm_a8w8_bpreshuffle`` entry, one program
per output tile, no atomics) and the BF16 GEMM do not depend on run order.
"""

import torch
from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.tuned_gemm import tgemm

from atom.models.muse_spark.fixed_fp8 import (
    encode_rows,
    fp8_projection_applies,
    muse_qkvg_gemm,
    muse_qkvg_gemm_flydsl,
)
from atom.utils.forward_context import get_forward_context


def _run_fp8_qkvg(codes, scales, weight_fp8, weight_scale, weight_fp8_shuffled):
    if weight_fp8_shuffled is not None:
        return muse_qkvg_gemm_flydsl(codes, weight_fp8_shuffled, scales, weight_scale)
    return muse_qkvg_gemm(codes, weight_fp8, scales, weight_scale)


def _muse_qkvg_project_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_fp8: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_fp8_shuffled: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.empty((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)


@torch_compile_guard(gen_fake=_muse_qkvg_project_fake, mutates_args=[])
def muse_qkvg_project(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_fp8: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_fp8_shuffled: torch.Tensor | None = None,
) -> torch.Tensor:
    """``x @ weight.T`` for the concatenated [qkv; gate] weight [N, K] (BF16), or its FP8 form when this forward is a decode / verify
    forward of 33..512 rows (``fp8_projection_applies``).  ``weight_fp8`` [N, K] E4M3 and ``weight_scale`` [N, 1] FP32 are the
    per-output-channel quantisation of ``weight`` made after loading; ``weight_fp8_shuffled`` is that weight in aiter's (16, 16)
    FlyDSL preshuffle layout, or None to keep the Triton ``gemm_a8w8`` development arm.
    """
    if fp8_projection_applies(x.shape[0], get_forward_context().context.is_prefill):
        codes, scales = encode_rows(x)
        return _run_fp8_qkvg(
            codes, scales, weight_fp8, weight_scale, weight_fp8_shuffled
        )
    return tgemm.mm(x, weight, otype=x.dtype)


def _muse_qkvg_project_encoded_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_fp8: torch.Tensor,
    weight_scale: torch.Tensor,
    codes_buf: torch.Tensor,
    scales_buf: torch.Tensor,
    weight_fp8_shuffled: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.empty((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)


@torch_compile_guard(gen_fake=_muse_qkvg_project_encoded_fake, mutates_args=[])
def muse_qkvg_project_encoded(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_fp8: torch.Tensor,
    weight_scale: torch.Tensor,
    codes_buf: torch.Tensor,
    scales_buf: torch.Tensor,
    weight_fp8_shuffled: torch.Tensor | None = None,
) -> torch.Tensor:
    """``muse_qkvg_project`` consuming the E4M3 codes and fp32 scales that
    ``muse_k1::gate_boundary_encode`` wrote into ``codes_buf[:M]`` / ``scales_buf[:M]``
    when ``fp8_projection_applies`` holds; otherwise runs the BF16 GEMM over ``x``."""
    rows = x.shape[0]
    if fp8_projection_applies(rows, get_forward_context().context.is_prefill):
        return _run_fp8_qkvg(
            codes_buf[:rows],
            scales_buf[:rows],
            weight_fp8,
            weight_scale,
            weight_fp8_shuffled,
        )
    return tgemm.mm(x, weight, otype=x.dtype)
