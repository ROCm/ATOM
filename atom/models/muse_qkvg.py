# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Muse attention input projection (qkv + output gate, N = 4608) with the FP8 small-M window decided where the row count is known.

TokenSpeed runs this projection through an FP8 GEMM (per-row E4M3 activations, per-output-channel E4M3 weights, BF16 output) for decode / verify
forwards of 33..128 rows and in BF16 otherwise.  ``MuseSparkAttention.forward_heads`` used to take that decision in Python inside the model forward,
which Dynamo evaluates once, while tracing, with whichever batch it traces first (the prefill warm-up: 24,576 rows, is_prefill), so the compiled
decode graphs never contained the FP8 branch for the serving configuration.  The decision is moved into the body of one opaque custom op: the body
runs eagerly, so every captured decode graph records the branch of its own row count (graph capture runs the body once per captured size),
and prefill batches (is_prefill) run it eagerly at their own row count.  Nothing here reads an environment variable.

Determinism: ``_encode_rows`` (one program per row, no atomics), the Triton a8w8 GEMM (``gemm_a8w8``: a fixed config per shape, K-split 1 at every row count of
the window, so no split-K reduction) and the BF16 GEMM do not depend on run order.
"""

import torch
from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.tuned_gemm import tgemm

from atom.models.muse_fixed_fp8 import (
    encode_rows,
    fp8_projection_applies,
    muse_qkvg_gemm,
)
from atom.utils.forward_context import get_forward_context


def _muse_qkvg_project_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_fp8: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    return torch.empty((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)


@torch_compile_guard(gen_fake=_muse_qkvg_project_fake, mutates_args=[])
def muse_qkvg_project(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_fp8: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    """``x @ weight.T`` for the concatenated [qkv; gate] weight [N, K] (BF16), or its FP8 form when this forward is a decode / verify
    forward of 33..128 rows (``fp8_projection_applies``).  ``weight_fp8`` [N, K] E4M3 and ``weight_scale`` [N, 1] FP32 are the
    per-output-channel quantisation of ``weight`` made after loading."""
    if fp8_projection_applies(x.shape[0], get_forward_context().context.is_prefill):
        codes, scales = encode_rows(x)
        return muse_qkvg_gemm(codes, weight_fp8, scales, weight_scale)
    return tgemm.mm(x, weight, otype=x.dtype)
