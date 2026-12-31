# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# Adapted from the online softmax in sparse_attn.py to handle empty rows.
# The original vLLM code remains under Apache-2.0.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Online softmax shared by MiniMax M3 packed and split KV attention."""

import triton
import triton.language as tl


@triton.jit
def softmax_shift(x):
    # Subtract a finite shift even when every score is -inf. Keep the actual
    # maximum at -inf so a later block can establish a negative maximum.
    return tl.where(x == float("-inf"), 0.0, x)


@triton.jit
def sparse_softmax_step(qk, m_i, lse_i):
    m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
    shift = softmax_shift(m_ij)
    p = tl.exp2(qk - shift[:, None])
    alpha = tl.exp2(m_i - shift)
    denom = tl.exp2(lse_i - shift) + tl.sum(p, axis=1)
    # A nonempty row has at least one unit weight. An empty one keeps lse=-inf.
    lse_ij = m_ij + tl.log2(tl.maximum(denom, 1.0))
    return p, alpha, m_ij, lse_ij
