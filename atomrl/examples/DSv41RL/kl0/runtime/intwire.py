# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Lossless transport for promoted BF16 features with FP32 side columns, EP8 only.

Use only on inputs formed by widening BF16, never on a summed FP32 derivative.
Each word holds two existing BF16 codes or one intact FP32 field.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _encode(X, Y, WIDTH: tl.constexpr, PACK: tl.constexpr):
    i = tl.program_id(0)
    k = tl.program_id(1) * 512 + tl.arange(0, 512)
    if tl.program_id(1) < 5:
        lo = tl.load(X + i * WIDTH + 2 * k).to(tl.uint32, bitcast=True)
        hi = tl.load(X + i * WIDTH + 2 * k + 1).to(tl.uint32, bitcast=True)
        tl.store(
            Y + i * PACK + k,
            ((lo >> 16) | (hi & 0xFFFF0000)).to(tl.int32, bitcast=True),
        )
    else:
        a = tl.arange(0, 32)
        v = tl.load(X + i * WIDTH + 5120 + a, mask=a < WIDTH - 5120, other=0.0)
        tl.store(
            Y + i * PACK + 2560 + a, v.to(tl.int32, bitcast=True), mask=a < WIDTH - 5120
        )


@triton.jit
def _decode(X, Y, WIDTH: tl.constexpr, PACK: tl.constexpr):
    i = tl.program_id(0)
    k = tl.program_id(1) * 512 + tl.arange(0, 512)
    if tl.program_id(1) < 5:
        v = tl.load(X + i * PACK + k).to(tl.uint32, bitcast=True)
        tl.store(Y + i * WIDTH + 2 * k, (v << 16).to(tl.float32, bitcast=True))
        tl.store(
            Y + i * WIDTH + 2 * k + 1, (v & 0xFFFF0000).to(tl.float32, bitcast=True)
        )
    else:
        a = tl.arange(0, 32)
        w = tl.load(X + i * PACK + 2560 + a, mask=a < WIDTH - 5120, other=0)
        tl.store(
            Y + i * WIDTH + 5120 + a,
            w.to(tl.float32, bitcast=True),
            mask=a < WIDTH - 5120,
        )


def encode(x):
    m, n = x.shape
    assert n in (5132, 5152) and x.dtype == torch.float32
    out = x.new_empty((m, n - 2560), dtype=torch.int32)
    if m:
        _encode[(m, 6)](x.contiguous(), out, n, n - 2560)
    return out


def decode(x):
    m, n = x.shape
    assert n in (2572, 2592) and x.dtype == torch.int32
    out = x.new_empty((m, n + 2560), dtype=torch.float32)
    if m:
        _decode[(m, 6)](x.contiguous(), out, n + 2560, n)
    return out
