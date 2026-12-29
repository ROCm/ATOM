# SPDX-License-Identifier: MIT
"""FP4 NATURAL decode projection. Keep the 256-element reduction tree."""

import torch
import triton
import triton.language as tl
from aiter.ops.triton._triton_kernels.quant.quant import _mxfp4_quant_op


@triton.jit
def _project(Q, Pos, CS, X, W, Values, Scales, Weights, UNROLL: tl.constexpr):
    row = tl.program_id(0)
    heads = tl.program_id(1) * 4 + tl.arange(0, 4)
    pairs = tl.arange(0, 64)
    addr = row * 32 + heads
    pos = tl.load(Pos + row)
    x = tl.load(Q + addr[:, None] * 128 + tl.arange(0, 128)[None, :]).to(tl.float32)
    even, odd = tl.split(tl.reshape(x, (4, 64, 2)))
    cs = CS + pos * 64 + tl.maximum(pairs - 32, 0)
    c = tl.load(cs).to(tl.float32)
    s = tl.load(cs + 32).to(tl.float32)
    a = tl.where(pairs >= 32, even * c - odd * s, even)
    b = tl.where(pairs >= 32, odd * c + even * s, odd)
    q = tl.reshape(tl.join(a, b), (4, 128)).to(tl.bfloat16).to(tl.float32)
    v, scale = _mxfp4_quant_op(q, 128, 4, 32, SCALING_MODE=1, USE_ASM=True)
    tl.store(Values + addr[:, None] * 64 + pairs[None, :], v)
    tl.store(Scales + addr[:, None] * 4 + tl.arange(0, 4)[None, :], scale)
    acc = tl.zeros((4,), tl.float32)
    for group in range(20 // UNROLL):
        for j in tl.static_range(UNROLL):
            col = (group * UNROLL + j) * 256 + tl.arange(0, 256)
            h = tl.load(X + row * 5120 + col).to(tl.float32)
            w = tl.load(W + heads[:, None] * 5120 + col[None, :]).to(tl.float32)
            acc += tl.sum(h[None, :] * w, axis=1)
    tl.store(Weights + addr, acc.to(tl.bfloat16))


def project(q, pos, cs, x, w, unroll=4):
    n = pos.numel()
    v = torch.empty((n, 1, 32, 64), device=x.device, dtype=torch.uint8)
    s = torch.empty((n, 1, 32, 4), device=x.device, dtype=torch.uint8)
    weights = torch.empty((n, 32), device=x.device, dtype=torch.bfloat16)
    _project[(n, 8)](q, pos, cs, x, w, v, s, weights, unroll, num_warps=1)
    return (v, s), weights
