# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Direct EP dispatch. Pack BF16 bytes and FP32 side fields without a promoted row matrix."""

import torch
import triton
import triton.language as tl
from intwire import decode


@triton.jit
def _pack(X, V, I, ROWS, OUT):
    t = tl.program_id(0)
    block = tl.program_id(1)
    r = tl.load(ROWS + t).to(tl.int64)
    o = t.to(tl.int64) * 2572
    if block < 5:
        c = block * 512 + tl.arange(0, 512)
        w = tl.load(X + r * 2560 + c)
        tl.store(OUT + o + c, w)
    else:
        s = tl.arange(0, 8)
        weight = tl.load(V + r * 6 + s, mask=s < 6, other=0)
        ids = tl.load(I + r * 6 + s, mask=s < 6, other=0).to(tl.float32)
        tl.store(OUT + o + 2560 + s, weight, mask=s < 6)
        tl.store(OUT + o + 2566 + s, ids.to(tl.int32, bitcast=True), mask=s < 6)


def pack(x, v, i, rows):
    assert x.dtype == torch.bfloat16 and x.shape == (len(x), 5120)
    assert v.dtype == torch.float32 and i.dtype in (torch.int32, torch.int64)
    assert v.shape == i.shape == (len(x), 6)
    assert rows.dtype == torch.int64 and rows.ndim == 1
    out = x.new_empty((len(rows), 2572), dtype=torch.int32)
    if len(rows):
        _pack[(len(rows), 6)](
            x.contiguous().view(torch.int32),
            v.contiguous().view(torch.int32),
            i.contiguous(),
            rows.contiguous(),
            out,
        )
    return out


class Direct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, v, i, rows, send, recv, group):
        from kl_ep import exchange

        ctx.save_for_backward(rows)
        ctx.options = recv, send, group
        ctx.n = len(x)
        msg = pack(x, v, i, rows)
        return decode(exchange(msg, send, recv, group))

    @staticmethod
    def backward(ctx, grad):
        from kl_ep import exchange

        (rows,) = ctx.saved_tensors
        assert grad.dtype == torch.float32 and grad.shape[1] == 5132
        dy = exchange(grad, *ctx.options)
        # Match the native advanced-index adjoint before casting dX to BF16.
        dx = dy.new_zeros((ctx.n, 5132))
        dx.index_put_((rows,), dy, accumulate=True)
        return dx[:, :5120].bfloat16(), dx[:, 5120:5126], None, None, None, None, None
