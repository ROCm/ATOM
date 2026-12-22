# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Same 16-row router MFMA and part order in every CTA. Launch independent token tiles as grid Y."""

# import order kept as in the measured runs (I001)
import functools  # noqa: I001
import torch
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, range_constexpr

# import kept as in the measured runs (F401)
from flydsl.expr.typing import Int64, T  # noqa: F401
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from atom.mono.device.ops import bf16_pair, kernel_symbol, launcher, row_sum, rsrc
from atom.mono.plan.execution import THREADS, WAVES
from atom.model_ops.deepseek_v41.router import (
    router_weight_loads,
    router_x_loads,
    router_tile_mfma,
    router_logits,
    PARTS,
    ROWS,
    EXPERTS,
)

_CURRENT = fx.Stream(None)


@functools.cache
def grid(groups):
    @fx.struct
    class Smem:
        red: fx.Array[fx.Float32, WAVES * 64 * 4, 16]

    name = kernel_symbol("v41_kl_tiles", s=groups)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(x: Int64, w: Int64, out: Int64):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        t0 = fx.block_idx.y * 16
        red = fx.SharedAllocator().allocate(Smem).peek().red.ptr
        mine = tid < ROWS // 2 * 16
        rp = tid % (ROWS // 2)
        t = fx.min(tid // (ROWS // 2), 15)
        acc0, acc1 = fx.Float32(0.0), fx.Float32(0.0)
        for part in range_constexpr(PARTS):
            lane = tid % 64
            wave = tid // 64
            wvs = router_weight_loads(w, bid, part, lane, wave)
            xvs = router_x_loads(x, part, 16, lane, wave, t0=t0)
            router_tile_mfma(wvs, xvs, lane, wave, red)
            gpu.barrier()
            acc0 = acc0 + row_sum(red, 2 * rp, t)
            acc1 = acc1 + row_sum(red, 2 * rp + 1, t)
            gpu.barrier()
        if mine:
            bo.buffer_store(
                bf16_pair(acc0, acc1).bitcast(fx.Int32),
                rsrc(out),
                ((t0 + t) * EXPERTS + bid * ROWS + 2 * rp) // 2,
            )

    @launcher(name)
    def launch(x: Int64, w: Int64, out: Int64, stream: fx.Stream = _CURRENT):
        kernel(x, w, out).launch(
            grid=(EXPERTS // ROWS, groups), block=(THREADS,), stream=stream
        )

    return launch


def tiles(x, w):
    n = len(x)
    assert n and x.shape == (n, 5120) and w.shape == (384, 5120)
    assert x.dtype == w.dtype == torch.bfloat16 and w.is_contiguous()
    x = x.contiguous()
    if n <= 16:
        return router_logits(x, w)
    out = x.new_empty(n, 384)
    start = 0
    stream = torch.cuda.current_stream()
    for chunk in (8192, 2048, 512, 128, 32):
        if n - start >= chunk:
            run = grid(chunk // 16)
            while n - start >= chunk:
                _run_compiled(
                    run,
                    x[start:].data_ptr(),
                    w.data_ptr(),
                    out[start:].data_ptr(),
                    stream,
                )
                start += chunk
    for row in range(start, n, 16):
        out[row : row + 16].copy_(router_logits(x[row : row + 16], w))
    return out
