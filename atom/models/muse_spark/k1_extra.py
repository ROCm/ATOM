# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Additional fused kernels for Muse Spark (gfx950, wave64):

attn_out_gate : o_n = head_rms(o) (per 64-dim head, weightless) ; out = bf16(o_n * sigmoid(gate))
    replaces the Inductor reduction + pointwise pair.  (aiter #9214 has a Triton variant with bf16 sigmoid rounding for
    gfx1250; this one follows the compiled ATOM numerics: fp32 sigmoid, one bf16 store.)
pre_expert_norm_expand : h = bf16((x * rsqrt(mean(x^2)+eps)) * w) ; out[m*top_k+j] = h  (j < top_k)
    replaces the Inductor norm + repeat_interleave(top_k) pair.
"""

import functools

import torch

from atom.models.muse_spark.k1_prologue import _unpack2

_flydsl_ready = False


def _ensure_flydsl():
    """Import FlyDSL and its AITER helpers on first kernel build.

    Returns ``(_run_compiled, fx)`` so callers bind their launcher and stream
    helper locally instead of reading lazily bound module globals.
    """
    global _flydsl_ready, flyc, fx, bld, bst, lds_ld, lds_st, rsrc, _run_compiled
    global gpu, range_constexpr, fmath, Int32, Int64, T
    if _flydsl_ready:
        return _run_compiled, fx
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.mega_moe_tp.common import (
        bld,
        bst,
        lds_ld,
        lds_st,
        rsrc,
    )
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
    from flydsl.expr import gpu, range_constexpr
    from flydsl.expr import math as fmath
    from flydsl.expr.typing import Int32, Int64, T

    from atom.models.muse_spark import k1_prologue

    k1_prologue._ensure_flydsl()
    _flydsl_ready = True
    return _run_compiled, fx


def _wave_sum(x, width=64):
    off = width // 2
    while off >= 1:
        x = x + x.shuffle_xor(off, width)
        off //= 2
    return x


@functools.cache
def build_attn_out_gate(heads: int = 32, d: int = 64):
    _ensure_flydsl()
    threads = heads * 16

    @flyc.kernel(
        name=f"muse_k1_attn_out_gate_h{heads}", known_block_size=[threads, 1, 1]
    )
    def kernel(
        o_addr: Int64, g_addr: Int64, out_addr: Int64, g_stride: Int32, eps: fx.Float32
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        g = tid // fx.Int32(16)
        l = tid % fx.Int32(16)
        t = fx.Int64(gpu.block_id("x"))
        row = heads * d * 2
        o_rs = rsrc(o_addr + t * fx.Int64(row), row)
        g_rs = rsrc(g_addr + t * fx.Int64(g_stride) * fx.Int64(2), row)
        out_rs = rsrc(out_addr + t * fx.Int64(row), row)
        boff = g * fx.Int32(d * 2) + l * fx.Int32(4)
        a0, a1 = _unpack2(fx.Int32(bld(o_rs, boff, 0, T.i32)))
        b0, b1 = _unpack2(fx.Int32(bld(o_rs, boff + fx.Int32(64), 0, T.i32)))
        g0, g1 = _unpack2(fx.Int32(bld(g_rs, boff, 0, T.i32)))
        g2, g3 = _unpack2(fx.Int32(bld(g_rs, boff + fx.Int32(64), 0, T.i32)))
        ss = a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1
        for off in (8, 4, 2, 1):
            ss = ss + ss.shuffle_xor(off, 16)
        inv = fmath.rsqrt(ss * fx.Float32(1.0 / d) + eps)

        def sig(x):
            return fx.Float32(1.0) / (fx.Float32(1.0) + fmath.exp(fx.Float32(0.0) - x))

        res = fx.Vector.from_elements(
            [
                a0 * inv * sig(g0),
                a1 * inv * sig(g1),
                b0 * inv * sig(g2),
                b1 * inv * sig(g3),
            ],
            fx.Float32,
        )
        lo = res.to(fx.BFloat16).bitcast(fx.Int32)
        bst(lo[0], out_rs, boff, 0, 0)
        bst(lo[1], out_rs, boff + fx.Int32(64), 0, 0)

    @flyc.jit
    def launch(
        o_addr: Int64,
        g_addr: Int64,
        out_addr: Int64,
        rows: Int32,
        g_stride: Int32,
        eps: fx.Float32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008 - FlyDSL's launch default
    ):
        kernel(o_addr, g_addr, out_addr, g_stride, eps).launch(
            grid=(fx.Int64(rows), 1, 1), block=(threads, 1, 1), stream=stream
        )

    return launch


def attn_out_gate_flydsl(o, gate, eps, heads=32, d=64):
    """o [T, heads*d] bf16 contiguous; gate [T, heads*d] bf16 (row stride may differ, unit col stride)."""
    T_ = o.shape[0]
    assert (
        o.dtype == gate.dtype == torch.bfloat16
        and o.is_contiguous()
        and gate.stride(1) == 1
    )
    out = torch.empty_like(o)
    if T_ == 0:
        return out
    run, fx = _ensure_flydsl()
    fn = build_attn_out_gate(heads, d)
    run(
        fn,
        o.data_ptr(),
        gate.data_ptr(),
        out.data_ptr(),
        T_,
        gate.stride(0),
        float(eps),
        fx.Stream(torch.cuda.current_stream()),
    )
    return out


@functools.cache
def build_norm_expand(hidden: int = 4096, topk: int = 8):
    _ensure_flydsl()
    vectors = hidden // 8
    threads = vectors
    waves = threads // 64
    brow = hidden * 2

    @flyc.kernel(
        name=f"muse_k1_norm_expand_h{hidden}_k{topk}", known_block_size=[threads, 1, 1]
    )
    def kernel(x_addr: Int64, w_addr: Int64, out_addr: Int64, eps: fx.Float32):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid % fx.Int32(64)
        wave = tid // fx.Int32(64)
        row = fx.Int64(gpu.block_id("x"))
        x_rs = rsrc(x_addr + row * fx.Int64(brow), brow)
        w_rs = rsrc(w_addr, brow)
        o_rs = rsrc(out_addr + row * fx.Int64(topk * brow), topk * brow)
        shared = fx.SharedAllocator(static=False).allocate(waves * 4)._ptr
        lds = fx.Int32(fx.ptrtoint(shared))
        byte = tid * fx.Int32(16)
        xv = (
            fx.Vector(bld(x_rs, byte, 0, T.vec(4, T.i32)))
            .bitcast(fx.BFloat16)
            .to(fx.Float32)
        )
        wv = (
            fx.Vector(bld(w_rs, byte, 0, T.vec(4, T.i32)))
            .bitcast(fx.BFloat16)
            .to(fx.Float32)
        )
        from flydsl.expr.typing import ReductionOp

        part = _wave_sum((xv * xv).reduce(ReductionOp.ADD, fx.Float32(0.0)))
        if lane == fx.Int32(0):
            lds_st(lds, wave * fx.Int32(4), part)
        gpu.barrier()
        tot = fx.Float32(lds_ld(lds, fx.Int32(0), T.f32))
        for wi in range_constexpr(1, waves):
            tot = tot + fx.Float32(lds_ld(lds, fx.Int32(wi * 4), T.f32))
        inv = fmath.rsqrt(tot * fx.Float32(1.0 / hidden) + eps)
        h = ((xv * inv) * wv).to(fx.BFloat16).bitcast(fx.Int32)
        for j in range_constexpr(topk):
            bst(h, o_rs, byte + fx.Int32(j * brow), 0, 0)

    @flyc.jit
    def launch(
        x_addr: Int64,
        w_addr: Int64,
        out_addr: Int64,
        rows: Int32,
        eps: fx.Float32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008 - FlyDSL's launch default
    ):
        kernel(x_addr, w_addr, out_addr, eps).launch(
            grid=(fx.Int64(rows), 1, 1), block=(threads, 1, 1), stream=stream
        )

    return launch


def norm_expand_flydsl(x, weight, eps, topk=8):
    """x [M, H] bf16 contiguous, weight [H] bf16 -> [M*topk, H] bf16 (row m*topk+j = norm(x[m]))."""
    M, H = x.shape
    assert (
        x.dtype == weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
    )
    out = torch.empty((M * topk, H), dtype=torch.bfloat16, device=x.device)
    if M == 0:
        return out
    run, fx = _ensure_flydsl()
    fn = build_norm_expand(H, topk)
    run(
        fn,
        x.data_ptr(),
        weight.data_ptr(),
        out.data_ptr(),
        M,
        float(eps),
        fx.Stream(torch.cuda.current_stream()),
    )
    return out
