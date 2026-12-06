# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""FlyDSL kernels that fuse Muse Spark's element-wise and norm chains (gfx950, wave64).

combine   : per-slot input-scaled RMSNorm + routing-weighted slot sum, one pass
    over the expert output (replaces the Inductor reduction + pointwise pair).
    Algorithm and numeric contract follow ROCm/aiter #9212
    (muse_post_expert_combine, gfx1250 TDM); this one is a VMEM (buffer load)
    rewrite for wave64 / gfx950.
boundary  : [optional bf16(w*x)] -> weightless RMSNorm -> bf16 -> residual gate
    alpha*s + beta*y -> optional second RMSNorm (+ weight) -> bf16.  Follows the
    VMEM path of aiter #9212 muse_residual_gate, plus a wave64 block reduction.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels.mega_moe_tp.common import bld, bst, lds_ld, lds_st, rsrc
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import Int32, Int64, T

_WAVE = 64
_VEC = 8


def _wave_sum(x):
    for off in (32, 16, 8, 4, 2, 1):
        x = x + x.shuffle_xor(off, _WAVE)
    return x


@functools.cache
def build_combine(hidden: int = 4096, topk: int = 8, round_scaled: bool = False):
    assert (
        hidden % _VEC == 0 and topk == 8
    )  # transposed wave reduction below is written for 8 slots
    vectors = hidden // _VEC
    assert vectors % _WAVE == 0
    threads = vectors  # one 16-B vector per thread per slot
    waves = threads // _WAVE
    row_bytes = hidden * 2

    @flyc.kernel(
        name=f"muse_fused_combine_h{hidden}_k{topk}_r{int(round_scaled)}",
        known_block_size=[threads, 1, 1],
    )
    def kernel(
        y_addr: Int64,
        scores_addr: Int64,
        w_addr: Int64,
        out_addr: Int64,
        eps: fx.Float32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid % fx.Int32(_WAVE)
        wave = tid // fx.Int32(_WAVE)
        row = fx.Int64(gpu.block_id("x"))

        y_rs = rsrc(y_addr + row * fx.Int64(topk * row_bytes), topk * row_bytes)
        o_rs = rsrc(out_addr + row * fx.Int64(row_bytes), row_bytes)
        s_rs = rsrc(scores_addr + row * fx.Int64(topk * 4), topk * 4)
        w_rs = rsrc(w_addr, row_bytes)

        shared = fx.SharedAllocator(static=False).allocate(waves * topk * 4)._ptr
        lds = fx.Int32(fx.ptrtoint(shared))

        byte = tid * fx.Int32(_VEC * 2)
        w = (
            fx.Vector(bld(w_rs, byte, 0, T.vec(4, T.i32)))
            .bitcast(fx.BFloat16)
            .to(fx.Float32)
        )
        # routing weights: issued up front so their latency overlaps the y loads / reduction
        sc_a = fx.Vector(bld(s_rs, fx.Int32(0), 0, T.vec(4, T.f32)))
        sc_b = fx.Vector(bld(s_rs, fx.Int32(16), 0, T.vec(4, T.f32)))
        scs = [sc_a[i] for i in range(4)] + [sc_b[i] for i in range(4)]

        scaled = []
        for s in range_constexpr(topk):
            yv = (
                fx.Vector(bld(y_rs, byte + fx.Int32(s * row_bytes), 0, T.vec(4, T.i32)))
                .bitcast(fx.BFloat16)
                .to(fx.Float32)
            )
            if const_expr(round_scaled):
                # eager semantics: weight*y rounded to bf16 before the norm
                scaled.append((yv * w).to(fx.BFloat16).to(fx.Float32))
            else:
                # Inductor (the serving numerics) fuses the product in fp32, no rounding
                scaled.append(yv * w)

        from flydsl.expr.typing import ReductionOp

        sq = [
            (scaled[s] * scaled[s]).reduce(ReductionOp.ADD, fx.Float32(0.0))
            for s in range_constexpr(topk)
        ]
        # Transposed wave reduction of the 8 per-slot partials: 3 halving steps (7 shuffles) + 3 plain steps
        # leave slot (lane >> 3)'s wave total in every lane whose lane>>3 equals it.
        vals = sq
        for off in (32, 16, 8):
            cond = (lane & fx.Int32(off)) != fx.Int32(0)
            n = len(vals) // 2
            vals = [
                cond.select(vals[j + n], vals[j])
                + cond.select(vals[j], vals[j + n]).shuffle_xor(off, _WAVE)
                for j in range(n)
            ]
        y = vals[0]
        for off in (4, 2, 1):
            y = y + y.shuffle_xor(off, _WAVE)
        if (lane & fx.Int32(7)) == fx.Int32(0):
            lds_st(
                lds, (wave * fx.Int32(topk) + (lane >> fx.Int32(3))) * fx.Int32(4), y
            )
        gpu.barrier()

        acc = None
        for s in range_constexpr(topk):
            tot = fx.Float32(lds_ld(lds, fx.Int32(s * 4), T.f32))
            for wv in range_constexpr(1, waves):
                tot = tot + fx.Float32(
                    lds_ld(lds, fx.Int32((wv * topk + s) * 4), T.f32)
                )
            inv = fmath.rsqrt(tot * fx.Float32(1.0 / hidden) + eps)
            term = (scaled[s] * scs[s]) * inv
            acc = term if acc is None else acc + term
        out = acc.to(fx.BFloat16).bitcast(fx.Int32)
        bst(out, o_rs, byte, 0, 0)

    @flyc.jit
    def launch(
        y_addr: Int64,
        scores_addr: Int64,
        w_addr: Int64,
        out_addr: Int64,
        rows: Int32,
        eps: fx.Float32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(y_addr, scores_addr, w_addr, out_addr, eps).launch(
            grid=(fx.Int64(rows), 1, 1), block=(threads, 1, 1), stream=stream
        )

    return launch


def combine_flydsl(y, scores, weight, eps, out=None, round_scaled=False):
    """y [M*topk, H] (or [M, topk, H]) bf16, scores [M, topk] fp32 -> [M, H] bf16."""
    topk = scores.shape[1]
    M = scores.shape[0]
    H = weight.shape[0]
    assert (
        y.dtype == torch.bfloat16
        and scores.dtype == torch.float32
        and weight.dtype == torch.bfloat16
    )
    assert y.is_contiguous() and scores.is_contiguous() and weight.is_contiguous()
    if out is None:
        out = torch.empty((M, H), dtype=torch.bfloat16, device=y.device)
    if M == 0:
        return out
    _run_compiled(
        build_combine(H, topk, round_scaled),
        y.data_ptr(),
        scores.data_ptr(),
        weight.data_ptr(),
        out.data_ptr(),
        M,
        float(eps),
        fx.Stream(torch.cuda.current_stream()),
    )
    return out


# --------------------------------------------------------------------------------------
# Residual-gate boundary
# --------------------------------------------------------------------------------------
def _ld_f32x8(rs, byte):
    a = fx.Vector(bld(rs, byte, 0, T.vec(4, T.f32)))
    b = fx.Vector(bld(rs, byte + fx.Int32(16), 0, T.vec(4, T.f32)))
    return fx.Vector.from_elements(
        [a[i] for i in range(4)] + [b[i] for i in range(4)], fx.Float32
    )


def _st_f32x8(v, rs, byte):
    a = fx.Vector.from_elements([v[i] for i in range(4)], fx.Float32)
    b = fx.Vector.from_elements([v[i + 4] for i in range(4)], fx.Float32)
    bst(a, rs, byte, 0, 0)
    bst(b, rs, byte + fx.Int32(16), 0, 0)


def _ld_bf16x8(rs, byte):
    return (
        fx.Vector(bld(rs, byte, 0, T.vec(4, T.i32))).bitcast(fx.BFloat16).to(fx.Float32)
    )


def _st_bf16x8(v, rs, byte):
    bst(v.to(fx.BFloat16).bitcast(fx.Int32), rs, byte, 0, 0)


@functools.cache
def build_boundary(
    hidden: int = 8192,
    pre_w: bool = False,  # x := w_post * x (fp32 product, Inductor numerics) before the weightless norm
    norm2: bool = True,  # second RMSNorm (with weight) on the new stream -> bf16
    norm2_round_in: bool = False,  # last layer: norm2 input is bf16(stream')
    threads: int = 1024,
):
    assert hidden % (_VEC * threads) == 0 or (hidden // _VEC) % threads == 0
    vpt = hidden // _VEC // threads
    waves = threads // _WAVE
    brow = hidden * 2  # bf16 row bytes
    frow = hidden * 4  # fp32 row bytes
    name = f"muse_fused_boundary_h{hidden}_p{int(pre_w)}_n{int(norm2)}_r{int(norm2_round_in)}_t{threads}"

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def kernel(
        x_addr: Int64,
        s_addr: Int64,
        wpre_addr: Int64,
        alpha_addr: Int64,
        beta_addr: Int64,
        w2_addr: Int64,
        sout_addr: Int64,
        out2_addr: Int64,
        eps1: fx.Float32,
        eps2: fx.Float32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid % fx.Int32(_WAVE)
        wave = tid // fx.Int32(_WAVE)
        row = fx.Int64(gpu.block_id("x"))

        x_rs = rsrc(x_addr + row * fx.Int64(brow), brow)
        s_rs = rsrc(s_addr + row * fx.Int64(frow), frow)
        so_rs = rsrc(sout_addr + row * fx.Int64(frow), frow)
        al_rs = rsrc(alpha_addr, frow)
        be_rs = rsrc(beta_addr, frow)
        if const_expr(pre_w):
            wp_rs = rsrc(wpre_addr, brow)
        if const_expr(norm2):
            w2_rs = rsrc(w2_addr, brow)
            o2_rs = rsrc(out2_addr + row * fx.Int64(brow), brow)

        shared = fx.SharedAllocator(static=False).allocate(2 * waves * 4)._ptr
        lds = fx.Int32(fx.ptrtoint(shared))

        def block_sum(val, region):
            v = _wave_sum(val)
            base = fx.Int32(region * waves * 4)
            if lane == fx.Int32(0):
                lds_st(lds, base + wave * fx.Int32(4), v)
            gpu.barrier()
            tot = fx.Float32(lds_ld(lds, base, T.f32))
            for wv in range_constexpr(1, waves):
                tot = tot + fx.Float32(lds_ld(lds, base + fx.Int32(wv * 4), T.f32))
            return tot

        from flydsl.expr.typing import ReductionOp

        xs = []
        part = fx.Float32(0.0)
        for j in range_constexpr(vpt):
            vi = tid + fx.Int32(j * threads)
            xv = _ld_bf16x8(x_rs, vi * fx.Int32(_VEC * 2))
            if const_expr(pre_w):
                xv = xv * _ld_bf16x8(wp_rs, vi * fx.Int32(_VEC * 2))
            xs.append(xv)
            part = part + (xv * xv).reduce(ReductionOp.ADD, fx.Float32(0.0))
        inv1 = fmath.rsqrt(block_sum(part, 0) * fx.Float32(1.0 / hidden) + eps1)

        s2s = []
        part2 = fx.Float32(0.0)
        for j in range_constexpr(vpt):
            vi = tid + fx.Int32(j * threads)
            fb = vi * fx.Int32(_VEC * 4)
            sv = _ld_f32x8(s_rs, fb)
            av = _ld_f32x8(al_rs, fb)
            bv = _ld_f32x8(be_rs, fb)
            s2 = av * sv + bv * (xs[j] * inv1)
            _st_f32x8(s2, so_rs, fb)
            if const_expr(norm2):
                nin = (
                    s2.to(fx.BFloat16).to(fx.Float32)
                    if const_expr(norm2_round_in)
                    else s2
                )
                s2s.append(nin)
                part2 = part2 + (nin * nin).reduce(ReductionOp.ADD, fx.Float32(0.0))
        if const_expr(norm2):
            inv2 = fmath.rsqrt(block_sum(part2, 1) * fx.Float32(1.0 / hidden) + eps2)
            for j in range_constexpr(vpt):
                vi = tid + fx.Int32(j * threads)
                wv = _ld_bf16x8(w2_rs, vi * fx.Int32(_VEC * 2))
                _st_bf16x8((s2s[j] * inv2) * wv, o2_rs, vi * fx.Int32(_VEC * 2))

    @flyc.jit
    def launch(
        x_addr: Int64,
        s_addr: Int64,
        wpre_addr: Int64,
        alpha_addr: Int64,
        beta_addr: Int64,
        w2_addr: Int64,
        sout_addr: Int64,
        out2_addr: Int64,
        rows: Int32,
        eps1: fx.Float32,
        eps2: fx.Float32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(
            x_addr,
            s_addr,
            wpre_addr,
            alpha_addr,
            beta_addr,
            w2_addr,
            sout_addr,
            out2_addr,
            eps1,
            eps2,
        ).launch(grid=(fx.Int64(rows), 1, 1), block=(threads, 1, 1), stream=stream)

    return launch


def boundary_flydsl(
    x,
    stream,
    alpha,
    beta,
    eps1,
    w_pre=None,
    w2=None,
    eps2=0.0,
    norm2_round_in=False,
    threads=1024,
):
    """x: branch bf16 [M,H]; stream fp32 [M,H]; alpha/beta fp32 [H]; w_pre bf16 [H] or None;
    w2 bf16 [H] (second norm weight) or None.  Returns (stream', out2 or None)."""
    M, H = x.shape
    assert x.dtype == torch.bfloat16 and stream.dtype == torch.float32
    assert (
        x.is_contiguous()
        and stream.is_contiguous()
        and alpha.is_contiguous()
        and beta.is_contiguous()
    )
    s_out = torch.empty_like(stream)
    out2 = (
        torch.empty((M, H), dtype=torch.bfloat16, device=x.device)
        if w2 is not None
        else None
    )
    if M == 0:
        return s_out, out2
    fn = build_boundary(H, w_pre is not None, w2 is not None, norm2_round_in, threads)
    z = x.data_ptr()
    _run_compiled(
        fn,
        x.data_ptr(),
        stream.data_ptr(),
        w_pre.data_ptr() if w_pre is not None else z,
        alpha.data_ptr(),
        beta.data_ptr(),
        w2.data_ptr() if w2 is not None else z,
        s_out.data_ptr(),
        out2.data_ptr() if out2 is not None else z,
        M,
        float(eps1),
        float(eps2),
        fx.Stream(torch.cuda.current_stream()),
    )
    return s_out, out2
