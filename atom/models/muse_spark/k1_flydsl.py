# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""FlyDSL kernels that fuse Muse Spark's element-wise and norm chains (gfx950, wave64).

combine  : per-slot input-scaled RMSNorm + routing-weighted slot sum (replaces
    the Inductor reduction + pointwise pair).  Algorithm and numeric contract
    follow ROCm/aiter #9212 (muse_post_expert_combine, gfx1250 TDM); this one is
    a VMEM (buffer load) rewrite for wave64 / gfx950, one pass over y.
boundary : [optional bf16(w*x)] -> weightless RMSNorm -> bf16 -> residual gate
    alpha*s + beta*y -> optional second RMSNorm (+ weight) -> bf16, optional aux
    write (DFlash2 tap).  Follows the VMEM path of aiter #9212
    muse_residual_gate, plus wave64 block reduction.
"""

import functools

import torch

_flydsl_ready = False


def _ensure_flydsl():
    """Import FlyDSL and its AITER helpers on first kernel build.

    Returns ``(_run_compiled, fx)`` so callers bind their launcher and stream
    helper locally instead of reading lazily bound module globals.
    """
    global _flydsl_ready, flyc, fx, bld, bst, lds_ld, lds_st, rsrc, _run_compiled
    global const_expr, gpu, range_constexpr, rocdl, fmath, Int32, Int64, T
    global div_rn, fp8_pack4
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
    from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
    from flydsl.expr import math as fmath
    from flydsl.expr.typing import Int32, Int64, T

    from atom.mono.device.ops import div_rn, fp8_pack4

    _flydsl_ready = True
    return _run_compiled, fx


_WAVE = 64
_VEC = 8


def _wave_sum(x):
    for off in (32, 16, 8, 4, 2, 1):
        x = x + x.shuffle_xor(off, _WAVE)
    return x


@functools.cache
def build_combine(
    hidden: int = 4096, topk: int = 8, round_scaled: bool = False, _dbg: int = 3
):
    _ensure_flydsl()
    assert (
        hidden % _VEC == 0 and topk == 8
    )  # transposed wave reduction below is written for 8 slots
    vectors = hidden // _VEC
    assert vectors % _WAVE == 0
    threads = vectors  # one 16-B vector per thread per slot
    waves = threads // _WAVE
    row_bytes = hidden * 2

    @flyc.kernel(
        name=f"muse_k1_combine_h{hidden}_k{topk}_r{int(round_scaled)}_d{_dbg}",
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

        sq = []
        for s in range_constexpr(topk):
            from flydsl.expr.typing import ReductionOp

            part = (scaled[s] * scaled[s]).reduce(ReductionOp.ADD, fx.Float32(0.0))
            sq.append(part if _dbg >= 1 else _wave_sum(part))
        if const_expr(_dbg == 3):
            # transposed wave reduction of the 8 per-slot partials: 3 halving steps (7 shuffles) + 3 plain steps
            # leave slot (lane >> 3)'s wave total in every lane whose lane>>3 equals it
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
                    lds,
                    (wave * fx.Int32(topk) + (lane >> fx.Int32(3))) * fx.Int32(4),
                    y,
                )
            gpu.barrier()
        elif const_expr(_dbg < 2):
            if lane == fx.Int32(0):
                for s in range_constexpr(topk):
                    lds_st(
                        lds, (wave * fx.Int32(topk) + fx.Int32(s)) * fx.Int32(4), sq[s]
                    )
            gpu.barrier()

        acc = None
        for s in range_constexpr(topk):
            if const_expr(_dbg == 2):
                tot = sq[s]
            else:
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


def combine_flydsl(y, scores, weight, eps, out=None, round_scaled=False, _dbg=3):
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
    run, fx = _ensure_flydsl()
    fn = build_combine(H, topk, round_scaled, _dbg)
    run(
        fn,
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
# residual-gate boundary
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
    pre_w: bool = False,  # post-FFN input scale: x := w_post * x (fp32 product, Inductor numerics) before the weightless norm
    norm2: bool = True,  # second RMSNorm (with weight) on the fp32 stream' -> bf16
    aux: bool = False,  # also write bf16/fp32(stream') into aux[row]
    aux_f32: bool = False,
    threads: int = 1024,
    encode: bool = False,  # also write the next layer's E4M3 qkvg input (bit-exact encode_rows)
):
    """Gate boundary kernel; ``encode`` adds the per-row E4M3 encode of ``out2``."""
    _ensure_flydsl()
    assert hidden % (_VEC * threads) == 0 or (hidden // _VEC) % threads == 0
    vpt = hidden // _VEC // threads
    waves = threads // _WAVE
    brow = hidden * 2  # bf16 row bytes
    frow = hidden * 4  # fp32 row bytes
    if encode:
        name = (
            f"muse_k1_boundary_enc_h{hidden}_p{int(pre_w)}"
            f"_a{int(aux)}{int(aux_f32)}_t{threads}"
        )
    else:
        name = (
            f"muse_k1_boundary_h{hidden}_p{int(pre_w)}_n{int(norm2)}"
            f"_a{int(aux)}{int(aux_f32)}_t{threads}"
        )
    tiny_bits = 0x2B8CBCCC  # fp32(1e-12), the encode_rows floor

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
        aux_addr: Int64,
        codes_addr: Int64,
        scale_addr: Int64,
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
        if const_expr(norm2 or encode):
            w2_rs = rsrc(w2_addr, brow)
            o2_rs = rsrc(out2_addr + row * fx.Int64(brow), brow)
        if const_expr(aux):
            ax_rs = rsrc(
                aux_addr + row * fx.Int64(frow if aux_f32 else brow),
                frow if aux_f32 else brow,
            )
        if const_expr(encode):
            codes_rs = rsrc(codes_addr + row * fx.Int64(hidden), hidden)
            scales_rs = rsrc(scale_addr + row * fx.Int64(4), 4)

        shared = (
            fx.SharedAllocator(static=False)
            .allocate((3 if encode else 2) * waves * 4)
            ._ptr
        )
        lds = fx.Int32(fx.ptrtoint(shared))

        def block_sum(val, region):
            v = _wave_sum(val)
            base = fx.Int32(region * waves * 4)
            if lane == fx.Int32(0):
                lds_st(lds, base + wave * fx.Int32(4), v)
            gpu.barrier()
            # 4-wide LDS reads of the wave partials, summed left to right: the add
            # order is the scalar walk's, so the total is bit-identical.
            tot = None
            for wv in range_constexpr(0, waves, 4):
                vv = fx.Vector(
                    lds_ld(lds, base + fx.Int32(wv * 4), T.vec(4, T.f32), 16)
                )
                for k in range_constexpr(4):
                    tot = vv[k] if tot is None else tot + vv[k]
            return tot

        def block_max(val, region):
            v = _wave_max(val)
            base = fx.Int32(region * waves * 4)
            if lane == fx.Int32(0):
                lds_st(lds, base + wave * fx.Int32(4), v)
            gpu.barrier()
            tot = fx.Float32(lds_ld(lds, base, T.f32))
            for wv in range_constexpr(1, waves):
                tot = fx.maxnumf(
                    tot, fx.Float32(lds_ld(lds, base + fx.Int32(wv * 4), T.f32))
                )
            return tot

        from flydsl.expr.typing import ReductionOp

        # The gate weights (alpha/beta), the second-norm weight and the residual
        # branch input do not depend on either reduction: issue their loads before
        # the first block sum so the latency overlaps it instead of following it.
        pre_s = []
        pre_a = []
        pre_b = []
        pre_w2 = []
        for j in range_constexpr(vpt):
            vi = tid + fx.Int32(j * threads)
            fb = vi * fx.Int32(_VEC * 4)
            pre_s.append(_ld_f32x8(s_rs, fb))
            pre_a.append(_ld_f32x8(al_rs, fb))
            pre_b.append(_ld_f32x8(be_rs, fb))
            if const_expr(norm2 or encode):
                pre_w2.append(_ld_bf16x8(w2_rs, vi * fx.Int32(_VEC * 2)))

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
            s2 = pre_a[j] * pre_s[j] + pre_b[j] * (xs[j] * inv1)
            _st_f32x8(s2, so_rs, fb)
            if const_expr(aux):
                if const_expr(aux_f32):
                    _st_f32x8(s2, ax_rs, fb)
                else:
                    _st_bf16x8(s2, ax_rs, vi * fx.Int32(_VEC * 2))
            if const_expr(norm2 or encode):
                s2s.append(s2)
                part2 = part2 + (s2 * s2).reduce(ReductionOp.ADD, fx.Float32(0.0))
        if const_expr(encode):
            inv2 = fmath.rsqrt(block_sum(part2, 1) * fx.Float32(1.0 / hidden) + eps2)
            # ---- epilogue: bf16 out2 (unchanged) + its per-row E4M3 encode ----
            xout = []
            amax = fx.Float32(0.0)
            for j in range_constexpr(vpt):
                vi = tid + fx.Int32(j * threads)
                vb = ((s2s[j] * inv2) * pre_w2[j]).to(fx.BFloat16)
                bst(vb.bitcast(fx.Int32), o2_rs, vi * fx.Int32(_VEC * 2), 0, 0)
                xf = vb.to(fx.Float32)
                xout.append(xf)
                for k in range_constexpr(_VEC):
                    amax = fx.maxnumf(amax, fmath.absf(xf[k]))

            amax = block_max(amax, 2)
            scale = fx.maxnumf(
                amax / fx.Float32(448.0), fx.Int32(tiny_bits).bitcast(fx.Float32)
            )
            r_scale = fx.Float32(1.0) / scale
            r_is_zero = r_scale == fx.Float32(0.0)
            if tid == fx.Int32(0):
                bst(scale, scales_rs, fx.Int32(0), 0, 0)
            for j in range_constexpr(vpt):
                vi = tid + fx.Int32(j * threads)
                xf = xout[j]
                q = []
                for k in range_constexpr(_VEC):
                    q.append(
                        _clamp_e4m3(_div_rn_e4m3(xf[k], scale, r_scale, r_is_zero))
                    )
                c0 = fp8_pack4(q[0], q[1], q[2], q[3])
                c1 = fp8_pack4(q[4], q[5], q[6], q[7])
                cb = vi * fx.Int32(8)
                bst(c0, codes_rs, cb, 0, 0)
                bst(c1, codes_rs, cb + fx.Int32(4), 0, 0)
        elif const_expr(norm2):
            inv2 = fmath.rsqrt(block_sum(part2, 1) * fx.Float32(1.0 / hidden) + eps2)
            for j in range_constexpr(vpt):
                vi = tid + fx.Int32(j * threads)
                _st_bf16x8((s2s[j] * inv2) * pre_w2[j], o2_rs, vi * fx.Int32(_VEC * 2))

    default_stream = fx.Stream(None)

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
        aux_addr: Int64,
        codes_addr: Int64,
        scale_addr: Int64,
        rows: Int32,
        eps1: fx.Float32,
        eps2: fx.Float32,
        stream: fx.Stream = default_stream,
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
            aux_addr,
            codes_addr,
            scale_addr,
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
    aux=None,
    threads=512,
):
    """x: branch bf16 [M,H]; stream fp32 [M,H]; alpha/beta fp32 [H]; w_pre bf16 [H] (post-FFN input scale) or None;
    w2 bf16 [H] (second norm weight) or None.  Returns (stream', out2 or None).

    stream' = alpha * stream + beta * (x * rsqrt(mean(x^2) + eps1)) is fp32; when w2 is given the
    second norm consumes that fp32 stream' directly (no intermediate bf16 rounding),
    multiplies by w2 and stores out2 in bf16.  threads=512 (two 16-B vectors per thread,
    8 waves) is the preferred setting for the Muse shape at 24 rows (gfx950, graph replay).
    The two thread counts sum the per-wave partials in a different order, so 512 moves a
    handful of output elements by one bf16 ULP; pass threads=1024 for the bit-exact
    original reduction order.
    """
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
    if aux is not None:
        assert aux.shape[1] == H and aux.is_contiguous() and aux.shape[0] >= M
        assert aux.dtype in (torch.bfloat16, torch.float32)
    if M == 0:
        return s_out, out2
    run, fx = _ensure_flydsl()
    fn = build_boundary(
        H,
        w_pre is not None,
        w2 is not None,
        aux is not None,
        aux is not None and aux.dtype == torch.float32,
        threads,
    )
    z = x.data_ptr()
    run(
        fn,
        x.data_ptr(),
        stream.data_ptr(),
        w_pre.data_ptr() if w_pre is not None else z,
        alpha.data_ptr(),
        beta.data_ptr(),
        w2.data_ptr() if w2 is not None else z,
        s_out.data_ptr(),
        out2.data_ptr() if out2 is not None else z,
        aux.data_ptr() if aux is not None else z,
        z,
        z,
        M,
        float(eps1),
        float(eps2),
        fx.Stream(torch.cuda.current_stream()),
    )
    return s_out, out2


# K1 boundary p1 + encode_rows: norm2 output is the next layer's E4M3 qkvg input.
def _wave_max(x):
    for off in (32, 16, 8, 4, 2, 1):
        x = fx.maxnumf(x, x.shuffle_xor(off, _WAVE))
    return x


def _div_rn_e4m3(x, d, r, r_is_zero):
    """``div_rn(x, d)`` rounded to fp32, plus the zero-magnitude sign fix-up and
    the zero-divisor branch of the E4M3 encode."""
    q0 = x * r
    q = div_rn(x, d, r)
    qb = q.bitcast(fx.Int32)
    mag = qb & fx.Int32(0x7FFFFFFF)
    sign = x.bitcast(fx.Int32) & fx.Int32(-0x80000000)
    q = (mag == fx.Int32(0)).select((mag | sign).bitcast(fx.Float32), q)
    return r_is_zero.select(q0, q)


def _clamp_e4m3(v):
    """``maxnum(v, -448)`` + select >448: NaN -> -448 and -0.0 keeps its sign."""
    v = fx.maxnumf(v, fx.Float32(-448.0))
    return (v > fx.Float32(448.0)).select(fx.Float32(448.0), v)


def boundary_encode_flydsl(
    x,
    stream,
    alpha,
    beta,
    eps1,
    w_pre=None,
    w2=None,
    eps2=0.0,
    aux=None,
    threads=512,
    codes_out=None,
    scales_out=None,
):
    """``boundary_flydsl`` that also encodes the norm2 output to per-row E4M3
    codes + fp32 scales: returns ``(stream, out2, codes, scales)``.

    When ``codes_out`` / ``scales_out`` are supplied (preallocated reusable
    ``[>=M, H]`` / ``[>=M, 1]`` buffers), the kernel writes into their leading
    ``M`` rows in place without allocating per layer.
    """
    M, H = x.shape
    assert x.dtype == torch.bfloat16 and stream.dtype == torch.float32
    assert (
        x.is_contiguous()
        and stream.is_contiguous()
        and alpha.is_contiguous()
        and beta.is_contiguous()
    )
    assert w2 is not None, "the boundary encode needs the following norm's weight"
    assert H == 8192, "boundary encode is built for the Muse hidden width"
    if aux is not None:
        assert aux.shape[1] == H and aux.is_contiguous() and aux.shape[0] >= M
        assert aux.dtype in (torch.bfloat16, torch.float32)
    s_out = torch.empty_like(stream)
    out2 = torch.empty((M, H), dtype=torch.bfloat16, device=x.device)
    codes = (
        codes_out[:M]
        if codes_out is not None
        else torch.empty((M, H), dtype=torch.float8_e4m3fn, device=x.device)
    )
    scales = (
        scales_out[:M]
        if scales_out is not None
        else torch.empty((M, 1), dtype=torch.float32, device=x.device)
    )
    if M == 0:
        return s_out, out2, codes, scales
    run, fx = _ensure_flydsl()
    fn = build_boundary(
        H,
        w_pre is not None,
        True,
        aux is not None,
        aux is not None and aux.dtype == torch.float32,
        threads,
        encode=True,
    )
    z = x.data_ptr()
    run(
        fn,
        x.data_ptr(),
        stream.data_ptr(),
        w_pre.data_ptr() if w_pre is not None else z,
        alpha.data_ptr(),
        beta.data_ptr(),
        w2.data_ptr(),
        s_out.data_ptr(),
        out2.data_ptr(),
        aux.data_ptr() if aux is not None else z,
        codes.data_ptr(),
        scales.data_ptr(),
        M,
        float(eps1),
        float(eps2),
        fx.Stream(torch.cuda.current_stream()),
    )
    return s_out, out2, codes, scales


_ENC_WARMED: set = set()


def boundary_encode_warm_up(device=None, threads: int = 512):
    """Build/load every boundary-encode FlyDSL variant before graph capture."""
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    else:
        device = torch.device(device)
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (idx, threads)
    if key in _ENC_WARMED:
        return
    hidden = 8192
    with torch.cuda.device(device):
        x = torch.zeros((1, hidden), dtype=torch.bfloat16, device=device)
        stream = torch.zeros((1, hidden), dtype=torch.float32, device=device)
        alpha = torch.zeros((hidden,), dtype=torch.float32, device=device)
        beta = torch.zeros((hidden,), dtype=torch.float32, device=device)
        w_pre = torch.zeros((hidden,), dtype=torch.bfloat16, device=device)
        w2 = torch.zeros((hidden,), dtype=torch.bfloat16, device=device)
        aux_bf16 = torch.zeros((1, hidden), dtype=torch.bfloat16, device=device)
        aux_f32 = torch.zeros((1, hidden), dtype=torch.float32, device=device)
        for aux in (None, aux_bf16, aux_f32):
            boundary_encode_flydsl(
                x,
                stream,
                alpha,
                beta,
                1e-6,
                w_pre=w_pre,
                w2=w2,
                eps2=0.0,
                aux=aux,
                threads=threads,
            )
    _ENC_WARMED.add(key)
