# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Muse attention prologue in one FlyDSL kernel (gfx950, wave64).

per-head weightless RMSNorm of q and k, q * qk_scale, neox RoPE (bf16 cos/sin tables, fp32 math),
v copy -> contiguous q [T, 32*64], k [T, 4*64], v [T, 4*64] bf16.
Replaces 4 Inductor kernels (red/per for q and k) + aiter kn_entry_2c RoPE + v.contiguous().
16 lanes per head; lane owns dims (2l, 2l+1) and (32+2l, 33+2l), so the RoPE partner is in-lane.
Numerics follow the compiled ATOM path: norm*scale rounded to bf16 once, RoPE in fp32 on the
bf16 values, bf16 store (the aiter HIP RoPE kernel reads/writes bf16).
"""

import functools

import torch

_flydsl_ready = False


def _ensure_flydsl():
    """Import FlyDSL and its AITER helpers on first kernel build.

    Returns ``(_run_compiled, fx)`` so callers bind their launcher and stream
    helper locally instead of reading lazily bound module globals.
    """
    global _flydsl_ready, flyc, fx, bld, bst, rsrc, _run_compiled
    global const_expr, gpu, fmath, Int32, Int64, T
    if _flydsl_ready:
        return _run_compiled, fx
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.mega_moe_tp.common import bld, bst, rsrc
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
    from flydsl.expr import const_expr, gpu
    from flydsl.expr import math as fmath
    from flydsl.expr.typing import Int32, Int64, T

    _flydsl_ready = True
    return _run_compiled, fx


def _unpack2(x):
    """i32 holding two bf16 (lo = element 0) -> two fp32 scalars (bf16 bits are the top half of fp32)."""
    lo = (x << fx.Int32(16)).bitcast(fx.Float32)
    hi = (x & fx.Int32(-65536)).bitcast(fx.Float32)
    return lo, hi


@functools.cache
def build_prologue(
    rope: bool,
    pos_i64: bool = True,
    hq: int = 32,
    hk: int = 4,
    hv: int = 4,
    d: int = 64,
    rope_mode: int = 0,
):
    _ensure_flydsl()
    assert d == 64
    heads = hq + hk + hv
    threads = heads * 16
    assert threads <= 1024 and hq % 4 == 0 and hk % 4 == 0
    half = d // 2

    @flyc.kernel(
        name=f"muse_k1_prologue_r{int(rope)}_p{int(pos_i64)}_m{rope_mode}",
        known_block_size=[threads, 1, 1],
    )
    def kernel(
        qkv_addr: Int64,
        q_addr: Int64,
        k_addr: Int64,
        v_addr: Int64,
        pos_addr: Int64,
        cos_addr: Int64,
        sin_addr: Int64,
        row_stride: Int32,
        eps: fx.Float32,
        qscale: fx.Float32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        g = tid // fx.Int32(16)
        l = tid % fx.Int32(16)
        t = fx.Int64(gpu.block_id("x"))
        qkv_rs = rsrc(qkv_addr + t * fx.Int64(row_stride) * fx.Int64(2), heads * d * 2)
        boff = g * fx.Int32(d * 2) + l * fx.Int32(4)
        a0, a1 = _unpack2(fx.Int32(bld(qkv_rs, boff, 0, T.i32)))
        b0, b1 = _unpack2(fx.Int32(bld(qkv_rs, boff + fx.Int32(64), 0, T.i32)))
        ss = a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1
        for off in (8, 4, 2, 1):
            ss = ss + ss.shuffle_xor(off, 16)
        inv = fmath.rsqrt(ss * fx.Float32(1.0 / d) + eps)
        is_q = g < fx.Int32(hq)
        is_v = g >= fx.Int32(hq + hk)
        sc = is_q.select(qscale, fx.Float32(1.0))
        n = fx.Vector.from_elements(
            [a0 * inv * sc, a1 * inv * sc, b0 * inv * sc, b1 * inv * sc], fx.Float32
        )
        n = n.to(fx.BFloat16).to(fx.Float32)  # round 1: norm * q_scale -> bf16
        r0, r1, r2, r3 = n[0], n[1], n[2], n[3]
        if const_expr(rope):
            if const_expr(pos_i64):
                pos = fx.Int32(bld(rsrc(pos_addr + t * fx.Int64(8), 8), 0, 0, T.i32))
            else:
                pos = fx.Int32(bld(rsrc(pos_addr + t * fx.Int64(4), 4), 0, 0, T.i32))
            cs_rs = rsrc(cos_addr + fx.Int64(pos) * fx.Int64(half * 2), half * 2)
            sn_rs = rsrc(sin_addr + fx.Int64(pos) * fx.Int64(half * 2), half * 2)
            c0, c1 = _unpack2(fx.Int32(bld(cs_rs, l * fx.Int32(4), 0, T.i32)))
            s0, s1 = _unpack2(fx.Int32(bld(sn_rs, l * fx.Int32(4), 0, T.i32)))
            o0 = r0 * c0 - r2 * s0  # neox: x1 = dims[0:32], x2 = dims[32:64]
            o1 = r1 * c1 - r3 * s1
            o2 = r2 * c0 + r0 * s0
            o3 = r3 * c1 + r1 * s1
            res = fx.Vector.from_elements(
                [
                    is_v.select(a0, o0),
                    is_v.select(a1, o1),
                    is_v.select(b0, o2),
                    is_v.select(b1, o3),
                ],
                fx.Float32,
            )
        else:
            res = fx.Vector.from_elements(
                [
                    is_v.select(a0, r0),
                    is_v.select(a1, r1),
                    is_v.select(b0, r2),
                    is_v.select(b1, r3),
                ],
                fx.Float32,
            )
        lo = res.to(fx.BFloat16).bitcast(
            fx.Int32
        )  # (dims 2l,2l+1), (dims 32+2l, 33+2l)
        gk = g - fx.Int32(hq)
        gv = g - fx.Int32(hq + hk)
        if is_q:
            o_rs = rsrc(q_addr + t * fx.Int64(hq * d * 2), hq * d * 2)
            ooff = g * fx.Int32(d * 2) + l * fx.Int32(4)
            bst(lo[0], o_rs, ooff, 0, 0)
            bst(lo[1], o_rs, ooff + fx.Int32(64), 0, 0)
        else:
            if is_v:
                o_rs = rsrc(v_addr + t * fx.Int64(hv * d * 2), hv * d * 2)
                ooff = gv * fx.Int32(d * 2) + l * fx.Int32(4)
                bst(lo[0], o_rs, ooff, 0, 0)
                bst(lo[1], o_rs, ooff + fx.Int32(64), 0, 0)
            else:
                o_rs = rsrc(k_addr + t * fx.Int64(hk * d * 2), hk * d * 2)
                ooff = gk * fx.Int32(d * 2) + l * fx.Int32(4)
                bst(lo[0], o_rs, ooff, 0, 0)
                bst(lo[1], o_rs, ooff + fx.Int32(64), 0, 0)

    @flyc.jit
    def launch(
        qkv_addr: Int64,
        q_addr: Int64,
        k_addr: Int64,
        v_addr: Int64,
        pos_addr: Int64,
        cos_addr: Int64,
        sin_addr: Int64,
        rows: Int32,
        row_stride: Int32,
        eps: fx.Float32,
        qscale: fx.Float32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008 - FlyDSL's launch default
    ):
        kernel(
            qkv_addr,
            q_addr,
            k_addr,
            v_addr,
            pos_addr,
            cos_addr,
            sin_addr,
            row_stride,
            eps,
            qscale,
        ).launch(grid=(fx.Int64(rows), 1, 1), block=(threads, 1, 1), stream=stream)

    return launch


def prologue_flydsl(
    qkv,
    positions,
    cos,
    sin,
    qk_scale,
    eps,
    hq=32,
    hk=4,
    hv=4,
    rope=True,
    rope_mode=0,
    q=None,
    k=None,
    v=None,
):
    """qkv [T, >=(hq+hk+hv)*64] bf16, unit column stride (row stride may exceed);
    cos/sin [max_pos, 32] bf16 contiguous. Returns q [T,hq*64], k [T,hk*64], v [T,hv*64] bf16.
    """
    T_ = qkv.shape[0]
    d = 64
    assert qkv.dtype == torch.bfloat16 and qkv.stride(1) == 1
    if q is None:
        q = torch.empty((T_, hq * d), dtype=torch.bfloat16, device=qkv.device)
        k = torch.empty((T_, hk * d), dtype=torch.bfloat16, device=qkv.device)
        v = torch.empty((T_, hv * d), dtype=torch.bfloat16, device=qkv.device)
    if T_ == 0:
        return q, k, v
    z = qkv.data_ptr()
    cp = cos.data_ptr() if rope else z
    sp = sin.data_ptr() if rope else z
    pp = positions.data_ptr() if rope else z
    run, fx = _ensure_flydsl()
    fn = build_prologue(rope, positions.dtype == torch.int64, hq, hk, hv, d, rope_mode)
    run(
        fn,
        qkv.data_ptr(),
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        pp,
        cp,
        sp,
        T_,
        qkv.stride(0),
        float(eps),
        float(qk_scale),
        fx.Stream(torch.cuda.current_stream()),
    )
    return q, k, v
