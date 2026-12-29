# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa
# fmt: off
"""MXFP8 projection primitives shared by the standalone query tiles."""
import flydsl.expr as fx
from atom.models.deepseek_v41.mono.gfx1250.kernels import device as hx
I32, F32 = fx.Int32, fx.Float32

def i64(x):
    return fx.Int64(x)


def ld_op(row, kb, l):
    p = row + i64(kb) + i64((l // 16) * 16)
    parts = [hx.gload(p + i64(c * 32), I32, 4) for c in range(4)]
    return fx.Vector.from_elements([parts[c][e] for c in range(4) for e in range(4)], I32)


def mx_loop(n, fa, fb, D=4):
    """n K128 MXFP8 WMMA steps, D operand pairs in flight. Sched barriers keep the D-deep load ring in flight (each refill
    issued right after the WMMA that freed its slot)."""
    A, SA, B, SB = [None] * D, [None] * D, [None] * D, [None] * D
    for i in range(min(D, n)):
        B[i], SB[i] = fb(i)
        A[i], SA[i] = fa(i)
    _sbar()
    c = fx.Vector.filled(8, 0.0, F32)
    for ks in range(0, n, D):
        for i in range(D):
            if ks + i < n:
                c = hx.wmma_mx(A[i], SA[i], B[i], SB[i], c)
                if ks + i + D < n:
                    A[i], SA[i] = fa(ks + i + D)
                    B[i], SB[i] = fb(ks + i + D)
                    _sbar()
    return c


def _sbar():
    hx.intrin(None, "llvm.amdgcn.sched.barrier", [I32(0)])
