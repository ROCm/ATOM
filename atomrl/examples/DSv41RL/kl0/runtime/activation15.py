# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""AMD FP32 instruction boundaries mirror eager operations."""

import torch
import triton
import triton.language as tl


@triton.jit
def _mul(a, b):
    return tl.inline_asm_elementwise(
        "v_mul_f32 $0, $1, $2",
        constraints="=v,v,v",
        args=[a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _sub(a, b):
    return tl.inline_asm_elementwise(
        "v_sub_f32 $0, $1, $2",
        constraints="=v,v,v",
        args=[a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _add(a, b):
    return tl.inline_asm_elementwise(
        "v_add_f32 $0, $1, $2",
        constraints="=v,v,v",
        args=[a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _back(
    DH,
    U,
    SIG,
    G,
    GATE,
    SILU,
    UP,
    DZ,
    sd: tl.constexpr,
    su: tl.constexpr,
    ss: tl.constexpr,
    sg: tl.constexpr,
    sa: tl.constexpr,
    si: tl.constexpr,
    sp: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    dh = tl.load(DH + r * sd + i)
    u = tl.load(U + r * su + i)
    s = tl.load(SIG + r * ss + i)
    g = tl.load(G + r * sg + i)
    gate = tl.load(GATE + r * sa + i)
    silu = tl.load(SILU + r * si + i)
    up = tl.load(UP + r * sp + i)
    one = tl.full((BLOCK,), 1.0, tl.float32)
    left = _mul(_mul(dh, u), s)
    right = _add(one, _mul(g, _sub(one, s)))
    dg = _mul(_mul(left, right), (gate <= 10.0).to(tl.float32))
    dup = _mul(_mul(dh, silu), (tl.abs(up) <= 10.0).to(tl.float32))
    tl.store(DZ + r * 4608 + i, dg)
    tl.store(DZ + r * 4608 + 2304 + i, dup)


def fused(dh, u, sigmoid, g, gate, silu, up):
    args = (dh, u, sigmoid, g, gate, silu, up)
    n = len(dh)
    assert 0 <= n <= 24576 * 6
    assert all(
        x.is_cuda
        and x.device == dh.device
        and x.dtype == torch.float32
        and x.shape == (n, 2304)
        and x.stride(1) == 1
        and x.stride(0) >= 2304
        for x in args
    )
    dz = dh.new_empty((n, 4608))
    if n:
        _back[(n, 9)](
            *args,
            dz,
            *(x.stride(0) for x in args),
            BLOCK=256,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return dz


def eager(dh, u, sigmoid, g, gate, silu, up):
    dg = dh * u * sigmoid * (1.0 + g * (1.0 - sigmoid)) * (gate <= 10.0)
    dup = dh * silu * (up.abs() <= 10.0)
    return torch.cat((dg, dup), -1)
