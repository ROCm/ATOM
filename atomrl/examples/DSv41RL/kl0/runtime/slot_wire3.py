# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Same return path as slot_wire2. Read BF16 gradients and their FP32 fields in route order."""

import torch
import triton
import triton.language as tl


@triton.jit
def _grad(G, DU, IDS, ORDER, P, N):
    j = tl.program_id(0)
    k = tl.program_id(1)
    route = tl.load(ORDER + j)
    branch = tl.load(IDS + route) // 96
    src = branch * N + route // 6
    if k < 5:
        c = k * 512 + tl.arange(0, 512)
        feature = tl.load(G + src * 2560 + c)
        tl.store(P + j * 2592 + c, feature)
    else:
        a = tl.arange(0, 32)
        aux = tl.load(DU + src * 32 + a)
        tl.store(P + j * 2592 + 2560 + a, aux)


def gather_grad(g, du, i, route):
    n = len(i)
    assert i.shape == (n, 6) and route.shape == (6 * n,) and n <= 20480
    assert g.shape == (4, n, 5120) and g.dtype == torch.bfloat16
    assert du.shape == (4, n, 32) and du.dtype == torch.float32
    assert route.is_contiguous()
    pkt = du.new_empty((len(route), 2592), dtype=torch.int32)
    _grad[(len(route), 6)](
        g.contiguous().view(torch.int32),
        du.contiguous().view(torch.int32),
        i.contiguous(),
        route,
        pkt,
        n,
    )
    return pkt
