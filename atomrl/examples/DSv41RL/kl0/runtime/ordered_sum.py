# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Accumulate in the original six-slot order, without allocating a dense [n,6,5120] tensor."""

# import order kept as in the measured runs (I001)
import triton  # noqa: I001
import triton.language as tl
import torch


@triton.jit
def _restore_rows(Y, MAP, DX, WIDTH: tl.constexpr, TILE: tl.constexpr):
    i = tl.program_id(0)
    off = tl.program_id(1) * TILE + tl.arange(0, TILE)
    # Probed the native axis-1 reduction with cancellation triples at all target sizes.
    for slot in tl.static_range(6):
        pos = tl.load(MAP + i * 6 + slot)
        val = tl.load(
            DX + tl.maximum(pos, 0) * WIDTH + off, mask=pos >= 0, other=0.0
        ).to(tl.float32)
        if slot == 0:
            v0 = val
        if slot == 1:
            v1 = val
        if slot == 2:
            v2 = val
        if slot == 3:
            v3 = val
        if slot == 4:
            v4 = val
        if slot == 5:
            v5 = val
    y = (((v0 + v4) + (v1 + v5)) + v2) + v3
    tl.store(Y + i * WIDTH + off, y)


def restore(x, tr, sl, ordered):
    assert (
        ordered.shape == (len(tr), 5120)
        and ordered.is_contiguous()
        and ordered.dtype == torch.bfloat16
    )
    lut = torch.full((len(x), 6), -1, device=x.device, dtype=torch.int32)
    lut[tr, sl] = torch.arange(len(tr), device=x.device, dtype=torch.int32)
    out = torch.empty((len(x), 5120), device=x.device, dtype=torch.float32)
    _restore_rows[(len(x), 5)](out, lut, ordered, 5120, 1024, num_warps=4)
    return out
