# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A preshuffled 32x32 group32 FP8 weight whose N the GEMM cannot tile (gfx1250: N % 128,
V4.1-Flash's shared gate_up at TP8: 576) runs padded with zero rows; the output is the
real N columns, and a weight the GEMM tiles is passed as it is."""

import pytest
import torch

from atom.model_ops import blockscale

K = 256


def _call(monkeypatch, n, align, group_rows=32, preshuffled=True, batched=False):
    seen = {}

    def run(x, w, xs, ws, dtype, isBpreshuffled, split_k):
        seen.update(w=w, ws=ws)
        return (
            torch.arange(x.shape[0] * w.shape[0], dtype=torch.float32)
            .view(x.shape[0], w.shape[0])
            .to(dtype)
        )

    monkeypatch.setattr(blockscale, "_aiter_fp8_gemm", run)
    monkeypatch.setattr(blockscale, "_preshuffled_n_align", lambda: align)
    w8 = torch.randint(1, 120, (n, K), dtype=torch.uint8)
    w = w8.view(torch.float8_e4m3fn)
    ws = torch.randint(
        100, 130, (-(-n // group_rows), K // 32), dtype=torch.uint8
    ).view(torch.float8_e8m0fnu)
    x = torch.zeros((2, 3, K) if batched else (3, K), dtype=torch.float8_e4m3fn)
    xs = torch.zeros(x.shape[:-1] + (K // 32,), dtype=torch.float8_e8m0fnu)
    y = blockscale.native_quant_linear(
        x,
        w,
        ws,
        x_scale=xs,
        weight_group_rows=group_rows,
        weight_preshuffled=preshuffled,
    )
    return y, seen, w8, ws


@pytest.mark.parametrize("batched", [False, True])
def test_unaligned_n_is_zero_padded_and_sliced(monkeypatch, batched):
    y, seen, w8, ws = _call(monkeypatch, 576, 128, batched=batched)
    assert seen["w"].shape == (640, K) and seen["ws"].shape == (640 // 32, K // 32)
    assert torch.equal(seen["w"].view(torch.uint8)[:576], w8)
    assert not seen["w"].view(torch.uint8)[576:].any()
    assert torch.equal(seen["ws"].view(torch.uint8)[:18], ws.view(torch.uint8))
    assert not seen["ws"].view(torch.uint8)[18:].any()
    assert y.shape[-1] == 576 and y.is_contiguous()
    # the real columns of the padded GEMM's rows, none of the pad's
    rows = y.numel() // 576
    ref = torch.arange(rows * 640, dtype=torch.float32).view(rows, 640)[:, :576]
    assert torch.equal(y.reshape(rows, 576).float(), ref.to(torch.bfloat16).float())


@pytest.mark.parametrize(
    "n,align,group_rows,preshuffled",
    [
        (1152, 128, 32, True),
        (576, 1, 32, True),
        (576, 128, 1, True),
        (576, 128, 32, False),
    ],
)
def test_other_weights_are_not_touched(monkeypatch, n, align, group_rows, preshuffled):
    y, seen, _w8, _ = _call(monkeypatch, n, align, group_rows, preshuffled)
    assert seen["w"].shape == (n, K) and y.shape == (3, n)
