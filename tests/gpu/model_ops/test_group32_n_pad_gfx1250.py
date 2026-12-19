# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""gfx1250: V4.1-Flash's TP8 shared expert (gate_up N = 576, down K = 288) through
``native_quant_linear`` on the native weight equals the zero-padded weight
(288 -> 320: N 640, K 320) the loader used to store, bit for bit."""

import pytest
import torch
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.shuffle import shuffle_weight

from atom.model_ops.blockscale import native_quant_linear

pytestmark = pytest.mark.skipif(
    not str(get_gfx()).startswith("gfx1250"), reason="gfx1250 FlyDSL GEMM"
)

HIDDEN, SHARE, PADDED = 4096, 288, 320


def _codes(g, *shape):
    # finite E4M3 codes of either sign (|code| <= 0x77: never the NaN 0x7f)
    c = torch.randint(1, 120, shape, dtype=torch.uint8, generator=g)
    return c | (torch.randint(0, 2, shape, dtype=torch.uint8, generator=g) << 7)


def _scales(g, *shape):
    return torch.randint(115, 130, shape, dtype=torch.uint8, generator=g)


def _gemm(x, xs, w, ws):
    w = shuffle_weight(w.view(torch.float8_e4m3fn).cuda(), layout=(16, 16))
    return native_quant_linear(
        x.view(torch.float8_e4m3fn).cuda(),
        w,
        ws.view(torch.float8_e8m0fnu).cuda(),
        x_scale=xs.view(torch.float8_e8m0fnu).cuda(),
        weight_group_rows=32,
        weight_preshuffled=True,
    )


def _pad(t, rows, cols):
    out = torch.zeros((rows, cols), dtype=torch.uint8)
    out[: t.shape[0], : t.shape[1]] = t
    return out


@pytest.mark.parametrize("m", [1, 16, 1000, 4096, 9000])
def test_gate_up_n576_equals_padded_640(m):
    g = torch.Generator().manual_seed(m)
    x, xs = _codes(g, m, HIDDEN), _scales(g, m, HIDDEN // 32)
    w, ws = _codes(g, 2 * SHARE, HIDDEN), _scales(g, 2 * SHARE // 32, HIDDEN // 32)
    got = _gemm(x, xs, w, ws)
    assert got.shape == (m, 2 * SHARE)
    # the old store: the gate and up halves each padded to 320 rows, zero scale codes
    halves = [
        (w[i * SHARE : (i + 1) * SHARE], ws[i * SHARE // 32 : (i + 1) * SHARE // 32])
        for i in (0, 1)
    ]
    wp = torch.cat([_pad(h, PADDED, HIDDEN) for h, _ in halves])
    wsp = torch.cat([_pad(s, PADDED // 32, HIDDEN // 32) for _, s in halves])
    ref = _gemm(x, xs, wp, wsp)
    assert torch.equal(got[:, :SHARE], ref[:, :SHARE])
    assert torch.equal(got[:, SHARE:], ref[:, PADDED : PADDED + SHARE])


@pytest.mark.parametrize("m", [1, 16, 1000, 4096, 9000])
def test_down_k288_equals_padded_320(m):
    g = torch.Generator().manual_seed(100 + m)
    x, xs = _codes(g, m, SHARE), _scales(g, m, SHARE // 32)
    w, ws = _codes(g, HIDDEN, SHARE), _scales(g, HIDDEN // 32, SHARE // 32)
    got = _gemm(x, xs, w, ws)
    ref = _gemm(
        _pad(x, m, PADDED),
        _pad(xs, m, PADDED // 32),
        _pad(w, HIDDEN, PADDED),
        _pad(ws, HIDDEN // 32, PADDED // 32),
    )
    assert torch.equal(got, ref)
