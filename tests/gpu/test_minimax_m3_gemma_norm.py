# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The one-launch Gemma RMSNorm of a TP 1 MiniMax-M3 layer (gfx1250, ATOM_MINIMAX_M3_FLY_NORM) writes the bytes of
the one it replaces: ATOM's ``gemma_rmsnorm_mxfp8`` as a compiled model launches it (an fp64 ``eps``).
"""

import pytest
import torch

from atom.model_ops.gemma_rmsnorm_mxfp8 import gemma_rmsnorm_mxfp8
from atom.models.minimax_m3.mono.gfx1250 import gemma_norm as G

pytestmark = pytest.mark.arch("gfx1250")

H, EPS = G.HIDDEN, 1e-6
PAD = 3  # rows past the step's whose bytes must stay untouched
NAMES = ("codes", "scales", "residual")


def make_case(n, seed=0, spread=0):
    """``n`` rows; ``spread``: groups of 32 columns of very different magnitude, some of zeros."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(n, H, generator=g, device="cuda") * 0.3
    res = torch.randn(n, H, generator=g, device="cuda") * 2.0
    if spread:
        e = torch.randint(-spread, 12, (n, H // 32, 1), generator=g, device="cuda")
        by = (2.0 ** e.float()).masked_fill(e < 4 - spread, 0)
        by = by.expand(-1, -1, 32).reshape(n, H)
        x, res = x * by, res * by
    w = torch.randn(H, generator=g, device="cuda") * 0.1
    return x.bfloat16(), res.bfloat16(), w.bfloat16()


def u8(t):
    return t.contiguous().view(torch.uint8)


@torch.no_grad()
def triton_norm(x, res, w, eps=EPS):
    """The Triton norm out of a compiled graph, which passes ``eps`` as an fp64: (codes, scales, residual)."""

    def f(x, res):
        return gemma_rmsnorm_mxfp8(x + 0, w, eps, res)

    return torch.compile(f, backend="inductor", fullgraph=True)(x, res)


def assert_same(got, ref):
    for name, a, b in zip(NAMES, got, ref, strict=True):
        diff = u8(a) != u8(b)
        assert (
            not diff.any()
        ), f"{name}: {int(diff.sum())} bytes in {int(diff.any(1).sum())} of {len(a)} rows"


# spread 100: products under 2^-80, which the kernel takes to fp64 where a pair of fp32 is needed
@pytest.mark.parametrize("spread", [0, 40, 100])
@pytest.mark.parametrize("n", [1, 7, 64, 1537, 4096, 16384])
def test_writes_the_triton_norms_bytes(n, spread):
    x, res, w = make_case(n, seed=n, spread=spread)
    assert_same(G.minimax_m3_norm_mxfp8(x, res, w, EPS), triton_norm(x, res, w))


def test_a_long_step_takes_several_launches(monkeypatch):
    x, res, w = make_case(300, seed=9)
    whole = G.minimax_m3_norm_mxfp8(x, res, w, EPS)
    monkeypatch.setattr(G, "MAX_ROWS", 128)
    monkeypatch.setattr(G, "_RUNS", {})
    assert_same(G.minimax_m3_norm_mxfp8(x, res, w, EPS), whole)


def test_rows_past_the_step_stay():
    n = 130
    x, res, w = make_case(n)
    q = torch.full((n + PAD, H), 0x7F, dtype=torch.uint8, device="cuda")
    qs = torch.full((n + PAD, H // 32), 0x7F, dtype=torch.uint8, device="cuda")
    ro = torch.full((n + PAD, H), -3.0, dtype=torch.bfloat16, device="cuda")
    G._launch(x, res, w, EPS, q, qs, ro)
    torch.cuda.synchronize()
    assert (q[n:] == 0x7F).all() and (qs[n:] == 0x7F).all()
    assert (ro[n:] == -3.0).all()


def test_no_rows():
    x, res, w = make_case(0)
    q, qs, ro = G.minimax_m3_norm_mxfp8(x, res, w, EPS)
    assert q.shape == ro.shape == (0, H) and qs.shape == (0, H // 32)


def test_another_width_is_refused():
    x, res, w = make_case(4)
    with pytest.raises(ValueError, match="columns"):
        G.minimax_m3_norm_mxfp8(x[:, :4096], res[:, :4096], w[:4096], EPS)


def test_compiled_call_writes_the_eager_bytes():
    x, res, w = make_case(300, seed=5)

    def f(x, res):
        return torch.ops.aiter.minimax_m3_norm_mxfp8(x + 0, res, w, EPS)

    eager = f(x, res)
    compiled = torch.compile(f, backend="inductor", fullgraph=True)(x, res)
    assert_same(compiled, eager)
