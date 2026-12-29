# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The one-launch Gemma RMSNorms of a TP 1 MiniMax-M3 layer (gfx1250, ATOM_MINIMAX_M3_FLY_NORM) write the bytes of
the two they replace: ATOM's ``gemma_rmsnorm_mxfp8`` as a compiled model launches it (an fp64 ``eps``) and aiter's
``fused_qk_rmsnorm_group_quant``.
"""

import subprocess
import sys

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("runs the gfx1250 norm kernels; needs a GPU", allow_module_level=True)

from aiter.jit.utils.chip_info import get_gfx_runtime

if get_gfx_runtime() != "gfx1250":
    pytest.skip("the one-launch norms are gfx1250's", allow_module_level=True)

from atom.model_ops.gemma_rmsnorm_mxfp8 import gemma_rmsnorm_mxfp8
from atom.model_ops.layernorm import gemma_rms_norm_bf16_and_mxfp8_into
from atom.models.minimax_m3.mono.gfx1250 import gemma_norm as G

H, EPS = G.HIDDEN, 1e-6
PAD = 3  # rows past the step's whose bytes must stay untouched
NAMES = ("codes", "scales", "residual", "bf16 row")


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


def aiter_norm(x, res, w, eps=EPS):
    n = x.shape[0]
    q = torch.empty(n, H, dtype=torch.float8_e4m3fn, device="cuda")
    qs = torch.empty(n, H // 32, dtype=torch.float8_e8m0fnu, device="cuda")
    y, ro = torch.empty_like(x), torch.empty_like(x)
    gemma_rms_norm_bf16_and_mxfp8_into(x, res, w, eps, q, qs, y, ro)
    return q, qs, ro, y


def ours(kind, x, res, w, eps=EPS):
    if kind == "triton":
        return G.minimax_m3_norm_mxfp8(x, res, w, eps)
    q, qs, y, ro = G.minimax_m3_norm_bf16_mxfp8(x, res, w, eps)
    return q, qs, ro, y


def assert_same(got, ref):
    for name, a, b in zip(NAMES, got, ref):
        diff = u8(a) != u8(b)
        assert (
            not diff.any()
        ), f"{name}: {int(diff.sum())} bytes in {int(diff.any(1).sum())} of {len(a)} rows"


# spread 100: products under 2^-80, which the kernel takes to fp64 where a pair of fp32 is needed
@pytest.mark.parametrize("spread", [0, 40, 100])
@pytest.mark.parametrize("n", [1, 7, 64, 1537, 4096, 16384])
def test_writes_the_triton_norms_bytes(n, spread):
    x, res, w = make_case(n, seed=n, spread=spread)
    assert_same(ours("triton", x, res, w), triton_norm(x, res, w))


def test_zeros_subnormals_and_huge_values():
    """The Triton norm's bytes where a value, a sum of squares or a whole row is at an end of the range."""
    x, res, w = make_case(14, seed=3)
    small = torch.randint(-300, 300, (4, H), device="cuda").float() * 2.0**-133
    x[0] = res[0] = 0.0
    x[1] = res[1] = -0.0
    x[2], res[2] = 0.0, -0.0
    x[3:6], res[3:6] = small[:3].bfloat16(), 0.0
    res[4] = small[3].bfloat16()
    x[6, 32:64] = res[6, 32:64] = 0.0
    x[6, 40] = 2.0**-133  # the one value of a group
    x[7, :] = res[7, :] = 0.0
    x[7, 9] = -1e-39
    for i, by in enumerate((1e17, 1e19, 1e-20, 1e-30), start=8):
        x[i] *= by
        res[i] *= by
    x[12, 100], res[13, 200] = 3.3e38, -3.3e38
    assert_same(ours("triton", x, res, w), triton_norm(x, res, w))


@pytest.mark.parametrize("kind", ["triton", "aiter"])
def test_a_nan_or_an_infinity_stays_in_its_row(kind):
    """A NaN in either input makes every code of its row NaN. An infinity makes the root 0: NaN where it was, zeros
    elsewhere. A group with a NaN has the scale code 0. The rows around are as without it.
    """
    x, res, w = make_case(9, seed=4)
    want = ours(kind, x, res, w)
    x[1, 70], res[2, 70] = float("nan"), float("nan")
    x[4, 70], res[5, 70] = float("inf"), float("-inf")
    got = ours(kind, x, res, w)
    clean = [0, 3, 6, 7, 8]
    assert_same([t[clean] for t in got], [t[clean] for t in want])
    codes, scales = u8(got[0]), u8(got[1])
    assert ((codes[1:3] & 0x7F) == 0x7F).all() and (scales[1:3] == 0).all()
    at = torch.arange(H, device="cuda") == 70
    assert (((codes[4:6] & 0x7F) == 0x7F) == at).all()
    assert (codes[4:6][:, ~at] & 0x7F == 0).all()
    assert ((scales[4:6] == 0) == (torch.arange(H // 32, device="cuda") == 2)).all()


@pytest.mark.parametrize("spread", [0, 40])
@pytest.mark.parametrize("n", [1, 7, 64, 1537, 4096, 16384])
def test_writes_aiters_bytes(n, spread):
    x, res, w = make_case(n, seed=n + 1, spread=spread)
    assert_same(ours("aiter", x, res, w), aiter_norm(x, res, w))


def test_a_long_step_takes_several_launches(monkeypatch):
    x, res, w = make_case(300, seed=9)
    whole = ours("aiter", x, res, w)
    monkeypatch.setattr(G, "MAX_ROWS", 128)
    monkeypatch.setattr(G, "_RUNS", {})
    assert_same(ours("aiter", x, res, w), whole)


@pytest.mark.parametrize("bf16", [False, True])
def test_rows_past_the_step_stay(bf16):
    n = 130
    x, res, w = make_case(n)
    q = torch.full((n + PAD, H), 0x7F, dtype=torch.uint8, device="cuda")
    qs = torch.full((n + PAD, H // 32), 0x7F, dtype=torch.uint8, device="cuda")
    ro = torch.full((n + PAD, H), -3.0, dtype=torch.bfloat16, device="cuda")
    y = torch.full((n + PAD, H), -3.0, dtype=torch.bfloat16, device="cuda")
    G._launch(x, res, w, EPS, q, qs, ro, y if bf16 else None)
    torch.cuda.synchronize()
    assert (q[n:] == 0x7F).all() and (qs[n:] == 0x7F).all()
    assert (ro[n:] == -3.0).all() and (y[n if bf16 else 0 :] == -3.0).all()


def test_no_rows():
    x, res, w = make_case(0)
    q, qs, y, ro = G.minimax_m3_norm_bf16_mxfp8(x, res, w, EPS)
    assert q.shape == y.shape == ro.shape == (0, H) and qs.shape == (0, H // 32)


@pytest.mark.parametrize("op", ["minimax_m3_norm_mxfp8", "minimax_m3_norm_bf16_mxfp8"])
def test_compiled_call_writes_the_eager_bytes(op):
    x, res, w = make_case(300, seed=5)

    def f(x, res):
        return getattr(torch.ops.aiter, op)(x + 0, res, w, EPS)

    eager = f(x, res)
    compiled = torch.compile(f, backend="inductor", fullgraph=True)(x, res)
    for a, b in zip(eager, compiled):
        assert torch.equal(u8(a), u8(b))


@pytest.mark.parametrize("n", [1, 100, 4096])
@pytest.mark.parametrize("spread", [0, 40])
def test_fp4_rows_are_the_experts_quant(n, spread):
    """``fp4``: the bytes of aiter's ``moe_apre_quant`` on the bf16 row, the other outputs as without it."""
    from aiter.ops.flydsl import moe_kernels as MK
    from aiter.ops.flydsl.kernels.tensor_shim import (
        _run_compiled,
        current_stream_arg,
        ptr_arg,
    )

    x, res, w = make_case(n, seed=n + 2, spread=spread)
    without = ours("aiter", x, res, w)
    q, qs, ro, y = (torch.empty_like(t) for t in without)
    fp4 = [torch.empty(n, H // by, dtype=torch.uint8, device="cuda") for by in (2, 32)]
    G._launch(x, res, w, EPS, q, qs, ro, y, fp4)
    assert_same((q, qs, ro, y), without)
    ref = [torch.empty_like(t) for t in fp4]
    _run_compiled(
        MK._get_compiled_apre_quant(H, 8),
        *map(ptr_arg, (y, *ref)),
        n,
        (n + 15) // 16,
        current_stream_arg(y.device),
    )
    for a, b in zip(fp4, ref):
        assert torch.equal(a, b)


def test_the_kernel_needs_no_mori():
    """MoRI is optional: the kernel's module imports where it is missing."""
    code = "import sys; sys.modules['mori'] = None; import atom.models.minimax_m3.mono.gfx1250.kernels.gemma_norm"
    subprocess.run([sys.executable, "-c", code], check=True, timeout=300)
