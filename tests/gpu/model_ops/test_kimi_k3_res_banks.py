# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_KIMI_K3_RES_BANKS on a gfx950: a block's residuals from the sums its close
made, against fp64 and against the residual over the banks."""

import pytest
import torch

from atom.model_ops import stream_gemm as sg
from atom.model_ops.kimi_k3 import attention_residual as ar
from atom.model_ops.stream_gemm import res_banks as rb

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not sg._gfx950_256(), reason="gfx950 kernels"
)
H, EPS = 7168, 1e-6
CUDA = torch.device("cuda", 0)


@pytest.fixture(autouse=True)
def switches(monkeypatch):
    monkeypatch.setenv("ATOM_KIMI_K3_ATTN_RES_HIP", "1")
    monkeypatch.setenv("ATOM_KIMI_K3_RES_BANKS", "1")
    rb._made.clear()


def _exact(bank, prefix, weight, norm):
    v = torch.cat([bank.double(), prefix.double()[:, None]], 1)
    s = (v @ weight.double()) * (v.square().mean(-1) + EPS).rsqrt()
    y = (torch.softmax(s, 1)[..., None] * v).sum(1)
    return y * (y.square().mean(-1, keepdim=True) + EPS).rsqrt() * norm.double()


def _error(y, exact):
    return ((y.double() - exact).norm(dim=1) / exact.norm(dim=1)).max().item()


class Case:
    def __init__(self, rows, sites=24, block_major=False, seed=0, spread=3.0):
        g = torch.Generator(CUDA).manual_seed(seed)
        rand = lambda *shape: torch.randn(*shape, device=CUDA, generator=g)
        channels = rand(H).mul(1.2).exp()  # a few large channels, as in the model
        size = torch.rand(rows, 9, 1, device=CUDA, generator=g).mul(spread).exp()
        bank = (rand(rows, 9, H) * channels * size).bfloat16()
        if block_major:
            bank = bank.transpose(0, 1).contiguous().transpose(0, 1)
        self.bank = bank
        gain = (rand(H).abs() + 0.5).bfloat16().float()
        self.weights = (rand(sites, H) / 40).bfloat16().float() * gain
        self.norm = (rand(H).abs() + 0.5).bfloat16()
        self.rows = [(rand(rows, H) * channels).bfloat16() for _ in range(3)]

    def site(self, k, banks, adds, close=False, readers=None):
        """One call of the op, its prefix in fp32, and the summed prefix it wrote."""
        prefix, extra = self.rows[0], [*self.rows[1 : 1 + adds], None, None][:2]
        if close:
            out = ar._apply_attn_res_close_op(
                *(prefix, self.bank, self.weights[k], EPS, banks, extra[0], self.norm),
                *(EPS, extra[1], None, readers),
            )
        else:
            out = ar._apply_attn_res_impl(
                *(prefix, self.bank, self.weights[k], EPS, extra[0], self.norm, EPS),
                *(extra[1], None, banks),
            )
        summed = sum((r.float() for r in self.rows[1 : 1 + adds]), prefix.float())
        return out[0], summed, self.bank[:, banks] if close else out[1]


@pytest.mark.parametrize("rows", [1, 7, 28, 63, 64, 85, 126, 128])
@pytest.mark.parametrize("block_major", [False, True])
def test_a_block_of_residuals_is_as_exact_as_over_the_banks(rows, block_major):
    case = Case(rows, block_major=block_major, seed=rows)
    for banks in range(2, 9):
        case.site(0, banks - 1, 2, close=True, readers=case.weights)
        made = rb._made[rb._stream(CUDA)]
        assert made.banks == banks and made.sites == 24
        for k in range(0, 24, 5):
            assert rb.find(case.bank, banks, case.weights[k]) is not None
            y, prefix, stored = case.site(k, banks, k % 3)
            assert torch.equal(stored, prefix.bfloat16())
            exact = _exact(case.bank[:, :banks], prefix, case.weights[k], case.norm)
            today = torch.empty_like(y)
            adds = case.rows[1 : 1 + k % 3]
            sg.attn_res(
                *(today, None, case.bank, case.rows[0], adds, case.weights[k]),
                *(case.norm, banks, EPS, EPS),
            )
            assert _error(y, exact) <= _error(today, exact) * 1.002
            assert (y != today).float().mean() < 2e-3


@pytest.mark.parametrize("adds", [0, 1, 2])
def test_one_bank_is_its_own_sum(adds):
    case = Case(63, seed=11)
    y, prefix, stored = case.site(3, 1, adds)
    exact = _exact(case.bank[:, :1], prefix, case.weights[3], case.norm)
    assert torch.equal(stored, prefix.bfloat16())
    assert _error(y, exact) < 2.6e-3
    assert not rb._made


def test_a_row_does_not_depend_on_its_batch():
    case = Case(126, seed=5)
    case.site(0, 4, 2, close=True, readers=case.weights)
    whole = case.site(9, 5, 1)[0]
    for rows in (1, 7, 63):
        part = Case(126, seed=5)
        part.bank = part.bank[:rows]
        part.rows = [r[:rows] for r in part.rows]
        part.weights = case.weights
        part.site(0, 4, 2, close=True, readers=case.weights)
        assert torch.equal(part.site(9, 5, 1)[0], whole[:rows])


@pytest.mark.parametrize("banks", [1, 2, 8])
def test_a_prefix_that_cancels_the_banks(banks):
    """The square sum from the four sums would keep few bits; the kernel then takes it
    from the mixture itself."""
    case = Case(16, seed=7)
    for bank in range(banks):
        case.bank[:, bank] = case.bank[:, 0]
    noise = torch.randn(16, H, device=CUDA).mul(2e-3) * case.bank[:, 0].float().abs()
    case.rows[0] = (-case.bank[:, 0].float() + noise).bfloat16()
    weights = torch.zeros_like(case.weights)  # every score 0: the plain mean
    case.weights = weights
    if banks == 1:
        y, prefix, _ = case.site(1, 1, 0)
        pair = case.bank[:, :1]
    else:
        # the mean of two: bank 0, and `banks - 1` others that cancel but for one
        for bank in range(1, banks):
            case.bank[:, bank] = case.bank[:, 0] * (0 if bank > 1 else 1)
        case.bank[:, 1] = 0
        rb.close(case.bank, banks, weights, EPS)
        y, prefix, _ = case.site(1, banks, 0)
        pair = case.bank[:, :banks]
    exact = _exact(pair, prefix, weights[1], case.norm)
    assert torch.isfinite(y.float()).all()
    assert _error(y, exact) < 4e-3


def test_scores_far_apart_and_empty_rows():
    case = Case(8, seed=9)
    case.weights = case.weights * 400  # factors down to zero
    case.bank[2, 1] = 0
    case.bank[3] = 0
    case.rows = [r.clone() for r in case.rows]
    case.rows[0][3] = 0
    rb.close(case.bank, 6, case.weights, EPS)
    for k in (0, 7, 23):
        y, prefix, _ = case.site(k, 6, 0)
        exact = _exact(case.bank[:, :6], prefix, case.weights[k], case.norm)
        live = exact.norm(dim=1) > 0
        assert live.sum() == 7 and (y[~live] == 0).all()
        assert _error(y[live], exact[live]) < 2.6e-3


def test_captured_graphs_of_two_batches_share_the_workspace():
    cases = {rows: Case(rows, sites=5, seed=rows) for rows in (7, 63)}
    graphs, outputs, eager = {}, {}, {}

    def block(case):
        case.site(0, 2, 2, close=True, readers=case.weights)
        return [case.site(k, 3, 1)[0] for k in range(5)]

    for rows, case in cases.items():
        eager[rows] = [y.clone() for y in block(case)]
        graphs[rows] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[rows]):
            outputs[rows] = block(case)
    for rows in (7, 63, 7, 7, 63):
        for y in outputs[rows]:
            y.zero_()
        graphs[rows].replay()
        torch.cuda.synchronize()
        assert all(torch.equal(a, b) for a, b in zip(outputs[rows], eager[rows]))
