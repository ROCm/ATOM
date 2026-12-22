# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The race draft's Triton noise (``race_sample._race_noise`` /
``_race_keys``) against a torch oracle written from the spec:
Philox4x32-10 at the counter's (low, high) words under the sign-extended
seed, ``race.exp_var`` of its first word, the key ``fma(-log2 E, ln 2,
rel)`` on ``rel = (l - m) / T`` (``rel`` itself greedy); and the race's
argmax a draw from softmax(rel)."""

import math

import pytest
import torch
import triton
import triton.language as tl

from atom.model_ops.spec_sampling.draft.race_sample import _race_keys

M0, M1 = 0xD2511F53, 0xCD9E8D57
W0, W1 = 0x9E3779B9, 0xBB67AE85
MASK = 0xFFFFFFFF
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453


def mulhilo(a, m: int):
    """(high, low) words of the u64 product of u32 words ``a`` (int64) and
    ``m``, without int64 overflow."""
    lo = (a * m) & MASK  # the low 64 bits wrap alike
    hi = ((a >> 16) * m + (((a & 0xFFFF) * m) >> 16)) >> 16
    return hi & MASK, lo


def philox4x32(c0, c1, k0, k1):
    """Philox4x32-10 of (c0, c1, 0, 0) under (k0, k1), int64 tensors of u32
    words -> its first word."""
    c2 = torch.zeros_like(c0)
    c3 = torch.zeros_like(c0)
    for _ in range(10):
        hb, lb = mulhilo(c2, M1)
        ha, la = mulhilo(c0, M0)
        c0, c1, c2, c3 = (hb ^ c1 ^ k0) & MASK, lb, (ha ^ c3 ^ k1) & MASK, la
        k0, k1 = (k0 + W0) & MASK, (k1 + W1) & MASK
    return c0


def fma32(a, b, c):
    """fp32 fma: the exact product in fp64, one rounding of the sum (a
    double rounding off by an ulp at most once in ~2^29)."""
    return (a.double() * b.double() + c.double()).float()


def exp_var(word):
    """``atom.mono.device.race.exp_var`` from its spec."""
    kk = (word >> 8) & 0xFFFFFF
    up = kk >= (1 << 23)
    x = (torch.where(up, 0xFFFFFF - kk, kk).float() + 0.5) * 2.0**-24
    lg = -torch.log2(torch.where(up, 1.0 - x, x))
    f = lambda v: torch.full_like(x, v)
    ser = fma32(
        x, fma32(x, fma32(x, fma32(x, f(0.2), f(0.25)), f(1 / 3)), f(0.5)), f(1.0)
    )
    return torch.where(up & (x < 2.0**-5), x * ser * LOG2E, lg)


def oracle_keys(rel, greedy, seed, offsets):
    k0 = seed & MASK
    k1 = MASK if seed < 0 else 0
    word = philox4x32(offsets & MASK, (offsets >> 32) & MASK, k0, k1)
    noise = -torch.log2(exp_var(word))
    keys = fma32(noise, torch.full_like(rel, LN2), rel)
    return torch.where(greedy[:, None], rel, keys)


@triton.jit
def _keys_kernel(s_ptr, off_ptr, greedy_ptr, seed_ptr, out_ptr, V: tl.constexpr):
    r = tl.program_id(0)
    v = tl.arange(0, V)
    s = tl.load(s_ptr + r * V + v)[None, :]
    off = tl.load(off_ptr + r * V + v)[None, :]
    greedy = tl.load(greedy_ptr + r + tl.arange(0, 1)) != 0
    key = _race_keys(s, greedy, tl.load(seed_ptr), off)
    tl.store(out_ptr + r * V + v[None, :], key)


@pytest.mark.parametrize("seed", [12345, -7, 2**31 - 1, -(2**31)])
def test_race_keys_match_the_oracle_bit_for_bit(seed):
    rows, V = 6, 4096
    g = torch.Generator(device="cpu").manual_seed(seed & 0xFFFF)
    # rel <= 0: each row on its max, as the race keys it
    s = torch.randn(rows, V, generator=g) * 6
    s = (s - s.max(dim=1, keepdim=True).values).cuda()
    # counters past 2^32: both words in play
    offsets = (
        torch.randint(0, 2**40, (rows, 1), generator=g) + torch.arange(V)[None, :]
    ).cuda()
    greedy = torch.tensor([0, 1, 0, 0, 1, 0], dtype=torch.int32).cuda()
    seed_t = torch.tensor([seed], dtype=torch.int32).cuda()
    out = torch.empty_like(s)
    _keys_kernel[(rows,)](s, offsets, greedy, seed_t, out, V=V)
    want = oracle_keys(s, greedy.bool(), seed, offsets)
    same = (out.view(torch.int32) == want.view(torch.int32)).float().mean().item()
    assert same > 1 - 1e-6, f"{same:.9f} of the keys bitwise equal"


def test_the_race_argmax_draws_from_softmax():
    """The oracle's race over many counters: the empirical distribution of
    its argmax is softmax(s) (a chi-square test)."""
    V, draws = 16, 200_000
    s = torch.linspace(-2.0, 1.5, V).cuda()
    counters = torch.arange(draws, device="cuda")[:, None] * V + torch.arange(V).cuda()
    keys = oracle_keys(
        s.expand(draws, V), torch.zeros(draws, dtype=torch.bool).cuda(), 99, counters
    )
    hits = torch.bincount(keys.argmax(dim=1), minlength=V).double().cpu()
    p = torch.softmax(s.double(), 0).cpu()
    chi2 = (((hits - draws * p) ** 2) / (draws * p)).sum().item()
    # 15 degrees of freedom: p < 1e-4 past ~44
    assert chi2 < 44, chi2
    assert math.isfinite(chi2)
