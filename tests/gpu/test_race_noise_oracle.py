# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The race draft's Triton noise (``race_sample._race_noise`` /
``_race_keys``) against a torch oracle written from the spec:
Philox4x32-10 at the counter's (low, high) words under the sign-extended
seed, ``race.exp_var(word, bits=32)`` of its whole first word, the key
``fma(-log2 E, ln 2, rel)`` on ``rel = (l - m) / T`` (``rel`` itself greedy); the noise's
reach over the word's 32 bits; the FlyDSL ``exp_var(word, bits=32)`` the
fused draft head takes, bit for bit the Triton one's; and the oracle race's
argmax a draw from softmax(rel). The Philox is the tests' one
(`philox_reference`)."""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import pytest
import torch
import triton
import triton.language as tl
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr.typing import Int64
from philox_reference import philox

from atom.model_ops.spec_sampling.draft.race_sample import _exp_var, _race_keys
from atom.mono.device import race
from atom.mono.device.ops import kernel_symbol, ld_i32, rsrc

MASK = 0xFFFFFFFF
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
WORDS = 4096
THREADS = 256
_STREAM = fx.Stream(None)


def fma32(a, b, c):
    """fp32 fma: the exact product in fp64, one rounding of the sum (a
    double rounding off by an ulp at most once in ~2^29)."""
    return (a.double() * b.double() + c.double()).float()


def exp_var(word):
    """``atom.mono.device.race.exp_var(word, bits=32)`` from its spec,
    ``word`` int64 tensors of u32 words."""
    up = word >= (1 << 31)
    x = (torch.where(up, MASK - word, word).float() + 0.5) * 2.0**-32
    lg = -torch.log2(torch.where(up, 1.0 - x, x))
    f = lambda v: torch.full_like(x, v)
    ser = fma32(
        x, fma32(x, fma32(x, fma32(x, f(0.2), f(0.25)), f(1 / 3)), f(0.5)), f(1.0)
    )
    return torch.where(up & (x < 2.0**-5), x * ser * LOG2E, lg)


def oracle_keys(rel, greedy, seed, offsets):
    k0 = seed & MASK
    k1 = MASK if seed < 0 else 0
    zero = torch.zeros_like(offsets)
    word, _, _, _ = philox(
        (offsets & MASK, (offsets >> 32) & MASK, zero, zero), (zero + k0, zero + k1)
    )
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


@triton.jit
def _exp_var_kernel(w_ptr, out_ptr, N: tl.constexpr):
    i = tl.arange(0, N)
    w = tl.load(w_ptr + i).to(tl.uint32, bitcast=True)
    tl.store(out_ptr + i, _exp_var(w))


@flyc.kernel(name=kernel_symbol("race_exp_var32_gpu"), known_block_size=[THREADS, 1, 1])
def _device_exp_var(src: Int64, out: Int64):
    i = fx.block_idx.x * THREADS + fx.thread_idx.x
    e = race.exp_var(ld_i32(src, i), bits=32)
    bo.buffer_store(fx.Float32(e).bitcast(fx.Int32), rsrc(out), i)


@flyc.jit
def _device_launch(src: Int64, out: Int64, stream: fx.Stream = _STREAM):
    _device_exp_var(src, out).launch(
        grid=(WORDS // THREADS, 1, 1), block=(THREADS,), stream=stream
    )


def _words():
    """The extreme words and random ones: (u32 words as int64, as int32 on
    the GPU)."""
    ends = [0, 1, 2, 2**24, 2**31 - 2, 2**31 - 1, 2**31, 2**31 + 1, MASK - 1, MASK]
    g = torch.Generator(device="cpu").manual_seed(5)
    words = torch.cat(
        [torch.tensor(ends), torch.randint(0, 2**32, (WORDS - len(ends),), generator=g)]
    )
    return words, (words - (words >= 2**31).long() * 2**32).to(torch.int32).cuda()


def _triton_exp_var(w32):
    out = torch.empty(WORDS, dtype=torch.float32, device="cuda")
    _exp_var_kernel[(1,)](w32, out, N=WORDS)
    return out


def test_the_noise_reaches_over_the_words_32_bits():
    """`_exp_var` on the extreme words and random ones equals the oracle bit
    for bit, and its E spans ln(E_max / E_min) > 25 nats: a race keyed by it
    reaches ids that far below the row's max (the word's top 24 bits alone
    stop near 20)."""
    words, w32 = _words()
    out = _triton_exp_var(w32)
    want = exp_var(words.cuda())
    assert torch.equal(out.view(torch.int32), want.view(torch.int32))
    e = want.double()
    assert (e > 0).all()
    assert math.log(e.max().item() / e.min().item()) > 25


def test_the_device_exp_var_of_32_bits_is_the_tritons():
    """The FlyDSL ``race.exp_var(word, bits=32)`` (the fused draft head's
    noise) equals `race_sample._exp_var` bit for bit on the same words."""
    _, w32 = _words()
    out = torch.zeros_like(w32)
    _device_launch(
        out=out.data_ptr(), src=w32.data_ptr(), stream=torch.cuda.current_stream()
    )
    torch.cuda.synchronize()
    want = _triton_exp_var(w32)
    same = out == want.view(torch.int32)
    assert (
        same.all()
    ), f"{int((~same).sum())} words differ, first {int((~same).nonzero()[0])}"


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
