# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A token's temperature sampling over the vocab as an exponential race
(Gumbel-max): id v's score b_v log2(e) / T - log2(E_v), b_v its bf16 logit and
E_v an exponential variable from the id's Philox word; the token's argmax
score is one sample of softmax(b / T).

The words: Philox2x32-10 under key ``seed0`` at counter (id / 2 | token_idx
<< ``counter_shift``, tag ^ ``seed1``), one word an id (the even id the
first).
The tag is new every step and the same on every TP rank, so every rank samples
the same words and picks the same id (the hi head's counter, ``hi/blocks``).
"""

import flydsl.expr as fx
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr

from atom.mono.device.ops import LOG2E, bf16_round, hw_log2, i64_words

PHILOX_M, PHILOX_W = 0xD256D193, 0x9E3779B9 - 2**32
#: `philox4x32`'s multipliers and key bumps (the bumps as Int32 constants).
PHILOX4X32_M0, PHILOX4X32_M1 = 0xD2511F53, 0xCD9E8D57
PHILOX4X32_W0, PHILOX4X32_W1 = 0x9E3779B9 - 2**32, 0xBB67AE85 - 2**32
# the widest vocab the counter's first word holds beside the token index
MAX_VOCAB = 2**18


def counter_shift(vocab_size: int) -> int:
    """The token index's shift in the counter's first word: ids / 2 below
    it."""
    assert (
        vocab_size <= MAX_VOCAB
    ), f"race: a vocab of {vocab_size} ids past {MAX_VOCAB}"
    return max(16, (vocab_size - 1).bit_length() - 1)


def seed_words(seed: int):
    """A 64-bit seed's (low, high) words as Int32 constants (``seed0``,
    ``seed1``)."""
    words = [(seed >> s) & 0xFFFFFFFF for s in (0, 32)]
    return tuple(fx.Int32(w - (1 << 32) if w >> 31 else w) for w in words)


def philox(c0, c1, key):
    """Philox2x32-10 of counter (c0, c1) under ``key`` -> two uniform words."""
    for _ in range_constexpr(10):
        prod = (fx.Int64(c0) & fx.Int64(0xFFFFFFFF)) * fx.Int64(PHILOX_M)
        hi, lo = fx.Int32(prod >> 32), fx.Int32(prod)
        c0, c1 = hi ^ key ^ c1, lo
        key = key + fx.Int32(PHILOX_W)
    return c0, c1


def _mul_wide(a, factor: int):
    """``(high, low)`` words of the 64-bit product of the unsigned word ``a``
    and ``factor``."""
    lo, hi = i64_words((fx.Int64(a) & 0xFFFFFFFF) * fx.Int64(factor))
    return hi, lo


def philox4x32(c0, c1, k0, k1, c2=0, c3=0):
    """Philox4x32-10 of counter (c0, c1, c2, c3) under key (k0, k1) -> its
    first two words; at (c0, c1, 0, 0) `triton.language.randint4x`'s, Triton's
    own. The lossless sampling kernels' noise: the DSpark draft's race at
    (c0, c1, 0, 0), the ratio verify's uniforms with a request's id in (c2,
    c3)."""
    c2 = fx.Int32(c2)
    c3 = fx.Int32(c3)
    for _ in range_constexpr(10):
        hi_b, lo_b = _mul_wide(c2, PHILOX4X32_M1)
        hi_a, lo_a = _mul_wide(c0, PHILOX4X32_M0)
        c0, c1, c2, c3 = hi_b ^ c1 ^ k0, lo_b, hi_a ^ c3 ^ k1, lo_a
        k0 = k0 + PHILOX4X32_W0
        k1 = k1 + PHILOX4X32_W1
    return c0, c1


def philox_word(seed, counter):
    """``tl.randint(seed, counter)``: the first word of Philox4x32-10 at the
    Int64 ``counter``'s (low, high) words under the sign-extended Int32
    ``seed``."""
    lo, hi = i64_words(counter)
    return philox4x32(lo, hi, seed, seed >> 31)[0]


def split_word(word):
    """A whole 32-bit word as its half and ``x``: ``up`` where its sign bit
    is set, and ``x`` = (k + 1/2) 2^-32 for k the word (``~word`` where
    ``up``), so ``x`` is U = (word + 1/2) 2^-32 in the lower half and 1 - U
    in the upper, rounded to fp32."""
    up = word < fx.Int32(0)
    k = up.select(word ^ fx.Int32(-1), word)
    return up, (k.to(fx.Float32) + fx.Float32(0.5)) * fx.Float32(2.0**-32)


def _fma(a, b, c):
    return fmath.fma(fx.Float32(a), fx.Float32(b), fx.Float32(c))


def exp_var(word, bits: int = 24):
    """E = -log2 U (an exponential variable, in log2 units), U = (k + 1/2)
    2^-bits for k the word's top ``bits`` bits: in (0, 1) exactly. The upper
    half works from x = 1 - U (exact, below 1/2): -log2(1 - x) by its series
    below 2^-5, else the log of 1 - x.

    ``bits`` 24 (the mono heads' race): x is exact in fp32. ``bits`` 32
    (``race_sample._exp_var``'s, op for op): the whole word, the
    upper half (the sign bit set) from ``~word``, x rounded to fp32 (exact up
    to 2^24 / 2^32, where the far tails lie); its E spans about 26 nats
    (ln(E_max / E_min)) where 24 bits span about 20, so a race keyed by it
    reaches ids that far below the row's max."""
    if bits == 24:
        kk = (word >> 8) & 0xFFFFFF
        up = kk >= fx.Int32(1 << 23)
        k = up.select(fx.Int32(0xFFFFFF) - kk, kk)
        x = (k.to(fx.Float32) + fx.Float32(0.5)) * fx.Float32(2.0**-24)
    else:
        assert bits == 32, bits
        up, x = split_word(word)
    lg = -hw_log2(up.select(fx.Float32(1.0) - x, x))
    ser = _fma(
        x,
        _fma(
            x,
            _fma(x, _fma(x, fx.Float32(0.2), fx.Float32(0.25)), fx.Float32(1 / 3)),
            fx.Float32(0.5),
        ),
        fx.Float32(1.0),
    )
    return (up & (x < fx.Float32(2.0**-5))).select(x * ser * fx.Float32(LOG2E), lg)


def race_scores(vals, gid, token_idx, scale, tag, seed0, seed1, shift: int):
    """The race scores of token ``token_idx``'s 4 consecutive ids ``gid`` ..
    + 3 (``gid`` even) of fp32 logits ``vals``, ``scale`` = log2(e) / T."""
    words = []
    for h in range_constexpr(2):
        words += list(
            philox(((gid >> 1) + h) | (token_idx << shift), tag ^ seed1, seed0)
        )
    return [
        _fma(bf16_round(vals[e]), scale, -hw_log2(exp_var(words[e])))
        for e in range_constexpr(4)
    ]
