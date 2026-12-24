# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The tests' one Philox4x32-10 (Salmon et al. 2011), written from Triton's
definition (`triton.language.random.philox_impl`), not from ATOM's kernels:
`spec_lossless_reference` draws its reference uniforms from it, and the race
verify's noise tests compare its words at their exact key and counter.
`tests/test_philox_reference.py` checks it against Random123's known-answer
vectors. torch and numpy only, so a CPU test can import it."""

import numpy as np
import torch

# The round multipliers, and the constants the key advances by after each
# round.
_PHILOX_ROUND = (0xD2511F53, 0xCD9E8D57)
_PHILOX_BUMP = (0x9E3779B9, 0xBB67AE85)
_PHILOX_ROUNDS = 10
_U32 = 0xFFFFFFFF
# `uint_to_uniform_float`'s scale for a 32-bit word, applied in fp32 (the
# draft's `tl.rand`).
_RAND_SCALE = 4.6566127342e-10


def _mul_hi_lo(a, b):
    """``(hi, lo)`` 32-bit words of ``a * b``: ``a`` an int64 tensor of uint32
    words, ``b`` a uint32 constant, multiplied by the 16-bit halves of ``b`` so
    no product leaves int64."""
    low = a * (b & 0xFFFF)
    high = a * (b >> 16) + (low >> 16)
    return high >> 16, ((high & 0xFFFF) << 16) | (low & 0xFFFF)


def philox(counter, key):
    """Philox4x32-10 as Triton runs it: four counter and two key words, int64
    tensors holding uint32 values; the four output words."""
    c0, c1, c2, c3 = counter
    k0, k1 = key
    a, b = _PHILOX_ROUND
    for _ in range(_PHILOX_ROUNDS):
        hi_a, lo_a = _mul_hi_lo(c0, a)
        hi_b, lo_b = _mul_hi_lo(c2, b)
        c0, c1, c2, c3 = hi_b ^ c1 ^ k0, lo_b, hi_a ^ c3 ^ k1, lo_a
        k0 = (k0 + _PHILOX_BUMP[0]) & _U32
        k1 = (k1 + _PHILOX_BUMP[1]) & _U32
    return c0, c1, c2, c3


def uniform_of_word(word):
    """A Philox word as `tl.rand` reads it: as int32, complemented if
    negative, scaled in fp32."""
    word = torch.where(word >= 1 << 31, _U32 - word, word)
    scale = torch.tensor(_RAND_SCALE, dtype=torch.float32, device=word.device)
    return word.to(torch.int32).float() * scale


def exponential_of_word(word):
    """A Philox word as the race draft's `_exp1` reads it, in fp32: U = (w +
    1/2) / 2^32 and E = -log U, the upper half folded to b = 1 - U and taken
    as -log1p(-b), a three-term series below 2^-8."""
    hi = word >= 1 << 31
    v = (torch.where(hi, _U32 - word, word).float() + 0.5) * 2.3283064365386963e-10
    e_hi = torch.where(
        v < 0.00390625, v * (1.0 + v * (0.5 + v * 0.3333333333)), -torch.log(1.0 - v)
    )
    return torch.where(hi, e_hi, -torch.log(v))


def philox_word(step, purpose, c0, c1, stream):
    """The first word, as a numpy uint32 array, at key (``step``, ``purpose``)
    and counter (``c0``, ``c1``, the int64 ``stream``'s low word, its high
    word); ``c0`` and ``c1`` 32-bit words or arrays of them."""
    s = int(stream) & 0xFFFFFFFFFFFFFFFF
    c0, c1 = np.broadcast_arrays(np.asarray(c0, np.int64), np.asarray(c1, np.int64))
    c0 = torch.from_numpy(np.ascontiguousarray(c0) & _U32)
    c1 = torch.from_numpy(np.ascontiguousarray(c1) & _U32)
    zero = torch.zeros_like(c0)
    word, _, _, _ = philox(
        (c0, c1, zero + (s & _U32), zero + (s >> 32)),
        (zero + (step & _U32), zero + (purpose & _U32)),
    )
    return word.numpy().astype(np.uint32)


def uint_to_uniform_float(words):
    """`triton.language.uint_to_uniform_float` of numpy uint32 words."""
    words = torch.from_numpy(np.asarray(words, np.uint32).astype(np.int64))
    return uniform_of_word(words).numpy()
