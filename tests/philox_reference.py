# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""An independent Philox4x32-10 (Salmon et al. 2011) in numpy, for tests that
check the lossless sampling kernels' Philox words at their exact key and
counter (`tests/test_philox_reference.py` checks it against Random123's
known-answer vectors)."""

import numpy as np

MASK = 0xFFFFFFFF


def philox4x32(c0, c1, c2, c3, k0, k1):
    """Philox4x32-10 of counter (c0, c1, c2, c3) under key (k0, k1), each a
    32-bit word or an array of them: its four output words (uint64 arrays
    holding 32-bit words)."""
    u, m, s32 = np.uint64, np.uint64(MASK), np.uint64(32)
    c0, c1, c2, c3 = np.broadcast_arrays(
        *(np.asarray(c, dtype=np.int64).astype(u) & m for c in (c0, c1, c2, c3))
    )
    k0, k1 = u(k0 & MASK), u(k1 & MASK)
    for _ in range(10):
        p0 = c0 * u(0xD2511F53)
        p1 = c2 * u(0xCD9E8D57)
        c0, c1, c2, c3 = (p1 >> s32) ^ c1 ^ k0, p1 & m, (p0 >> s32) ^ c3 ^ k1, p0 & m
        k0 = (k0 + u(0x9E3779B9)) & m
        k1 = (k1 + u(0xBB67AE85)) & m
    return c0, c1, c2, c3


def philox_word(step, purpose, c0, c1, stream):
    """The first word, as uint32, at key (``step``, ``purpose``) and counter
    (``c0``, ``c1``, the int64 ``stream``'s low word, its high word)."""
    s = stream & 0xFFFFFFFFFFFFFFFF
    word = philox4x32(c0, c1, s & MASK, s >> 32, step, purpose)[0]
    return word.astype(np.uint32)


def uint_to_uniform_float(words):
    """`triton.language.uint_to_uniform_float` of uint32 words."""
    x = words.astype(np.uint32).view(np.int32).astype(np.int64)
    x = np.where(x < 0, -x - 1, x)
    return x.astype(np.float32) * np.float32(4.6566127342e-10)
