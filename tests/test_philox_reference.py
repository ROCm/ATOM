# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The tests' Philox4x32-10 (`philox_reference`) against Random123's
known-answer vectors, on CPU."""

import math

import torch
from philox_reference import exp_var_of_word, philox


def test_the_reference_philox_reproduces_random123():
    """`philox` against Random123's known-answer vectors for Philox4x32-10."""
    known = [
        ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
        (
            (0xFFFFFFFF,) * 4,
            (0xFFFFFFFF,) * 2,
            (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD),
        ),
        (
            (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
            (0xA4093822, 0x299F31D0),
            (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1),
        ),
    ]
    for counter, key, words in known:
        out = philox(
            tuple(torch.tensor([c]) for c in counter),
            tuple(torch.tensor([k]) for k in key),
        )
        assert [int(w) for w in out] == list(words), counter


def test_exponential_of_a_word_keeps_both_tails_relative():
    """`exp_var_of_word` (the race's `exp_var`) against fp64 -log2 U, U = (w +
    1/2) / 2^32: fp32's relative error at both ends, also at the far tail (w
    near 2^32, E near 2^-33), which -log of `tl.rand`'s uniform resolves only
    to steps of 2^-31."""
    words = torch.tensor(
        [0, 1, 1 << 20, (1 << 31) - 1, 1 << 31, 0xFFFF0000, 0xFFFFFFFE, 0xFFFFFFFF],
        dtype=torch.int64,
    )
    want = -torch.log1p(-(1.0 - (words.double() + 0.5) / 2**32)) / math.log(2)
    got = exp_var_of_word(words).double()
    torch.testing.assert_close(got, want, rtol=2e-6, atol=0)
