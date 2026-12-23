# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2025-2026 ATOM Project Contributors
"""The tests' Philox4x32-10 (`philox_reference`) against Random123's
known-answer vectors, on CPU."""

import torch
from philox_reference import philox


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
