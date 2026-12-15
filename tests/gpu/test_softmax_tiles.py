# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The Philox key words the lossless sampling streams are told apart by."""

import pytest
import torch
import triton
import triton.language as tl
from spec_lossless_reference import (
    ACCEPT_KEY,
    DEV,
    RESIDUAL_KEY,
)


@triton.jit
def _uniforms(out_ptr, seed, base, WIDE: tl.constexpr, N: tl.constexpr):
    offs = tl.arange(0, N)
    if WIDE:
        u = tl.rand(seed, base + offs.to(tl.int64))
    else:
        u = tl.rand(seed, offs)
    tl.store(out_ptr + offs, u)


@pytest.mark.parametrize("wide", [False, True], ids=["int32-offset", "int64-offset"])
def test_the_key_purpose_word_separates_streams_at_any_offset_width(wide):
    """Draft noise, the verify's accept uniforms and its sample differ only in
    the key's high word (0, 1, 2); that word must reach Philox whether the
    offset is 32-bit or 64-bit (the draft noise; the verify's noise lane
    times 65536 plus a position)."""

    step, n = 12345, 1024
    base = 5 * 2**31 if wide else 0
    streams = []
    for purpose in (0, ACCEPT_KEY, RESIDUAL_KEY):
        out = torch.empty(n, device=DEV)
        _uniforms[(1,)](out, purpose | step, base, WIDE=wide, N=n)
        streams.append(out)
    for i in range(3):
        for j in range(i + 1, 3):
            assert not torch.equal(streams[i], streams[j]), (i, j)
