# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from atom.weight_sync.codec import decode, encode


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("profile", ["index32", "auto", "bitmap"])
@pytest.mark.parametrize("stride", [0, 1, 15, 32, 33, 511, 8192])
def test_gpu_compaction_matches_reference(profile, stride):
    old = torch.zeros(2**20 + 17, dtype=torch.int16)
    new = old.clone()
    if stride:
        new[::stride] = -32768
        new[-1] = 123
    a, b = old.view(torch.uint8), new.view(torch.uint8)
    ref, payload = encode(b, a, profile)
    mode, data = encode(b.cuda(), a.cuda(), profile)
    assert mode == ref
    assert torch.equal(data.cpu(), payload)
    assert torch.equal(decode(mode, data, a.cuda()).cpu(), b)
