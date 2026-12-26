# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Qwen3.8-Flash-Next mono's bind-time A8W4 expert check (``weights.source.check``): only ATOM's own tensors whose K is
unpadded past the weights (``k_weights``: their scale codes' K is padded to 256) relax the stored K to a multiple of
128; Mono's own interleaved copy keeps K % 256.
"""

import pytest
import torch

from atom.models.qwen38.mono.kernels.weights.source import (
    LayoutError,
    WeightSpec,
    check,
)


def test_mono_own_a8w4_copy_keeps_k_multiple_of_256():
    slots, n, k = 2, 64, 384  # K % 128 == 0 but K % 256 != 0
    w = torch.zeros(slots, n, k // 2, dtype=torch.uint8)
    params = (("gate_up", False), ("n", n), ("k", k))
    spec = WeightSpec(
        "w", "aiter.a8w4.moe", tuple(w.shape), (torch.uint8,), params=params
    )
    with pytest.raises(LayoutError, match=r"needs N % 32 == 0 and K % 256 == 0"):
        check(w, spec)
