# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""situ_and_mul past 2^31 input elements: the K3.1 dense layer (2 x 33792
columns) at a 32K-token PP pass. With int32 row offsets the kernel read and
wrote out of bounds (GPU memory access fault on stage 0)."""

import torch

from atom.model_ops.kimi_k3.activations import _situ_and_mul_torch, situ_and_mul


def test_rows_past_int32_offsets_match_torch():
    d, m = 33792, 32768  # m * 2d = 2.2e9 > 2^31
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn((m, 2 * d), dtype=torch.bfloat16, device="cuda", generator=g)
    y = situ_and_mul(x, 4.0, 25.0)
    for rows in (
        slice(0, 8),
        slice(31770, 31782),
        slice(m - 8, m),
    ):  # around the old 2^31 boundary
        ref = _situ_and_mul_torch(x[rows], 4.0, 25.0)
        torch.testing.assert_close(y[rows], ref, rtol=1.6e-2, atol=1e-2)
