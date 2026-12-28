# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The ``ptpc_fp8`` plane's addresses against what imports aiter and FlyDSL:
aiter's preshuffle, which ``pack_ptpc_fp8`` reproduces, and the GEMV's FP8
loads, which index through ``preshuffle``. The addresses themselves are checked
on CPU in tests/test_mono_plan.py."""

import torch
from aiter.ops import shuffle
from test_mono_plan import _random_plane

from atom.mono.device import gemv
from atom.mono.plan import preshuffle


def test_pack_ptpc_fp8_is_aiters_preshuffle():
    # the tests' reference, against the shuffle ATOM's FP8 linears apply
    for rows, k in ((48, 384), (256, 128)):
        plain, flat = _random_plane(rows, k)
        aiter = shuffle.shuffle_weight(plain.view(torch.float8_e4m3fn), layout=(16, 16))
        assert torch.equal(aiter.view(torch.uint8).reshape(-1), flat)


def test_gemv_indexes_through_w8_lane_dwords():
    # what tests/test_mono_plan.py checks is what gemv's FP8 loads call
    assert gemv.w8_lane_dwords is preshuffle.w8_lane_dwords
