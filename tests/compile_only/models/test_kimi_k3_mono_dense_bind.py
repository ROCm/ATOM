# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""K1's KDA stage indexes its FP8 ``f_b`` operands through ``kda_plan``, whose
offsets tests/models/test_kimi_k3_mono_dense_bind.py checks against the
production preshuffle. The kernel module imports FlyDSL."""

from atom.models.kimi_k3.mono import kda_plan
from atom.models.kimi_k3.mono.config import HEAD_DIM
from atom.models.kimi_k3.mono.kernels.attention import kda


def test_the_kernels_index_through_these():
    assert kda.fb_w8_dword is kda_plan.fb_w8_dword
    assert kda.HD == HEAD_DIM
    for h, wave, lane in ((0, 0, 0), (1, 7, 63), (3, 2, 17)):
        c = {"lane": lane, "wave": wave, "w8": True}
        assert kda.fb_offset(c, h) == kda_plan.fb_w8_offset(h, wave, lane)
