# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The mono hi MX codecs (``mono/hi/weights/mx.py``) on the GPU, and ``pack_mxfp4_exact``
(FlyDSL module code) on the CPU and the GPU: every E8M0 scale code reads exactly.

The codec tests are tests/test_deepseek_v41_mono_hi_mx.py's, run here at ``device="cuda"``,
where the old fp32 ``torch.ldexp`` build of a scale was one ulp low (gfx950, torch 2.10 /
ROCm 7.2.4); that file runs them on the CPU.
"""

import pytest
import test_deepseek_v41_mono_hi_mx as cpu_half
import torch

from atom.models.deepseek_v41.mono.hi.weights import mx


@pytest.mark.parametrize("device", ["cuda"])
def test_every_code_reads_as_its_exact_power_of_two(device):
    cpu_half.test_every_code_reads_as_its_exact_power_of_two(device)


@pytest.mark.parametrize("device", ["cuda"])
def test_mxfp4_round_trip_is_exact_at_every_scale(device):
    cpu_half.test_mxfp4_round_trip_is_exact_at_every_scale(device)


@pytest.mark.parametrize("device", ["cuda"])
def test_mxfp8_round_trip_is_exact_at_every_scale(device):
    cpu_half.test_mxfp8_round_trip_is_exact_at_every_scale(device)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_pack_mxfp4_exact_accepts_mxfp4_weights_at_every_scale(device):
    # (imported here: its import chain takes aiter's FP8 dtype, which probes a GPU's arch)
    from atom.models.deepseek_v41.mono.hi.blocks.gfx950.hc import pack_mxfp4_exact

    w = cpu_half._mxfp4_weight(device)
    packed, codes = pack_mxfp4_exact(w)
    assert torch.equal(mx.dequantize_mxfp4(packed, codes), w.float())
