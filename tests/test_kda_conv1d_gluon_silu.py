# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""silu_exact against the compiled ``acc / (1 + gl.exp(-acc))`` for all FP32 inputs."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from atom.model_ops.mamba_ops import causal_conv1d as conv

device = torch.device("cuda", torch.cuda.current_device())
if conv._get_kda_conv1d_gluon_kernel(device, True) is None:
    pytest.skip("requires gfx1250 and the CDNA5 Gluon APIs", allow_module_level=True)

import triton.experimental.gluon.language as gl
from triton.experimental import gluon

from atom.model_ops.mamba_ops.kda_conv1d_gluon_silu import silu_exact

CHUNK = 1 << 28
BLOCK = 1024


@gluon.jit
def _silu_pair_kernel(reference_ptr, exact_ptr, first_bits, BLOCK: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([2], [32], [gl.num_warps()], [0])
    offsets = gl.program_id(0) * BLOCK + gl.arange(0, BLOCK, layout=layout)
    acc = (first_bits + offsets).to(gl.float32, bitcast=True)
    reference = acc / (1 + gl.exp(-acc))
    gl.store(reference_ptr + offsets, reference.to(gl.int32, bitcast=True))
    gl.store(exact_ptr + offsets, silu_exact(acc).to(gl.int32, bitcast=True))


def test_silu_exact_matches_ieee_silu_bitwise_for_every_input():
    reference = torch.empty(CHUNK, dtype=torch.int32, device="cuda")
    exact = torch.empty_like(reference)
    for chunk in range((1 << 32) // CHUNK):
        first_bits = chunk * CHUNK - (1 << 31)
        _silu_pair_kernel[(CHUNK // BLOCK,)](
            reference,
            exact,
            first_bits,
            BLOCK=BLOCK,
            num_warps=4,
            enable_fp_fusion=False,
        )
        mismatch = (reference != exact).nonzero()
        assert (
            mismatch.numel() == 0
        ), f"first differing input bits {first_bits + int(mismatch[0]):#010x}"
