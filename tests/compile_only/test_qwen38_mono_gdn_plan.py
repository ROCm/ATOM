# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Qwen3.8 Mono's GDN core under the state dtype ATOM serves: ``GDNPlan`` (its
module imports FlyDSL) reads the geometry's state dtype for its state loads /
stores and slot size. The geometry half is in tests/test_qwen38_mono.py; the
device loads / stores are in tests/gpu/test_qwen38_mono_gdn_state.py."""

import pytest
import torch
from qwen38_mono_helpers import _config_json

from atom.models.qwen38.mono.kernels.blocks.gdn import GDNPlan
from atom.models.qwen38.mono.kernels.geometry import geometry


@pytest.mark.parametrize(
    "in_file,served,want",
    [
        ("float32", "float32", torch.float32),
        ("float32", "bfloat16", torch.bfloat16),
        ("bfloat16", "bfloat16", torch.bfloat16),
    ],
)
@pytest.mark.parametrize("splits", [1, 2])
def test_gdn_plan_takes_the_served_state_dtype(in_file, served, want, splits):
    geo = geometry(_config_json(in_file), served)
    plan = GDNPlan(batch=1, spec=4, splits=splits, geo=geo.gdn, ba_k=2560, replay=16)
    assert plan.is_state_bf16 == (want == torch.bfloat16)
    assert plan.slot_nbytes == 48 * 128 * 128 * want.itemsize
