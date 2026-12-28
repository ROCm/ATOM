# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The one-launch DSpark confidence head's (`atom.model_ops.dspark_confidence`)
refusals on CPU tensors, which need the Triton stack but no GPU: a direct call
with a shape the kernel does not tile, and the gate on tensors off the GPU. Its
numerics and the gate on GPU tensors are tests/gpu/test_dspark_confidence_fused.py.
"""

import pytest
import torch

from atom.model_ops.dspark_confidence import (
    can_fuse_confidence,
    fused_confidence,
)


@pytest.mark.parametrize(
    "hidden_size, rank, weight_cols",
    [(500, 64, 564), (512, 48, 560), (512, 64, 600)],
)
def test_fused_confidence_refuses_shapes_it_would_read_past(
    hidden_size, rank, weight_cols
):
    """The kernel loads without masks: a direct call with a shape it does not
    tile raises instead of reading out of bounds."""
    h = torch.zeros(4, hidden_size, dtype=torch.bfloat16)
    m = torch.zeros(4, rank, dtype=torch.bfloat16)
    w = torch.zeros(1, weight_cols, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="fused_confidence needs"):
        fused_confidence(h, m, w)


def test_gate_rejects_cpu_tensors():
    h = torch.zeros(4, 512, dtype=torch.bfloat16)
    m = torch.zeros(4, 64, dtype=torch.bfloat16)
    w = torch.zeros(1, 576, dtype=torch.bfloat16)
    assert not can_fuse_confidence(h, m, w, None)
