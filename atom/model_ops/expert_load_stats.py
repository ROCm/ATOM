# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""One pass of physical expert assignments, before EP dispatch.

Each placement has its own fixed-address table. EPLB keeps direct references
to the table and device flag for its fused routes and its load window.
"""

import torch


class ExpertLoadStats:
    def __init__(self, num_layers, num_physical, device, *, eplb_recording=False):
        self.counts = torch.zeros(
            (num_layers, num_physical), dtype=torch.int32, device=device
        )
        self.record_on = torch.full(
            (1,), int(eplb_recording), dtype=torch.int32, device=device
        )

    def set_eplb_recording(self, enabled):
        self.record_on.fill_(int(enabled))


def count_physical_load(topk_physical: torch.Tensor, num_physical: int) -> torch.Tensor:
    """EPLB's torch fallback. Fixed-shape scatter keeps graph capture safe."""
    assert topk_physical.dtype in (
        torch.int32,
        torch.int64,
    ), f"topk_physical must be int32 or int64, got {topk_physical.dtype}"
    counts = torch.zeros(num_physical, dtype=torch.int32, device=topk_physical.device)
    if topk_physical.numel() == 0:
        return counts
    flat = topk_physical.reshape(-1).to(torch.int64)
    valid = (flat >= 0) & (flat < num_physical)
    safe_idx = torch.where(valid, flat, torch.zeros_like(flat))
    counts.scatter_add_(0, safe_idx, valid.to(torch.int32))
    return counts
