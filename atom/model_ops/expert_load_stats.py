# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""One pass of physical expert assignments, before EP dispatch.

Each placement has its own fixed-address table. EPLB keeps direct references
to the table and device flag for its fused routes and its load window. Only
a profiled target needs the step counter and the optional snapshot callback.
"""

from functools import partial
from weakref import WeakSet

import torch

# The MoE layers whose experts an extension's launch runs
# (`eplb.own_expert_launch`): it counts the rows they take.
OWN_LAUNCH_LAYERS: WeakSet[torch.nn.Module] = WeakSet()


class ExpertLoadStats:
    def __init__(self, num_layers, num_physical, device, *, eplb_recording=False):
        self.counts = torch.zeros(
            (num_layers, num_physical), dtype=torch.int32, device=device
        )
        self.record_on = torch.full(
            (1,), int(eplb_recording), dtype=torch.int32, device=device
        )
        self._eplb_recording = eplb_recording
        self.profiling = False
        self.step_id = 0

    def set_eplb_recording(self, enabled):
        self._eplb_recording = enabled
        self.record_on.fill_(int(enabled or self.profiling))

    def set_profiling(self, enabled):
        """Start or end a profile window without changing any policy state."""
        if not self._eplb_recording:
            self.record_on.fill_(int(enabled))
        self.profiling = enabled

    def bind_record(self, row, num_physical, num_columns, gathered):
        # Register the standalone custom op only for a dump that needs it.
        from atom.model_ops.ep_load_counter import record_physical_load

        return partial(
            record_physical_load,
            counts=self.counts[row, :num_physical],
            record_on=self.record_on,
            num_columns=num_columns,
            gathered=gathered,
        )

    def on_forward_start(self):
        # A recording EPLB monitor already cleared the table at forward entry.
        if not self._eplb_recording and self.profiling:
            self.counts.zero_()

    def on_forward_end(self, batch, sync, snapshot):
        """After target execution, before an EPLB commit or decode arm reset."""
        step_id = self.step_id
        self.step_id += 1
        if self.profiling:
            snapshot(step_id, batch, sync)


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
