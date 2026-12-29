# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""EPLB slots for MoE weights AITER IOD-placed (``aiter.ops.flydsl.iod_locality``):
a placed pair's experts move in the shuffled layout an unplaced pair holds."""

import torch
from aiter.ops.flydsl.iod_locality import is_placed, read_experts, write_experts

from atom.model_ops.eplb import ExpertSlots, collect_expert_views


class IodExpertSlots(ExpertSlots):
    """EPLB slots of a layer with IOD-placed pairs. A placed pair's experts are
    copied and written in the shuffled layout, so ranks whose placements differ
    exchange the same bytes; sends go through the placement's staging."""

    is_staged = True

    def __init__(self, tensors, pairs):
        super().__init__(tensors)
        # (weight index, scale index, placed weight, placed scale) per pair.
        self.pairs = pairs
        self.placed = {i for wi, si, _, _ in pairs for i in (wi, si)}
        self.ids = torch.arange(tensors[0].shape[0], device=tensors[0].device)
        for wi, si, weight, scale in pairs:
            read_experts(weight, scale, self.ids[:0], tensors[wi][:0], tensors[si][:0])

    def copy(self, slot: int, out: list[torch.Tensor]) -> None:
        for i, (w, o) in enumerate(zip(self, out, strict=True)):
            if i not in self.placed:
                o.copy_(w[slot])
        ids = self.ids[slot : slot + 1]
        for wi, si, weight, scale in self.pairs:
            read_experts(weight, scale, ids, out[wi][None], out[si][None])

    def write(self, dst: slice, src: list[torch.Tensor]) -> None:
        for i, (w, s) in enumerate(zip(self, src, strict=True)):
            if i not in self.placed:
                w[dst].copy_(s)
        ids = self.ids[dst]
        for wi, si, weight, scale in self.pairs:
            write_experts(weight, scale, ids, src[wi], src[si])


def iod_expert_slots(layer, num_local: int) -> IodExpertSlots | None:
    """``layer``'s EPLB slots when AITER placed its W13 or W2 pair, else None."""
    pairs = [
        (weight, scale)
        for weight, scale in (
            (layer.w13_weight, layer.w13_weight_scale),
            (layer.w2_weight, layer.w2_weight_scale),
        )
        if is_placed(weight)
    ]
    if not pairs:
        return None
    views = collect_expert_views(layer, num_local)
    ptrs = [v.data_ptr() for v in views]
    return IodExpertSlots(
        views,
        [(ptrs.index(w.data_ptr()), ptrs.index(s.data_ptr()), w, s) for w, s in pairs],
    )
