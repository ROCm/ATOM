# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Copy identical FP8 rows into one pinned buffer per field, then dequantize on device."""

import torch


def gather(table, scale, indices):
    shape = indices.shape
    flat = indices.detach().reshape(-1).cpu().long()

    def part(src):
        assert src.device.type == "cpu" and src.ndim == 2 and src.element_size() == 1
        stride = src.shape[1]
        b = torch.empty(
            (flat.numel(), stride), device="cpu", dtype=torch.uint8, pin_memory=True
        )
        torch.index_select(src.view(torch.uint8), 0, flat, out=b)
        return (
            b.to(indices.device, non_blocking=True).view(src.dtype).view(*shape, stride)
        )

    return part(table), part(scale)
