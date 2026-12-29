# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A split TBO decode step's buffers and metadata, as the TBO wrapper receives
them: shared by `test_tbo_decode_ubatch_split` (on the CPU) and
`gpu.test_tbo_decode_ubatch_split` (a recorded step on a GPU)."""

import types

import torch

from atom.utils import CpuGpuBuffer
from atom.utils.tbo.ubatch_splitting import decode_ubatch_token_order


def forward_vars(running_tokens, device):
    return {
        "ubatch_token_order": CpuGpuBuffer(
            running_tokens,
            dtype=torch.int64,
            device=device,
            pin_memory=device != "cpu",
        ),
        "ubatch_scheduled_tokens": CpuGpuBuffer(
            2, dtype=torch.int32, device=device, pin_memory=device != "cpu"
        ),
    }


def split_decode_metadata(var, slices, scheduled_tokens):
    """A split decode's step metadata as the TBO wrapper receives it: the
    token order and each micro-batch's scheduled tokens `prepare_query_metadata`
    staged, handed over on the metadata (`_attach_decode_ubatch_order`)."""
    decode_ubatch_token_order(slices, scheduled_tokens, var["ubatch_token_order"].np)
    var["ubatch_scheduled_tokens"].np[:] = [s.scheduled_tokens for s in slices]
    for name in ("ubatch_token_order", "ubatch_scheduled_tokens"):
        var[name].gpu.copy_(var[name].cpu)
    scheduled = var["ubatch_scheduled_tokens"].gpu
    return types.SimpleNamespace(
        ubatch_token_order=var["ubatch_token_order"].gpu[: slices[-1].token_slice.stop],
        ubatches=[
            types.SimpleNamespace(scheduled_tokens_gpu=scheduled[i : i + 1])
            for i in range(len(slices))
        ],
    )
