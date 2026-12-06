# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only decode admission of the standalone indexer's native-layer route."""

import torch

from atom.utils.forward_context import get_forward_context


def step_supported(input_ids: torch.Tensor, inputs_embeds, *, max_rows: int) -> bool:
    """Is this forward a decode step of up to ``max_rows`` rows? Its width,
    not the scheduled request count: a captured graph's width is the one
    its replays run, while the scheduled count differs from replay to replay.
    Under DP attention a rank's indexer is its own (world 1), so its step is
    judged on this rank alone."""
    rows = input_ids.numel()
    if inputs_embeds is not None or not 0 < rows <= max_rows:
        return False
    fwd = get_forward_context()
    if fwd.context is None or fwd.context.is_prefill or fwd.ubatch_slices is not None:
        return False
    md = fwd.attn_metadata
    step = getattr(md, "step", None)
    if step is None or getattr(md, "image_mask", None) is not None:
        return False
    return step.decode and step.running_tokens == rows
