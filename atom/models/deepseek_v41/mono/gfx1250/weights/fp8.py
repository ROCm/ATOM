# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""FP8 projection layout helpers shared by TP1 indexers and whole-step runners.

Importing this module must not load a TP-specific manifest or expert shape.
"""

import torch

from atom.model_ops.linear import weight_is_stored_preshuffled


def unshuffle_weight(w, out=None):
    """The checkpoint row-major ``[N, K]`` FP8 bytes of a weight ``shuffle_weights`` rearranged in place for the
    preshuffled GEMM (aiter ``shuffle_weight``, layout (16, 16), one byte an element: ``[N/16][16][K/32][2][16]`` ->
    ``[N/16][K/32][2][16][16]``), written into ``out`` (uint8 ``[N, K]``) when given."""
    n, k = w.shape
    x = w.view(torch.uint8).reshape(n // 16, k // 32, 2, 16, 16).permute(0, 3, 1, 2, 4)
    if out is None:
        return x.reshape(n, k).contiguous()
    out.view(n // 16, 16, k // 32, 2, 16).copy_(x)
    return out


def stored_preshuffled(linear) -> bool:
    """Whether ``LinearBase.process_weights_after_loading`` shuffled this FP8 linear's weight in place for the
    preshuffled group32 GEMM (decided the way the loader decided it)."""
    rows = getattr(linear, "native_a8_group_rows", None)
    return rows is not None and weight_is_stored_preshuffled(
        linear.quant_type,
        linear.params_dtype,
        needs_preshuffled_weight=getattr(linear, "needs_preshuffled_weight", False),
        native_group_rows=rows,
    )


def checkpoint_bytes(weight, shuffled: bool):
    """A loaded FP8 weight as checkpoint row-major bytes ``[N, K]`` (uint8): the parameter itself, or (``shuffled``) a
    temporary unshuffled copy (``pack_shared``'s input, never bound)."""
    return unshuffle_weight(weight) if shuffled else weight.view(torch.uint8)
