# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SP MegaMoE against AITER's own activation resolver; the CPU checks of its
dispatch, tiling and setup agreement are in tests/model_ops/test_sp_mega_moe.py,
which also holds `_layer`."""

from types import SimpleNamespace

import torch
from model_ops.test_sp_mega_moe import _layer

from atom.model_ops import moe
from atom.model_ops.fused_moe.sp_mega_moe import SPMegaMoE


def test_small_decode_batches_keep_the_native_moe():
    """AITER's own resolver: at SP4, M3's MXFP4 SwiGLU MoE quantizes to FP4,
    so MegaMoE runs, from 256 global tokens, 64 rows a rank."""
    layer = _layer(moe)
    layer.quant_method.is_guinterleave = False
    layer.w13_weight = torch.empty(1, dtype=moe.dtypes.fp4x2)
    runtime = SimpleNamespace(cfg=SimpleNamespace(world_size=4))
    backend = SPMegaMoE(runtime, layer, 1, None)
    assert [backend.runs(r) for r in (1, 63, 64, 8192)] == [False, False, True, True]
