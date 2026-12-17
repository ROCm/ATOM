# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors


def test_rollout_recognizes_layers_built_by_fused_moe(monkeypatch, aiter_quant_arch):
    from torch import nn

    from atom.model_ops.moe import FusedMoE

    # Keep the real lazy constructor, without allocating experts or setting up TP.
    monkeypatch.setattr(FusedMoE.__base__, "__init__", nn.Module.__init__)
    layer = FusedMoE()
    assert isinstance(layer, FusedMoE)
    assert issubclass(type(layer), FusedMoE)
