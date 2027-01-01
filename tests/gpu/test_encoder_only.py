# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The encoder-only server's module names, read off the models that import
aiter at load (MiniMax-M3 VL, Kimi-K3). The server itself is
tests/test_encoder_only.py.

The models are imported inside the tests: aiter probes the GPU arch at import,
so a module-level import would fail collection on a host without a visible
GPU."""

from types import SimpleNamespace

import pytest
from torch import nn


def test_minimax_m3_names_its_vision_modules_as_the_model_does(monkeypatch):
    from atom.models.minimax_m3 import vl

    built = (nn.Linear(1, 1), nn.Linear(1, 1), nn.Linear(1, 1))
    monkeypatch.setattr(vl, "build_vision_modules", lambda hf_config: built)
    modules = vl.MiniMaxM3SparseForConditionalGenerationVL.encoder_only_modules(
        SimpleNamespace(hf_config=None)
    )
    assert list(modules) == ["vision_tower", "multi_modal_projector", "patch_merge_mlp"]
    assert tuple(modules.values()) == built


def test_kimi_k3_names_its_vision_modules_as_the_model_does(monkeypatch):
    import atom.models.kimi_k3_vl as kimi_vl
    from atom.models.kimi_k3 import model

    built = (nn.Linear(1, 1), nn.Linear(1, 1))
    vision_config = object()
    monkeypatch.setattr(
        kimi_vl,
        "build_vision_modules",
        lambda config: built if config is vision_config else None,
    )
    config = SimpleNamespace(
        multimodal_config=SimpleNamespace(vision_config=vision_config)
    )
    modules = model.KimiK3ForConditionalGeneration.encoder_only_modules(config)
    assert list(modules) == ["vision_tower", "mm_projector"]
    assert tuple(modules.values()) == built


def test_kimi_k3_without_a_vision_config_is_refused():
    from atom.models.kimi_k3 import model

    with pytest.raises(ValueError, match="vision_config"):
        model.KimiK3ForConditionalGeneration.encoder_only_modules(
            SimpleNamespace(multimodal_config=None)
        )
