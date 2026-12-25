# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Kimi-K2.5's vLLM language model selects its speculative target taps through
DeepseekV2Model's validating setter, as the native DeepSeek path does."""

import sys
import types

import pytest
from aiter_stub import atom_under_stubs
from torch import nn

_VLLM_MODULES = (
    "vllm.config",
    "vllm.distributed",
    "vllm.forward_context",
    "vllm.model_executor",
    "vllm.model_executor.layers",
    "vllm.model_executor.layers.logits_processor",
    "vllm.model_executor.models",
    "vllm.model_executor.models.interfaces",
    "vllm.model_executor.models.interfaces_base",
    "vllm.model_executor.models.kimi_k25",
    "vllm.model_executor.models.kimi_k25_vit",
    "vllm.model_executor.models.utils",
    "vllm.model_executor.models.vision",
    "vllm.multimodal",
    "vllm.multimodal.inputs",
    "vllm.sequence",
)


class _MultimodalRegistry:
    def register_processor(self, *args, **kwargs):
        return lambda cls: cls


def _stub_getattr(attr):
    if attr.startswith("__") and attr.endswith("__"):
        raise AttributeError(attr)
    return type(attr, (), {})


@pytest.fixture
def kimi_k25(monkeypatch):
    """`atom.plugin.vllm.models.kimi_k25` against stand-in vLLM modules."""
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.__path__ = []
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    for name in _VLLM_MODULES:
        module = types.ModuleType(name)
        module.__path__ = []
        module.__getattr__ = _stub_getattr
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["vllm.multimodal"].MULTIMODAL_REGISTRY = _MultimodalRegistry()
    with atom_under_stubs() as load:
        return load("atom.plugin.vllm.models.kimi_k25")


def _language_model(kimi_k25, num_layers):
    # The setter reads only the decoder stack: skip the full construction.
    model = kimi_k25.KimiK25Model.__new__(kimi_k25.KimiK25Model)
    nn.Module.__init__(model)
    model.layers = nn.ModuleList(nn.Identity() for _ in range(num_layers))
    model.aux_hidden_state_layers = ()
    language_model = kimi_k25.KimiK25ForCausalLM.__new__(kimi_k25.KimiK25ForCausalLM)
    nn.Module.__init__(language_model)
    language_model.model = model
    return language_model


def test_kimi_k25_aux_layers_take_one_based_output_boundaries(kimi_k25):
    language_model = _language_model(kimi_k25, num_layers=8)

    language_model.set_aux_hidden_state_layers((2, 4, 8))

    assert language_model.model.aux_hidden_state_layers == (2, 4, 8)


@pytest.mark.parametrize(
    "layers, message",
    [
        # Boundary 0 is the embedding, which no decoder layer's output taps.
        ((0, 4), r"\[1, 8\]"),
        ((2, 9), r"\[1, 8\]"),
        ((4, 2), "strictly increasing"),
    ],
    ids=["boundary-0", "past-last-layer", "unsorted"],
)
def test_kimi_k25_aux_layers_refuse_what_the_native_path_refuses(
    kimi_k25, layers, message
):
    language_model = _language_model(kimi_k25, num_layers=8)

    with pytest.raises(ValueError, match=message):
        language_model.set_aux_hidden_state_layers(layers)
    assert language_model.model.aux_hidden_state_layers == ()
