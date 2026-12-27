# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A DSA target's indexer caches reach vLLM's KV-cache allocation."""

from __future__ import annotations

import abc
import sys
import types
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs
from torch import nn

_VLLM_MODULES = (
    "vllm.compilation",
    "vllm.config",
    "vllm.distributed",
    "vllm.forward_context",
    "vllm.model_executor",
    "vllm.model_executor.layers",
    "vllm.model_executor.layers.logits_processor",
    "vllm.model_executor.models",
    "vllm.model_executor.models.interfaces",
    "vllm.model_executor.models.interfaces_base",
    "vllm.model_executor.models.utils",
    "vllm.multimodal",
    "vllm.multimodal.inputs",
    "vllm.sequence",
)


class _AttentionLayerBase(abc.ABC):
    pass


@pytest.fixture
def stub_vllm(monkeypatch):
    """Just enough of vLLM for `atom.plugin.vllm.model_wrapper` to import."""

    def stub_getattr(attr):
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(attr)
        return type(attr, (), {})

    vllm = types.ModuleType("vllm")
    vllm.__path__ = []
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    for name in _VLLM_MODULES:
        module = types.ModuleType(name)
        module.__path__ = []
        module.__getattr__ = stub_getattr
        monkeypatch.setitem(sys.modules, name, module)
    attention_layer_base = types.ModuleType(
        "vllm.model_executor.layers.attention_layer_base"
    )
    attention_layer_base.AttentionLayerBase = _AttentionLayerBase
    monkeypatch.setitem(
        sys.modules, attention_layer_base.__name__, attention_layer_base
    )


def _wrapper(model_wrapper, modules, static_forward_context):
    wrapper = model_wrapper.ATOMForCausalLM.__new__(model_wrapper.ATOMForCausalLM)
    nn.Module.__init__(wrapper)
    wrapper.model = SimpleNamespace(named_modules=lambda: iter(modules))
    wrapper.atom_config = object()
    wrapper.vllm_compilation_config = SimpleNamespace(
        static_forward_context=static_forward_context
    )
    return wrapper


def test_dsa_target_registers_its_indexer_caches(stub_vllm):
    with atom_under_stubs() as load:
        model_wrapper = load("atom.plugin.vllm.model_wrapper")
        deepseek_v2 = load("atom.models.deepseek_v2")
        cache = deepseek_v2.DeepseekV32IndexerCache(
            head_dim=128,
            dtype=torch.bfloat16,
            prefix="model.layers.0.self_attn.indexer.k_cache",
            cache_config="auto",
        )
        static_forward_context = {}
        wrapper = _wrapper(model_wrapper, [("cache", cache)], static_forward_context)

        wrapper._register_indexer_caches_with_vllm()

    assert static_forward_context == {cache.prefix: cache}
    assert cache.atom_config is wrapper.atom_config
    assert isinstance(cache, _AttentionLayerBase)


def test_target_without_indexer_caches_does_not_import_deepseek(stub_vllm):
    with atom_under_stubs() as load:
        model_wrapper = load("atom.plugin.vllm.model_wrapper")
        sys.modules.pop("atom.models.deepseek_v2", None)
        static_forward_context = {}
        wrapper = _wrapper(
            model_wrapper, [("", nn.Linear(1, 1))], static_forward_context
        )

        wrapper._register_indexer_caches_with_vllm()

        assert "atom.models.deepseek_v2" not in sys.modules
    assert static_forward_context == {}
