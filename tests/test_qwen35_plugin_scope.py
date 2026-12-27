# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Tests for Qwen3.5 plugin patch scope helpers."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
from aiter_stub import atom_under_stubs

from atom.plugin.vllm import qwen35_plugin_scope


def _atom_config(*, hidden: int, layers: int, experts: int):
    text_config = SimpleNamespace(
        model_type="qwen3_5_moe_text",
        hidden_size=hidden,
        num_hidden_layers=layers,
        num_experts=experts,
    )
    hf_config = SimpleNamespace(
        architectures=["Qwen3_5MoeForConditionalGeneration"],
        model_type="qwen3_5_moe",
        text_config=text_config,
    )
    plugin_config = SimpleNamespace(is_vllm=True)
    return SimpleNamespace(hf_config=hf_config, plugin_config=plugin_config)


@pytest.mark.parametrize(
    "atom_config, expected",
    [
        (_atom_config(hidden=2048, layers=40, experts=256), True),
        (_atom_config(hidden=4096, layers=60, experts=512), False),
        (
            SimpleNamespace(
                hf_config=SimpleNamespace(
                    architectures=["LlamaForCausalLM"], model_type="llama"
                ),
                plugin_config=SimpleNamespace(is_vllm=True),
            ),
            False,
        ),
    ],
    ids=["35b-a3b", "397b", "non-qwen"],
)
def test_scope_matches_only_35b_a3b(monkeypatch, atom_config, expected):
    monkeypatch.setattr(
        qwen35_plugin_scope, "maybe_get_current_atom_config", lambda: atom_config
    )
    assert qwen35_plugin_scope.is_qwen35_35b_a3b_vllm_plugin_model() is expected


def test_scope_is_off_without_a_current_config(monkeypatch):
    # A vLLM-built model without an ATOM config keeps vLLM's attention; the
    # asserting accessor stays as it was.
    import atom.config

    monkeypatch.setattr(atom.config, "_current_atom_config", None)
    monkeypatch.setattr(atom.config, "is_vllm", lambda: False)
    assert atom.config.maybe_get_current_atom_config() is None
    with pytest.raises(AssertionError):
        atom.config.get_current_atom_config()
    assert qwen35_plugin_scope.is_qwen35_35b_a3b_vllm_plugin_model() is False


def test_config_accessors_read_the_vllm_forward_context_first(monkeypatch):
    import atom.config

    forward_config = SimpleNamespace(name="forward")
    global_config = SimpleNamespace(name="global")
    monkeypatch.setattr(atom.config, "_current_atom_config", global_config)
    monkeypatch.setattr(atom.config, "is_vllm", lambda: True)
    monkeypatch.setattr(
        atom.config,
        "_get_current_atom_config_from_vllm_forward_context",
        lambda: forward_config,
    )
    assert atom.config.maybe_get_current_atom_config() is forward_config
    assert atom.config.get_current_atom_config() is forward_config

    # Outside a forward, both fall back to the process-wide config.
    monkeypatch.setattr(
        atom.config, "_get_current_atom_config_from_vllm_forward_context", lambda: None
    )
    assert atom.config.maybe_get_current_atom_config() is global_config
    assert atom.config.get_current_atom_config() is global_config


def test_attention_new_patch_routes_only_supported_qwen35(monkeypatch):
    from atom.plugin import prepare

    with atom_under_stubs() as load:
        patch = load("atom.plugin.vllm.qwen35_attention_patch")

    class Attention:
        def __new__(cls, *args, **kwargs):
            return ("original", args, kwargs)

    base_attention = ModuleType("atom.model_ops.base_attention")
    base_attention.Attention = Attention
    monkeypatch.setitem(sys.modules, base_attention.__name__, base_attention)
    monkeypatch.setattr(prepare, "is_vllm", lambda: True)
    monkeypatch.setattr(patch, "_QWEN35_ATTENTION_PATCH_APPLIED", False)
    monkeypatch.setattr(
        patch,
        "Qwen35VllmPagedAttention",
        lambda *args, **kwargs: ("qwen35", args, kwargs),
    )

    enabled = True
    monkeypatch.setattr(
        patch,
        "is_qwen35_35b_a3b_vllm_plugin_model",
        lambda: enabled,
    )
    patch.apply_qwen35_vllm_attention_patch()

    assert Attention(1, prefix="layer.0") == (
        "qwen35",
        (1,),
        {"prefix": "layer.0"},
    )
    enabled = False
    assert Attention(2, prefix="layer.1") == (
        "original",
        (2,),
        {"prefix": "layer.1"},
    )
