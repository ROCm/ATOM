"""Tests for Qwen3.5 plugin patch scope helpers."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

from aiter_stub import atom_under_stubs

from atom.plugin.vllm.qwen35_plugin_scope import use_qwen35_vllm_attention_patch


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


def test_scope_matches_35b_a3b():
    cfg = _atom_config(hidden=2048, layers=40, experts=256)
    assert use_qwen35_vllm_attention_patch(cfg)


def test_scope_excludes_397b():
    cfg = _atom_config(hidden=4096, layers=60, experts=512)
    assert not use_qwen35_vllm_attention_patch(cfg)


def test_scope_excludes_non_qwen():
    llama = SimpleNamespace(
        hf_config=SimpleNamespace(
            architectures=["LlamaForCausalLM"],
            model_type="llama",
        ),
        plugin_config=SimpleNamespace(is_vllm=True),
    )

    assert not use_qwen35_vllm_attention_patch(llama)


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
        "use_qwen35_vllm_attention_patch",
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
