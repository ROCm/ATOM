# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
from aiter_stub import atom_under_stubs


def test_disable_vllm_plugin_flag_disables_platform(monkeypatch):
    # ATOM_DISABLE_VLLM_PLUGIN disables the whole vLLM plugin.
    monkeypatch.setenv("ATOM_DISABLE_VLLM_PLUGIN", "1")

    import atom.plugin.vllm.platform as platform_module
    import atom.plugin.vllm.register as register_module

    importlib.reload(platform_module)
    importlib.reload(register_module)

    assert platform_module.ATOMPlatform is None
    assert register_module.register_platform() is None


def _attention_factory(monkeypatch, hf_config, *, dflash=False):
    ops = ModuleType("atom.plugin.vllm.attention.ops")
    monkeypatch.setitem(sys.modules, ops.__name__, ops)
    mha = ModuleType("atom.plugin.vllm.attention.layer_mha")
    mha.AttentionForVllmMHA = lambda *_args, **_kwargs: "atom"
    monkeypatch.setitem(sys.modules, mha.__name__, mha)
    mla = ModuleType("atom.plugin.vllm.attention.layer_mla")
    mla.AttentionForVllmMLA = lambda *_args, **_kwargs: "atom-mla"
    mla.AttentionForVllmSparseMLA = lambda *_args, **_kwargs: "atom-sparse"
    monkeypatch.setitem(sys.modules, mla.__name__, mla)
    with atom_under_stubs() as load:
        layer = load("atom.plugin.vllm.attention.layer")
    atom_config = SimpleNamespace(
        plugin_config=SimpleNamespace(
            is_vllm=True,
            vllm_use_atom_attention=False,
        ),
        hf_config=hf_config,
        speculative_config=SimpleNamespace(method="dflash") if dflash else None,
    )
    monkeypatch.setattr(layer, "get_current_atom_config", lambda: atom_config)
    monkeypatch.setattr(layer, "AttentionForVllmMHA", lambda *_args, **_kwargs: "atom")
    monkeypatch.setattr(
        layer, "AttentionForVllmMLA", lambda *_args, **_kwargs: "atom-mla"
    )
    monkeypatch.setattr(
        layer,
        "AttentionForVllmSparseMLA",
        lambda *_args, **_kwargs: "atom-sparse",
    )
    monkeypatch.setattr(
        layer,
        "_minimax_m3_attention_cls_for_vllm",
        lambda config, _kwargs: (
            (lambda *_args, **_kwargs: "minimax")
            if getattr(config.hf_config, "model_type", "") == "minimax_m3"
            else None
        ),
    )
    return layer.AttentionForVllm


def _qwen35_hf(*, hidden, layers, experts):
    return SimpleNamespace(
        model_type="qwen3_5_moe",
        architectures=["Qwen3_5MoeForConditionalGeneration"],
        text_config=SimpleNamespace(
            model_type="qwen3_5_moe_text",
            hidden_size=hidden,
            num_hidden_layers=layers,
            num_experts=experts,
        ),
    )


@pytest.mark.parametrize(
    ("hf_config", "dflash", "kwargs", "expected"),
    [
        (_qwen35_hf(hidden=2048, layers=40, experts=256), False, {}, "atom"),
        (_qwen35_hf(hidden=4096, layers=60, experts=512), False, {}, "atom"),
        (SimpleNamespace(model_type="llama"), False, {}, "atom"),
        (
            _qwen35_hf(hidden=2048, layers=40, experts=256),
            False,
            {"use_mla": True},
            "atom-mla",
        ),
        (
            _qwen35_hf(hidden=2048, layers=40, experts=256),
            False,
            {
                "use_mla": True,
                "mla_modules": SimpleNamespace(is_sparse=True, indexer=None),
            },
            "atom-sparse",
        ),
        (
            _qwen35_hf(hidden=2048, layers=40, experts=256),
            False,
            {"impl_cls": object()},
            "atom",
        ),
        (
            SimpleNamespace(model_type="deepseek_v3"),
            False,
            {"use_mla": True},
            "atom-mla",
        ),
        (
            SimpleNamespace(model_type="deepseek_v3"),
            False,
            {
                "use_mla": True,
                "mla_modules": SimpleNamespace(is_sparse=True, indexer=None),
            },
            "atom-sparse",
        ),
        (
            SimpleNamespace(model_type="minimax_m3"),
            False,
            {"rotary_emb": object(), "q_norm": object(), "k_norm": object()},
            "minimax",
        ),
    ],
)
def test_disable_only_atom_attention_preserves_model_specific_routing(
    monkeypatch, hf_config, dflash, kwargs, expected
):
    assert (
        _attention_factory(monkeypatch, hf_config, dflash=dflash)(**kwargs) == expected
    )
