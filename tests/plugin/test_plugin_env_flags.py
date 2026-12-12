import ast
import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Optional

import pytest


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
    path = Path(__file__).resolve().parents[2] / "atom/plugin/vllm/attention/layer.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    factory = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "AttentionForVllm"
    )

    native_module = ModuleType("atom.plugin.vllm.qwen35_attention_patch")
    native_module.Qwen35VllmPagedAttention = lambda *_args, **_kwargs: "native"
    monkeypatch.setitem(
        sys.modules, "atom.plugin.vllm.qwen35_attention_patch", native_module
    )
    atom_config = SimpleNamespace(
        plugin_config=SimpleNamespace(vllm_use_atom_attention=False),
        hf_config=hf_config,
        speculative_config=SimpleNamespace(method="dflash") if dflash else None,
    )

    def minimax_cls(config, _kwargs):
        if getattr(config.hf_config, "model_type", "") == "minimax_m3":
            return lambda *_args, **_kwargs: "minimax"
        return None

    def qwen_fallback(config, use_mla, mla_modules, kwargs):
        return (
            not use_mla
            and mla_modules is None
            and kwargs.get("impl_cls") is None
            and (
                getattr(config.hf_config, "model_type", "").startswith("qwen3_")
                or any(
                    arch.startswith(("Qwen3_5", "Qwen3_8", "Qwen38"))
                    for arch in getattr(config.hf_config, "architectures", [])
                )
            )
        )

    namespace = {
        "Optional": Optional,
        "MLAModules": object,
        "get_current_atom_config": lambda: atom_config,
        "AttentionForVllmMHA": lambda *_args, **_kwargs: "atom",
        "AttentionForVllmMLA": lambda *_args, **_kwargs: "atom-mla",
        "AttentionForVllmSparseMLA": lambda *_args, **_kwargs: "atom-sparse",
        "_minimax_m3_attention_cls_for_vllm": minimax_cls,
        "_qwen_native_attention_fallback_supported": qwen_fallback,
    }
    exec(  # noqa: S102 - execute the checked-in factory in isolation
        compile(
            ast.fix_missing_locations(ast.Module(body=[factory], type_ignores=[])),
            str(path),
            "exec",
        ),
        namespace,
    )
    return namespace["AttentionForVllm"]


@pytest.mark.parametrize(
    ("hf_config", "dflash", "kwargs", "expected"),
    [
        (SimpleNamespace(model_type="qwen3_5"), False, {}, "native"),
        (
            SimpleNamespace(
                model_type="qwen3_5",
                architectures=["Qwen3_5ForConditionalGeneration"],
            ),
            True,
            {},
            "native",
        ),
        (SimpleNamespace(model_type="llama"), False, {}, "atom"),
        (
            SimpleNamespace(model_type="qwen3_5"),
            False,
            {"use_mla": True},
            "atom-mla",
        ),
        (
            SimpleNamespace(model_type="qwen3_5"),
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
