# SPDX-License-Identifier: MIT

import ast
import importlib
import runpy
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("module_path", "aiter_module", "aiter_name", "wrapper_name", "arg_count"),
    [
        (
            "atom/model_ops/dflash2_conv.py",
            "aiter.ops.triton.conv.block_local_dynamic_conv1d",
            "block_local_dynamic_conv1d",
            "dflash2_grouped_conv",
            5,
        ),
    ],
)
def test_atom_adapter_caches_generic_aiter_callable_without_local_registration(
    monkeypatch, module_path, aiter_module, aiter_name, wrapper_name, arg_count
):
    """Each adapter resolves once and keeps imports off its repeated-call path."""
    registrations = []
    custom_register = ModuleType("atom.utils.custom_register")

    def register(**kwargs):
        registrations.append(kwargs)

    custom_register.direct_register_custom_op = register
    monkeypatch.setitem(sys.modules, "atom.utils.custom_register", custom_register)

    calls = []
    sentinel = object()
    generic = ModuleType(aiter_module)
    setattr(
        generic,
        aiter_name,
        lambda *args: calls.append(args) or sentinel,
    )
    monkeypatch.setitem(sys.modules, aiter_module, generic)
    imports = []

    def import_module(name):
        imports.append(name)
        assert name == aiter_module
        return generic

    monkeypatch.setattr(importlib, "import_module", import_module)

    # These shims let the pre-migration implementation load far enough for the
    # assertion to report the ownership violation as a RED test.
    triton = ModuleType("triton")
    triton.jit = lambda function: function
    triton.language = ModuleType("triton.language")
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.language", triton.language)

    namespace = runpy.run_path(str(ROOT / module_path))
    assert imports == [aiter_module]

    arguments = tuple(range(arg_count))
    assert namespace[wrapper_name](*arguments) is sentinel
    assert namespace[wrapper_name](*arguments) is sentinel
    assert calls == [arguments, arguments]
    assert imports == [aiter_module]
    assert registrations == []


@pytest.mark.parametrize(
    "module_path",
    [
        "atom/model_ops/dflash2_conv.py",
        "atom/model_ops/dflash2_attention.py",
    ],
)
def test_atom_adapter_source_contains_no_kernel_or_registration(module_path):
    source = (ROOT / module_path).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported_roots = {
        alias.name.split(".", 1)[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    imported_from_roots = {
        (node.module or "").split(".", 1)[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    }

    assert "triton" not in imported_roots | imported_from_roots
    assert "direct_register_custom_op" not in source
    assert "torch.library" not in source
    assert "torch.ops" not in source
    assert "@triton.jit" not in source


def test_atom_selector_kernel_remains_an_explicitly_owned_runtime_boundary():
    source = (ROOT / "atom/spec_decode/dflash2_selector.py").read_text(encoding="utf-8")

    assert "import triton" in source
    assert "@triton.jit" in source
    assert "_dflash2_philox_select_kernel" in source
    assert "DFLASH2_DRAW_SEED" in source
    assert "self.seeds" in source
    assert "self.positions" in source
    assert "self.q_store" in source
    assert "sample_and_publish" in source
    assert "direct_register_custom_op" not in source


@pytest.mark.parametrize(
    ("module_path", "wrapper_name", "arg_count"),
    [
        ("atom/model_ops/dflash2_conv.py", "dflash2_grouped_conv", 5),
        (
            "atom/model_ops/dflash2_attention.py",
            "dflash2_paged_block_attention",
            12,
        ),
    ],
)
def test_missing_target_aiter_module_has_actionable_error(
    monkeypatch, module_path, wrapper_name, arg_count
):
    target_module = {
        "atom/model_ops/dflash2_conv.py": (
            "aiter.ops.triton.conv.block_local_dynamic_conv1d"
        ),
        "atom/model_ops/dflash2_attention.py": ("aiter.ops.unified_attention"),
    }[module_path]
    imports = []

    def missing_target(name):
        imports.append(name)
        assert name == target_module
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    monkeypatch.setattr(importlib, "import_module", missing_target)
    namespace = runpy.run_path(str(ROOT / module_path))
    assert imports == [target_module]
    assert namespace["_AITER_OP"] is None

    with pytest.raises(
        RuntimeError,
        match=r"AIter main.*3f2a65e98178.*#9110 and #9114",
    ):
        namespace[wrapper_name](*range(arg_count))


@pytest.mark.parametrize(
    ("module_path", "wrapper_name", "arg_count"),
    [
        ("atom/model_ops/dflash2_conv.py", "dflash2_grouped_conv", 5),
        (
            "atom/model_ops/dflash2_attention.py",
            "dflash2_paged_block_attention",
            12,
        ),
    ],
)
@pytest.mark.parametrize(
    "failure",
    [
        ModuleNotFoundError("No module named 'triton'", name="triton"),
        ImportError("broken AIter config import"),
    ],
)
def test_transitive_aiter_import_failure_is_preserved(
    monkeypatch, module_path, wrapper_name, arg_count, failure
):
    def fail_inside_aiter(_name):
        raise failure

    monkeypatch.setattr(importlib, "import_module", fail_inside_aiter)

    with pytest.raises(type(failure)) as caught:
        runpy.run_path(str(ROOT / module_path))
    assert caught.value is failure


@pytest.mark.parametrize(
    ("module_path", "wrapper_name", "arg_count"),
    [
        ("atom/model_ops/dflash2_conv.py", "dflash2_grouped_conv", 5),
        (
            "atom/model_ops/dflash2_attention.py",
            "dflash2_paged_block_attention",
            12,
        ),
    ],
)
def test_missing_exported_aiter_api_has_actionable_error(
    monkeypatch, module_path, wrapper_name, arg_count
):
    module = ModuleType("old_aiter_target_module")
    monkeypatch.setattr(importlib, "import_module", lambda _name: module)
    namespace = runpy.run_path(str(ROOT / module_path))
    assert namespace["_AITER_OP"] is None

    with pytest.raises(
        RuntimeError,
        match=r"AIter main.*3f2a65e98178.*#9110 and #9114",
    ):
        namespace[wrapper_name](*range(arg_count))


def test_conv_and_attention_cache_separate_aiter_adapters(monkeypatch):
    targets = {
        "aiter.ops.triton.conv.block_local_dynamic_conv1d": (
            "block_local_dynamic_conv1d"
        ),
        "aiter.ops.unified_attention": "unified_attention",
    }
    modules = {}
    imports = []
    for module_name, api_name in targets.items():
        module = ModuleType(module_name)
        setattr(module, api_name, lambda *args: args)
        modules[module_name] = module

    def import_module(name):
        imports.append(name)
        return modules[name]

    monkeypatch.setattr(importlib, "import_module", import_module)
    conv = runpy.run_path(str(ROOT / "atom/model_ops/dflash2_conv.py"))
    attention = runpy.run_path(str(ROOT / "atom/model_ops/dflash2_attention.py"))
    assert imports == list(targets)
    assert conv["load_optional_aiter_op"] is attention["load_optional_aiter_op"]

    conv["dflash2_grouped_conv"](*range(5))
    conv["dflash2_grouped_conv"](*range(5))
    assert imports == [conv["_AITER_MODULE"], attention["_AITER_MODULE"]]
