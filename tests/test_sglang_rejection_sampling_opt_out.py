# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU coverage of opt-in admission and resolver conflict handling.

The temporary SGLang modules test the integration boundary without importing
SGLang's GPU stack. They do not claim model or sampling-distribution coverage.
"""

import ast
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import ClassVar

import pytest

from atom.plugin.sglang.patches import rejection_sampling_opt_out_patch as opt_out
from atom.plugin.sglang.patches.sglang_version_guard import SUPPORTED_SGLANG_VERSIONS


@pytest.fixture(autouse=True)
def environment_module(monkeypatch):
    # Execute the real central definitions without importing atom.utils' GPU stack.
    path = Path(__file__).parents[1] / "atom/utils/envs.py"
    spec = importlib.util.spec_from_file_location("opt_out_test_envs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    package = ModuleType("atom.utils")
    package.envs = module
    monkeypatch.setitem(sys.modules, "atom.utils", package)
    return module


@pytest.fixture
def upstream(monkeypatch, tmp_path):
    for name in (
        "sglang",
        "sglang.srt",
        "sglang.srt.plugins",
        "sglang.srt.arg_groups",
    ):
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    sys.modules["sglang"].__version__ = SUPPORTED_SGLANG_VERSIONS[0]

    # Written to a file so that the needle check can read the predicate source.
    source = (
        "def _should_auto_enable_hip_rejection_sampling(\n"
        "    *, is_hip, use_rejection_sampling\n"
        "):\n"
        "    return is_hip and not use_rejection_sampling\n\n"
        "def handle_speculative_decoding(server_args):\n"
        "    return server_args\n"
    )
    path = tmp_path / "speculative_hook.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(opt_out._MODULE, path)
    speculative = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(speculative)
    monkeypatch.setitem(sys.modules, opt_out._MODULE, speculative)

    class Registry:
        _hooks: ClassVar[dict] = {}
        _patched: ClassVar[set] = set()

        @classmethod
        def register(cls, target, hook, kind):
            cls._hooks.setdefault(target, []).append((kind, hook))

    registry = ModuleType("sglang.srt.plugins.hook_registry")
    registry.HookRegistry = Registry
    registry.HookType = SimpleNamespace(AROUND="around")
    monkeypatch.setitem(sys.modules, registry.__name__, registry)

    overrides = ModuleType("sglang.srt.arg_groups.overrides")
    overrides.resolving_view = lambda args: getattr(args, "effective", args)
    overrides.resolved_view = lambda args: getattr(args, "effective", args)
    monkeypatch.setitem(sys.modules, overrides.__name__, overrides)
    monkeypatch.setenv(opt_out._ENV, "1")
    return SimpleNamespace(
        registry=Registry, speculative=speculative, overrides=overrides
    )


def _args():
    return SimpleNamespace(
        speculative_use_rejection_sampling=False,
        speculative_use_block_verification=False,
    )


@pytest.mark.parametrize("value", [None, "0", "", "false", "off"])
def test_disabled_does_not_import_sglang(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(opt_out._ENV, raising=False)
    else:
        monkeypatch.setenv(opt_out._ENV, value)

    def unexpected_import(name):
        pytest.fail(f"Disabled opt-out imported {name}")

    monkeypatch.setattr(opt_out.importlib, "import_module", unexpected_import)
    assert opt_out.register_rejection_sampling_opt_out() is False


@pytest.mark.parametrize("value", ["1", "true"])
def test_enabled_values_install_the_hooks(upstream, monkeypatch, value):
    monkeypatch.setenv(opt_out._ENV, value)
    assert opt_out.register_rejection_sampling_opt_out() is True
    assert set(upstream.registry._hooks) == {opt_out._AUTO, opt_out._HANDLE}


def test_registration_is_idempotent_and_preserves_originals(upstream):
    original = upstream.speculative._should_auto_enable_hip_rejection_sampling
    assert opt_out.register_rejection_sampling_opt_out() is True
    assert opt_out.register_rejection_sampling_opt_out() is True
    hooks = upstream.registry._hooks
    assert set(hooks) == {opt_out._AUTO, opt_out._HANDLE}
    assert all(len(entries) == 1 for entries in hooks.values())
    kind, hook = hooks[opt_out._AUTO][0]
    assert kind == "around"
    assert original(is_hip=True, use_rejection_sampling=False) is True
    assert hook(original, is_hip=True, use_rejection_sampling=False) is False
    with pytest.raises(TypeError):
        hook(original, is_hip=True, use_rejection_sampling=False, unexpected=True)
    with pytest.raises(TypeError):
        hook(original)


def test_unsupported_sglang_version_aborts_before_registration(upstream):
    sys.modules["sglang"].__version__ = "0.0.0"
    with pytest.raises(SystemExit, match="does not support this SGLang"):
        opt_out.register_rejection_sampling_opt_out()
    assert upstream.registry._hooks == {}


def test_changed_auto_enable_predicate_aborts_before_registration(
    upstream, monkeypatch
):
    def changed(**kwargs):
        return True

    monkeypatch.setattr(
        upstream.speculative, "_should_auto_enable_hip_rejection_sampling", changed
    )
    with pytest.raises(SystemExit, match="no longer looks like"):
        opt_out.register_rejection_sampling_opt_out()
    assert upstream.registry._hooks == {}


@pytest.mark.parametrize(
    "name",
    ["_should_auto_enable_hip_rejection_sampling", "handle_speculative_decoding"],
)
def test_missing_hook_target_aborts_before_registration(upstream, monkeypatch, name):
    monkeypatch.delattr(upstream.speculative, name)
    with pytest.raises(SystemExit, match="Missing hook target"):
        opt_out.register_rejection_sampling_opt_out()
    assert upstream.registry._hooks == {}


def test_missing_overrides_aborts_before_registration(upstream, monkeypatch):
    monkeypatch.setitem(sys.modules, "sglang.srt.arg_groups.overrides", None)
    with pytest.raises(SystemExit, match="Cannot install requested"):
        opt_out.register_rejection_sampling_opt_out()
    assert upstream.registry._hooks == {}


@pytest.mark.parametrize("name", ["resolved_view", "resolving_view"])
@pytest.mark.parametrize("failure", ["missing", "not_callable", "signature"])
def test_incompatible_override_helper_aborts_before_registration(
    upstream, monkeypatch, name, failure
):
    if failure == "missing":
        monkeypatch.delattr(upstream.overrides, name)
    elif failure == "not_callable":
        monkeypatch.setattr(upstream.overrides, name, None)
    else:
        monkeypatch.setattr(upstream.overrides, name, lambda a, b: a)
    with pytest.raises(SystemExit, match="Cannot install requested"):
        opt_out.register_rejection_sampling_opt_out()
    assert upstream.registry._hooks == {}


@pytest.mark.parametrize("already_patched", [False, True])
def test_existing_hook_or_patched_target_is_rejected(upstream, already_patched):
    if already_patched:
        upstream.registry._patched.add(opt_out._AUTO)
    else:
        upstream.registry._hooks[opt_out._AUTO] = [("before", lambda: None)]
    with pytest.raises(SystemExit, match="Conflicting or partially installed"):
        opt_out.register_rejection_sampling_opt_out()
    assert opt_out._HANDLE not in upstream.registry._hooks


def test_partial_registration_failure_cannot_be_retried(upstream, monkeypatch):
    original = upstream.registry.register

    def fail_second(target, hook, kind):
        if target == opt_out._HANDLE:
            raise RuntimeError("registration failed")
        original(target, hook, kind)

    monkeypatch.setattr(upstream.registry, "register", fail_second)
    with pytest.raises(SystemExit, match="registration failed"):
        opt_out.register_rejection_sampling_opt_out()
    with pytest.raises(SystemExit, match="Conflicting or partially installed"):
        opt_out.register_rejection_sampling_opt_out()


def test_resolver_returns_original_result_and_checks_effective_stash(upstream):
    args = _args()
    result = object()
    calls = []

    def resolve(value):
        calls.append(value)
        value.effective = _args()
        return result

    assert opt_out._resolve_without_rejection(resolve, args) is result
    assert calls == [args]
    assert args.effective.speculative_use_rejection_sampling is False


@pytest.mark.parametrize(
    "field",
    ["speculative_use_rejection_sampling", "speculative_use_block_verification"],
)
@pytest.mark.parametrize("stage", ["raw", "effective_before", "effective_after"])
def test_true_rejection_or_block_setting_is_rejected(upstream, field, stage):
    args = _args()
    calls = []
    if stage == "raw":
        setattr(args, field, True)
    elif stage == "effective_before":
        args.effective = _args()
        setattr(args.effective, field, True)

    def resolve(value):
        calls.append(value)
        value.effective = _args()
        if stage == "effective_after":
            setattr(value.effective, field, True)

    with pytest.raises(ValueError, match=field):
        opt_out._resolve_without_rejection(resolve, args)
    assert len(calls) == (1 if stage == "effective_after" else 0)


def test_plugin_entry_point_registers_rejection_opt_out():
    # CPU CI has no SGLang. Check the real entry point's unconditional wiring
    # without importing its unrelated optional runtime dependencies.
    source = Path(__file__).resolve().parents[1] / "atom/plugin/sglang/register.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    entry = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "register_plugin"
    )
    target = "register_rejection_sampling_opt_out"
    imports = [
        index
        for index, node in enumerate(entry.body)
        if isinstance(node, ast.ImportFrom)
        and node.level == 0
        and node.module == "atom.plugin.sglang.patches.rejection_sampling_opt_out_patch"
        and any(name.name == target and name.asname is None for name in node.names)
    ]
    calls = [
        index
        for index, node in enumerate(entry.body)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == target
        and not node.value.args
        and not node.value.keywords
    ]
    assert len(imports) == len(calls) == 1
    assert imports[0] < calls[0]
