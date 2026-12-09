# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU coverage of opt-in admission and resolver conflict handling.

The temporary SGLang modules test the integration boundary without importing
SGLang's GPU stack. They do not claim model or sampling-distribution coverage.
"""

import hashlib
import importlib.util
import sys
from types import ModuleType, SimpleNamespace
from typing import ClassVar

import pytest

from atom.plugin.sglang.patches import rejection_sampling_opt_out_patch as opt_out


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

    source = (
        "def _should_auto_enable_hip_rejection_sampling(*, is_hip):\n"
        "    return is_hip\n\n"
        "def handle_speculative_decoding(server_args):\n"
        "    return server_args\n"
    )
    path = tmp_path / "speculative_hook.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(opt_out._MODULE, path)
    speculative = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(speculative)
    monkeypatch.setitem(sys.modules, opt_out._MODULE, speculative)
    monkeypatch.setattr(
        opt_out, "_SOURCE_SHA256", hashlib.sha256(path.read_bytes()).hexdigest()
    )

    class Registry:
        _hooks: ClassVar[dict] = {}
        _patched: ClassVar[set] = set()

        @classmethod
        def register(cls, target, hook, kind):
            cls._hooks.setdefault(target, []).append((kind, hook))

    registry_path = tmp_path / "hook_registry.py"
    registry_path.write_text(
        "# Registry fixture, not upstream source.\n", encoding="utf-8"
    )
    registry = ModuleType("sglang.srt.plugins.hook_registry")
    registry.__file__ = str(registry_path)
    registry.HookRegistry = Registry
    registry.HookType = SimpleNamespace(AROUND="around")
    monkeypatch.setitem(sys.modules, registry.__name__, registry)
    monkeypatch.setattr(
        opt_out,
        "_REGISTRY_SHA256",
        hashlib.sha256(registry_path.read_bytes()).hexdigest(),
    )

    overrides = ModuleType("sglang.srt.arg_groups.overrides")
    overrides.resolving_view = lambda args: getattr(args, "effective", args)
    overrides.resolved_view = lambda args: getattr(args, "effective", args)
    monkeypatch.setitem(sys.modules, overrides.__name__, overrides)
    monkeypatch.setenv(opt_out._ENV, "1")
    monkeypatch.setattr(sys, "argv", ["server"])
    return SimpleNamespace(registry=Registry, speculative=speculative)


def _args():
    return SimpleNamespace(
        speculative_use_rejection_sampling=False,
        speculative_use_block_verification=False,
    )


@pytest.mark.parametrize("value", [None, "0"])
def test_disabled_does_not_import_sglang(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(opt_out._ENV, raising=False)
    else:
        monkeypatch.setenv(opt_out._ENV, value)

    def unexpected_import(name):
        pytest.fail(f"Disabled opt-out imported {name}")

    monkeypatch.setattr(opt_out.importlib, "import_module", unexpected_import)
    assert opt_out.register_rejection_sampling_opt_out() is False


@pytest.mark.parametrize("value", ["", "true", "false", "2", " 1 "])
def test_invalid_setting_aborts_startup(monkeypatch, value):
    monkeypatch.setenv(opt_out._ENV, value)
    with pytest.raises(SystemExit, match="must be 0 or 1"):
        opt_out.register_rejection_sampling_opt_out()


def test_registration_is_idempotent_and_preserves_originals(upstream):
    original = upstream.speculative._should_auto_enable_hip_rejection_sampling
    assert opt_out.register_rejection_sampling_opt_out() is True
    assert opt_out.register_rejection_sampling_opt_out() is True
    hooks = upstream.registry._hooks
    assert set(hooks) == {opt_out._AUTO, opt_out._HANDLE}
    assert all(len(entries) == 1 for entries in hooks.values())
    kind, hook = hooks[opt_out._AUTO][0]
    assert kind == "around"
    assert original(is_hip=True) is True
    assert hook(original, is_hip=True) is False
    with pytest.raises(TypeError):
        hook(original, is_hip=True, unexpected=True)
    with pytest.raises(TypeError):
        hook(original)


@pytest.mark.parametrize("guard", ["_SOURCE_SHA256", "_REGISTRY_SHA256"])
def test_source_mismatch_aborts_before_registration(upstream, monkeypatch, guard):
    monkeypatch.setattr(opt_out, guard, "0" * 64)
    with pytest.raises(SystemExit, match="Unsupported frozen source"):
        opt_out.register_rejection_sampling_opt_out()
    assert upstream.registry._hooks == {}


def test_live_function_replacement_is_rejected(upstream, monkeypatch):
    monkeypatch.setattr(
        upstream.speculative,
        "_should_auto_enable_hip_rejection_sampling",
        lambda **kwargs: True,
    )
    with pytest.raises(SystemExit, match="Live function differs"):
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


@pytest.mark.parametrize(
    "flag",
    ["--speculative-use-rejection-sampling", "--speculative-use-block-verification"],
)
@pytest.mark.parametrize("suffix", ["", "=true"])
def test_explicit_cli_conflict_is_rejected(upstream, monkeypatch, flag, suffix):
    monkeypatch.setattr(sys, "argv", ["server", flag + suffix])

    def unexpected_resolve(args):
        pytest.fail("Conflicting CLI reached resolver")

    with pytest.raises(ValueError, match="conflicts with explicit"):
        opt_out._resolve_without_rejection(unexpected_resolve, _args())
