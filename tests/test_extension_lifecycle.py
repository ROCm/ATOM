# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The model runner's lifecycle events and the model-install step a plugin wraps."""

import ast
import pathlib
from types import SimpleNamespace

import pytest

from atom import extensions
from atom.extensions import hooks, lifecycle, loader

ROOT = pathlib.Path(extensions.__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("ATOM_PLUGINS", raising=False)
    for module in (hooks, loader, lifecycle):
        module._reset_for_testing()
    yield
    for module in (hooks, loader, lifecycle):
        module._reset_for_testing()


# -- the model-install step ----------------------------------------------------


def _native(log):
    def native(model, config, drafter, **kwargs):
        log.append(("native", model, config, drafter, kwargs))
        return f"{model}+native"

    return native


def test_without_a_wrapper_the_native_install_is_called_as_it_was():
    log = []
    got = lifecycle.model_install(_native(log), "m", "cfg", "d", metadata_builder="b")
    assert got == "m+native"
    assert log == [("native", "m", "cfg", "d", {"metadata_builder": "b"})]


def test_wrappers_nest_in_registration_order_and_may_skip_the_native_install():
    log = []

    def a(native, model, config, drafter, **kwargs):
        log.append("a")
        return native(model + "+a", config, drafter, **kwargs)

    def b(native, model, config, drafter, **kwargs):
        log.append("b")
        return native(model, config, drafter, **kwargs) + "+b"

    lifecycle.add_model_install_wrapper(a, owner="a")
    lifecycle.add_model_install_wrapper(b, owner="b")
    # b is outside a: b runs first, calls a, which calls the native install.
    assert lifecycle.model_install(_native([]), "m", None, None) == "m+a+native+b"
    assert log == ["b", "a"]

    lifecycle._reset_for_testing()

    def replace(native, model, config, drafter, **kwargs):
        return "replaced"

    native_log = []
    lifecycle.add_model_install_wrapper(replace, owner="r")
    assert lifecycle.model_install(_native(native_log), "m", None, None) == "replaced"
    assert native_log == []


def test_a_wrapper_that_raises_is_reported_with_its_plugin():
    def broken(native, model, config, drafter, **kwargs):
        raise RuntimeError("no kernel")

    lifecycle.add_model_install_wrapper(broken, owner="myplugin")
    with pytest.raises(extensions.HookError, match="myplugin.*no kernel"):
        lifecycle.model_install(_native([]), "m", None, None)
    with pytest.raises(TypeError):
        lifecycle.add_model_install_wrapper("not callable")


def test_a_plugin_wraps_through_its_api_and_a_failed_load_leaves_nothing(monkeypatch):
    def good(api):
        api.wrap_model_install(lambda native, m, c, d, **k: "good")
        api.on("pre_warmup", lambda runner: None)

    def bad(api):
        api.wrap_model_install(lambda native, m, c, d, **k: "bad")
        raise RuntimeError("boom")

    points = [
        SimpleNamespace(name=n, value=f"x:{n}", load=lambda f=f: f, dist=None)
        for n, f in (("good", good), ("bad", bad))
    ]
    monkeypatch.setattr(loader, "_entry_points", lambda: points)
    monkeypatch.setenv("ATOM_PLUGINS", "good")
    extensions.load_plugins("worker")
    assert lifecycle.model_install(_native([]), "m", None, None) == "good"
    monkeypatch.setenv("ATOM_PLUGINS", "good,bad")
    with pytest.raises(extensions.PluginLoadError):
        extensions.load_plugins("worker")
    assert lifecycle.model_install(_native([]), "m", None, None) == "good"


# -- where the runner reaches them ---------------------------------------------


def _function(path, qualname):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    cls, _, name = qualname.rpartition(".")
    scope = next(n for n in ast.walk(tree) if getattr(n, "name", None) == cls)
    return next(
        n for n in ast.walk(scope) if isinstance(n, ast.FunctionDef) and n.name == name
    )


def _line_of(func, callee, first_arg=None):
    """The first line of ``func`` (outside nested functions) that calls
    ``callee`` (with a string literal first argument, if given)."""
    lines = []
    for node in ast.walk(func):
        if not isinstance(node, ast.Call) or ast.unparse(node.func) != callee:
            continue
        if first_arg is not None and not (
            node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == first_arg
        ):
            continue
        lines.append(node.lineno)
    assert lines, (callee, first_arg)
    return min(lines)


def test_the_runner_reaches_its_events_in_the_order_the_plugin_host_needs():
    init = _function("model_engine/model_runner.py", "ModelRunner.__init__")
    order = [
        _line_of(init, "extensions.load_plugins", "worker"),
        _line_of(init, "get_model"),
        _line_of(init, "self._build_and_load_drafter"),
        _line_of(init, "extensions.emit", "post_model_build"),
        _line_of(init, "self.allocate_forward_vars"),
        _line_of(init, "PPAuxRelay.build"),
        _line_of(init, "lifecycle.model_install"),
        _line_of(init, "self._bind_verify_head"),
        _line_of(init, "initialize_eplb_runtime"),
        _line_of(init, "extensions.emit", "pre_warmup"),
        _line_of(init, "self._maybe_warmup"),
    ]
    assert order == sorted(order) and len(set(order)) == len(order), order


def test_capture_cudagraph_is_bracketed_by_its_events():
    func = _function("model_engine/model_runner.py", "ModelRunner.capture_cudagraph")
    body = [
        s
        for s in func.body
        if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
    ]
    assert ast.unparse(body[0]) == "extensions.emit('pre_capture', self)"
    assert ast.unparse(body[-2]) == "extensions.emit('post_capture', self)"
    assert isinstance(body[-1], ast.Return)


def test_every_event_the_runner_emits_is_registered():
    for event in ("post_model_build", "pre_warmup", "pre_capture", "post_capture"):
        assert hooks.EVENTS[event][0] == "notify"
        hooks.on(event, lambda runner: None, owner="p")
