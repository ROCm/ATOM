# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Plugin loading, events and the plugin config (``atom/extensions``)."""

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from atom import extensions
from atom.extensions import hooks, loader


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("ATOM_PLUGINS", raising=False)
    loader._reset_for_testing()
    hooks._reset_for_testing()
    yield
    loader._reset_for_testing()
    hooks._reset_for_testing()


def _point(name, load, value=None, version="1.0"):
    return SimpleNamespace(
        name=name,
        value=value or f"pkg_{name}:load",
        load=lambda: load,
        dist=SimpleNamespace(version=version),
    )


def _installed(monkeypatch, *points):
    monkeypatch.setattr(loader, "_entry_points", lambda: list(points))


# -- loading -------------------------------------------------------------------


def test_nothing_is_loaded_and_nothing_scanned_without_the_allow_list(monkeypatch):
    def scanned():
        raise AssertionError("the installed packages were scanned")

    monkeypatch.setattr(loader, "_entry_points", scanned)
    assert extensions.load_plugins("worker") == ()
    monkeypatch.setenv("ATOM_PLUGINS", "")
    assert extensions.load_plugins("worker") == ()
    assert extensions.loaded_plugins() == {} and extensions.role() is None


def test_the_allow_list_loads_those_plugins_in_its_order(monkeypatch):
    seen = []
    _installed(
        monkeypatch,
        _point("a", lambda api: seen.append(("a", api.name, api.role))),
        _point("b", lambda api: seen.append(("b", api.name, api.role)), version="2"),
        _point("c", lambda api: seen.append(("c", api.name, api.role))),
    )
    monkeypatch.setenv("ATOM_PLUGINS", "b, a")
    assert extensions.load_plugins("worker") == ("b", "a")
    assert seen == [("b", "b", "worker"), ("a", "a", "worker")]
    assert extensions.loaded_plugins() == {"b": "2", "a": "1.0"}
    assert extensions.role() == "worker"


@pytest.mark.parametrize("star", ["*", "all", "a,all"])
def test_star_loads_every_installed_plugin_sorted(monkeypatch, star):
    seen = []
    _installed(
        monkeypatch,
        _point("b", lambda api: seen.append("b")),
        _point("a", lambda api: seen.append("a")),
    )
    monkeypatch.setenv("ATOM_PLUGINS", star)
    assert extensions.load_plugins() == ("a", "b") and seen == ["a", "b"]


def test_loading_is_idempotent_and_picks_up_a_later_name(monkeypatch):
    seen = []
    _installed(
        monkeypatch,
        _point("a", lambda api: seen.append("a")),
        _point("b", lambda api: seen.append("b")),
    )
    monkeypatch.setenv("ATOM_PLUGINS", "a")
    extensions.load_plugins("engine")
    extensions.load_plugins("worker")
    assert seen == ["a"] and extensions.role() == "engine"
    monkeypatch.setenv("ATOM_PLUGINS", "a,b")
    assert extensions.load_plugins("worker") == ("a", "b") and seen == ["a", "b"]


def test_a_named_plugin_that_is_not_installed_refuses_the_start(monkeypatch):
    _installed(monkeypatch, _point("a", lambda api: None))
    monkeypatch.setenv("ATOM_PLUGINS", "a,zzz")
    with pytest.raises(extensions.PluginLoadError, match=r"\['zzz'\].*installed"):
        extensions.load_plugins()
    assert extensions.loaded_plugins() == {}


def test_a_plugin_provided_by_two_packages_refuses_the_start(monkeypatch):
    _installed(
        monkeypatch,
        _point("a", lambda api: None, value="one:load"),
        _point("a", lambda api: None, value="two:load"),
    )
    monkeypatch.setenv("ATOM_PLUGINS", "a")
    with pytest.raises(extensions.PluginLoadError, match="several packages"):
        extensions.load_plugins()


def test_a_failing_load_refuses_the_start_and_leaves_no_handler(monkeypatch):
    def load(api):
        api.on("plugin_config_parsed", lambda cfg, kwargs: cfg)
        raise RuntimeError("boom")

    _installed(monkeypatch, _point("bad", load))
    monkeypatch.setenv("ATOM_PLUGINS", "bad")
    with pytest.raises(extensions.PluginLoadError, match="'bad'.*boom"):
        extensions.load_plugins()
    assert extensions.loaded_plugins() == {}
    assert hooks.handlers("plugin_config_parsed") == ()


def test_a_load_function_that_is_not_callable_refuses_the_start(monkeypatch):
    _installed(monkeypatch, _point("bad", "not callable"))
    monkeypatch.setenv("ATOM_PLUGINS", "bad")
    with pytest.raises(extensions.PluginLoadError, match="not callable"):
        extensions.load_plugins()


def test_an_unknown_role_is_refused(monkeypatch):
    monkeypatch.setenv("ATOM_PLUGINS", "a")
    with pytest.raises(ValueError, match="role"):
        extensions.load_plugins("trainer")


# -- events --------------------------------------------------------------------


def test_an_unknown_event_or_handler_is_refused():
    with pytest.raises(ValueError, match="unknown extension event"):
        hooks.on("no_such_event", lambda: None)
    with pytest.raises(TypeError):
        hooks.on("plugin_config_parsed", "not callable")


def test_a_filter_chains_in_registration_order_and_none_clears():
    hooks.on("plugin_config_parsed", lambda cfg, kw: {**(cfg or {}), "a": 1}, owner="a")
    hooks.on("plugin_config_parsed", lambda cfg, kw: {**cfg, "b": kw["x"]}, owner="b")
    assert extensions.emit_filter("plugin_config_parsed", None, {"x": 2}) == {
        "a": 1,
        "b": 2,
    }
    hooks.on("plugin_config_parsed", lambda cfg, kw: None, owner="c")
    assert extensions.emit_filter("plugin_config_parsed", {"k": 1}, {"x": 2}) is None


def test_an_event_without_handlers_returns_its_input():
    value = {"k": 1}
    assert extensions.emit_filter("plugin_config_parsed", value, {}) is value
    assert extensions.emit("plugin_config_parsed", value, {}) is None


def test_a_handler_that_raises_is_reported_with_its_plugin():
    def refuse(cfg, kwargs):
        raise ValueError("bad recipe")

    hooks.on("plugin_config_parsed", refuse, owner="myplugin")
    with pytest.raises(extensions.HookError, match="myplugin.*plugin_config_parsed"):
        extensions.emit_filter("plugin_config_parsed", None, {})


# -- --plugin-config -------------------------------------------------------------


def test_parse_config_takes_inline_json_a_file_a_mapping_or_nothing(tmp_path):
    path = tmp_path / "c.json"
    path.write_text('{"recipe": "r", "arm": "plugin"}')
    want = {"recipe": "r", "arm": "plugin"}
    assert extensions.parse_config(' {"recipe": "r", "arm": "plugin"} ') == want
    assert extensions.parse_config(str(path)) == want
    assert extensions.parse_config(want) == want
    assert extensions.parse_config(want) is not want
    assert extensions.parse_config(None) is None
    assert extensions.parse_config("  ") is None


@pytest.mark.parametrize(
    "value,message",
    [
        ("[1, 2]", "JSON object"),
        ('{"a": ', "not valid JSON"),
        ("/no/such/file.json", "no/such"),
        ({"a": object()}, "plain JSON"),
    ],
)
def test_parse_config_refuses_what_is_not_a_json_object(value, message):
    with pytest.raises(ValueError, match=message):
        extensions.parse_config(value)


def test_the_cache_key_is_absent_without_plugins_and_config(monkeypatch):
    assert extensions.cache_key(SimpleNamespace()) is None
    assert extensions.cache_key(SimpleNamespace(extension_config=None)) is None
    assert extensions.cache_key(SimpleNamespace(extension_config={})) is None


def test_the_cache_key_follows_the_config_and_the_loaded_plugins(monkeypatch):
    def key(**cfg):
        return extensions.cache_key(SimpleNamespace(extension_config=cfg))

    a = key(recipe="x", arm="plugin")
    assert a == key(arm="plugin", recipe="x")  # key order does not matter
    assert a != key(recipe="x", arm="native") and a is not None
    _installed(monkeypatch, _point("p", lambda api: None, version="1"))
    monkeypatch.setenv("ATOM_PLUGINS", "p")
    extensions.load_plugins()
    with_plugin = key(recipe="x", arm="plugin")
    assert with_plugin != a
    assert extensions.cache_key(SimpleNamespace()) is not None  # a plugin alone keys
    loader._loaded["p"] = "2"  # another version of the plugin
    assert key(recipe="x", arm="plugin") != with_plugin


# -- no cost without plugins ---------------------------------------------------


def test_importing_extensions_imports_neither_torch_nor_aiter():
    code = (
        "import sys, atom.extensions;"
        "bad = [m for m in ('torch', 'aiter') if m in sys.modules];"
        "print(','.join(bad))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == ""


def test_no_event_name_is_registered_that_atom_never_reaches():
    # An event is added by the change that reaches it: each name here has an
    # emit in the engine (grep the sources, not a list kept in the test).
    import pathlib

    root = pathlib.Path(extensions.__file__).resolve().parents[1]
    text = "\n".join(
        p.read_text(encoding="utf-8")
        for p in root.rglob("*.py")
        if "extensions" not in p.parts
    )
    for event in hooks.EVENTS:
        assert f'"{event}"' in text, event
    assert json.dumps(sorted(hooks.EVENTS))


def _first_statement_loads(path, qualname, role):
    import ast
    import pathlib

    root = pathlib.Path(extensions.__file__).resolve().parents[1]
    tree = ast.parse((root / path).read_text(encoding="utf-8"))
    cls, _, name = qualname.rpartition(".")
    scope = tree
    if cls:
        scope = next(n for n in ast.walk(tree) if getattr(n, "name", "") == cls)
    func = next(
        n for n in ast.walk(scope) if isinstance(n, ast.FunctionDef) and n.name == name
    )
    body = [
        s
        for s in func.body
        if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
    ]
    call = ast.unparse(body[0])
    return call == f"extensions.load_plugins('{role}')", call


@pytest.mark.parametrize(
    "path,qualname,role",
    [
        ("model_engine/model_runner.py", "ModelRunner.__init__", "worker"),
    ],
)
def test_a_spawned_process_loads_the_plugins_before_anything_else(path, qualname, role):
    ok, call = _first_statement_loads(path, qualname, role)
    assert ok, call


# -- how an extension point plugs in ----------------------------------------------


def test_an_event_is_declared_once_per_kind():
    extensions.declare_event("test_event", "notify", "a test")
    extensions.declare_event("test_event", "notify", "a test")
    assert extensions.EVENTS["test_event"][0] == "notify"
    with pytest.raises(ValueError, match="declared as 'notify'"):
        extensions.declare_event("test_event", "filter", "x")
    with pytest.raises(ValueError, match="kind"):
        extensions.declare_event("other_event", "sometimes", "x")
    hooks.on("test_event", lambda: None)  # a declared event takes handlers
    del extensions.EVENTS["test_event"]


def test_an_extension_point_adds_its_method_to_the_plugin_api():
    from atom.extensions import api as api_module

    def probe_method(api, value):
        return (api.name, value)

    try:
        extensions.api_method(probe_method)
        extensions.api_method(probe_method)  # the same function: idempotent
        api = extensions.ExtensionAPI("p", "worker")
        assert api.probe_method(3) == ("p", 3)
        assert "probe_method" in dir(api)

        def other(api):
            pass

        other.__name__ = "probe_method"
        other.__module__ = "another.module"
        with pytest.raises(ValueError, match="already defined"):
            extensions.api_method(other)
        with pytest.raises(AttributeError, match="not part of this ATOM"):
            api.__getattr__("not_a_method")
    finally:
        api_module._methods.pop("probe_method", None)


def test_a_failed_load_runs_every_registered_dropper(monkeypatch):
    from atom.extensions import api as api_module

    dropped = []
    dropper = dropped.append
    extensions.register_owner_dropper(dropper)
    extensions.register_owner_dropper(dropper)  # once
    try:

        def bad(api):
            raise RuntimeError("boom")

        _installed(monkeypatch, _point("bad", bad))
        monkeypatch.setenv("ATOM_PLUGINS", "bad")
        with pytest.raises(extensions.PluginLoadError):
            extensions.load_plugins()
        assert dropped == ["bad"]
    finally:
        api_module._droppers.remove(dropper)


def test_the_loader_imports_the_extension_points_before_a_plugin_loads(monkeypatch):
    imported = []
    real = loader.importlib.import_module
    monkeypatch.setattr(
        loader.importlib,
        "import_module",
        lambda name, *a: imported.append(name) or real(name, *a),
    )
    seen = []
    _installed(monkeypatch, _point("a", lambda api: seen.append(list(imported))))
    monkeypatch.setenv("ATOM_PLUGINS", "a")
    extensions.load_plugins()
    # Every module of the package was imported before the load function ran.
    assert "atom.extensions.config" in seen[0] and "atom.extensions.hooks" in seen[0]
