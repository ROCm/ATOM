# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Loading of extensions (``atom/extensions.py``) and how they key the caches."""

import ast
import pathlib
from types import SimpleNamespace

import pytest

from atom import extensions

ROOT = pathlib.Path(extensions.__file__).resolve().parent  # atom/


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("ATOM_EXTENSIONS", raising=False)
    monkeypatch.setattr(extensions, "_loaded", {})
    monkeypatch.setattr(extensions, "_factors", {})
    monkeypatch.setattr(extensions, "_keyed", set())


def _point(name, load, value=None, version="1.0"):
    return SimpleNamespace(
        name=name,
        value=value or f"pkg_{name}:load",
        load=lambda: load,
        dist=SimpleNamespace(version=version),
    )


def _installed(monkeypatch, *points):
    monkeypatch.setattr(extensions, "_entry_points", lambda: list(points))


def test_nothing_is_loaded_and_nothing_scanned_without_the_allow_list(monkeypatch):
    def scanned():
        raise AssertionError("the installed packages were scanned")

    monkeypatch.setattr(extensions, "_entry_points", scanned)
    assert extensions.load_extensions() == ()
    monkeypatch.setenv("ATOM_EXTENSIONS", "  ")
    assert extensions.load_extensions() == ()
    assert extensions.loaded_extensions() == {}


def test_importlib_metadata_is_imported_only_when_the_allow_list_is_set():
    # `import atom` imports importlib.metadata anyway, so only the source says it.
    tree = ast.parse((ROOT / "extensions.py").read_text(encoding="utf-8"))
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = {a.name for n in top for a in n.names} | {
        getattr(n, "module", "") or "" for n in top
    }
    assert "metadata" not in names and "importlib.metadata" not in names


def test_load_takes_no_argument_and_the_allow_list_sets_the_order(monkeypatch):
    seen = []
    _installed(
        monkeypatch,
        _point("a", lambda: seen.append("a")),
        _point("b", lambda: seen.append("b"), version="2"),
        _point("c", lambda: seen.append("c")),
    )
    monkeypatch.setenv("ATOM_EXTENSIONS", "b, a")
    assert extensions.load_extensions() == ("b", "a")
    assert seen == ["b", "a"]
    assert extensions.loaded_extensions() == {"b": "2", "a": "1.0"}


@pytest.mark.parametrize("star", ["*", "all", "a,all"])
def test_star_loads_every_installed_extension_sorted(monkeypatch, star):
    seen = []
    _installed(
        monkeypatch,
        _point("b", lambda: seen.append("b")),
        _point("a", lambda: seen.append("a")),
    )
    monkeypatch.setenv("ATOM_EXTENSIONS", star)
    assert extensions.load_extensions() == ("a", "b") and seen == ["a", "b"]


def test_loading_is_idempotent_and_picks_up_a_later_name(monkeypatch):
    seen = []
    _installed(
        monkeypatch,
        _point("a", lambda: seen.append("a")),
        _point("b", lambda: seen.append("b")),
    )
    monkeypatch.setenv("ATOM_EXTENSIONS", "a")
    extensions.load_extensions()
    extensions.load_extensions()
    assert seen == ["a"]
    monkeypatch.setenv("ATOM_EXTENSIONS", "a,b")
    assert extensions.load_extensions() == ("a", "b") and seen == ["a", "b"]


def test_zero_is_an_extension_named_zero_not_off(monkeypatch):
    # aiter's AITER_PLUGINS=0 switches its plugins off; here 0 is a name.
    _installed(monkeypatch, _point("a", lambda: None))
    monkeypatch.setenv("ATOM_EXTENSIONS", "0")
    with pytest.raises(extensions.ExtensionLoadError, match=r"\['0'\]"):
        extensions.load_extensions()


def test_a_named_extension_that_is_not_installed_refuses_the_start(monkeypatch):
    _installed(monkeypatch, _point("a", lambda: None))
    monkeypatch.setenv("ATOM_EXTENSIONS", "a,zzz")
    with pytest.raises(extensions.ExtensionLoadError, match=r"\['zzz'\].*installed"):
        extensions.load_extensions()
    assert extensions.loaded_extensions() == {}


def test_an_extension_provided_by_two_packages_refuses_the_start(monkeypatch):
    _installed(
        monkeypatch,
        _point("a", lambda: None, value="one:load"),
        _point("a", lambda: None, value="two:load"),
    )
    monkeypatch.setenv("ATOM_EXTENSIONS", "a")
    with pytest.raises(extensions.ExtensionLoadError, match="several packages"):
        extensions.load_extensions()


@pytest.mark.parametrize("load", [lambda: 1 / 0, "not callable"])
def test_a_load_that_fails_refuses_the_start(monkeypatch, load):
    _installed(monkeypatch, _point("bad", load))
    monkeypatch.setenv("ATOM_EXTENSIONS", "bad")
    with pytest.raises(extensions.ExtensionLoadError, match="'bad'.*failed to load"):
        extensions.load_extensions()
    assert extensions.loaded_extensions() == {}


def _function(path, qualname):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    cls, _, name = qualname.rpartition(".")
    scope = (
        next(n for n in ast.walk(tree) if getattr(n, "name", None) == cls)
        if cls
        else tree
    )
    return next(
        n for n in ast.walk(scope) if isinstance(n, ast.FunctionDef) and n.name == name
    )


def _body(func):
    return [
        s
        for s in func.body
        if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
    ]


def test_the_processes_that_run_extended_code_load_the_extensions():
    runner = _function("model_engine/model_runner.py", "ModelRunner.__init__")
    assert ast.unparse(_body(runner)[0]) == "extensions.load_extensions()"
    rank = _function("model_loader/weight_cache/daemon.py", "_serve_rank")
    assert "extensions.load_extensions()" in ast.unparse(rank)
    for name in ("main", "_frontend_worker_main"):
        func = _function("entrypoints/openai/api_server.py", name)
        assert ast.unparse(func).count("extensions.load_extensions()") == 1, name
    # The engine core processes load none.
    for path in ("model_engine/engine_core.py", "model_engine/engine_utility.py"):
        assert "load_extensions" not in (ROOT / path).read_text(encoding="utf-8")


# -- cache factors ------------------------------------------------------------------


def test_nothing_loaded_and_no_factor_means_no_cache_key_entry():
    assert extensions.cache_key("compile") is None
    assert extensions.cache_key("weights") is None


def test_the_cache_key_holds_the_loaded_extensions_and_their_factors(monkeypatch):
    _installed(monkeypatch, _point("a", lambda: extensions.set_cache_factor("a", "x")))
    monkeypatch.setenv("ATOM_EXTENSIONS", "a")
    extensions.load_extensions()

    assert extensions.cache_factors() == {"a": "x"}
    # the default scope is both; the compile key has the version, the weights key not
    assert extensions.cache_key("compile") == {
        "loaded": {"a": "1.0"},
        "factors": {"a": "x"},
    }
    assert extensions.cache_key("weights") == {"loaded": ["a"], "factors": {"a": "x"}}


def test_a_new_version_is_in_the_compile_key_and_not_in_the_weights_key(monkeypatch):
    monkeypatch.setattr(extensions, "_loaded", {"a": "1.0"})
    old = (extensions.cache_key("compile"), extensions.cache_key("weights"))
    monkeypatch.setattr(extensions, "_loaded", {"a": "2.0"})  # rebuilt, upgraded
    new = (extensions.cache_key("compile"), extensions.cache_key("weights"))

    assert new[0] != old[0], "its code may be traced"
    assert new[1] == old[1], "the daemon's weights are what they were"


def test_a_different_set_of_extensions_changes_both_keys(monkeypatch):
    monkeypatch.setattr(extensions, "_loaded", {"a": "1.0"})
    one = (extensions.cache_key("compile"), extensions.cache_key("weights"))
    monkeypatch.setattr(extensions, "_loaded", {"a": "1.0", "b": "1.0"})
    two = (extensions.cache_key("compile"), extensions.cache_key("weights"))

    assert one[0] != two[0] and one[1] != two[1]


def test_a_factor_keys_only_the_scopes_it_names():
    extensions.set_cache_factor("graph", "g1", scope=("compile",))
    extensions.set_cache_factor("model", "m1", scope=("weights",))
    extensions.set_cache_factor("both", "b1")

    assert extensions.cache_key("compile")["factors"] == {"graph": "g1", "both": "b1"}
    assert extensions.cache_key("weights")["factors"] == {"model": "m1", "both": "b1"}
    assert extensions.cache_factors("compile") == {"graph": "g1", "both": "b1"}


def test_loaded_extensions_are_in_every_scope_whatever_their_factors(monkeypatch):
    _installed(
        monkeypatch,
        _point("a", lambda: extensions.set_cache_factor("a", "x", scope=("compile",))),
    )
    monkeypatch.setenv("ATOM_EXTENSIONS", "a")
    extensions.load_extensions()

    assert extensions.cache_key("weights") == {"loaded": ["a"], "factors": {}}
    assert extensions.cache_key("compile")["factors"] == {"a": "x"}


@pytest.mark.parametrize("scope", [(), ("graph",), ("compile", "graph")])
def test_a_scope_must_be_a_subset_of_the_known_ones(scope):
    with pytest.raises(ValueError, match="scope"):
        extensions.set_cache_factor("a", "x", scope=scope)
    with pytest.raises(ValueError, match="scope"):
        extensions.cache_key("graph")


def test_a_factor_may_not_change_once_its_scopes_key_was_computed():
    extensions.set_cache_factor("a", "x")
    extensions.set_cache_factor("a", "y")  # nothing keyed yet: still being set up
    extensions.cache_key("compile")

    extensions.set_cache_factor("a", "y")  # the same value is not a change
    with pytest.raises(RuntimeError, match="after it was computed"):
        extensions.set_cache_factor("a", "z")
    with pytest.raises(RuntimeError, match="after it was computed"):
        extensions.set_cache_factor("b", "z")  # a new factor changes the key too
    assert extensions.cache_factors() == {"a": "y"}


def test_immutability_is_per_scope():
    extensions.set_cache_factor("a", "x", scope=("compile",))
    extensions.cache_key("compile")  # the compile key is fixed, the weights key is not

    with pytest.raises(RuntimeError, match="compile"):
        extensions.set_cache_factor("a", "y", scope=("compile",))
    # a factor for the scope that is still open may change, and so may a new one
    extensions.set_cache_factor("w", "1", scope=("weights",))
    extensions.set_cache_factor("w", "2", scope=("weights",))
    assert extensions.cache_key("weights")["factors"] == {"w": "2"}
    # once the weights key was computed it is fixed too
    with pytest.raises(RuntimeError, match="weights"):
        extensions.set_cache_factor("w", "3", scope=("weights",))
    # widening a compile-only factor to both would change the weights key
    with pytest.raises(RuntimeError, match="weights"):
        extensions.set_cache_factor("a", "x")
