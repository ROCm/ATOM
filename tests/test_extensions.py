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
    monkeypatch.setattr(extensions, "_keyed", False)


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


@pytest.mark.parametrize("value", ["*,zzz", "zzz,all", "a,*,zzz"])
def test_a_named_extension_that_is_not_installed_refuses_the_start_with_a_star_too(
    monkeypatch, value
):
    seen = []
    _installed(monkeypatch, _point("a", lambda: seen.append("a")))
    monkeypatch.setenv("ATOM_EXTENSIONS", value)
    with pytest.raises(extensions.ExtensionLoadError, match=r"\['zzz'\].*installed"):
        extensions.load_extensions()
    assert seen == [] and extensions.loaded_extensions() == {}


def test_a_named_extension_keeps_its_place_before_what_the_star_adds(monkeypatch):
    seen = []
    _installed(
        monkeypatch,
        _point("a", lambda: seen.append("a")),
        _point("b", lambda: seen.append("b")),
        _point("c", lambda: seen.append("c")),
    )
    monkeypatch.setenv("ATOM_EXTENSIONS", "c,*")
    assert extensions.load_extensions() == ("c", "a", "b") and seen == ["c", "a", "b"]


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
    # Nothing else in native ATOM serving loads them: `load()` runs at the top of
    # `ModelRunner.__init__` before model construction, while the API server, engine
    # core, and weight-cache daemon stay extension-agnostic (plugin-mode processes load
    # them in `atom/plugin/`).
    for path in (
        "entrypoints/openai/api_server.py",
        "model_engine/engine_core.py",
        "model_engine/engine_utility.py",
        "model_loader/weight_cache/daemon.py",
    ):
        assert "load_extensions" not in (ROOT / path).read_text(encoding="utf-8"), path


# -- the compile cache key ----------------------------------------------------------


def test_nothing_loaded_and_no_factor_means_no_cache_key_entry():
    assert extensions.compile_cache_key() is None


def test_the_key_holds_the_loaded_extensions_with_their_versions_and_their_factors(
    monkeypatch,
):
    _installed(
        monkeypatch,
        _point("a", lambda: extensions.set_compile_cache_factor("a", "x")),
    )
    monkeypatch.setenv("ATOM_EXTENSIONS", "a")
    extensions.load_extensions()

    assert extensions.compile_cache_key() == {
        "loaded": {"a": "1.0"},
        "factors": {"a": "x"},
    }


def test_a_new_version_or_another_set_of_extensions_changes_the_key(monkeypatch):
    monkeypatch.setattr(extensions, "_loaded", {"a": "1.0"})
    old = extensions.compile_cache_key()
    monkeypatch.setattr(extensions, "_loaded", {"a": "2.0"})  # rebuilt, upgraded
    new = extensions.compile_cache_key()
    monkeypatch.setattr(extensions, "_loaded", {"a": "2.0", "b": "1.0"})

    assert old != new != extensions.compile_cache_key()


def test_a_factor_alone_changes_the_key():
    extensions.set_compile_cache_factor("a", "x")
    one = extensions.compile_cache_key()

    assert one == {"loaded": {}, "factors": {"a": "x"}}


def test_a_factor_may_not_change_once_the_key_was_computed():
    extensions.set_compile_cache_factor("a", "x")
    extensions.set_compile_cache_factor("a", "y")  # nothing keyed yet: still setting up
    extensions.compile_cache_key()

    extensions.set_compile_cache_factor("a", "y")  # the same value is not a change
    with pytest.raises(RuntimeError, match="after the key was computed"):
        extensions.set_compile_cache_factor("a", "z")
    with pytest.raises(RuntimeError, match="after the key was computed"):
        extensions.set_compile_cache_factor("b", "z")  # a new factor changes it too
    assert extensions._factors == {"a": "y"}
