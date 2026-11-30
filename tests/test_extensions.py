# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Loading of extensions (``atom/extensions.py``) and how they key the caches."""

import ast
import pathlib
import subprocess
import sys
from types import SimpleNamespace

import pytest

from atom import extensions

ROOT = pathlib.Path(extensions.__file__).resolve().parent  # atom/


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("ATOM_EXTENSIONS", raising=False)
    extensions._loaded.clear()
    yield
    extensions._loaded.clear()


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


def test_importlib_metadata_is_not_imported_until_the_allow_list_is_set():
    code = (
        "import sys\n"
        "import atom.extensions as e\n"
        "import atom.utils.envs  # every caller has it already\n"
        "before = 'importlib.metadata' in sys.modules\n"
        "e.load_extensions()\n"
        "print(before == ('importlib.metadata' in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": "", "ATOM_EXTENSIONS": ""},
    )
    assert out.stdout.strip() == "True"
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
