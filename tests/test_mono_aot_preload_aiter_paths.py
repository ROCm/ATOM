"""``aot_preload`` finds aiter's FlyDSL AOT runtime modules under the
package aiter moved them to (``aiter.aot.flydsl``) and, on an aiter from
before the move, under ``aiter.ops.flydsl``."""

import importlib
import types

import pytest

from atom.mono.runtime import aot_preload


def _fake(monkeypatch, present):
    """Make only the module names in ``present`` importable."""
    real = importlib.import_module

    def imp(name, *a, **k):
        if name.startswith(("aiter.aot", "aiter.ops.flydsl.aot_")):
            if name in present:
                return types.SimpleNamespace(__name__=name)
            missing = name
            for pkg in ("aiter.aot", "aiter.aot.flydsl"):
                if name.startswith(pkg) and pkg not in present:
                    missing = pkg
                    break
            raise ModuleNotFoundError(f"No module named {missing!r}", name=missing)
        return real(name, *a, **k)

    monkeypatch.setattr(aot_preload.importlib, "import_module", imp)


@pytest.mark.parametrize("name", ["aot_cache", "aot_launch"])
def test_takes_the_new_package_where_aiter_has_it(monkeypatch, name):
    _fake(
        monkeypatch,
        {
            "aiter.aot",
            "aiter.aot.flydsl",
            f"aiter.aot.flydsl.{name}",
            f"aiter.ops.flydsl.{name}",
        },
    )
    assert aot_preload._aot_module(name).__name__ == f"aiter.aot.flydsl.{name}"


@pytest.mark.parametrize("name", ["aot_cache", "aot_launch"])
def test_falls_back_to_the_old_package_on_an_aiter_before_the_move(monkeypatch, name):
    _fake(monkeypatch, {f"aiter.ops.flydsl.{name}"})
    assert aot_preload._aot_module(name).__name__ == f"aiter.ops.flydsl.{name}"


def test_an_import_error_inside_the_new_module_is_not_masked(monkeypatch):
    real = importlib.import_module

    def imp(name, *a, **k):
        if name == "aiter.aot.flydsl.aot_launch":
            raise ModuleNotFoundError("No module named 'flydsl_x'", name="flydsl_x")
        return real(name, *a, **k)

    monkeypatch.setattr(aot_preload.importlib, "import_module", imp)
    with pytest.raises(ModuleNotFoundError, match="flydsl_x"):
        aot_preload._aot_module("aot_launch")
