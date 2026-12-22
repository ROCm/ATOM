# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

import importlib.machinery
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aiter_stub import _binds_from, stubbed_aiter, stubbed_flydsl
from conftest import (
    _duplicated_atom_classes,
    _is_stand_in,
    _stand_in_state,
    _stand_ins_left,
)

from atom import quant_spec


def test_a_stand_in_another_module_left_serves_what_it_lacks(monkeypatch):
    """A test's own stand-in for aiter's parallel_state holds only the
    functions it needs. The stub kept it as it was, so importing any other
    name from it under the stub raised ImportError at collection."""
    stand_in = types.ModuleType("aiter.dist.parallel_state")
    stand_in.get_tp_group = lambda: "tp"
    monkeypatch.setitem(sys.modules, stand_in.__name__, stand_in)

    with stubbed_aiter():
        from aiter.dist.parallel_state import get_tp_group, get_world_group

    assert get_tp_group() == "tp" and callable(get_world_group)
    assert sys.modules[stand_in.__name__] is stand_in
    assert not hasattr(stand_in, "get_world_group")


def test_a_lazy_aiter_name_first_read_under_the_stub_is_put_back(monkeypatch):
    """`quant_spec.QuantType` keeps what its first read resolved; read under
    the stand-ins, it would serve a mock to every later test. A real AITER
    another file imported is set aside meanwhile: ``stubbed_aiter`` keeps an
    installed module, so the read would resolve the real name."""
    for name in [n for n in sys.modules if n == "aiter" or n.startswith("aiter.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(vars(quant_spec), "_guard_probe", _GuardProbe())
    before = quant_spec.QuantType._value
    _, lazy_names = _stand_in_state()
    assert lazy_names[quant_spec.QuantType] is before
    served_under_the_stub = SimpleNamespace(No=0)
    with stubbed_aiter():
        monkeypatch.setattr(sys.modules["aiter"], "QuantType", served_under_the_stub)
        quant_spec.QuantType._value = None
        quant_spec.QuantType.No  # noqa: B018 - resolves the lazy name
        assert quant_spec.QuantType._value is served_under_the_stub
    assert quant_spec.QuantType._value is before


def test_the_leftover_check_sees_a_stand_in_and_an_atom_module_bound_to_one(
    monkeypatch,
):
    """Positive control for conftest's `kernel_stand_ins_stay_in_their_module`:
    what a leaking file would leave is reported, and nothing else is."""
    before = _stand_in_state()
    assert _stand_ins_left(before) == []

    stand_in = types.ModuleType("triton.language")
    bound = types.ModuleType("atom.bound_to_a_stand_in")
    bound.tl = stand_in
    monkeypatch.setitem(sys.modules, stand_in.__name__, stand_in)
    monkeypatch.setitem(sys.modules, bound.__name__, bound)
    assert _stand_ins_left(before) == [
        "atom.bound_to_a_stand_in, bound to a stand-in",
        "stand-in triton.language",
    ]


class _GuardProbe:
    def __getattribute__(self, name):
        if name in ("__class__", "__module__"):
            raise AssertionError(f"the scanner read {name} from an instance")
        return object.__getattribute__(self, name)


def test_kernel_stand_in_scans_skip_instance_attribute_hooks(monkeypatch):
    holder = types.ModuleType("atom._stand_in_guard_holder")
    holder.probe = _GuardProbe()
    before = _stand_in_state()
    monkeypatch.setitem(sys.modules, holder.__name__, holder)
    assert _stand_ins_left(before) == []

    origin = "atom._stand_in_guard_origin"
    assert not _binds_from(holder, {origin})
    holder.borrowed = type("Borrowed", (), {"__module__": origin})
    assert _binds_from(holder, {origin})


def test_stub_cleanup_keeps_a_package_when_only_one_child_is_tainted(
    monkeypatch, tmp_path
):
    import atom

    package_name = "atom._stub_teardown_package"
    package = tmp_path / "_stub_teardown_package"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "clean.py").write_text("")
    (package / "tainted.py").write_text("from aiter import teardown_probe\n")
    monkeypatch.setattr(atom, "__path__", [*atom.__path__, str(tmp_path)])
    for name in [n for n in sys.modules if n == "aiter" or n.startswith("aiter.")]:
        monkeypatch.delitem(sys.modules, name)

    try:
        with stubbed_aiter():
            clean = importlib.import_module(f"{package_name}.clean")
            importlib.import_module(f"{package_name}.tainted")
        assert f"{package_name}.tainted" not in sys.modules
        parent = importlib.import_module(package_name)
        assert parent.clean is clean
        assert importlib.import_module(f"{package_name}.clean") is clean
    finally:
        sys.modules.pop(f"{package_name}.tainted", None)
        sys.modules.pop(f"{package_name}.clean", None)
        sys.modules.pop(package_name, None)
        vars(atom).pop("_stub_teardown_package", None)


def test_duplicate_class_guard_skips_instance_hooks_and_finds_a_stale_class(
    monkeypatch,
):
    home = types.ModuleType("atom._duplicate_guard_origin")
    holder = types.ModuleType("atom._duplicate_guard_holder")
    home.Borrowed = type("Borrowed", (), {"__module__": home.__name__})
    holder.probe = _GuardProbe()
    holder.Borrowed = type("Borrowed", (), {"__module__": home.__name__})
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, home.__name__, home)
        patch.setitem(sys.modules, holder.__name__, holder)
        assert (
            f"{holder.__name__}.Borrowed is a stale copy of {home.__name__}.Borrowed"
            in _duplicated_atom_classes()
        )


def test_a_module_served_under_a_second_name_is_no_stand_in(monkeypatch, tmp_path):
    """aiter serves a moved module under its old path too: the same module,
    its file kept, its spec under the old name naming no origin. Installed
    code, not a test's stand-in -- nor is an ``atom`` module bound to it."""
    source = tmp_path / "unified_attention.py"
    source.write_text("")
    moved = types.ModuleType("aiter.ops.triton.unified_attention")
    moved.__file__ = str(source)
    moved.__spec__ = importlib.machinery.ModuleSpec(moved.__name__, loader=None)
    bound = types.ModuleType("atom.bound_to_an_alias")
    bound.unified_attention = moved
    before = _stand_in_state()
    monkeypatch.setitem(sys.modules, moved.__name__, moved)
    monkeypatch.setitem(sys.modules, bound.__name__, bound)
    assert _stand_ins_left(before) == []


def test_a_submodule_of_an_extension_submodule_is_no_stand_in(monkeypatch):
    """The bindings nest (Triton's ``_C.libtriton.amd.passes.ttgpuir``): a
    submodule of an extension module's submodule is installed code too, and
    only where each parent up to the extension holds it. ``torch._C`` stands
    for the extension: torch's bindings are always a shared object. FlyDSL's
    own extension module is checked in tests/compile_only/test_aiter_stub.py."""
    built = types.ModuleType(f"{torch._C.__name__}.built")
    nested = types.ModuleType(f"{built.__name__}.nested")
    del built.__spec__, nested.__spec__  # as ``def_submodule`` makes them
    monkeypatch.setitem(sys.modules, built.__name__, built)
    monkeypatch.setitem(sys.modules, nested.__name__, nested)
    built.nested = nested
    assert _is_stand_in(built) and _is_stand_in(nested)

    monkeypatch.setattr(torch._C, "built", built, raising=False)
    assert not _is_stand_in(built) and not _is_stand_in(nested)


@pytest.mark.parametrize(
    "make",
    [
        # a hand-made module, and the stub's: its file names no file on disk
        lambda name: types.ModuleType(name),
        lambda name: _stub_module(name),
        # passes `isinstance(_, ModuleType)` and has no `__name__`
        lambda name: MagicMock(spec=types.ModuleType),
    ],
    ids=["module_type", "stub_loader", "mock_module"],
)
def test_a_stand_in_is_still_one(make, monkeypatch):
    name = "triton.language.fake_for_the_check"
    before = _stand_in_state()
    monkeypatch.setitem(sys.modules, name, make(name))
    assert _stand_ins_left(before) == [f"stand-in {name}"]


def _stub_module(name):
    module = types.ModuleType(name)
    module.__file__ = f"<test stub for {name}>"
    module.__path__ = []
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
    return module


def test_a_stand_in_set_on_an_installed_parent_is_still_one(monkeypatch):
    """Only an extension module's own submodules are installed code without
    a file: a stand-in a test also set on a parent loaded from source is not
    one of them."""
    parent = types.ModuleType("triton.fake_parent")
    parent.__file__ = __file__
    stand_in = types.ModuleType("triton.fake_parent.child")
    parent.child = stand_in
    before = _stand_in_state()
    monkeypatch.setitem(sys.modules, parent.__name__, parent)
    monkeypatch.setitem(sys.modules, stand_in.__name__, stand_in)
    assert _stand_ins_left(before) == ["stand-in triton.fake_parent.child"]


def test_stubbed_flydsl_drops_the_atom_consumers_it_served(monkeypatch, tmp_path):
    """Where FlyDSL is missing, an ATOM or AITER module first imported under
    the stand-ins is dropped afterwards with its parent binding, as the
    stand-ins are; a module imported before stays."""
    import atom

    pkg = tmp_path / "atom" / "_flydsl_consumer_pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "consumer.py").write_text("import flydsl.expr\nKERNEL = flydsl.expr\n")
    monkeypatch.setattr(atom, "__path__", [*atom.__path__, str(tmp_path / "atom")])
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: None if name == "flydsl" else real_find_spec(name, *a),
    )
    # On a host with FlyDSL, an earlier test may have imported it: hide those
    # entries for the missing-package branch (monkeypatch restores them).
    for name in [n for n in sys.modules if n == "flydsl" or n.startswith("flydsl.")]:
        monkeypatch.delitem(sys.modules, name)
    with stubbed_flydsl():
        consumer = importlib.import_module("atom._flydsl_consumer_pkg.consumer")
        assert isinstance(consumer.KERNEL, types.ModuleType)
        # An AITER module first imported here that bound a stand-in (a FlyDSL
        # kernel module an ATOM consumer pulls in) goes too; one that did not
        # stays (dropping it would re-import a real AITER module).
        bound = types.ModuleType("aiter._flydsl_consumer_probe")
        bound.fx = sys.modules["flydsl.expr"]
        monkeypatch.setitem(sys.modules, bound.__name__, bound)
        plain = types.ModuleType("aiter._plain_probe")
        plain.probe = _GuardProbe()
        monkeypatch.setitem(sys.modules, plain.__name__, plain)
    assert "aiter._flydsl_consumer_probe" not in sys.modules
    assert sys.modules["aiter._plain_probe"] is plain
    assert "atom._flydsl_consumer_pkg.consumer" not in sys.modules
    assert "atom._flydsl_consumer_pkg" not in sys.modules
    assert not hasattr(atom, "_flydsl_consumer_pkg")
    assert not any(n == "flydsl" or n.startswith("flydsl.") for n in sys.modules)
    assert "atom" in sys.modules
