# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`atom.model_ops.ext_kernels` (CPU): the aiter modules an extension provides.

A function that asks `aiter(module)` gets the module an extension registered as
`aiter.<module>`, and the installed aiter's otherwise. The names a module declares
(`take_aiter`) are the extension's objects once it calls `bind_aiter`, and a value
derived from one of them is computed again then (`when_bound`). With `strict`,
ending up with the installed aiter's object where an extension registered a module
is an error. Nothing here needs aiter: the installed aiter's module is a stand-in
in `sys.modules`."""

import ast
import pathlib
import re
import sys
import types

import pytest

from atom.model_ops import ext_kernels

MODULE = "ops.ext_kernels_test_op"  # stands for a module of the installed aiter
EXTENSION = "ext_kernels_test_extension.op"  # an extension's module of that name
NOT_IMPORTABLE = "ext_kernels_test_extension.no_such_module"
DECLARING = "atom.ext_kernels_test_declaring"  # an ATOM module that declares names
ATOM = pathlib.Path(ext_kernels.__file__).resolve().parents[1]  # atom/


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    monkeypatch.setattr(ext_kernels, "_MODULES", {})
    monkeypatch.setattr(ext_kernels, "_AITER", {})
    monkeypatch.setattr(ext_kernels, "_INSTALLED", {})
    monkeypatch.setattr(ext_kernels, "_AITER_SOURCE", {})
    monkeypatch.setattr(ext_kernels, "_TAKEN", [])
    monkeypatch.setattr(ext_kernels, "_WHEN_BOUND", [])
    monkeypatch.setattr(ext_kernels, "_bound", False)
    monkeypatch.setattr(ext_kernels, "_strict", False)


class _Log:
    """Stands for the module's logger: its lines, as their text."""

    def __init__(self):
        self.warnings = []
        self.infos = []

    def warning(self, text, *args):
        self.warnings.append(text % args)

    def info(self, text, *args):
        self.infos.append(text % args)


@pytest.fixture
def log(monkeypatch):
    log = _Log()
    monkeypatch.setattr(ext_kernels, "logger", log)
    return log


def _module(monkeypatch, name, **names):
    module = types.ModuleType(name)
    vars(module).update(names)
    monkeypatch.setitem(sys.modules, name, module)
    return module


@pytest.fixture
def installed(monkeypatch):
    """The installed aiter's module: a `gemm` and a `norm`."""
    return _module(
        monkeypatch,
        f"aiter.{MODULE}",
        gemm=lambda: "the installed aiter's gemm",
        norm=lambda: "the installed aiter's norm",
    )


@pytest.fixture
def provided(monkeypatch):
    """An extension's module of the same name, importable and not yet registered:
    its own `gemm` and `norm`, and a `tail` the installed aiter does not have."""
    return _module(
        monkeypatch,
        EXTENSION,
        gemm=lambda: "the extension's gemm",
        norm=lambda: "the extension's norm",
        tail=lambda: "the extension's tail",
    )


def _declaring(monkeypatch, **names):
    """The globals of a loaded ATOM module that holds ``names``."""
    return vars(_module(monkeypatch, DECLARING, **names))


# -- aiter(module): a use inside a function -----------------------------------------


def test_a_function_gets_the_extensions_module_when_one_is_registered(
    installed, provided
):
    ext_kernels.register(f"aiter.{MODULE}", EXTENSION)
    assert ext_kernels.aiter(MODULE) is provided
    assert ext_kernels.aiter_sources() == {MODULE: f"extension {EXTENSION}"}


def test_a_function_gets_the_installed_aiters_module_otherwise(installed, provided):
    assert ext_kernels.aiter(MODULE) is installed
    assert ext_kernels.aiter_sources() == {MODULE: "aiter"}


def test_a_module_neither_has_is_an_import_error(monkeypatch):
    monkeypatch.setitem(sys.modules, f"aiter.{MODULE}", None)  # does not import
    with pytest.raises(ImportError):
        ext_kernels.aiter(MODULE)
    assert ext_kernels.aiter_sources() == {MODULE: "missing"}


def test_an_extensions_module_is_found_once_a_process(monkeypatch, installed, provided):
    ext_kernels.register(f"aiter.{MODULE}", EXTENSION)
    assert ext_kernels.aiter(MODULE) is provided
    monkeypatch.setitem(sys.modules, EXTENSION, None)  # a second import would fail
    assert ext_kernels.aiter(MODULE) is provided


def test_the_installed_aiters_module_is_the_one_in_sys_modules_at_the_call(
    monkeypatch, installed
):
    """As for the function-level import this replaces: a test's stand-in is found."""
    assert ext_kernels.aiter(MODULE) is installed
    stand_in = _module(monkeypatch, f"aiter.{MODULE}", gemm=lambda: "a stand-in")
    assert ext_kernels.aiter(MODULE) is stand_in
    assert ext_kernels.aiter(MODULE) is stand_in
    monkeypatch.setitem(sys.modules, f"aiter.{MODULE}", None)  # gone: no import
    with pytest.raises(ImportError):
        ext_kernels.aiter(MODULE)
    assert ext_kernels.aiter_sources() == {MODULE: "missing"}


def test_bind_finds_again_a_module_asked_for_before_the_extension_registered_it(
    installed, provided
):
    assert ext_kernels.aiter(MODULE) is installed
    ext_kernels.register(f"aiter.{MODULE}", EXTENSION)
    assert ext_kernels.aiter(MODULE) is installed  # found once: the first answer
    ext_kernels.bind_aiter()
    assert ext_kernels.aiter(MODULE) is provided
    assert ext_kernels.aiter_sources() == {MODULE: f"extension {EXTENSION}"}


def test_an_extension_module_that_does_not_import_leaves_the_installed_aiters(
    monkeypatch, installed, log
):
    ext_kernels.register(f"aiter.{MODULE}", NOT_IMPORTABLE)
    assert ext_kernels.aiter(MODULE) is installed
    assert ext_kernels.aiter_sources() == {MODULE: "aiter"}
    assert len(log.warnings) == 1 and "does not import" in log.warnings[0]
    stand_in = _module(monkeypatch, f"aiter.{MODULE}")
    assert ext_kernels.aiter(MODULE) is stand_in  # the extension's is not tried again
    assert len(log.warnings) == 1


def test_strict_makes_an_extension_module_that_does_not_import_an_error(installed):
    ext_kernels.register(f"aiter.{MODULE}", NOT_IMPORTABLE)
    ext_kernels.bind_aiter(strict=True)
    with pytest.raises(ImportError, match="does not import"):
        ext_kernels.aiter(MODULE)


def test_without_an_extension_nothing_is_logged(installed, log):
    ext_kernels.aiter(MODULE)
    ext_kernels.aiter(MODULE)
    assert log.infos == [] and log.warnings == []


def test_under_an_extension_each_module_is_logged_once(
    monkeypatch, installed, provided, log
):
    other = "ops.ext_kernels_test_other_op"  # a module the extension does not carry
    _module(monkeypatch, f"aiter.{other}")
    ext_kernels.register(f"aiter.{MODULE}", EXTENSION)
    ext_kernels.bind_aiter()
    for _ in range(2):
        ext_kernels.aiter(MODULE)
        ext_kernels.aiter(other)
    assert log.infos == [
        f"ext_kernels: aiter.{MODULE} <- extension {EXTENSION}",
        f"ext_kernels: aiter.{other} <- aiter",
    ]


def test_strict_stays_on_for_the_process(installed):
    ext_kernels.bind_aiter(strict=True)
    ext_kernels.bind_aiter()  # a second extension that does not ask for it
    ext_kernels.register(f"aiter.{MODULE}", NOT_IMPORTABLE)
    with pytest.raises(ImportError, match="does not import"):
        ext_kernels.aiter(MODULE)


# -- take_aiter / bind_aiter: the names a module imported as it was imported --------


def test_declared_names_stay_the_installed_aiters_without_an_extension(
    monkeypatch, installed
):
    scope = _declaring(monkeypatch, gemm=installed.gemm)
    ext_kernels.take_aiter(scope, MODULE, "gemm")
    assert scope["gemm"] is installed.gemm
    ext_kernels.bind_aiter(strict=True)
    assert scope["gemm"] is installed.gemm
    assert ext_kernels.aiter_sources() == {MODULE: "aiter"}


def test_bind_sets_the_declared_names_to_the_extensions_objects(
    monkeypatch, installed, provided
):
    scope = _declaring(monkeypatch, gemm=installed.gemm, aiter_norm=installed.norm)
    ext_kernels.take_aiter(scope, MODULE, "gemm", "norm:aiter_norm")
    ext_kernels.register(f"aiter.{MODULE}", EXTENSION)
    assert scope["gemm"] is installed.gemm  # registering binds nothing
    ext_kernels.bind_aiter(strict=True)
    assert scope["gemm"] is provided.gemm
    assert scope["aiter_norm"] is provided.norm  # imported under another name
    assert "norm" not in scope
    assert ext_kernels.aiter_sources() == {MODULE: f"extension {EXTENSION}"}


def test_a_declaration_made_after_the_bind_binds_at_once(
    monkeypatch, installed, provided
):
    ext_kernels.register(f"aiter.{MODULE}", EXTENSION)
    ext_kernels.bind_aiter(strict=True)
    scope = _declaring(monkeypatch, gemm=installed.gemm)  # a module imported later
    ext_kernels.take_aiter(scope, MODULE, "gemm")
    assert scope["gemm"] is provided.gemm


def test_a_declared_name_the_installed_aiter_lacks_raises_when_used(
    monkeypatch, installed
):
    scope = _declaring(monkeypatch)  # its `from aiter... import tail` sat in a try
    ext_kernels.take_aiter(scope, MODULE, "tail")
    says = re.escape(f"aiter.{MODULE}.tail")
    assert not scope["tail"]
    with pytest.raises(ImportError, match=says):
        scope["tail"]()
    with pytest.raises(ImportError, match=says):
        scope["tail"].launch()


def test_an_extension_provides_a_name_the_installed_aiter_lacks(
    monkeypatch, installed, provided
):
    scope = _declaring(monkeypatch)
    ext_kernels.take_aiter(scope, MODULE, "tail")
    ext_kernels.register(f"aiter.{MODULE}", EXTENSION)
    ext_kernels.bind_aiter(strict=True)
    assert scope["tail"] is provided.tail


def test_a_declared_name_nothing_provides_is_reported_at_the_bind(
    monkeypatch, installed, log
):
    scope = _declaring(monkeypatch)
    ext_kernels.take_aiter(scope, MODULE, "tail")
    ext_kernels.bind_aiter()
    assert log.warnings == [
        f"ext_kernels: declared names nothing provides: aiter.{MODULE}.tail"
    ]
    with pytest.raises(RuntimeError, match="declared names nothing provides"):
        ext_kernels.bind_aiter(strict=True)


def test_an_extension_module_without_a_declared_name_fails_the_bind(
    monkeypatch, installed
):
    scope = _declaring(monkeypatch, gemm=installed.gemm)
    ext_kernels.take_aiter(scope, MODULE, "gemm")
    _module(monkeypatch, EXTENSION, tail=lambda: "the extension's tail")  # no gemm
    ext_kernels.register(f"aiter.{MODULE}", EXTENSION)
    with pytest.raises(AttributeError, match="gemm"):
        ext_kernels.bind_aiter()


def test_a_registered_module_that_does_not_import_keeps_the_declared_names(
    monkeypatch, installed, log
):
    scope = _declaring(monkeypatch, gemm=installed.gemm)
    ext_kernels.take_aiter(scope, MODULE, "gemm")
    ext_kernels.register(f"aiter.{MODULE}", NOT_IMPORTABLE)
    ext_kernels.bind_aiter()
    assert scope["gemm"] is installed.gemm
    assert len(log.warnings) == 1 and "does not import" in log.warnings[0]


def test_strict_bind_fails_on_a_registered_module_that_does_not_import(
    monkeypatch, installed
):
    scope = _declaring(monkeypatch, gemm=installed.gemm)
    ext_kernels.take_aiter(scope, MODULE, "gemm")
    ext_kernels.register(f"aiter.{MODULE}", NOT_IMPORTABLE)
    with pytest.raises(ImportError, match="does not import"):
        ext_kernels.bind_aiter(strict=True)


def test_a_second_holder_of_the_installed_aiters_object_is_reported_at_the_bind(
    monkeypatch, installed, provided, log
):
    scope = _declaring(monkeypatch, gemm=installed.gemm)
    ext_kernels.take_aiter(scope, MODULE, "gemm")
    # another loaded ATOM module took the name from the declaring one before the bind
    _module(monkeypatch, "atom.ext_kernels_test_holder", gemm_op=installed.gemm)
    ext_kernels.register(f"aiter.{MODULE}", EXTENSION)
    ext_kernels.bind_aiter()
    assert scope["gemm"] is provided.gemm
    held = f"atom.ext_kernels_test_holder.gemm_op (declared in {DECLARING})"
    assert log.warnings == [
        f"ext_kernels: names still bound to the installed aiter's objects: {held}"
    ]
    with pytest.raises(RuntimeError, match=re.escape(held)):
        ext_kernels.bind_aiter(strict=True)


# -- when_bound: a value a module derived from a declared name ----------------------


def test_a_derived_value_is_computed_again_once_bound(monkeypatch, installed, provided):
    scope = _declaring(monkeypatch, gemm=installed.gemm)
    ext_kernels.take_aiter(scope, MODULE, "gemm")

    def derive():
        scope["GEMM"] = scope["gemm"]()

    derive()  # as the module is imported
    ext_kernels.when_bound(derive)
    assert scope["GEMM"] == "the installed aiter's gemm"
    ext_kernels.register(f"aiter.{MODULE}", EXTENSION)
    ext_kernels.bind_aiter(strict=True)
    assert scope["GEMM"] == "the extension's gemm"


def test_when_bound_runs_once_and_at_once_after_the_bind():
    ran = []
    ext_kernels.when_bound(lambda: ran.append("declared before the bind"))
    assert ran == []
    ext_kernels.bind_aiter()
    ext_kernels.bind_aiter()
    assert ran == ["declared before the bind"]
    ext_kernels.when_bound(lambda: ran.append("declared after the bind"))
    assert ran == ["declared before the bind", "declared after the bind"]


# -- the declarations in ATOM's modules ---------------------------------------------


def _aiter_imports(statements, found):
    """``found[local name]``: the (aiter module, name) pairs module-level imports
    bind it to, the ones inside a ``try`` / ``if`` / ``with`` included."""
    for node in statements:
        if isinstance(node, ast.ImportFrom) and node.level == 0:
            module = node.module or ""
            if module == "aiter" or module.startswith("aiter."):
                for alias in node.names:
                    found.setdefault(alias.asname or alias.name, set()).add(
                        (module[len("aiter.") :], alias.name)
                    )
        elif isinstance(node, (ast.Try, ast.If, ast.With)):
            _aiter_imports(node.body, found)
            _aiter_imports(getattr(node, "orelse", []), found)
            _aiter_imports(getattr(node, "finalbody", []), found)
            for handler in getattr(node, "handlers", []):
                _aiter_imports(handler.body, found)
    return found


def _is_take_aiter(node):
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "take_aiter"
    )


def test_every_declared_name_is_one_its_module_imports_from_that_aiter_module():
    """`bind_aiter` sets the declared name: a declaration that names another module,
    or a name the module does not import, would leave the name the module really
    uses on the installed aiter's object."""
    declared, wrong = 0, []
    for path in sorted(ATOM.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "take_aiter" not in text or path.name == "ext_kernels.py":
            continue
        tree = ast.parse(text)
        where = path.relative_to(ATOM.parent).as_posix()
        imported = _aiter_imports(tree.body, {})
        statements = {
            id(node.value) for node in tree.body if isinstance(node, ast.Expr)
        }
        for call in (node for node in ast.walk(tree) if _is_take_aiter(node)):
            at = f"{where}:{call.lineno}"
            if id(call) not in statements:
                wrong.append(f"{at}: not a statement of the module")
                continue
            if ast.unparse(call.args[0]) != "globals()" or not all(
                isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                for arg in call.args[1:]
            ):
                wrong.append(f"{at}: wants globals(), then the module and names")
                continue
            module = call.args[1].value
            for arg in call.args[2:]:
                declared += 1
                name, _, local = arg.value.partition(":")
                # the aiter package re-exports some of its modules' names
                if not imported.get(local or name, set()) & {
                    (module, name),
                    ("", name),
                }:
                    wrong.append(
                        f"{at}: {local or name} is not imported from aiter.{module} "
                        f"as {name} (module-level aiter imports of it: "
                        f"{sorted(imported.get(local or name, set()))})"
                    )
    assert declared, "no module declares a name any more: is the scan still right?"
    assert not wrong, "\n".join(wrong)
