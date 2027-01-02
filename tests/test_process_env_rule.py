# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""No process-environment write in ``atom/`` outside ``atom/process_env.py``
(its ``scoped_env``, the entrypoints' ``setup_*`` functions and the one named
exception, ``set_compile_cache_dirs``), read
statically; and ``scoped_env`` itself.

``atom/plugin/`` is not scanned: plugin code runs inside a host engine's
process (vLLM, SGLang), which ATOM does not own and has no entrypoint in, so
the rule, which is about the processes ATOM runs, does not reach it."""

import ast
import os
from pathlib import Path

import pytest

from atom.process_env import scoped_env, setup_pd_send_process

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "atom"
ALLOWED = PACKAGE / "process_env.py"
PLUGIN = PACKAGE / "plugin"  # runs in a host engine's process (module docstring)

# methods of os.environ that change it
_MUTATORS = {
    "setdefault",
    "update",
    "pop",
    "popitem",
    "clear",
    "__setitem__",
    "__delitem__",
}
# functions of os that change the environment
_OS_WRITERS = {"putenv", "unsetenv"}


class _EnvWrites(ast.NodeVisitor):
    """The lines of one module that write the process environment."""

    def __init__(self):
        self.os_names = set()  # names bound to the os module
        self.environ_names = set()  # names bound to os.environ
        self.writer_names = set()  # names bound to os.putenv / os.unsetenv
        self.found = []

    def visit_Import(self, node):
        for alias in node.names:
            if alias.name == "os":
                self.os_names.add(alias.asname or "os")

    def visit_ImportFrom(self, node):
        if node.module != "os":
            return
        for alias in node.names:
            if alias.name == "environ":
                self.environ_names.add(alias.asname or alias.name)
            elif alias.name in _OS_WRITERS:
                self.writer_names.add(alias.asname or alias.name)

    def _is_environ(self, node) -> bool:
        if isinstance(node, ast.Name):
            return node.id in self.environ_names
        return (
            isinstance(node, ast.Attribute)
            and node.attr == "environ"
            and isinstance(node.value, ast.Name)
            and node.value.id in self.os_names
        )

    def _is_os_writer(self, func) -> bool:
        if isinstance(func, ast.Name):
            return func.id in self.writer_names
        return (
            isinstance(func, ast.Attribute)
            and func.attr in _OS_WRITERS
            and isinstance(func.value, ast.Name)
            and func.value.id in self.os_names
        )

    def _targets(self, node, targets):
        for target in targets:
            if isinstance(target, ast.Subscript) and self._is_environ(target.value):
                self.found.append((node.lineno, "assigns os.environ[...]"))

    def visit_Assign(self, node):
        self._targets(node, node.targets)
        if self._is_environ(node.value):
            self.found.append((node.lineno, "binds os.environ to another name"))
        self.generic_visit(node)

    def visit_AugAssign(self, node):
        self._targets(node, [node.target])
        if self._is_environ(node.target):
            self.found.append((node.lineno, "os.environ |= ..."))
        self.generic_visit(node)

    def visit_AnnAssign(self, node):
        self._targets(node, [node.target])
        self.generic_visit(node)

    def visit_Delete(self, node):
        for target in node.targets:
            if isinstance(target, ast.Subscript) and self._is_environ(target.value):
                self.found.append((node.lineno, "deletes os.environ[...]"))
        self.generic_visit(node)

    def visit_Call(self, node):
        func = node.func
        if isinstance(func, ast.Attribute):
            if func.attr in _MUTATORS and self._is_environ(func.value):
                self.found.append((node.lineno, f"os.environ.{func.attr}()"))
            # unittest.mock's patch.dict(os.environ, ...)
            if func.attr == "dict" and node.args and self._is_environ(node.args[0]):
                self.found.append((node.lineno, "patch.dict(os.environ)"))
        if self._is_os_writer(func):
            self.found.append((node.lineno, "os.putenv / os.unsetenv"))
        self.generic_visit(node)


def env_writes(source: str) -> list[tuple[int, str]]:
    """(line, what) of every process-environment write in ``source``."""
    tree = ast.parse(source)
    visitor = _EnvWrites()
    # the imports first: a function may write through a name imported below it
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            visitor.visit_Import(node)
        elif isinstance(node, ast.ImportFrom):
            visitor.visit_ImportFrom(node)
    visitor.visit(tree)
    return sorted(visitor.found)


def test_no_environment_write_outside_process_env():
    paths = [p for p in sorted(PACKAGE.rglob("*.py")) if PLUGIN not in p.parents]
    assert ALLOWED in paths
    bad = [
        f"{path.relative_to(ROOT)}:{line}: {what}"
        for path in paths
        if path != ALLOWED
        for line, what in env_writes(path.read_text(encoding="utf-8"))
    ]
    assert not bad, "\n".join(bad)


@pytest.mark.parametrize(
    "source",
    [
        "import os\nos.environ['A'] = '1'",
        "import os\nos.environ['A'] += '1'",
        "import os\ndel os.environ['A']",
        "import os\nos.environ.setdefault('A', '1')",
        "import os\nos.environ.update(A='1')",
        "import os\nos.environ.pop('A', None)",
        "import os\nos.environ.popitem()",
        "import os\nos.environ |= {'A': '1'}",
        "import os\nos.environ.clear()",
        "import os\nos.environ.__setitem__('A', '1')",
        "import os\nos.putenv('A', '1')",
        "import os\nos.unsetenv('A')",
        "import os as o\no.environ['A'] = '1'",
        "from os import environ\nenviron['A'] = '1'",
        "from os import environ as env\nenv.pop('A')",
        "from os import putenv\nputenv('A', '1')",
        "import os\nenv = os.environ",
        (
            "import os\nfrom unittest.mock import patch\n"
            "with patch.dict(os.environ, A='1'):\n    pass"
        ),
        "def f():\n    environ['A'] = '1'\nfrom os import environ",
    ],
)
def test_every_kind_of_write_is_found(source):
    assert len(env_writes(source)) == 1, source


@pytest.mark.parametrize(
    "source",
    [
        "import os\nos.environ.get('A')",
        "import os\nx = os.environ['A']",
        "import os\nenv = dict(os.environ)",
        "import os\nenv = os.environ.copy()\nenv['A'] = '1'",
        "import os\n'A' in os.environ",
        "environ = {}\nenviron['A'] = '1'",
    ],
)
def test_reads_and_copies_are_not_writes(source):
    assert env_writes(source) == [], source


@pytest.fixture
def names(monkeypatch):
    """Two variable names, one set to "before" and one unset, put back by
    monkeypatch whatever the test leaves."""
    set_name, unset_name = "ATOM_TEST_SCOPED_SET", "ATOM_TEST_SCOPED_UNSET"
    monkeypatch.setenv(set_name, "before")
    monkeypatch.setenv(unset_name, "")
    monkeypatch.delenv(unset_name)
    return set_name, unset_name


def test_scoped_env_sets_inside_and_restores_after(names):
    set_name, unset_name = names
    with scoped_env(ATOM_TEST_SCOPED_SET="inside", ATOM_TEST_SCOPED_UNSET="new"):
        assert os.environ[set_name] == "inside"
        assert os.environ[unset_name] == "new"
    assert os.environ[set_name] == "before"
    assert unset_name not in os.environ


def test_scoped_env_restores_when_the_block_raises(names):
    set_name, unset_name = names
    with (
        pytest.raises(KeyError),
        scoped_env(ATOM_TEST_SCOPED_SET="inside", ATOM_TEST_SCOPED_UNSET="new"),
    ):
        raise KeyError
    assert os.environ[set_name] == "before"
    assert unset_name not in os.environ


def test_scoped_env_none_unsets_inside(names):
    set_name, unset_name = names
    with scoped_env(ATOM_TEST_SCOPED_SET=None, ATOM_TEST_SCOPED_UNSET=None):
        assert set_name not in os.environ
        assert unset_name not in os.environ
    assert os.environ[set_name] == "before"
    assert unset_name not in os.environ


def test_scoped_env_restores_a_value_changed_inside(names):
    set_name, _ = names
    with scoped_env(ATOM_TEST_SCOPED_SET="inside"):
        os.environ[set_name] = "changed inside"
    assert os.environ[set_name] == "before"


def test_pd_send_process_env_sets_each_key_value(names):
    set_name, unset_name = names
    applied = setup_pd_send_process(f"{set_name}=1, {unset_name}=a=b")
    assert applied == {set_name: "1", unset_name: "a=b"}
    assert (os.environ[set_name], os.environ[unset_name]) == ("1", "a=b")


@pytest.mark.parametrize("bad", ["ATOM_TEST_SCOPED_SET", "=1", "ionic_1;ionic_1=x"])
def test_pd_send_process_env_refuses_all_of_it_on_a_bad_token(names, bad):
    set_name, unset_name = names
    with pytest.raises(ValueError, match="is not KEY=VALUE"):
        setup_pd_send_process(f"{unset_name}=1,{bad}")
    assert os.environ[set_name] == "before" and unset_name not in os.environ
