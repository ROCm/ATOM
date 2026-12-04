# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Insight's import guard and its one-way dependency rules."""

from __future__ import annotations

import ast
import subprocess
import sys
import textwrap
from pathlib import Path

import atomrl.insight

INSIGHT_DIR = Path(atomrl.insight.__file__).resolve().parent
ATOMRL_DIR = INSIGHT_DIR.parent
STDLIB = set(sys.stdlib_module_names) | {"__future__"}

# The entry points that start Insight may import the integration package.
ENTRY_POINT_IMPORTS = {
    "trainer/main.py": {"atomrl.insight.integration.bootstrap"},
}


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


def _top(name: str) -> str:
    return name.split(".", 1)[0]


def _violations(package: str, allowed_prefixes: tuple[str, ...]) -> list[str]:
    found = []
    for path in sorted((INSIGHT_DIR / package).rglob("*.py")):
        for name in sorted(_imports(path)):
            if _top(name) in STDLIB or name.startswith(allowed_prefixes):
                continue
            found.append(f"{path.relative_to(INSIGHT_DIR)} imports {name}")
    return found


def test_api_imports_only_the_standard_library_and_itself() -> None:
    assert _violations("api", ("atomrl.insight.api",)) == []


def test_core_imports_only_the_standard_library_and_api() -> None:
    assert _violations("core", ("atomrl.insight.api", "atomrl.insight.core")) == []


def test_plugins_import_neither_atomrl_nor_the_integration_package() -> None:
    allowed = ("atomrl.insight.api", "atomrl.insight.core", "atomrl.insight.plugins")
    assert _violations("plugins", allowed) == []


def test_atomrl_execution_code_imports_only_the_api() -> None:
    found = []
    for path in sorted(ATOMRL_DIR.rglob("*.py")):
        relative = path.relative_to(ATOMRL_DIR).as_posix()
        if relative.startswith("insight/"):
            continue
        allowed = ENTRY_POINT_IMPORTS.get(relative, set())
        for name in _imports(path):
            if not name.startswith("atomrl.insight") or name in allowed:
                continue
            if not name.startswith("atomrl.insight.api"):
                found.append(f"{relative} imports {name}")
    assert found == []


def test_import_guard_without_optional_dependencies() -> None:
    """Every Insight module outside ``integration`` imports with them blocked."""
    script = textwrap.dedent("""
        import importlib, importlib.abc, pkgutil, sys

        BLOCKED = {"torch", "ray", "omegaconf", "atom", "rocm_trace_lite", "numpy"}

        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                top = name.split(".")[0]
                if top in BLOCKED:
                    raise ImportError(f"blocked {name}")
                if name.startswith("atomrl.") and not name.startswith("atomrl.insight"):
                    raise ImportError(f"blocked {name}")
                return None

        sys.meta_path.insert(0, Block())
        import atomrl.insight

        modules = [
            info.name
            for info in pkgutil.walk_packages(atomrl.insight.__path__, "atomrl.insight.")
            if not info.name.startswith("atomrl.insight.integration")
        ]
        for name in modules:
            importlib.import_module(name)
        print(len(modules))
        """)
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        check=False,
        text=True,
        cwd=str(ATOMRL_DIR.parent),
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert int(result.stdout.strip().splitlines()[-1]) > 10
