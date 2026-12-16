# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The V4.1 mono hi runtime (``atom/models/deepseek_v41/mono/hi``): of ATOM it imports only the shared mono pieces
(``atom.mono``), and no file of the tree carries the name of the project the runtime grew out of. What needs FlyDSL and
aiter (the hook and its entry modules import, the schedules, the kernel's buffers and launch) is in
tests/compile_only/test_deepseek_v41_mono_hi_package.py, the launch in tests/gpu/test_deepseek_v41_mono_hi_package.py.
"""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "atom" / "models" / "deepseek_v41" / "mono" / "hi"
PKG = "atom.models.deepseek_v41.mono.hi"
# (spelled in pieces, so this file does not match itself)
OLD_NAME = re.compile("mono" + r"[\s_-]?" + "fly", re.IGNORECASE)
SCANNED = ("atom", "tests", "docs", "recipes", ".github", "docker")
TEXT = {
    ".py",
    ".md",
    ".toml",
    ".txt",
    ".cfg",
    ".yaml",
    ".yml",
    ".json",
    ".sh",
    ".ini",
    ".rst",
    "",
}


def test_no_file_carries_the_old_project_name():
    bad = []
    paths = [
        p for top in SCANNED if (ROOT / top).exists() for p in (ROOT / top).rglob("*")
    ]
    # (not ``.git``: in a worktree a file naming the checkout's path)
    paths += [p for p in ROOT.iterdir() if p.is_file() and p.name != ".git"]
    for path in paths:
        rel = path.relative_to(ROOT)
        if "__pycache__" in rel.parts:
            continue
        if OLD_NAME.search(str(rel)):
            bad.append(f"{rel} (path)")
        if not path.is_file() or path.suffix not in TEXT:
            continue
        try:
            text = path.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if OLD_NAME.search(line):
                bad.append(f"{rel}:{i}")
    assert not bad, bad


def _imports(path: Path):
    """(line, absolute module or None, level) of every import statement of ``path``."""
    for n in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(n, ast.Import):
            for a in n.names:
                yield n.lineno, a.name, 0
        elif isinstance(
            n, ast.ImportFrom
        ):  # (absolute: each name as a module path, ``atom.utils.envs``)
            for a in n.names if n.level == 0 and n.module else [None]:
                yield n.lineno, f"{n.module}.{a.name}" if a else n.module, n.level


# what the package may import of ATOM (the rest of its imports are relative or third-party: torch, flydsl, ...):
# the mono framework, and the one module that writes the process environment (a build's scoped FlyDSL settings)
ATOM_IMPORTS = ("atom.mono", "atom.process_env")


def test_the_package_is_self_contained():
    """Within the package every import is relative, of a third-party module, or of ``ATOM_IMPORTS``: no engine
    module (the hook is the package's only way into the engine)."""
    paths = sorted(PACKAGE.rglob("*.py"))
    assert paths
    bad = []
    for path in paths:
        for line, module, level in _imports(path):
            ok = (
                any(module == m or module.startswith(m + ".") for m in ATOM_IMPORTS)
                if module
                else False
            )
            if level == 0 and module and module.split(".")[0] == "atom" and not ok:
                bad.append(f"{path.relative_to(ROOT)}:{line}: {module}")
    assert not bad, bad
