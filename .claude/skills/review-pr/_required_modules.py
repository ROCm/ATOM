# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Every file of this skill a review runs, derived from what runs it (preflight.sh).

Start from what the workflows run (`.github/workflows/*.yml` naming `review-pr/<x>`
or the step's copy of the skill dir), then follow each shell script's paths into the
skill dir and each Python file's imports, at any depth -- a function's lazy
`import _x` too. A module is the skill's own when no other import path has it. A
hand-kept list here once missed six modules the gates import; a derived one cannot
miss the next. Prints one line per missing file, naming who needs it.

Usage: python3 _required_modules.py <skill-dir> [<repo-root>]  (exit 1 if any missing)
ATOM-only code, linted.
"""

import ast
import importlib.util
import pathlib
import re
import sys

# A path into the skill dir: `$S/x.py`, `$SKILL/x.sh`, `review-pr/x.py`, or the
# workflow's `${{ steps.rl.outputs.dir }}/x.py`.
SKILL_PATH = re.compile(
    r"(?:\$\{?(?:S|SKILL)\}?/|review-pr/|outputs\.dir \}\}/)([\w./-]+\.(?:py|sh))"
)


def _imports(src):
    """Top-level module names a Python file imports, anywhere in it."""
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return set()
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            names |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            names.add(n.module.split(".")[0])
    return names


def _elsewhere(name):
    """Whether `name` imports from somewhere other than the skill dir."""
    if name in sys.builtin_module_names:
        return True
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _needs(path, skill):
    """(file name -> why) for what one existing file of the skill runs or imports."""
    text = path.read_text(encoding="utf-8", errors="replace")
    out = {m.group(1): f"run by {path.name}" for m in SKILL_PATH.finditer(text)}
    if path.suffix == ".py":
        for name in _imports(text):
            if (skill / f"{name}.py").is_file() or not _elsewhere(name):
                out.setdefault(f"{name}.py", f"imported by {path.name}")
    return out


def entry_points(repo):
    """(file name -> why) for each skill file a workflow runs."""
    out = {}
    for wf in sorted((repo / ".github" / "workflows").glob("*.yml")):
        text = wf.read_text(encoding="utf-8", errors="replace")
        for m in SKILL_PATH.finditer(text):
            out.setdefault(m.group(1), f"run by {wf.name}")
    return out


def required(skill, repo):
    """(file name -> why it is needed) for the closure of what the workflows run."""
    need, todo = {}, entry_points(repo)
    while todo:
        name, why = todo.popitem()
        if name in need:
            continue
        need[name] = why
        path = skill / name
        if path.is_file() and path.suffix in (".py", ".sh"):
            todo.update({k: v for k, v in _needs(path, skill).items() if k not in need})
    return need


def main(argv):
    skill = pathlib.Path(argv[1]).resolve()
    repo = pathlib.Path(argv[2]) if len(argv) > 2 else skill.parents[2]
    need = required(skill, repo)
    if not need:
        print(f"no workflow under {repo}/.github/workflows runs this skill")
        return 1
    missing = sorted(n for n in need if not (skill / n).is_file())
    for name in missing:
        print(f"missing {name} ({need[name]})")
    if not missing:
        print(f"all {len(need)} files the workflows run or import are present")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
