# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM's additions to triage.py (vendored, lint-exempt), which calls them.

File type: a path is code when its extension says so, wherever it lives: a `.py`
or `.sh` under `.claude/` is code, a `.md` under `atom/` is text. Product code is
code that is not a test (triage.py's TEST_PATH decides that). K1 K2 go to every
PR, K5 K8 to every PR that changes code, and K3 K4 K6 K7 to every PR that changes
product code; the reviewer decides whether each one applies. triage.py emits the
families (its `hit` lines are what MAPPING.md is generated from) and asks this
module only whether each condition holds, and for rules.txt's `depth:` line.

`step_sections` hands `triage.py expand` rules.md's `### STEPn` sections, which are
pseudo-rules rather than `**id — **` bodies: STEP4 was derived on every Tier-1 diff
while its text reached no reviewer.
"""

CODE_TYPES = (
    ".py",
    ".pyi",
    ".sh",
    ".bash",
    ".rs",
    ".c",
    ".cc",
    ".cpp",
    ".cu",
    ".cuh",
    ".h",
    ".hpp",
    ".hip",
    ".s",
    ".proto",
    ".js",
    ".ts",
)
PROSE_TYPES = (".md", ".rst", ".txt")
# Families that put a kernel, a dispatch or a Tier 1/2 file in the diff.
DEEP_FAMILIES = frozenset(
    (
        "tier1-every-request",
        "tier2-shared-op",
        "dispatch-change",
        "cudagraph-capture",
        "flydsl-unbounded-descriptor",
        "production-kernel-belongs-in-aiter",
    )
)
DEEP_PREFIX = "triton-"
# Over this many added lines a review reads every changed file whole.
DEEP_ADDED = 300


def is_code(path):
    return path.endswith(CODE_TYPES)


def is_prose(path):
    """Prose quotes the tokens it is about; triage.py's content scan skips it."""
    return path.endswith(PROSE_TYPES)


def text_only(paths):
    """True for a non-empty diff with no code file in it."""
    return bool(paths) and not any(is_code(p) for p in paths)


def changes_product_code(paths, is_test):
    return any(is_code(p) and not is_test(p) for p in paths)


def depth(files, families, is_test):
    """The depth word and why, for rules.txt's `depth:` line (Quick, Standard, Deep).

    Deep wins over Quick: a docs-only or tests-only diff over DEEP_ADDED lines is
    read whole like any other."""
    added = sum(len(f["add"]) for f in files.values())
    names = {name for name, _ in families}
    deep = sorted(n for n in names if n in DEEP_FAMILIES or n.startswith(DEEP_PREFIX))
    if deep:
        return f"Deep -- {', '.join(deep)}"
    if added > DEEP_ADDED:
        return f"Deep -- {added} added lines (over {DEEP_ADDED})"
    if not changes_product_code(files, is_test):
        return f"Quick -- no product code, {added} added lines"
    return f"Standard -- product code, {added} added lines"


STEP_HEAD = "### STEP"
SECTION_END = ("### ", "## ", "---")


def step_sections(lines, want):
    """(lines, ids) of the `### STEPn — ...` sections whose id is in `want`; a
    section runs to the next heading or `---`."""
    out, emitted = [], []
    for i, line in enumerate(lines):
        rid = (
            line[len("### ") :].partition(" ")[0] if line.startswith(STEP_HEAD) else ""
        )
        if rid not in want:
            continue
        ends = (k for k in range(i + 1, len(lines)) if lines[k].startswith(SECTION_END))
        end = next(ends, len(lines))
        out.extend(lines[i:end])
        emitted.append(rid)
    return out, emitted
