# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM's additions to triage.py (vendored, lint-exempt), which calls them.

File type: a path is code when its type says so, wherever it lives: a `.py` or `.sh`
under `.claude/` is code, a `.md` under `atom/` is text. Build and CI files are code
too (they run), but not product code: a Dockerfile, a CMake file, a `.patch`
applied at build time, a GitHub workflow or action. Product code is code that is
neither a test (triage.py's TEST_PATH decides that) nor a build or CI file. K1 K2 go
to every PR, K5 K8 to every PR that changes code, and K3 K4 K6 K7 K9 K10 to every PR
that changes product code; the reviewer decides whether each one applies. triage.py
emits the families (its `hit` lines are what MAPPING.md is generated from) and asks
this module only whether each condition holds, for rules.txt's `depth:` line, and to
write the same facts as rules.json.
"""

import json
import pathlib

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
# Build and CI files run, so a change to one is code: the image every CI job and
# user runs (Dockerfile; the old directory rule gave it code families), the build
# (CMake), source applied at build time (.patch), and what CI executes.
BUILD_NAMES = ("Dockerfile", "CMakeLists.txt")
BUILD_TYPES = (".dockerfile", ".cmake", ".patch")
CI_DIRS = (".github/workflows/", ".github/actions/")
CI_TYPES = (".yml", ".yaml")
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


def is_build(path):
    name = pathlib.PurePosixPath(path).name
    if name.startswith(BUILD_NAMES) or path.endswith(BUILD_TYPES):
        return True
    return path.startswith(CI_DIRS) and path.endswith(CI_TYPES)


def is_code(path):
    return path.endswith(CODE_TYPES) or is_build(path)


def is_prose(path):
    """Prose quotes the tokens it is about; triage.py's content scan skips it."""
    return path.endswith(PROSE_TYPES) and not is_build(path)


def text_only(paths):
    """True for a non-empty diff with no code file in it."""
    return bool(paths) and not any(is_code(p) for p in paths)


def changes_product_code(paths, is_test):
    return any(is_code(p) and not is_test(p) and not is_build(p) for p in paths)


def depth(files, families, is_test):
    """(Quick | Standard | Deep, why), for rules.txt's `depth:` line and rules.json.

    Deep wins over Quick: a docs-only or tests-only diff over DEEP_ADDED lines is
    read whole like any other."""
    added = sum(len(f["add"]) for f in files.values())
    names = {name for name, _ in families}
    deep = sorted(n for n in names if n in DEEP_FAMILIES or n.startswith(DEEP_PREFIX))
    if deep:
        return "Deep", ", ".join(deep)
    if added > DEEP_ADDED:
        return "Deep", f"{added} added lines (over {DEEP_ADDED})"
    if not changes_product_code(files, is_test):
        return "Quick", f"no product code, {added} added lines"
    return "Standard", f"product code, {added} added lines"


def write_facts(path, coverage, depth, rules, tiers=None, too_large=False):
    """rules.json, the facts _panel.py checks a finder against: the Coverage verdict,
    the depth (level, why; None when underivable), the rule ids derived for this diff
    (a finding's `class` and the ledger's keys) and each file of the diff with its
    tier, TIER1 or TIER2 for a backbone file (each needs a Step 4 entry at that tier),
    TIER3 otherwise; None when the diff's files could not be read."""
    if not path:
        return
    level, why = depth or (None, None)
    data = {
        "coverage": coverage,
        "depth": level,
        "depth_why": why,
        "too_large": too_large,
        "rules": sorted(rules),
        "tiers": None if tiers is None else dict(sorted(tiers.items())),
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1)
        fh.write("\n")
