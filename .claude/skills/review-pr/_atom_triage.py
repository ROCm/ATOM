# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM's additions to triage.py, which calls them, and the
validation triage fetch.sh runs (`python3 _atom_triage.py validation ...`): whether the PR
needs runtime evidence, and the one test target a validator would run.

One classifier, `kind(path)`: its type (prose, test, build or product), its areas
(AREAS: the directories and names a family is keyed on) and its top-level directory.
Every reader of a PR's paths in this skill's triage asks it -- triage.py's families,
tiers, depth and K family, and the validation triage (runtime = build or product, and its
test target); nothing else classifies a path.

- prose is an allowlist: `.md` and `.rst` anywhere, and a `.txt` in a docs directory,
  never a requirements file. Every other path is code, wherever it lives: a `.py` or
  `.sh` under `.claude/` is code, a `.md` under `atom/` is prose, and a type nobody
  listed (a `.csv` tuning table, a `.json` or `.yaml` config, an extensionless script,
  a `.toml`) is code. A wrong "prose" drops every code check; a wrong "code" costs a
  check that does not apply.
- test: TEST_PATH (a tests/ or op_tests/ directory, a test_ or _test. name).
- build: code that builds or runs CI rather than ships: a Dockerfile, a CMake file, a
  `.patch` applied at build time, the packaging (pyproject.toml, setup.cfg,
  MANIFEST.in, requirements files) and everything under `.github/`. A name matches
  exactly (BUILD_NAMES) or by an fnmatch pattern (BUILD_PATTERNS), never by prefix.
- product: the rest.
- areas: every AREAS entry one of whose fnmatch patterns the path matches (`*` crosses
  `/`), and every NAME_AREAS entry one of whose patterns the path's file name matches.
- top: the path's first component (`atom` for `atom/x.py`; a top-level file's own name).

K1 K2 go to every PR, K5 K8 to every PR that changes code, and K3 K4 K6 K7 K9 K10 to
every PR that changes product code; the reviewer decides whether each one applies.
triage.py's FAMILIES table says which rules each family carries and which kinds of path
-- and, for the few keyed on an import, which top-level package `ast` finds -- derive it
(MAPPING.md is rendered from that table); this module says what kind each path is,
decides rules.txt's `depth:` line from the areas and facts alone (DEEP_AREAS,
DEEP_FACTS), never from which families fired, and writes the same facts as rules.json.
"""

import fnmatch
import json
import pathlib
import re
import sys
from typing import NamedTuple

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _panel

# Prose, the allowlist: documentation anywhere, and plain text in a docs directory.
PROSE_TYPES = (".md", ".rst")
DOC_TEXT_TYPE = ".txt"
DOC_DIRS = ("docs", "doc")
TEST_PATH = re.compile(r"(^|/)(tests?|op_tests)/|(^|/)test_|_test\.(py|cpp|cu)$")
# A requirements file, by pip's names for one: the environment every user installs.
REQUIREMENTS = (
    "requirements.txt",
    "requirements.in",
    "requirements-*.txt",
    "requirements-*.in",
)
# Build and CI files run, so a change to one is code: the image every CI job and
# user runs, the build (CMake, the packaging), source applied at build time (.patch).
BUILD_NAMES = frozenset(
    ("Dockerfile", "CMakeLists.txt", "pyproject.toml", "setup.cfg", "MANIFEST.in")
)
BUILD_PATTERNS = (*REQUIREMENTS, "Dockerfile.*", "*.dockerfile", "*.cmake", "*.patch")
CI_DIR = ".github/"
# Depth is not the checklist. Which rules a reviewer is shown is FAMILIES' (triage.py);
# how deep the review reads is decided only by what a path or a real tool carries: a
# product file in one of DEEP_AREAS, or one whose head blob `ast` finds importing one of
# DEEP_FACTS, top-level packages (triage.content_facts; a product Python file that does
# not parse counts as importing all of them), a product file that is not Python (C++,
# HIP, assembly, a shader, a shell script: `ast` reads none of them, so what it holds is
# unknown, and unknown is Deep) unless the repository's .gitattributes declares it
# `review-depth=data` at the merge base (is_data; git reading it as binary is no such
# word, and such a change is named "binary, unread"), or a diff over DEEP_ADDED lines. A family
# keyed on `atom` alone says nothing about depth: deriving it for every change under
# atom/ once made every one of them Deep (hostile13: a 9-line P/D fix read like a kernel
# rewrite). aiter is no depth fact for the same reason: most product files import it.
DEEP_AREAS = ("tier1", "tier2", "flydsl", "kernel")
DEEP_FACTS = ("triton",)
# Over this many added lines a review reads every changed file whole.
DEEP_ADDED = 300
# The value of the `review-depth` git attribute that declares a file data (is_data).
REVIEW_DEPTH_DATA = "data"


# ATOM's backbone table (spec S7.2). Tier 1: runs on every forward pass, or a base
# class shared by more than one model family. Tier 2: an op shared across model families,
# where a correctness bug silently gives every user of it a wrong answer, plus the two
# highest-churn model packages (deepseek_v4/, deepseek_v41/: 115 and 165 commits in six
# months), kept here so the corefiles gate asks for an assessment of them. A directory
# entry covers every file under it (`deepseek_v4.py` became the package `deepseek_v4/`).
# atom/plugin/{sglang,vllm} are hot too but Tier 3 by SKILL.md's Q4: the plugin area
# routes them to E2/E3. Calibrating this line more precisely is P1's job (spec S7).
TIER1 = (
    "atom/model_engine/model_runner.py",
    "atom/config.py",
    "atom/models/deepseek_v2.py",
)
TIER2 = (
    "atom/model_ops/moe.py",
    "atom/model_engine/scheduler.py",
    "atom/model_ops/attention_mla.py",
    "atom/model_ops/attentions/*",
    "atom/model_ops/linear.py",
    "atom/model_ops/attention_mha.py",
    "atom/model_ops/layernorm.py",
    "atom/models/deepseek_v4/*",
    "atom/models/deepseek_v41/*",
    "atom/model_ops/v4_kernels/*",
)
# The areas triage.py's families are keyed on, each an fnmatch pattern list; why each
# family reads its area is said where triage.py's derive() emits it.
AREAS = (
    ("atom", ("atom/*",)),
    ("tier1", TIER1),
    ("tier2", TIER2),
    ("plugin", ("atom/plugin/*",)),
    (
        "kv-transfer",
        (
            "*atom/kv_transfer/offload*",
            "*atom/kv_transfer/disaggregation*",
            "*mooncake*",
        ),
    ),
    ("mesh", ("atom/mesh/src/*",)),
    ("openai-entrypoint", ("atom/entrypoints/openai/*",)),
    ("flydsl", ("atom/mono/*", "atom/models/*/mono/*")),
    ("model-code", ("*model_runner.py", "*/models/*.py")),
    ("model-runner", ("*model_runner.py",)),
    ("models", ("atom/models/*",)),
    ("model-construction", ("atom/models/*", "atom/model_ops/*")),
    (
        "stateful-cache",
        (
            "atom/model_engine/state_cache.py",
            "atom/model_engine/state_pool.py",
            "atom/model_engine/state_runtime.py",
            "atom/model_engine/page_unit_checkpoint.py",
            "atom/model_engine/block_manager.py",
            "atom/model_ops/attentions/gdn_attn.py",
            "atom/model_ops/attentions/deepseek_v4_attn.py",
            "atom/plugin/sglang/deepseek_v4_bridge.py",
            "atom/plugin/vllm/deepseek_v4_bridge.py",
        ),
    ),
    (
        "engine",
        (
            "atom/model_ops/*",
            "atom/model_engine/*",
            "atom/models/*",
            "atom/spec_decode/*",
            "atom/mono/*",
        ),
    ),
    ("env-registry", ("atom/utils/envs.py",)),
    ("common-path", ("atom/model_ops/*", "atom/model_engine/*", "atom/spec_decode/*")),
    # A kernel by where it lives: a kernels directory. A Triton kernel can live in any
    # Python file under atom/ (on main, 2026-12, 180 do, in no directory list): depth
    # finds that one by its import (triage.content_facts), and a compiled kernel source
    # by not being Python (deep_reasons).
    ("kernel", ("atom/*/kernels/*", "atom/*_kernels/*")),
    ("process-env-module", ("atom/process_env.py",)),
    ("python", ("*.py",)),
    # The validation target's tree (ATOM's tests live under tests/), and benchmarks in it.
    ("tests-tree", ("tests/*",)),
    ("benchmarks", ("benchmarks/*", "*/benchmarks/*")),
)
# Areas decided by the file name alone (fnmatch over the last component).
NAME_AREAS = (("test-module", ("test_*.py",)),)


class Kind(NamedTuple):
    """A path's type ('prose', 'test', 'build' or 'product'), its AREAS and NAME_AREAS
    names, and its top-level directory."""

    type: str
    areas: frozenset
    top: str


def _named(path, names, patterns):
    name = pathlib.PurePosixPath(path).name
    return name in names or any(fnmatch.fnmatchcase(name, p) for p in patterns)


def is_prose(path):
    """On the allowlist above."""
    p = pathlib.PurePosixPath(path)
    if _named(path, (), REQUIREMENTS):
        return False
    if p.suffix in PROSE_TYPES:
        return True
    return p.suffix == DOC_TEXT_TYPE and any(d in DOC_DIRS for d in p.parts[:-1])


def is_test(path):
    return bool(TEST_PATH.search(path))


def is_build(path):
    return path.startswith(CI_DIR) or _named(path, BUILD_NAMES, BUILD_PATTERNS)


def _type(path):
    """'prose', 'test', 'build' or 'product' (see above), in that order of precedence."""
    if is_prose(path):
        return "prose"
    if is_test(path):
        return "test"
    if is_build(path):
        return "build"
    return "product"


def kind(path):
    """The path's Kind: its type, the areas it is in, and its top-level directory."""
    parts = pathlib.PurePosixPath(path).parts
    areas = frozenset(
        name
        for name, patterns in AREAS
        if any(fnmatch.fnmatchcase(path, p) for p in patterns)
    ) | frozenset(name for name, patterns in NAME_AREAS if _named(path, (), patterns))
    return Kind(_type(path), areas, parts[0])


def change_paths(path, change):
    """The paths the PR's change to `path` (a scope.json `files` entry, or
    triage.scoped_files') is classified by: `path`, and for a rename or copy the merge
    base's path it was made from (`from`). A product or backbone file moved out of
    product scope is still a change to that file, so every reader classifies a change
    by both and takes the stricter: a family, a depth reason, a tier or a runtime path
    either of them derives is derived, and it is data only where both are (is_data)."""
    source = change.get("from")
    return (path,) if source is None else (path, source)


def change_kinds(path, change):
    """The Kind of each of change_paths."""
    return tuple(kind(p) for p in change_paths(path, change))


def named_paths(files):
    """Every path the PR's `files` ({path: change}) are classified by (change_paths)."""
    return [p for path, change in files.items() for p in change_paths(path, change)]


def text_only(paths):
    """True for a non-empty diff with no code file in it."""
    return bool(paths) and all(kind(p).type == "prose" for p in paths)


def changes_product_code(paths):
    return any(kind(p).type == "product" for p in paths)


def is_data(change):
    """Whether a change (triage.scoped_files' value) is to a file that holds no code: the
    repository's .gitattributes sets REVIEW_DEPTH_DATA on every one of its paths
    (`review_depth`, {path: value} read at the merge base by _scope.depth_attrs: the
    file's, and a rename's or copy's source too -- code moved to a data path is still
    code, hostile23), nothing else. Git reading it as binary is no such word: one NUL
    byte makes a C++ change binary (hostile18), so an undeclared binary change is unread
    code, Deep (deep_reasons)."""
    depths = change.get("review_depth") or {}
    return bool(depths) and all(v == REVIEW_DEPTH_DATA for v in depths.values())


def deep_reasons(files, facts):
    """{reason: [path]}: each DEEP_AREAS area a product file is in, each DEEP_FACTS
    package it imports (`facts`: {path: frozenset of imported top-level packages, or None
    when its blob did not parse}), and whether it is not Python at all and not data
    (is_data).
    """
    out = {}
    for path in sorted(files):
        got = facts.get(path, frozenset())
        reasons = []
        # A rename by its source and its destination alike (change_kinds).
        for k in change_kinds(path, files[path]):
            if k.type != "product":
                continue
            reasons += [a for a in DEEP_AREAS if a in k.areas]
            if "python" in k.areas:
                if got is None:
                    reasons.append("unparsed Python")
                else:
                    reasons += [f"imports {f}" for f in DEEP_FACTS if f in got]
            elif not is_data(files[path]):
                # A binary change has no line in the diff the reviewer reads: named so.
                binary = files[path].get("binary") is True
                reasons.append("binary, unread" if binary else "not Python")
        for r in dict.fromkeys(reasons):
            out.setdefault(r, []).append(path)
    return out


def depth(files, facts):
    """(Quick | Standard | Deep, why), for rules.txt's `depth:` line and rules.json.

    Deep wins over Quick: a docs-only or tests-only diff over DEEP_ADDED lines is
    read whole like any other."""
    added = sum(f["added"] for f in files.values())
    deep = deep_reasons(files, facts)
    if deep:
        return "Deep", "; ".join(
            f"{r}: {ps[0]}" + (f" (+{len(ps) - 1})" if len(ps) > 1 else "")
            for r, ps in sorted(deep.items())
        )
    if added > DEEP_ADDED:
        return "Deep", f"{added} added lines (over {DEEP_ADDED})"
    if not changes_product_code(named_paths(files)):
        return "Quick", f"no product code, {added} added lines"
    return "Standard", f"product code, {added} added lines"


def write_facts(path, coverage, depth, rules, families, tiers=None):
    """rules.json, the facts _panel.py checks a finder against and fetch.sh's expand
    reads: the Coverage verdict, the depth (level, why; None when underivable), the rule
    ids derived for this diff (a finding's `class` and the ledger's keys), the families
    that derived them, and each file of the diff with its tier, TIER1 or TIER2 for a
    backbone file (each needs a Step 4 entry at that tier), TIER3 otherwise; None when
    the diff's files could not be read."""
    if not path:
        return
    level, why = depth or (None, None)
    data = {
        "coverage": coverage,
        "depth": level,
        "depth_why": why,
        "rules": sorted(rules),
        "families": list(families),
        "tiers": None if tiers is None else dict(sorted(tiers.items())),
    }
    _panel.write_json(path, data)


# ---------------------------------------------------------------- validation triage
# Whether this PR needs runtime evidence at all, and if so, what could carry it: decided
# here, executable, for the same reason the D9 scan runs in fetch.sh -- a judgement the
# checklist asks for mid-review is a judgement that does not get made, and a verdict line
# with two states reported a README fix as the same "NOT RUN" as an unvalidated kernel
# rewrite. This review runs none: a run the reviewer READS -- a CI job at this head, the
# numbers the PR posts -- is the evidence, and a required run nobody made is a gap in it.
RUNTIME = ("build", "product")


def is_candidate_target(path):
    """A test module (`test_*.py`) under tests/, benchmarks excluded: kind()'s areas."""
    areas = kind(path).areas
    return {"tests-tree", "test-module"} <= areas and "benchmarks" not in areas


def pick_target(required, paths, added):
    """(target, basis, blocker): the one test target a validator would run, or why none."""
    candidates = sorted(p for p in paths if is_candidate_target(p))
    added_candidates = [p for p in candidates if p in added]
    if not required:
        return None, None, "no runtime surface changed"
    if len(candidates) == 1:
        return candidates[0], "the one test target this PR touches", None
    if len(added_candidates) == 1:
        return added_candidates[0], "the one test target this PR adds", None
    if candidates:
        return (
            None,
            None,
            (
                f"{len(candidates)} candidate targets and no unique added one; "
                "name the target explicitly rather than letting the tool pick"
            ),
        )
    # A test the PR does not touch is not named here. Whether an existing test exercises
    # the change is not in its imports: an import is neither a call of the changed code
    # nor the only way to reach it (importlib, a fixture, a subprocess), and a test
    # importing a module may never reach the lines changed. Nothing exact decides it, so
    # the target is the reviewer's to name (hostile14 I4: a regex over test source picked
    # a test that named the module only in a comment).
    return (
        None,
        None,
        (
            "the PR changes runtime code and touches no test target; no existing test is "
            "picked for it -- name the target explicitly"
        ),
    )


def validation(files):
    """(validation_requirement.json's facts, validation.txt's lines). `files` is
    scope.json's (git's list), None when git could not name them: then the requirement
    is decided as for runtime code."""
    paths = sorted(files or ())
    types = {p: {k.type for k in change_kinds(p, files[p])} for p in paths}
    kinds = sorted(set().union(*types.values()))
    # A rename is runtime surface when its source or its destination is (change_kinds).
    runtime_paths = [p for p in paths if types[p] & set(RUNTIME)]
    required = bool(runtime_paths) or files is None
    added = {p for p, c in (files or {}).items() if c["status"] == "A"}
    # A target is a test at the PR's head: one it deletes is no target, nor a rival.
    at_head = [p for p in paths if files[p]["status"] != "D"]
    target, basis, blocker = pick_target(required, at_head, added)
    facts = {
        "required": required,
        "families": kinds,
        "runtime_paths": runtime_paths[:20],
        "runtime_path_count": len(runtime_paths),
        "target": target,
        "target_basis": basis,
        "candidates": [p for p in at_head if is_candidate_target(p)],
        "blocking_reason": blocker,
    }
    verdict = "REQUIRED" if required else "NOT REQUIRED"
    lines = [f"validation triage: {verdict} ({', '.join(kinds)})"]
    if runtime_paths:
        lines.append(
            f"  runtime surface: {len(runtime_paths)} path(s), e.g. {', '.join(runtime_paths[:3])}"
        )
    lines.append(
        f"  target: {target} — {basis}" if target else f"  no auto target: {blocker}"
    )
    if not required:
        lines.append(
            "validation not applicable: no runtime surface changed "
            f"({', '.join(kinds)}); a static-only review is complete here, not deficient"
        )
    else:
        lines.append(
            f"validation REQUIRED: {blocker or 'this review runs nothing'}. Read the CI runs at "
            "this head (K5) and the PR's own numbers; name what ran, or report the gap. A "
            "missing test target is a finding about the PR only if the changed path is "
            "EXECUTED at run time: this triage counts every build and product path "
            "(_atom_triage.kind) as runtime surface, and a tuned-config table, a tuner input "
            "CSV or a codegen manifest is read and looked up, never executed. Establish which."
        )
    return facts, lines


def main(argv):
    """validation <scope.json> <out json>."""
    if len(argv) != 3 or argv[0] != "validation":
        print(main.__doc__, file=sys.stderr)
        return 2
    _panel.git_stdio()
    scope_path, out_path = argv[1:]
    files = json.loads(pathlib.Path(scope_path).read_text(encoding="utf-8")).get(
        "files"
    )
    facts, lines = validation(files)
    _panel.write_json(out_path, facts)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
