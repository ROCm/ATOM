# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM's additions to triage.py (vendored, lint-exempt), which calls them, and the
validation triage fetch.sh runs (`python3 _atom_triage.py validation ...`).

One classifier, `kind(path)`: prose, test, build or product. Every reader of a PR's
paths in this skill's triage asks it -- triage.py's families, depth and K family, and
the validation triage (runtime = build or product).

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

K1 K2 go to every PR, K5 K8 to every PR that changes code, and K3 K4 K6 K7 K9 K10 to
every PR that changes product code; the reviewer decides whether each one applies.
triage.py emits the families (its `hit` lines are what MAPPING.md is generated from)
and asks this module only whether each condition holds, for rules.txt's `depth:` line,
and to write the same facts as rules.json.
"""

import fnmatch
import json
import pathlib
import re
import subprocess
import sys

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


def _named(path, names, patterns):
    name = pathlib.PurePosixPath(path).name
    return name in names or any(fnmatch.fnmatchcase(name, p) for p in patterns)


def is_prose(path):
    """On the allowlist above. Prose quotes the tokens it is about; triage.py's
    content scan skips it."""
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


def kind(path):
    """'prose', 'test', 'build' or 'product' (see above), in that order of precedence."""
    if is_prose(path):
        return "prose"
    if is_test(path):
        return "test"
    if is_build(path):
        return "build"
    return "product"


def text_only(paths):
    """True for a non-empty diff with no code file in it."""
    return bool(paths) and all(kind(p) == "prose" for p in paths)


def changes_product_code(paths):
    return any(kind(p) == "product" for p in paths)


def depth(files, families):
    """(Quick | Standard | Deep, why), for rules.txt's `depth:` line and rules.json.

    Deep wins over Quick: a docs-only or tests-only diff over DEEP_ADDED lines is
    read whole like any other."""
    added = sum(f["added"] for f in files.values())
    names = {name for name, _ in families}
    deep = sorted(n for n in names if n in DEEP_FAMILIES or n.startswith(DEEP_PREFIX))
    if deep:
        return "Deep", ", ".join(deep)
    if added > DEEP_ADDED:
        return "Deep", f"{added} added lines (over {DEEP_ADDED})"
    if not changes_product_code(files):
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
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1)
        fh.write("\n")


# ---------------------------------------------------------------- validation triage
# Whether this PR needs runtime evidence at all, and if so, what could carry it: decided
# here, executable, for the same reason the D9 scan runs in fetch.sh -- a judgement the
# checklist asks for mid-review is a judgement that does not get made, and a verdict line
# with two states reported a README fix as the same "NOT RUN" as an unvalidated kernel
# rewrite. This review runs none: a run the reviewer READS -- a CI job at this head, the
# numbers the PR posts -- is the evidence, and a required run nobody made is a gap in it.
RUNTIME = ("build", "product")
# The PR's own words for a performance change: only which of two reports to give.
PERF_WORDS = (
    "perf",
    "optimiz",
    "optimis",
    "faster",
    "speedup",
    "speed-up",
    "latency",
    "throughput",
    "tflops",
    "fuse",
    "regression",
    "us/",
    "µs",
)


def is_candidate_target(path):
    """A test file under tests/ (ATOM's tree is flat there), benchmarks excluded."""
    name = pathlib.PurePosixPath(path).name
    return (
        path.startswith("tests/")
        and "/benchmarks/" not in f"/{path}"
        and name.startswith("test_")
        and name.endswith(".py")
    )


def reached_tests(project_root, paths):
    """The existing tests that import a changed atom/ module (scripts/affected_tests.py,
    ATOM's own), or [] when it cannot run here, which it says."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "scripts"))
    try:
        import affected_tests

        reached, _hubs = affected_tests.affected_tests(
            pathlib.Path(project_root), paths, 30
        )
    except (ImportError, OSError, ValueError, re.error) as exc:
        print(
            f"note: affected_tests unavailable ({exc}); target selection falls back",
            file=sys.stderr,
        )
        return []
    return [r for r in reached if is_candidate_target(r)]


def pick_target(required, paths, added, project_root):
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
    reached = reached_tests(project_root, paths)
    if len(reached) == 1:
        return (
            reached[0],
            (
                "no test in this PR, but one existing test imports the changed module "
                "(scripts/affected_tests.py)"
            ),
            None,
        )
    if reached:
        return (
            None,
            None,
            (
                f"the PR ships no test, and {len(reached)} existing tests reach the changed "
                "module; name the target explicitly rather than letting the tool pick"
            ),
        )
    return (
        None,
        None,
        (
            "the PR changes runtime code, ships no test target, and no existing test "
            "imports the changed module"
        ),
    )


def perf_command(project_root, head_sha, path):
    """(command, why) for the target's benchmark entry point at the PR's head, or (None,
    why). Keep in step with perf_detect() in validate-atom-pr/validate_pr.sh."""
    shown = subprocess.run(
        ["git", "-C", str(project_root), "show", f"{head_sha}:{path}"],
        capture_output=True,
        check=False,
    )
    text = shown.stdout.decode("utf-8", "replace") if shown.returncode == 0 else ""
    if not text:
        return None, "the target's contents could not be read"
    if "--scenario" in text and "bench" in text:
        return f"python3 {path} --scenario bench", "target exposes --scenario bench"
    if "perftest" in text or "@benchmark" in text:
        return f"python3 {path}", "target uses the perftest/@benchmark harness"
    return None, (
        "target exposes no benchmark entry point "
        "(no --scenario bench, no perftest/@benchmark harness)"
    )


def validation(meta, files, project_root, head_sha):
    """(validation_requirement.json's facts, validation.txt's lines). `files` is
    scope.json's (git's list), None when git could not name them: then the requirement
    is decided as for runtime code."""
    paths = sorted(files or ())
    kinds = sorted({kind(p) for p in paths})
    runtime_paths = [p for p in paths if kind(p) in RUNTIME]
    required = bool(runtime_paths) or files is None
    added = {p for p, c in (files or {}).items() if c["status"] == "A"}
    target, basis, blocker = pick_target(required, paths, added, project_root)
    blurb = f"{meta.get('title', '')}\n{meta.get('body', '') or ''}".lower()
    perf_claimed = any(w in blurb for w in PERF_WORDS)
    perf_cmd = None
    if target:
        perf_cmd, perf_reason = perf_command(project_root, head_sha, target)
    elif required:
        perf_reason = (
            f"no perf target for the same reason there is no test target: {blocker}"
        )
    else:
        perf_reason = "no runtime surface changed"
    facts = {
        "required": required,
        "families": kinds,
        "runtime_paths": runtime_paths[:20],
        "runtime_path_count": len(runtime_paths),
        "target": target,
        "target_basis": basis,
        "candidates": sorted(p for p in paths if is_candidate_target(p)),
        "blocking_reason": blocker,
        "perf_required": required,
        "perf_claimed": perf_claimed,
        "perf_command": perf_cmd,
        "perf_basis": perf_reason,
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
    lines.append(
        f"perf triage: {verdict}"
        + (" (PR claims perf)" if perf_claimed else " (no perf claim)")
    )
    if perf_cmd:
        lines += [
            f"  harness: {perf_reason}",
            "  this review runs nothing. With no posted numbers for both sides, ask the author",
            f"  for ONE same-node A/B of `{perf_cmd}`, base and head back to back on one GPU --",
            "  head alone only reproduces the PR's own comparison and cannot show a regression.",
        ]
    else:
        lines.append(f"  no perf run possible: {perf_reason}")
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
    """validation <pr_meta.json> <scope.json> <out json> <project root> <head sha>."""
    if len(argv) != 6 or argv[0] != "validation":
        print(main.__doc__, file=sys.stderr)
        return 2
    meta_path, scope_path, out_path, root, head = argv[1:]
    meta = json.loads(pathlib.Path(meta_path).read_text(encoding="utf-8"))
    files = json.loads(pathlib.Path(scope_path).read_text(encoding="utf-8")).get(
        "files"
    )
    facts, lines = validation(meta, files, root, head)
    pathlib.Path(out_path).write_text(
        json.dumps(facts, indent=2) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
