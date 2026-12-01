# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Report how long each unit test and each test file took, from pytest's JUnit
reports.

Writes the full table (every file, then every test, slowest first) to --out,
and the slowest files and tests as markdown to --summary (a job's
$GITHUB_STEP_SUMMARY). A test's time is pytest's: setup, call and teardown.

Usage:
    unit_test_durations.py REPORT.xml [REPORT.xml ...] --out FILE
        [--summary FILE] [--top N] [--root DIR]
"""

import argparse
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TestTime:
    file: str
    test_id: str
    seconds: float


@dataclass(frozen=True)
class FileTime:
    file: str
    seconds: float
    tests: int


def module_file(dotted: str, root: Path) -> str:
    """The test file a JUnit classname names: its longest dotted prefix that is
    a .py file under root (the rest is a class). The dotted name itself when
    none is."""
    parts = dotted.split(".")
    for end in range(len(parts), 0, -1):
        path = Path(*parts[:end]).with_suffix(".py")
        if (root / path).is_file():
            return path.as_posix()
    return dotted


def read_report(report: Path, root: Path) -> list[TestTime]:
    times = []
    for case in ET.parse(report).getroot().iter("testcase"):
        classname = case.get("classname", "")
        name = case.get("name", "")
        # A module skipped or failed at collection has no classname; its
        # dotted module path is the name.
        file = module_file(classname or name, root)
        test_id = f"{file}::{name}" if classname else file
        times.append(TestTime(file, test_id, float(case.get("time") or 0.0)))
    return times


def by_file(tests: list[TestTime]) -> list[FileTime]:
    seconds: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for test in tests:
        seconds[test.file] += test.seconds
        counts[test.file] += 1
    files = [FileTime(f, seconds[f], counts[f]) for f in seconds]
    return sorted(files, key=lambda f: (-f.seconds, f.file))


def slowest_first(tests: list[TestTime]) -> list[TestTime]:
    return sorted(tests, key=lambda t: (-t.seconds, t.test_id))


def full_table(files: list[FileTime], tests: list[TestTime], missing: list[str]) -> str:
    total = sum(f.seconds for f in files)
    lines = [f"{len(tests)} tests in {len(files)} files, {total:.1f} s in total"]
    lines += [f"report not produced: {m}" for m in missing]
    lines += ["", "seconds  tests  file"]
    lines += [f"{f.seconds:8.2f} {f.tests:6d}  {f.file}" for f in files]
    lines += ["", "seconds  test"]
    lines += [f"{t.seconds:8.3f}  {t.test_id}" for t in tests]
    return "\n".join(lines) + "\n"


def markdown_summary(
    files: list[FileTime], tests: list[TestTime], missing: list[str], top: int
) -> str:
    total = sum(f.seconds for f in files)
    lines = [
        "### Unit test durations",
        "",
        f"{len(tests)} tests in {len(files)} files, {total:.1f} s in total.",
        "The full table is in the `unit-test-report` artifact.",
    ]
    lines += [f"- report not produced: `{m}`" for m in missing]
    lines += ["", f"Slowest {top} files:", "", "| s | tests | file |", "|--:|--:|---|"]
    lines += [f"| {f.seconds:.1f} | {f.tests} | `{f.file}` |" for f in files[:top]]
    lines += ["", f"Slowest {top} tests:", "", "| s | test |", "|--:|---|"]
    lines += [f"| {t.seconds:.2f} | `{t.test_id}` |" for t in tests[:top]]
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)

    # A report is missing when its step did not run (an earlier step
    # failed); the others are still reported, and the missing one named.
    present = [r for r in args.reports if r.is_file()]
    missing = [str(r) for r in args.reports if not r.is_file()]
    tests = slowest_first([t for r in present for t in read_report(r, args.root)])
    files = by_file(tests)

    args.out.write_text(full_table(files, tests, missing), encoding="utf-8")
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as summary:
            summary.write(markdown_summary(files, tests, missing, args.top))
    for m in missing:
        print(f"report not produced: {m}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
