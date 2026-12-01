# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Report how long each unit test and each test file took, from pytest's JUnit
reports.

Writes the full table (every file, then every test, slowest first) to --out,
and the slowest files and tests as markdown to stdout and to --summary (a
job's $GITHUB_STEP_SUMMARY); with --file-durations-json, each test file's
seconds, the table the CI shards split the suite by
(tests/unit_test_file_durations.json), from --file-durations-reports when
given (the shards' own reports: a file another job runs, skipped in the
shards, would otherwise carry that job's time), else from every report. A
test's time is pytest's: setup, call
and teardown; a run's is the report's own (collection included), so the two
differ by what no test accounts for.

Usage:
    unit_test_durations.py REPORT.xml [REPORT.xml ...] --out FILE
        [--summary FILE] [--top N] [--root DIR] [--file-durations-json FILE]
        [--file-durations-reports REPORT.xml [REPORT.xml ...]]
"""

import argparse
import json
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


@dataclass(frozen=True)
class Durations:
    tests: list[TestTime]  # slowest first
    files: list[FileTime]  # slowest first
    run_seconds: float  # the pytest runs', collection included
    missing: list[str]  # reports not produced


def split_classname(dotted: str, root: Path) -> tuple[str, list[str]]:
    """The test file a JUnit classname names, its longest dotted prefix that
    is a .py file under root, and the classes after it. The dotted name itself
    and no classes when no prefix is a file."""
    parts = dotted.split(".")
    for end in range(len(parts), 0, -1):
        path = Path(*parts[:end]).with_suffix(".py")
        if (root / path).is_file():
            return path.as_posix(), parts[end:]
    return dotted, []


def read_report(report: Path, root: Path) -> tuple[list[TestTime], float]:
    """A report's tests, each named as pytest names it (file::Class::test),
    and the time its runs took."""
    tree = ET.parse(report).getroot()
    times = []
    for case in tree.iter("testcase"):
        classname = case.get("classname", "")
        name = case.get("name", "")
        seconds = float(case.get("time") or 0.0)
        if not classname:
            # A module skipped or failed at collection: its dotted module
            # path is the name.
            file, _ = split_classname(name, root)
            times.append(TestTime(file, file, seconds))
            continue
        file, classes = split_classname(classname, root)
        times.append(TestTime(file, "::".join([file, *classes, name]), seconds))
    run_seconds = sum(float(s.get("time") or 0.0) for s in tree.iter("testsuite"))
    return times, run_seconds


def by_file(tests: list[TestTime]) -> list[FileTime]:
    seconds: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for test in tests:
        seconds[test.file] += test.seconds
        counts[test.file] += 1
    files = [FileTime(f, seconds[f], counts[f]) for f in seconds]
    return sorted(files, key=lambda f: (-f.seconds, f.file))


def read_reports(reports: list[Path], root: Path) -> Durations:
    # A report is missing when its step did not run (an earlier step
    # failed); the others are still reported, and the missing one named.
    tests, run_seconds = [], 0.0
    for report in reports:
        if report.is_file():
            report_tests, report_seconds = read_report(report, root)
            tests += report_tests
            run_seconds += report_seconds
    tests.sort(key=lambda t: (-t.seconds, t.test_id))
    missing = [str(r) for r in reports if not r.is_file()]
    return Durations(tests, by_file(tests), run_seconds, missing)


def headline(d: Durations) -> str:
    test_seconds = sum(t.seconds for t in d.tests)
    return (
        f"{len(d.tests)} tests in {len(d.files)} files: {test_seconds:.1f} s in "
        f"the tests, {d.run_seconds:.1f} s for the pytest runs (collection "
        "included)"
    )


def full_table(d: Durations) -> str:
    lines = [headline(d)]
    lines += [f"report not produced: {m}" for m in d.missing]
    lines += ["", "seconds  tests  file"]
    lines += [f"{f.seconds:8.2f} {f.tests:6d}  {f.file}" for f in d.files]
    lines += ["", "seconds  test"]
    lines += [f"{t.seconds:8.3f}  {t.test_id}" for t in d.tests]
    return "\n".join(lines) + "\n"


def markdown_summary(d: Durations, top: int) -> str:
    lines = [
        "### Unit test durations",
        "",
        f"{headline(d)}.",
        "The full table is in the `unit-test-report` artifact.",
    ]
    lines += [f"- report not produced: `{m}`" for m in d.missing]
    lines += ["", f"Slowest {top} files:", "", "| s | tests | file |", "|--:|--:|---|"]
    lines += [f"| {f.seconds:.1f} | {f.tests} | `{f.file}` |" for f in d.files[:top]]
    lines += ["", f"Slowest {top} tests:", "", "| s | test |", "|--:|---|"]
    lines += [f"| {t.seconds:.2f} | `{t.test_id}` |" for t in d.tests[:top]]
    return "\n".join(lines) + "\n"


def file_durations_json(d: Durations) -> str:
    """Each test file's seconds, the table tests/unit_test_shard.py splits
    the suite by (tests/unit_test_file_durations.json)."""
    seconds = {f.file: round(f.seconds, 2) for f in d.files if f.file.endswith(".py")}
    return json.dumps(dict(sorted(seconds.items())), indent=1) + "\n"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--file-durations-json", type=Path)
    parser.add_argument("--file-durations-reports", nargs="+", type=Path)
    args = parser.parse_args(argv)

    durations = read_reports(args.reports, args.root)
    args.out.write_text(full_table(durations), encoding="utf-8")
    if args.file_durations_json:
        table_durations = (
            read_reports(args.file_durations_reports, args.root)
            if args.file_durations_reports
            else durations
        )
        args.file_durations_json.write_text(
            file_durations_json(table_durations), encoding="utf-8"
        )
    summary = markdown_summary(durations, args.top)
    # In the step's log, and on the job's summary page.
    print(summary, end="")
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as step_summary:
            step_summary.write(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
