# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The unit-test durations report reads pytest's JUnit reports right."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / ".github/scripts/unit_test_durations.py"
spec = importlib.util.spec_from_file_location("unit_test_durations", SCRIPT)
durations = importlib.util.module_from_spec(spec)
spec.loader.exec_module(durations)

REPORT = """<?xml version="1.0" encoding="utf-8"?>
<testsuites name="pytest tests"><testsuite name="pytest" tests="5">
<testcase classname="" name="tests.sub.test_skipped" time="0.000">
  <skipped message="collection skipped">needs Triton</skipped></testcase>
<testcase classname="tests.test_a" name="test_fast" time="0.5" />
<testcase classname="tests.test_a" name="test_slow[1.5-x]" time="3.0" />
<testcase classname="tests.test_a.TestGroup" name="test_in_class" time="1.0" />
<testcase classname="tests.sub.test_b" name="test_b" time="2.0" />
</testsuite></testsuites>
"""


def _repo(tmp_path: Path) -> Path:
    for path in ("tests/test_a.py", "tests/sub/test_b.py", "tests/sub/test_skipped.py"):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("")
    (tmp_path / "unit-report.xml").write_text(REPORT)
    return tmp_path


def test_a_class_in_the_classname_maps_to_its_module_file(tmp_path):
    root = _repo(tmp_path)
    assert durations.module_file("tests.test_a.TestGroup", root) == "tests/test_a.py"
    assert durations.module_file("tests.sub.test_b", root) == "tests/sub/test_b.py"
    assert durations.module_file("tests.gone", root) == "tests.gone"


def test_files_sum_their_tests_slowest_first(tmp_path):
    root = _repo(tmp_path)
    tests = durations.slowest_first(
        durations.read_report(root / "unit-report.xml", root)
    )
    files = durations.by_file(tests)

    assert [(f.file, f.seconds, f.tests) for f in files] == [
        ("tests/test_a.py", 4.5, 3),
        ("tests/sub/test_b.py", 2.0, 1),
        ("tests/sub/test_skipped.py", 0.0, 1),
    ]
    assert [t.test_id for t in tests[:2]] == [
        "tests/test_a.py::test_slow[1.5-x]",
        "tests/sub/test_b.py::test_b",
    ]
    # A module skipped at collection is reported as its file.
    assert tests[-1].test_id == "tests/sub/test_skipped.py"


def test_main_writes_the_table_and_appends_the_summary(tmp_path):
    root = _repo(tmp_path)
    out = tmp_path / "durations.txt"
    summary = tmp_path / "summary.md"
    summary.write_text("earlier step\n")
    missing = tmp_path / "mla-k-copy-report.xml"

    code = durations.main(
        [
            str(root / "unit-report.xml"),
            str(missing),
            "--out",
            str(out),
            "--summary",
            str(summary),
            "--top",
            "1",
            "--root",
            str(root),
        ]
    )

    assert code == 0
    table = out.read_text()
    assert table.startswith("5 tests in 3 files, 6.5 s in total\n")
    assert f"report not produced: {missing}" in table
    assert "   3.000  tests/test_a.py::test_slow[1.5-x]" in table
    text = summary.read_text()
    assert text.startswith("earlier step\n### Unit test durations")
    assert "| 4.5 | 3 | `tests/test_a.py` |" in text
    assert "tests/sub/test_b.py" not in text  # only the top 1 of each
