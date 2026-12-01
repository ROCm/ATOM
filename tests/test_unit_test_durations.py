# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The unit-test durations report reads pytest's JUnit reports right."""

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / ".github/scripts/unit_test_durations.py"
spec = importlib.util.spec_from_file_location("unit_test_durations", SCRIPT)
durations = importlib.util.module_from_spec(spec)
spec.loader.exec_module(durations)

REPORT = """<?xml version="1.0" encoding="utf-8"?>
<testsuites name="pytest tests"><testsuite name="pytest" tests="6" time="7.25">
<testcase classname="" name="tests.sub.test_skipped" time="0.000">
  <skipped message="collection skipped">needs Triton</skipped></testcase>
<testcase classname="tests.test_a" name="test_fast" time="0.5" />
<testcase classname="tests.test_a" name="test_slow[1.5-x]" time="3.0" />
<testcase classname="tests.test_a.TestCache" name="test_update" time="0.75" />
<testcase classname="tests.test_a.TestThroughput" name="test_update" time="0.25" />
<testcase classname="tests.sub.test_b" name="test_b" time="2.0" />
</testsuite></testsuites>
"""


def _repo(tmp_path: Path) -> Path:
    for path in ("tests/test_a.py", "tests/sub/test_b.py", "tests/sub/test_skipped.py"):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("")
    (tmp_path / "unit-report.xml").write_text(REPORT)
    return tmp_path


def test_a_classname_splits_into_its_module_file_and_classes(tmp_path):
    root = _repo(tmp_path)
    split = durations.split_classname
    assert split("tests.test_a.TestCache", root) == ("tests/test_a.py", ["TestCache"])
    assert split("tests.sub.test_b", root) == ("tests/sub/test_b.py", [])
    assert split("tests.gone", root) == ("tests.gone", [])


def test_tests_are_named_as_pytest_names_them(tmp_path):
    root = _repo(tmp_path)
    tests, _ = durations.read_report(root / "unit-report.xml", root)
    ids = [t.test_id for t in tests]

    # The same method in two classes stays two tests.
    assert "tests/test_a.py::TestCache::test_update" in ids
    assert "tests/test_a.py::TestThroughput::test_update" in ids
    assert "tests/test_a.py::test_slow[1.5-x]" in ids
    # A module skipped at collection is reported as its file.
    assert "tests/sub/test_skipped.py" in ids
    assert len(set(ids)) == len(ids)


def test_files_sum_their_tests_slowest_first(tmp_path):
    root = _repo(tmp_path)
    d = durations.read_reports([root / "unit-report.xml"], root)

    assert [(f.file, f.seconds, f.tests) for f in d.files] == [
        ("tests/test_a.py", 4.5, 4),
        ("tests/sub/test_b.py", 2.0, 1),
        ("tests/sub/test_skipped.py", 0.0, 1),
    ]
    assert [t.test_id for t in d.tests[:2]] == [
        "tests/test_a.py::test_slow[1.5-x]",
        "tests/sub/test_b.py::test_b",
    ]
    # The run's own time, collection included, apart from the tests'.
    assert d.run_seconds == 7.25


def test_main_writes_the_table_and_prints_and_appends_the_summary(tmp_path, capsys):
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
    assert table.startswith(
        "6 tests in 3 files: 6.5 s in the tests, 7.2 s for the pytest runs "
        "(collection included)\n"
    )
    assert f"report not produced: {missing}" in table
    assert "   3.000  tests/test_a.py::test_slow[1.5-x]" in table
    printed = capsys.readouterr().out
    assert printed.startswith("### Unit test durations")
    assert summary.read_text() == "earlier step\n" + printed
    assert "| 4.5 | 4 | `tests/test_a.py` |" in printed
    assert "tests/sub/test_b.py" not in printed  # only the top 1 of each


def test_the_file_durations_table_is_what_the_shards_read(tmp_path):
    root = _repo(tmp_path)
    table = tmp_path / "unit_test_file_durations.json"

    durations.main(
        [
            str(root / "unit-report.xml"),
            "--out",
            str(tmp_path / "durations.txt"),
            "--file-durations-json",
            str(table),
            "--root",
            str(root),
        ]
    )

    assert json.loads(table.read_text()) == {
        "tests/sub/test_b.py": 2.0,
        "tests/sub/test_skipped.py": 0.0,
        "tests/test_a.py": 4.5,
    }


def test_the_file_durations_table_reads_only_the_reports_named_for_it(tmp_path):
    root = _repo(tmp_path)
    other = tmp_path / "unit-report-mla-k-copy.xml"
    other.write_text(
        '<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite time="9.0">'
        '<testcase classname="tests.sub.test_skipped" name="test_k" time="9.0" />'
        "</testsuite></testsuites>"
    )
    out = tmp_path / "durations.txt"
    table = tmp_path / "unit_test_file_durations.json"

    durations.main(
        [
            str(root / "unit-report.xml"),
            str(other),
            "--out",
            str(out),
            "--file-durations-json",
            str(table),
            "--file-durations-reports",
            str(root / "unit-report.xml"),
            "--root",
            str(root),
        ]
    )

    # the full table covers both reports; the shards' table only the one named
    assert "tests/sub/test_skipped.py::test_k" in out.read_text()
    assert json.loads(table.read_text())["tests/sub/test_skipped.py"] == 0.0
