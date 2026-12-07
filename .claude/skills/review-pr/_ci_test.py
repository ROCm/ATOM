# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""fetch.sh's CI evidence (_fetch_lib.sh ci_evidence, _ci.py), run as fetch.sh runs it,
with `gh` a stub answering GitHub's JSON from a table and logging every call: what lands
in WORK/ci, read-only, and what its manifest says -- a completed run's JUnit report and
failed job's log, a run in progress, no run, an artifact too large, a zip that unpacks
too large, a log longer than its bound, a log GitHub no longer has, a listing that fails,
and a replay's runs as of its cutoff. None of them fails the fetch."""

import errno
import io
import json
import os
import pathlib
import struct
import subprocess
import sys
import warnings
import zipfile

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _ci

REPO, HEAD = "x/y", "a" * 40
RUNS = f"repos/{REPO}/actions/runs?head_sha={HEAD}&per_page=100"
JUNIT = b'<testsuite><testcase name="test_new"/></testsuite>'

# The stub: `gh <args...>` answers the table entry of its last argument, the endpoint
# (`body` bytes on stdout, or `exit` with `stderr`), and appends its argv to calls.jsonl.
STUB = """#!/usr/bin/env python3
import json, os, sys
table = os.environ["CI_STUB"]
with open(os.path.join(table, "calls.jsonl"), "a") as fh:
    fh.write(json.dumps(sys.argv[1:]) + "\\n")
entry = json.load(open(os.path.join(table, "table.json"))).get(sys.argv[-1])
if entry is None:
    sys.stderr.write("gh: Not Found (HTTP 404)\\n"); sys.exit(1)
if "exit" in entry:
    sys.stderr.write(entry["stderr"] + "\\n"); sys.exit(entry["exit"])
sys.stdout.buffer.write(open(os.path.join(table, entry["body"]), "rb").read())
"""


class GitHub:
    """The stub's table, built per test."""

    def __init__(self, root):
        self.root = root
        self.table = {}

    def answer(self, endpoint, body):
        name = f"body{len(self.table)}"
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        (self.root / name).write_bytes(data)
        self.table[endpoint] = {"body": name}

    def fail(self, endpoint, code, stderr):
        self.table[endpoint] = {"exit": code, "stderr": stderr}

    def runs(self, *runs):
        self.answer(RUNS, [{"total_count": len(runs), "workflow_runs": list(runs)}])

    def calls(self):
        path = self.root / "calls.jsonl"
        if not path.exists():
            return []
        return [json.loads(l) for l in path.read_text().splitlines()]


@pytest.fixture
def gh(tmp_path):
    root = tmp_path / "gh"
    (root / "bin").mkdir(parents=True)
    (root / "bin" / "gh").write_text(STUB)
    (root / "bin" / "gh").chmod(0o755)
    return GitHub(root)


def run(run_id, minute, path=_ci.WORKFLOW, status="completed", conclusion="success"):
    return {
        "id": run_id,
        "name": pathlib.Path(path).stem,
        "path": path,
        "event": "pull_request",
        "run_attempt": 1,
        "status": status,
        "conclusion": conclusion if status == "completed" else None,
        "updated_at": f"2026-12-01T10:{minute:02d}:00Z",
    }


def zipped(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()


def artifact(gh, run_id, blob, size=None, name="unit-test-report", aid=None):
    aid = aid or run_id * 10
    gh.answer(
        f"repos/{REPO}/actions/runs/{run_id}/artifacts?per_page=100",
        [
            {
                "artifacts": [
                    {
                        "id": aid,
                        "name": name,
                        "expired": False,
                        "size_in_bytes": len(blob) if size is None else size,
                    }
                ]
            }
        ],
    )
    gh.answer(f"repos/{REPO}/actions/artifacts/{aid}/zip", blob)


def jobs(gh, run_id, *jobs_):
    gh.answer(
        f"repos/{REPO}/actions/runs/{run_id}/jobs?per_page=100", [{"jobs": list(jobs_)}]
    )


def fetch(gh, tmp_path, as_of=None):
    """ci_evidence as fetch.sh calls it; (its exit code and output, the manifest or None,
    WORK)."""
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    meta = {"headRefOid": HEAD}
    if as_of:
        meta["asOf"] = {"cutoff": as_of}
    (work / "pr_meta.json").write_text(json.dumps(meta))
    (gh.root / "table.json").write_text(json.dumps(gh.table))
    env = dict(
        os.environ,
        PATH=f"{gh.root / 'bin'}:{os.environ['PATH']}",
        CI_STUB=str(gh.root),
        WORK=str(work),
        SKILLS_ROOT=str(HERE.parent),
        REPO=REPO,
        HEAD_SHA=HEAD,
    )
    proc = subprocess.run(
        ["bash", "-c", f'. "{HERE}/_fetch_lib.sh"; ci_evidence'],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    path = work / _ci.CI_DIR / _ci.MANIFEST
    manifest = json.loads(path.read_text()) if path.exists() else None
    return proc, manifest, work


def test_a_completed_runs_junit_report_and_failed_jobs_log_land_in_ci(gh, tmp_path):
    """(Read-only to the agents: their sandboxes bind WORK/ci so, _panel_test.sh's
    escape case.)"""
    gh.runs(
        run(1, 5),
        run(2, 6, path=".github/workflows/atom-test.yaml", conclusion="failure"),
    )
    artifact(gh, 1, zipped({"shard-1/report.xml": JUNIT}))
    jobs(gh, 1, {"id": 11, "name": "unit", "conclusion": "success"})
    jobs(
        gh,
        2,
        {"id": 21, "name": "gpu", "conclusion": "failure"},
        {"id": 22, "name": "lint", "conclusion": "success"},
    )
    gh.answer(f"repos/{REPO}/actions/jobs/21/logs", b"step 3 failed: AssertionError\n")
    proc, manifest, work = fetch(gh, tmp_path)
    assert proc.returncode == 0, proc.stderr
    ci = work / _ci.CI_DIR
    first, second = manifest["runs"]
    assert first["conclusion"] == "success" and first["path"] == _ci.WORKFLOW
    assert first["artifacts"] == [
        {"name": "unit-test-report", "files": ["1/unit-test-report/shard-1/report.xml"]}
    ]
    assert (ci / "1/unit-test-report/shard-1/report.xml").read_bytes() == JUNIT
    assert first["failed_jobs"] == []
    # Only K5's workflow's artifacts are fetched; every run's failed jobs' logs are.
    assert "artifacts" not in second
    assert second["failed_jobs"] == [
        {
            "id": 21,
            "name": "gpu",
            "conclusion": "failure",
            "log": "2/jobs/21.log",
            "truncated": False,
        }
    ]
    assert (ci / "2/jobs/21.log").read_bytes() == b"step 3 failed: AssertionError\n"
    assert not any("jobs/22" in c[-1] for c in gh.calls())
    assert "2 run(s) at the head, 2 completed, 0 not" in proc.stdout


def test_a_run_in_progress_is_listed_as_such_and_nothing_of_it_is_fetched(gh, tmp_path):
    gh.runs(run(3, 1, status="in_progress"))
    proc, manifest, _ = fetch(gh, tmp_path)
    assert proc.returncode == 0
    (entry,) = manifest["runs"]
    assert entry["not_available"].startswith("in progress (in_progress)")
    assert "conclusion" not in entry and "artifacts" not in entry
    assert [c[-1] for c in gh.calls()] == [RUNS]


def test_no_run_at_the_head_is_an_empty_list(gh, tmp_path):
    gh.runs()
    proc, manifest, _ = fetch(gh, tmp_path)
    assert proc.returncode == 0
    assert manifest["runs"] == [] and "not_available" not in manifest


def test_runs_that_cannot_be_listed_are_said_and_fail_nothing(gh, tmp_path):
    gh.fail(RUNS, 1, "gh: Bad credentials (HTTP 401)")
    proc, manifest, _ = fetch(gh, tmp_path)
    assert proc.returncode == 0
    assert manifest["not_available"] == (
        "the head's runs were not listed: gh exited 1: gh: Bad credentials (HTTP 401)"
    )


def test_an_artifact_past_its_bound_is_not_downloaded(gh, tmp_path):
    gh.runs(run(4, 1))
    artifact(gh, 4, b"zip", size=_ci.MAX_ZIP + 1)
    jobs(gh, 4)
    proc, manifest, _ = fetch(gh, tmp_path)
    assert proc.returncode == 0
    (art,) = manifest["runs"][0]["artifacts"]
    assert art["not_available"] == f"{_ci.MAX_ZIP + 1} bytes, more than {_ci.MAX_ZIP}"
    assert not any(c[-1].endswith("/zip") for c in gh.calls())


def test_a_zip_that_unpacks_past_its_bound_is_not_unpacked(gh, tmp_path):
    gh.runs(run(5, 1))
    artifact(gh, 5, zipped({"big.xml": b"\0" * (_ci.MAX_UNPACKED + 1)}))
    jobs(gh, 5)
    proc, manifest, work = fetch(gh, tmp_path)
    assert proc.returncode == 0
    (art,) = manifest["runs"][0]["artifacts"]
    assert art["not_available"].startswith(f"unpacks to {_ci.MAX_UNPACKED + 1} bytes")
    assert not (work / _ci.CI_DIR / "5" / "unit-test-report").exists()


def test_a_log_past_its_bound_keeps_its_end_and_a_gone_log_is_said(gh, tmp_path):
    gh.runs(run(6, 1, path=".github/workflows/atom-test.yaml", conclusion="failure"))
    jobs(
        gh,
        6,
        {"id": 61, "name": "a", "conclusion": "failure"},
        {"id": 62, "name": "b", "conclusion": "timed_out"},
    )
    long = b"x" * _ci.MAX_LOG + b"the end\n"
    gh.answer(f"repos/{REPO}/actions/jobs/61/logs", long)
    gh.fail(f"repos/{REPO}/actions/jobs/62/logs", 1, "gh: Gone (HTTP 410)")
    proc, manifest, work = fetch(gh, tmp_path)
    assert proc.returncode == 0
    one, two = manifest["runs"][0]["failed_jobs"]
    assert one["truncated"] is True
    kept = (work / _ci.CI_DIR / one["log"]).read_bytes()
    assert len(kept) == _ci.MAX_LOG and kept == long[-_ci.MAX_LOG :]
    assert two["not_available"] == "gh exited 1: gh: Gone (HTTP 410)"


def test_a_replay_keeps_only_the_runs_updated_by_its_cutoff(gh, tmp_path):
    """Runs GitHub last updated after the cutoff are counted, never listed or fetched."""
    gh.runs(run(7, 10), run(8, 30))
    artifact(gh, 7, zipped({"r.xml": JUNIT}))
    jobs(gh, 7)
    proc, manifest, _ = fetch(gh, tmp_path, as_of="2026-12-01T10:20:00+00:00")
    assert proc.returncode == 0
    assert [r["id"] for r in manifest["runs"]] == [7]
    assert manifest["withheld_after_as_of"] == 1
    assert not any("/runs/8/" in c[-1] for c in gh.calls())
    assert "1 updated after '2026-12-01T10:20:00+00:00' withheld" in proc.stdout


def test_a_fetch_that_writes_no_manifest_still_fails_nothing(gh, tmp_path):
    gh.runs()
    (gh.root / "table.json").write_text("{}")
    work = tmp_path / "work"
    work.mkdir()
    env = dict(
        os.environ,
        PATH=f"{gh.root / 'bin'}:{os.environ['PATH']}",
        CI_STUB=str(gh.root),
        WORK=str(work),
        SKILLS_ROOT=str(HERE.parent),
        REPO=REPO,
        HEAD_SHA=HEAD,
    )
    proc = subprocess.run(
        ["bash", "-c", f'set -e; . "{HERE}/_fetch_lib.sh"; ci_evidence'],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "the agents find no CI manifest" in proc.stderr


# ---- HOSTILE_SWEEPS I: the filesystem refuses, and each refusal costs its piece alone


def lying_zip():
    """A zip whose headers say 10 bytes for a member of 1 MiB: zipfile writes part of
    it, then finds the CRC wrong."""
    raw = bytearray(zipped({"r.xml": b"\0" * (1 << 20)}))
    struct.pack_into("<I", raw, 22, 10)
    central = raw.rfind(b"PK\x01\x02")
    struct.pack_into("<I", raw, central + 24, 10)
    return bytes(raw)


def zip_of(entries):
    """A zip of (name, bytes) in order, a name repeated as given."""
    buf = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # zipfile warns of the repeated name we write
        with zipfile.ZipFile(buf, "w") as zf:
            for name, data in entries:
                zf.writestr(name, data)
    return buf.getvalue()


@pytest.mark.parametrize(
    "blob, why",
    [
        (zip_of([("a", b"x"), ("a/b", b"y")]), "not unpacked: Not a directory"),
        (zip_of([("n" * 300 + ".xml", b"x")]), "not unpacked: File name too long"),
        (lying_zip(), "not a zip: Bad CRC-32 for file 'r.xml'"),
    ],
    ids=["a member a file and a directory", "a name too long", "a partial write"],
)
def test_an_artifact_the_filesystem_refuses_is_a_line_and_leaves_nothing(
    gh, tmp_path, blob, why
):
    """The artifact is not_available with the OS's or zipfile's reason, nothing of it
    (nor a temporary directory) is left in WORK/ci, and the run's failed job's log,
    the next piece, still lands."""
    gh.runs(run(12, 1, conclusion="failure"))
    artifact(gh, 12, blob)
    jobs(gh, 12, {"id": 121, "name": "unit", "conclusion": "failure"})
    gh.answer(f"repos/{REPO}/actions/jobs/121/logs", b"boom\n")
    proc, manifest, work = fetch(gh, tmp_path)
    assert proc.returncode == 0, proc.stderr
    (entry,) = manifest["runs"]
    assert entry["artifacts"] == [{"name": "unit-test-report", "not_available": why}]
    assert sorted(p.name for p in (work / _ci.CI_DIR / "12").iterdir()) == ["jobs"]
    assert entry["failed_jobs"][0]["log"] == "12/jobs/121.log"


def corrupt_zip(method):
    """A zip of a good member and a second whose compressed bytes are flipped, every
    member compressed with `method`."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=method) as zf:
        zf.writestr("ok.xml", b"<a/>" * 50)
        zf.writestr("bad.xml", b"hello world " * 200)
    raw = bytearray(buf.getvalue())
    start = raw.find(b"bad.xml") + len(b"bad.xml") + 4
    for k in range(start, start + 20):
        raw[k] ^= 0xFF
    return bytes(raw)


@pytest.mark.parametrize(
    "method", [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA], ids=["bzip2", "lzma"]
)
def test_a_member_neither_stored_nor_deflated_is_refused_before_extracting(
    gh, tmp_path, method
):
    """A corrupt bzip2 or lzma member: that artifact is not_available, nothing of it
    is left, the manifest is written, and the other run's artifact still lands."""
    gh.runs(run(15, 2), run(14, 1))
    artifact(gh, 14, corrupt_zip(method))
    jobs(gh, 14)
    artifact(gh, 15, zipped({"r.xml": b"<ok/>"}))
    jobs(gh, 15)
    proc, manifest, work = fetch(gh, tmp_path)
    assert proc.returncode == 0, proc.stderr
    by_id = {r["id"]: r for r in manifest["runs"]}
    assert by_id[14]["artifacts"] == [
        {
            "name": "unit-test-report",
            "not_available": f"'ok.xml' is compressed with method {method},"
            " which is not stored or deflate",
        }
    ]
    assert not (work / _ci.CI_DIR / "14").exists() or not any(
        (work / _ci.CI_DIR / "14").iterdir()
    )
    assert by_id[15]["artifacts"] == [
        {"name": "unit-test-report", "files": ["15/unit-test-report/r.xml"]}
    ]


def test_an_os_error_without_strerror_is_said_in_its_own_words(tmp_path, monkeypatch):
    """An OSError raised with no errno (strerror None) still says why."""

    def refuse(*_args, **_kwargs):
        raise OSError("refused by a library")

    monkeypatch.setattr(_ci.tempfile, "mkstemp", refuse)
    with pytest.raises(_ci.Unavailable, match="not written: refused by a library"):
        _ci.write_whole(tmp_path / "x", b"y")
    monkeypatch.setattr(_ci.tempfile, "mkdtemp", refuse)
    with pytest.raises(_ci.Unavailable, match="not unpacked: refused by a library"):
        _ci.unpack(zipped({"r.xml": b"x"}), tmp_path / "a", _ci.Budget(_ci.MAX_TOTAL))


def test_a_member_name_repeated_in_the_zip_is_listed_once(gh, tmp_path):
    gh.runs(run(13, 1))
    artifact(gh, 13, zip_of([("r.xml", b"one"), ("r.xml", b"two")]))
    jobs(gh, 13)
    _, manifest, work = fetch(gh, tmp_path)
    (art,) = manifest["runs"][0]["artifacts"]
    assert art == {"name": "unit-test-report", "files": ["13/unit-test-report/r.xml"]}
    assert (work / _ci.CI_DIR / "13/unit-test-report/r.xml").read_bytes() == b"two"


def test_artifacts_that_cannot_be_listed_keep_the_failed_jobs_logs(gh, tmp_path):
    gh.runs(run(14, 1, conclusion="failure"))
    gh.fail(f"repos/{REPO}/actions/runs/14/artifacts?per_page=100", 1, "gh: boom")
    jobs(gh, 14, {"id": 141, "name": "unit", "conclusion": "failure"})
    gh.answer(f"repos/{REPO}/actions/jobs/141/logs", b"boom\n")
    _, manifest, work = fetch(gh, tmp_path)
    (entry,) = manifest["runs"]
    assert entry["artifacts"] == [
        {
            "name": "unit-test-report",
            "not_available": "the run's artifacts were not listed: gh exited 1: gh: boom",
        }
    ]
    assert "not_available" not in entry
    assert (
        work / _ci.CI_DIR / entry["failed_jobs"][0]["log"]
    ).read_bytes() == b"boom\n"


def test_jobs_that_cannot_be_listed_keep_the_artifacts(gh, tmp_path):
    gh.runs(run(15, 1))
    artifact(gh, 15, zipped({"r.xml": JUNIT}))
    gh.fail(f"repos/{REPO}/actions/runs/15/jobs?per_page=100", 1, "gh: boom")
    _, manifest, _ = fetch(gh, tmp_path)
    (entry,) = manifest["runs"]
    assert entry["artifacts"][0]["files"] == ["15/unit-test-report/r.xml"]
    assert (
        entry["not_available"]
        == "the run's jobs were not listed: gh exited 1: gh: boom"
    )


def test_a_run_listed_twice_is_fetched_once(gh, tmp_path):
    """A page shifting under the listing repeats a run: one entry, its artifact once."""
    gh.runs(run(16, 1), run(16, 1))
    artifact(gh, 16, zipped({"r.xml": JUNIT}))
    jobs(gh, 16)
    proc, manifest, _ = fetch(gh, tmp_path)
    assert proc.returncode == 0
    (entry,) = manifest["runs"]
    assert entry["artifacts"][0]["files"] == ["16/unit-test-report/r.xml"]
    assert sum(c[-1].endswith("/zip") for c in gh.calls()) == 1


@pytest.mark.parametrize(
    "where, why",
    [
        ("jobs/1.log", "File exists"),  # jobs is a file, not the directory
        ("jobs/x/1.log", "Not a directory"),
        ("n" * 300 + ".log", "File name too long"),
    ],
)
def test_a_log_the_filesystem_refuses_is_unavailable_and_leaves_nothing(
    tmp_path, where, why
):
    (tmp_path / "jobs").write_text("a file where the directory goes")
    with pytest.raises(_ci.Unavailable, match=f"not written: {why}"):
        _ci.write_whole(tmp_path / where, b"log")
    assert os.listdir(tmp_path) == ["jobs"]
    assert (tmp_path / "jobs").read_text() == "a file where the directory goes"


def test_a_log_write_that_fails_part_way_leaves_nothing(tmp_path, monkeypatch):
    real = os.fdopen

    class Full:
        def __init__(self, fh):
            self.fh = fh

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.fh.close()

        def write(self, data):
            self.fh.write(data[:2])
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    monkeypatch.setattr(_ci.os, "fdopen", lambda fd, mode: Full(real(fd, mode)))
    path = tmp_path / "jobs" / "1.log"
    with pytest.raises(_ci.Unavailable, match="No space left on device"):
        _ci.write_whole(path, b"a long log")
    assert list((tmp_path / "jobs").iterdir()) == []


# ---- the bounds, each held


def test_what_a_zip_unpacks_to_takes_from_the_budget(tmp_path):
    """unpack's budget.take: a budget one byte short of the unpacked size refuses it,
    and nothing is left; one byte more is left over."""
    blob = zipped({"r.xml": JUNIT})
    with pytest.raises(_ci.Unavailable, match="budget is spent"):
        _ci.unpack(blob, tmp_path / "a" / "r", _ci.Budget(len(JUNIT) - 1))
    assert os.listdir(tmp_path / "a") == []
    budget = _ci.Budget(len(JUNIT) + 1)
    _ci.unpack(blob, tmp_path / "a" / "r", budget)
    assert budget.left == 1


def test_an_artifact_past_the_budget_is_not_downloaded(gh, tmp_path, monkeypatch):
    """artifacts' budget.take of the zip's size, before any download."""
    blob = zipped({"r.xml": JUNIT})
    artifact(gh, 17, blob)
    budget = _ci.Budget(len(blob) - 1)
    (gh.root / "table.json").write_text(json.dumps(gh.table))
    monkeypatch.setenv("PATH", f"{gh.root / 'bin'}:{os.environ['PATH']}")
    monkeypatch.setenv("CI_STUB", str(gh.root))
    (got,) = _ci.artifacts(REPO, run(17, 1), tmp_path / "17", budget)
    assert got["not_available"] == "the CI evidence budget is spent"
    assert not any(c[-1].endswith("/zip") for c in gh.calls())


def test_a_log_past_the_budget_is_not_written(gh, tmp_path, monkeypatch):
    """failed_logs' budget.take of the log's kept bytes."""
    jobs(gh, 18, {"id": 181, "name": "a", "conclusion": "failure"})
    gh.answer(f"repos/{REPO}/actions/jobs/181/logs", b"0123456789")
    (gh.root / "table.json").write_text(json.dumps(gh.table))
    monkeypatch.setenv("PATH", f"{gh.root / 'bin'}:{os.environ['PATH']}")
    monkeypatch.setenv("CI_STUB", str(gh.root))
    (got,) = _ci.failed_logs(REPO, run(18, 1), tmp_path / "18", _ci.Budget(9))
    assert got["not_available"] == "the CI evidence budget is spent"
    assert not (tmp_path / "18").exists()


def test_failed_jobs_past_the_cap_are_listed_and_not_fetched(gh, tmp_path):
    n = _ci.MAX_FAILED_JOBS + 1
    gh.runs(run(19, 1, path=".github/workflows/atom-test.yaml", conclusion="failure"))
    failed = [
        {"id": 1900 + k, "name": f"j{k}", "conclusion": "failure"} for k in range(n)
    ]
    jobs(gh, 19, *failed)
    for job in failed:
        gh.answer(f"repos/{REPO}/actions/jobs/{job['id']}/logs", b"x\n")
    _, manifest, _ = fetch(gh, tmp_path)
    got = manifest["runs"][0]["failed_jobs"]
    assert [("log" in j) for j in got] == [True] * (n - 1) + [False]
    assert (
        got[-1]["not_available"] == f"past the first {_ci.MAX_FAILED_JOBS} failed jobs"
    )
    assert not any(c[-1].endswith(f"/jobs/{1900 + n - 1}/logs") for c in gh.calls())


def test_a_replay_keeps_a_run_updated_at_its_cutoff_exactly(gh, tmp_path):
    gh.runs(run(20, 20))
    artifact(gh, 20, zipped({"r.xml": JUNIT}))
    jobs(gh, 20)
    _, manifest, _ = fetch(gh, tmp_path, as_of="2026-12-01T10:20:00Z")
    assert [r["id"] for r in manifest["runs"]] == [20]
    assert manifest["withheld_after_as_of"] == 0


@pytest.mark.parametrize("held", [{"cutoff": "yesterday"}, {"cutoff": ""}, {}, None, 5])
def test_a_replay_whose_cutoff_is_no_time_withholds_every_run(
    gh, tmp_path, monkeypatch, held
):
    """An asOf whose cutoff no time reads is still a replay: nothing after the head
    may reach it, so every run is withheld, never all shown as live."""
    gh.runs(run(21, 1), run(22, 2))
    work = tmp_path / "work"
    work.mkdir()
    (work / "pr_meta.json").write_text(json.dumps({"headRefOid": HEAD, "asOf": held}))
    (gh.root / "table.json").write_text(json.dumps(gh.table))
    monkeypatch.setenv("PATH", f"{gh.root / 'bin'}:{os.environ['PATH']}")
    monkeypatch.setenv("CI_STUB", str(gh.root))
    manifest = _ci.fetch(work, REPO, HEAD)
    assert manifest["runs"] == [] and manifest["withheld_after_as_of"] == 2
    assert manifest["as_of"] is not None
