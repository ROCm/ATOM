# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""fetch.sh's CI evidence (_fetch_lib.sh ci_evidence, _ci.py), run as fetch.sh runs it,
with `gh` a stub answering GitHub's JSON from a table and logging every call: what lands
in WORK/ci, read-only, and what its manifest says -- a completed run's JUnit report and
failed job's log, a run in progress, no run, an artifact too large, a zip that unpacks
too large, a log longer than its bound, a log GitHub no longer has, a listing that fails,
and a replay's runs as of its cutoff. None of them fails the fetch."""

import io
import json
import os
import pathlib
import subprocess
import sys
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
    assert "1 updated after 2026-12-01T10:20:00+00:00 withheld" in proc.stdout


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
