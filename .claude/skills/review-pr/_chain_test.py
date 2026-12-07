# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A review's success chain on one WORK dir, end to end, with only GitHub and the model
outputs stubbed: a PR as fetch.sh leaves it (testdata/scoped_pr.py: a git repository,
_scope.record's scope.json, triage.py's rules), a finder's and a verifier's files as an
agent writes them, then the real `_panel.py union`, `seat` and `gate` as run_one.sh
calls them (gates.out its output), the real _collect.py, and _publish.py's decision and
payload over a fake GitHub: what is posted is the finding the gate passed, at the head
fetch.sh recorded, on its line."""

import json
import pathlib
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import _collect
import _panel
import _publish

PATH = "atom/model_ops/moe.py"
HEAD_TEXT = "".join(f"x{i} = {i}\n" for i in range(12))


def panel(*args):
    """`_panel.py <args>` as run_one.sh runs it: (exit code, its output)."""
    proc = subprocess.run(
        [sys.executable, str(HERE / "_panel.py"), *map(str, args)],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, proc.stdout + proc.stderr


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = data if isinstance(data, str) else json.dumps(data)
    path.write_text(text, encoding="utf-8")


def finder_outputs(work, d):
    """What a finder agent writes: its card, its steps (every rule the run derived
    answered, the one it fires backed by its finding) and one finding on a head line."""
    facts = json.loads((work / "rules.json").read_text(encoding="utf-8"))
    rules = facts["rules"]
    fire = rules[0]
    write(d / "card.json", {"what": "Adds x0..x11.", "validation": "N/A -- no runtime"})
    write(
        d / "steps.json",
        {
            "priors": {},
            "answers": {q: f"answer {q}" for q in _panel.ANSWERS},
            "diagnostic": {
                c: f"check {c}: opened {PATH}, clean" for c in _panel.CHECKS
            },
            "core_files": {
                p: {"tier": t, "status": "COVERED", "why": "read whole"}
                for p, t in facts["tiers"].items()
                if t != "TIER3"
            },
            "ledger": {
                r: {"verdict": "FIRE" if r == fire else "CLEAR", "why": f"read {PATH}"}
                for r in rules
            },
        },
    )
    row = {"file": PATH, "side": "head", "line": 3, "sev": "warn", "class": fire}
    row.update(problem="x2 is never read.", action="**Author must** drop it.")
    row.update(refutation=f"opened {PATH}; nothing reads x2.")
    write(d / "findings.jsonl", json.dumps(row) + "\n")


class GitHub:
    """The PR open, no review of the bot's yet."""

    def __init__(self):
        self.calls = []

    def api(self, path, method="GET", body=None):
        self.calls.append((method, path))
        return {"state": "open"} if path == "pulls/7" else None

    def pages(self, path):
        self.calls.append(("GET", path))
        return []


@pytest.fixture
def work(tmp_path):
    out = subprocess.run(
        [sys.executable, str(HERE / "testdata" / "scoped_pr.py"), tmp_path / "pr"]
        + [PATH, HEAD_TEXT],
        capture_output=True,
        text=True,
        check=True,
    )
    return pathlib.Path(out.stdout.strip())


def test_a_gated_finding_is_collected_and_planned_on_its_head_line(
    work, tmp_path, monkeypatch
):
    finder_outputs(work, work / "finder-1")
    rc, said = panel("union", work, "", work / "finder-1")
    assert rc == 0, said
    rc, seat = panel("seat", work, "v1")
    assert rc == 0, seat
    union = [json.loads(x) for x in (work / "union.jsonl").read_text().splitlines()]
    ballot = [{"id": r["id"], "vote": "SURVIVED", "why": "opened it"} for r in union]
    write(pathlib.Path(seat.strip()) / "ballot.jsonl", json.dumps(ballot[0]) + "\n")
    rc, gates = panel("gate", work, "v1")
    write(work / "gates.out", gates)
    assert rc == 0, gates

    reports = tmp_path / "reports"
    monkeypatch.setattr(_collect, "REPORTS", reports)
    monkeypatch.setattr(_publish, "REPORTS", reports)
    assert _collect.main([str(work)]) == 0
    report = reports / "PR-7"
    assert (report / "GATES.txt").read_text(encoding="utf-8") == gates

    gh = GitHub()
    monkeypatch.setattr(_publish, "_api", gh.api)
    monkeypatch.setattr(_publish, "_pages", gh.pages)
    assert _publish.decide("7") == ("POST", "postable")
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    v = _publish.verdict("7")
    plan = _publish.plan("7", v)
    assert plan["commit_id"] == meta["headRefOid"] and plan["event"] == "COMMENT"
    assert [(t["path"], t["line"]) for t in plan["threads"]] == [(PATH, 3)]
    assert _panel.code("x2 is never read.") in plan["threads"][0]["body"]
    assert ("GET", "pulls/7/reviews") in [(m, p.split("?")[0]) for m, p in gh.calls]
