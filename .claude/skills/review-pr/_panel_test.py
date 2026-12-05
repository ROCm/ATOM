# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The panel on files written by hand: what the union keeps, what the vote posts,
and the card and Review line the gate writes from them."""

import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _panel

CARD = {
    "what": "Moves the X gate to load time.",
    "validation": "Validation (advisory): N/A -- no runtime surface changed",
}
RULES = "  files=1\n  coverage: 1 files / 9 added lines -- within one review pass\n"


def finding(file, line, sev, cls, **extra):
    row = {"file": file, "line": line, "sev": sev, "class": cls}
    row.update(problem=f"{file} is wrong.", action="**Author must** fix it.", **extra)
    return row


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def work(tmp_path):
    w = tmp_path / "work"
    w.mkdir()
    meta = {"number": 7, "title": "fix: x"}
    (w / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (w / "rules.txt").write_text(RULES, encoding="utf-8")
    return w


def finder(work, name, rows, card=CARD):
    d = work / name
    d.mkdir()
    (d / "card.json").write_text(json.dumps(card), encoding="utf-8")
    write_rows(d / "findings.jsonl", rows)
    (d / "verdicts.txt").write_text(f"K3 FIRE -- {name}\n", encoding="utf-8")
    return d


def vote(work, voter, verdicts):
    (work / "votes").mkdir(exist_ok=True)
    rows = [{"id": i, "vote": v, "why": f"opened a.py for {i}"} for i, v in verdicts]
    write_rows(work / "votes" / f"{voter}.jsonl", rows)


def card(work):
    return (work / "card.md").read_text(encoding="utf-8")


def test_union_merges_on_file_line_and_class_first_finder_first(work):
    a = finder(work, "finder-1", [finding("a.py", 3, "warn", "K3")])
    b = finder(
        work,
        "finder-2",
        [finding("a.py", 3, "red", "K3"), finding("a.py", 3, "nit", "K4")],
    )
    assert _panel.union(work, [a, b]) == 0
    rows = _panel.read_jsonl(work / _panel.UNION)
    assert [(r["id"], r["sev"], r["found_by"]) for r in rows] == [
        ("r1.1", "warn", ["finder-1", "finder-2"]),
        ("r1.2", "nit", ["finder-2"]),
    ]
    assert (b / _panel.DRAFT).read_text(encoding="utf-8").count("`a.py:3`") == 2
    assert (work / "verdicts.txt").read_text(
        encoding="utf-8"
    ) == "K3 FIRE -- finder-1\n"


def test_a_malformed_finder_is_dropped_and_named(work):
    a = finder(work, "finder-1", [finding("a.py", 3, "major", "K3")])
    b = finder(work, "finder-2", [])
    assert _panel.union(work, [a, b]) == 0
    panel = json.loads((work / _panel.PANEL).read_text(encoding="utf-8"))
    assert panel["finders"] == [str(b)]
    assert "sev 'major'" in panel["dropped"]["finder-1"]


def test_fields_of_the_wrong_type_are_named():
    bad = finding(["a.py"], "3", "warn", "K3")
    assert _panel.problems(bad, 1) == [
        "file is not text",
        "line is not a number or null",
    ]


def test_no_usable_finder_fails(work):
    a = finder(work, "finder-1", [], card={"what": "x"})
    assert _panel.union(work, [a]) == 1


def test_old_code_is_raised_only_as_an_important_finding(work):
    (work / "scope.json").write_text(json.dumps({"round": {"round": 2}}), "utf-8")
    nit = finding("a.py", 3, "nit", "K2", missed=True)
    assert _panel.problems(nit, 2) == [
        "old code is raised only for an Important finding"
    ]
    assert _panel.problems(dict(nit, sev="warn"), 2) == []
    assert _panel.problems(dict(nit, sev="warn"), 1) == [
        "`missed` needs an earlier round"
    ]


def test_two_of_three_survived_is_posted_and_the_script_writes_the_review(work):
    rows = [finding("a.py", 3, "warn", "K3"), finding("b.py", 4, "nit", "K2")]
    _panel.union(work, [finder(work, "finder-1", rows)])
    vote(work, "v1", [("r1.1", "SURVIVED"), ("r1.2", "KILLED")])
    vote(work, "v2", [("r1.1", "SURVIVED"), ("r1.2", "KILLED")])
    vote(work, "v3", [("r1.1", "KILLED"), ("r1.2", "SURVIVED")])
    assert _panel.gate(work) == 0
    text = card(work)
    assert "Review: ⚠️ NEEDS WORK — 1 Important, 0 Nit\n" in text
    assert "⚠️ `a.py:3` a.py is wrong. **Author must** fix it. [r1.1]" in text
    assert "b.py" not in text
    assert "Coverage: 1 files / 9 added lines -- within one review pass" in text
    indep = (work / "independent.txt").read_text(encoding="utf-8").splitlines()
    assert indep == [
        "SURVIVED -- [r1.1] 2/3: opened a.py for r1.1",
        "KILLED -- [r1.2] 2/3: opened a.py for r1.2",
    ]


def test_a_timed_out_verifier_abstains_and_short_findings_are_held(work):
    rows = [finding("a.py", 3, "red", "K3"), finding("b.py", 4, "warn", "K7")]
    _panel.union(work, [finder(work, "finder-1", rows)])
    vote(work, "v1", [("r1.1", "SURVIVED"), ("r1.2", "SURVIVED")])
    vote(work, "v2", [("r1.1", "SURVIVED"), ("r1.2", "KILLED")])
    assert _panel.gate(work) == 0
    text = card(work)
    assert "Review: 🔴 BLOCK — 1 Important, 0 Nit; 1 more held back\n" in text
    assert "b.py" not in text
    assert "2 of 3 verifiers voted (v1, v2)" in text


def test_no_verifier_posts_nothing_never_reads_as_lgtm_and_is_red(work):
    _panel.union(work, [finder(work, "finder-1", [finding("a.py", 3, "red", "K3")])])
    assert _panel.gate(work) == 1
    text = card(work)
    assert "Review: ⏸ NOT VERIFIED — 1 finding(s) held back, none posted" in text
    assert "a.py" not in text.split("Panel:")[1]
    assert (
        (work / "independent.txt")
        .read_text(encoding="utf-8")
        .startswith("NONE AVAILABLE")
    )


def test_nothing_found_is_lgtm(work):
    _panel.union(work, [finder(work, "finder-1", [])])
    assert _panel.gate(work) == 0
    assert "Review: ✅ LGTM — nothing to fix\n" in card(work)


def test_pre_existing_is_shown_but_never_counted_and_nits_are_capped(work):
    rows = [finding(f"n{i}.py", i + 1, "nit", "K2") for i in range(4)]
    rows.append(finding("old.py", 9, "pre-existing", "K2"))
    _panel.union(work, [finder(work, "finder-1", rows)])
    ids = [(f"r1.{i}", "SURVIVED") for i in range(1, 6)]
    for voter in ("v1", "v2"):
        vote(work, voter, ids)
    assert _panel.gate(work) == 0
    text = card(work)
    assert "Review: ⚠️ NEEDS WORK — 0 Important, 3 Nit\n" in text
    assert "📝 Pre-existing: `old.py:9`" in text
    assert "n3.py" not in text and "1 Nit(s) over the cap of 3 not shown" in text


def test_a_prior_finding_is_referred_to_and_round_four_asks_for_another_approach(work):
    (work / "scope.json").write_text(json.dumps({"round": {"round": 4}}), "utf-8")
    rows = [finding("a.py", 3, "warn", "K3", prior="r3.1")]
    _panel.union(work, [finder(work, "finder-1", rows)])
    for voter in ("v1", "v2"):
        vote(work, voter, [("r4.1", "SURVIVED")])
    assert _panel.gate(work) == 0
    text = card(work)
    assert "(still open from [r3.1]) [r4.1]" in text
    assert "Round 4: an Important finding is still open after 3 rounds" in text


def test_a_truncated_ballot_line_is_no_vote(work):
    _panel.union(work, [finder(work, "finder-1", [finding("a.py", 3, "warn", "K3")])])
    vote(work, "v1", [("r1.1", "SURVIVED")])
    (work / "votes" / "v2.jsonl").write_text('{"id": "r1.1", "vote": "SURV', "utf-8")
    assert _panel.gate(work) == 0
    assert "⏸ NOT VERIFIED" in card(work)


def test_the_gate_needs_the_union(work):
    assert _panel.gate(work) == 1


def test_gate_specs_run_each_finder_against_its_own_draft(work, tmp_path):
    a = finder(work, "finder-1", [])
    b = finder(work, "finder-2", [])
    _panel.union(work, [a, b])
    names = [name for name, _ in _panel.gate_specs(work, tmp_path)]
    assert names[:2] == ["answers[finder-1]", "diagnostic[finder-1]"]
    assert "card[finder-2]" in names
    assert names[-3:] == ["panel", "independent", "scope"]
    args = dict(_panel.gate_specs(work, tmp_path))
    assert args["card[finder-2]"][1] == str(b / _panel.DRAFT)


def test_one_finder_in_work_itself_keeps_the_plain_gate_names(work, tmp_path):
    (work / "card.json").write_text(json.dumps(CARD), encoding="utf-8")
    write_rows(work / "findings.jsonl", [])
    _panel.union(work, [work])
    names = [name for name, _ in _panel.gate_specs(work, tmp_path)]
    assert names[:6] == [
        "answers",
        "diagnostic",
        "corefiles",
        "ledger",
        "card",
        "refutations",
    ]
