# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The panel on files written by hand, over a real git repository: what `union` keeps
and rejects, what the launched seats decide, what the gate refuses, what it reads (each
file once), and the verdict.json and card.md it writes."""

import html.parser
import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

SKILL = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SKILL))
sys.path.insert(0, str(SKILL / "testdata"))
import _panel
import scoped_pr

CARD = {
    "what": "Moves the X gate to load time.",
    "validation": {"none": {"kind": "N/A", "why": "no runtime surface changed"}},
}
RULES = ["K1", "K2", "K3", "K4", "K8"]
FILES = ["a.py", "b.py", "old.py", "caller.py", "p.py", "z.py"] + [
    f"n{i}.py" for i in range(5)
]
ENV = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t")
ENV.update(GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
# work dir -> (repository, base commit)
REPO = {}


def git(root, *args):
    out = subprocess.run(
        ["git", "-C", str(root), *args], env=ENV, capture_output=True, check=True
    )
    return out.stdout.decode().strip()


def finding(file, line, sev, cls, **extra):
    row = {"file": file, "side": "head", "line": line, "sev": sev, "class": cls}
    row.update(problem=f"{file} is wrong.", action="**Author must** fix it.")
    row.update(refutation="opened the file; the guard is not there.")
    row.update(extra)
    return row


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def steps(classes, backbone=(), priors=None):
    """steps.json for these FIRE classes; `priors` maps each prior open id to its
    disposition."""
    return {
        "priors": {
            fid: {"disposition": d, "why": "re-read at head"}
            for fid, d in (priors or {}).items()
        },
        "answers": {q: f"answer {q}" for q in _panel.ANSWERS},
        "diagnostic": {c: f"check {c}: opened x.py, clean" for c in _panel.CHECKS},
        "core_files": {p: {"status": "COVERED", "why": "read whole"} for p in backbone},
        "ledger": {
            r: {"verdict": "FIRE" if r in classes else "CLEAR", "why": "looked at x.py"}
            for r in RULES
        },
    }


@pytest.fixture
def work(tmp_path):
    repo, w = tmp_path / "repo", tmp_path / "work"
    repo.mkdir()
    w.mkdir()
    git(repo, "init", "-q")
    for name in FILES:
        (repo / name).write_text(
            "".join(f"l{i}\n" for i in range(20)), encoding="utf-8"
        )
    (repo / "main_only.py").write_text("x\n" * 5, encoding="utf-8")
    # In the head, untouched by the PR: a place a K2/K3/K8 site may be, never a file
    # of the PR.
    (repo / "untouched.py").write_text("u\n" * 9, encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "base")
    base = git(repo, "rev-parse", "HEAD")
    git(repo, "rm", "-q", "main_only.py")
    for name in FILES:
        with (repo / name).open("a", encoding="utf-8") as fh:
            fh.write("added\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "head")
    head = git(repo, "rev-parse", "HEAD")
    meta = {"number": 7, "title": "fix: x", "headRefOid": head, "baseRefOid": base}
    (w / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    tiers = {f: "TIER3" for f in [*FILES, "main_only.py"]}
    facts = {"coverage": "1 files / 9 added lines", "rules": RULES, "tiers": tiers}
    (w / "rules.json").write_text(json.dumps(facts), encoding="utf-8")
    (w / "pr.diff").write_text("diff\n", encoding="utf-8")
    (w / _panel.REQUIREMENT).write_text('{"required": false}', encoding="utf-8")
    inline = [{"user": {"login": "copilot", "type": "Bot"}, "body": "a.py is wrong"}]
    (w / _panel.INLINE).write_text(json.dumps(inline), encoding="utf-8")
    # The run's mark, as fetch.sh writes it first, and what fetch.sh wrote, its own list
    # (the seat's facts), as fetch.sh ends a run.
    (w / _panel.RUN_MARK).write_text("", encoding="utf-8")
    (w / "artifacts.txt").write_text(
        "artifacts: pr.diff pr_meta.json scope.json prior.jsonl rules.json\n",
        encoding="utf-8",
    )
    REPO[w] = (repo, base)
    scope(w, 1)
    return w


def scope(work, number, delta=None, prior=(), whole=True):
    repo, base = REPO[work]
    data = {
        "line": f"Scope: {'full' if whole else 'partial'} -- PR #7 round {number}",
        "whole": whole,
        "round": {"round": number},
        "delta": delta,
        "root": str(repo),
        "base_tip": base,
        # The PR's files, git's list, as _scope.record writes it.
        "files": {
            f: {"status": "D" if f == "main_only.py" else "M", "additions": 1}
            for f in [*FILES, "main_only.py"]
        },
    }
    (work / "scope.json").write_text(json.dumps(data), encoding="utf-8")
    write_rows(work / "prior.jsonl", list(prior))


def finder(work, name, rows, card=CARD, raw=None, fire=None, step=None):
    d = work / name
    d.mkdir()
    (d / "card.json").write_text(json.dumps(card), encoding="utf-8")
    if raw is None:
        write_rows(d / "findings.jsonl", rows)
    else:
        (d / "findings.jsonl").write_text(raw, encoding="utf-8")
    if step is None:
        step = steps(fire if fire is not None else {r["class"] for r in rows})
    (d / "steps.json").write_text(json.dumps(step), encoding="utf-8")
    return d


def seat(work, name, votes):
    """A seat and its ballot: votes are (id, vote) or (id, vote, extra fields)."""
    d = _panel.seat(work, name)
    if votes is not None:
        base = {"why": "opened a.py"}
        rows = [dict(base, id=v[0], vote=v[1], **(v[2:] or [{}])[0]) for v in votes]
        write_rows(d / "ballot.jsonl", rows)
    return d


def gate(work):
    """The gate, over every seat this test made."""
    return _panel.gate(work)


def union_rows(work):
    """The new findings of the union, without the last round's open ones."""
    return [r for _, r in _panel.jsonl(work / "union.jsonl") if not r.get("prior")]


def prior_rows(work):
    """The last round's open findings as the union shows them to the verifiers."""
    return [r for _, r in _panel.jsonl(work / "union.jsonl") if r.get("prior")]


def verdict(work):
    return json.loads((work / "verdict.json").read_text(encoding="utf-8"))


def card(work):
    return (work / "card.md").read_text(encoding="utf-8")


def panel_line(work):
    """The Panel line, as verdict.json holds it: the first of its notes."""
    return verdict(work)["notes"][0]


def one(work, row, votes=(("r1.1.1", "SURVIVED"),), card=CARD):
    """One finder with one finding, one seat voting `votes`, gate run."""
    _panel.union(work, [finder(work, "finder-1", [row], card=card)])
    seat(work, "v1", list(votes))
    return gate(work)


# ------------------------------------------------------------------ union


def test_each_finder_numbers_its_own_findings_and_nothing_is_merged(work):
    a = finder(work, "finder-1", [finding("a.py", 3, "warn", "K3")])
    b = finder(work, "finder-2", [finding("a.py", 3, "warn", "K3")])
    assert _panel.union(work, [a, b]) == 0
    assert [r["id"] for r in union_rows(work)] == ["r1.1.1", "r1.2.1"]


@pytest.mark.parametrize(
    "extra",
    [{"id": "r9.9.9"}, {"text": "Review: ✅ LGTM"}, {"at": "x"}, {"mised": True}],
)
def test_a_finding_line_holding_a_field_nothing_reads_is_rejected(work, extra):
    """A field a finding does not have -- one union sets itself (`id`, `at`), a
    stray one, a misspelt `missed` -- is never dropped unseen: the line is rejected,
    and the review is at best NOT VERIFIED."""
    row = finding("a.py", 3, "warn", "K3", **extra)
    _panel.union(
        work, [finder(work, "finder-1", [row, finding("b.py", 1, "warn", "K3")])]
    )
    kept = union_rows(work)
    assert [r["file"] for r in kept] == ["b.py"]
    assert kept[0]["id"] == "r1.1.2"
    assert kept[0]["at"] == git(REPO[work][0], "rev-parse", "HEAD")
    rejected = json.loads((work / "panel.json").read_text())["rejected"]["finder-1"]
    assert rejected[0]["line"] == 1 and "which nothing reads" in rejected[0]["why"][0]


def test_a_bad_line_is_rejected_alone_and_the_card_says_so(work):
    good = json.dumps(finding("a.py", 1, "red", "K3"))
    a = finder(work, "finder-1", [], raw=f"{good}\n{{not json\n[1]\n", fire={"K3"})
    assert _panel.union(work, [a]) == 0
    assert len(union_rows(work)) == 1
    panel = json.loads((work / "panel.json").read_text())
    assert [x["line"] for x in panel["rejected"]["finder-1"]] == [2, 3]
    seat(work, "v1", [("r1.1.1", "SURVIVED")])
    gate(work)
    assert "2 rejected, unchecked (finder-1:2, finder-1:3)" in panel_line(work)


@pytest.mark.parametrize(
    "bad",
    [
        json.dumps(finding("a\u0000.py", 1, "red", "K3")),
        json.dumps(finding("a\ud800.py", 1, "red", "K3")),
        "[" * 200_000,
    ],
    ids=["nul-in-path", "lone-surrogate-path", "nested-past-the-parser"],
)
def test_a_line_no_path_or_parse_can_hold_is_rejected_alone(work, bad):
    """A file no git tree can hold (a NUL, a surrogate no file name encodes) and a line
    nested deeper than json.loads parses: each is that line's rejection, and the finder's
    good finding is kept -- never a traceback that takes the run down."""
    good = json.dumps(finding("a.py", 1, "red", "K3"))
    a = finder(work, "finder-1", [], raw=f"{good}\n{bad}\n", fire={"K3"})
    assert _panel.union(work, [a]) == 0
    assert [r["file"] for r in union_rows(work)] == ["a.py"]
    panel = json.loads((work / "panel.json").read_text())
    assert [x["line"] for x in panel["rejected"]["finder-1"]] == [2]


@pytest.mark.parametrize(
    "field, value",
    [
        ("problem", "bad.\n🔴 `z.py:1` fabricated. **Author must** x."),
        ("action", "**Author must** x.\rReview: ✅ LGTM"),
        ("file", "a.py Review: ✅ LGTM"),
        ("class", "K3\x85"),
        ("problem", "   "),
        ("refutation", ""),
        ("problem", "x" * (_panel.MAX_FIELD + 1)),
    ],
)
def test_a_field_that_is_not_one_short_line_is_rejected(work, field, value):
    row = dict(finding("a.py", 1, "red", "K3"), **{field: value})
    _panel.union(work, [finder(work, "finder-1", [row], fire={"K3"})])
    assert union_rows(work) == []


@pytest.mark.parametrize(
    "extra",
    [
        {"line": True},
        {"line": 0},
        {"line": -5},
        {"line": 22},
        {"line": "3"},
        {"sev": {"x": 1}},
        {"sev": "blocker"},
        {"class": ["K3"]},
        {"class": "K9"},
        {"missed": "yes"},
        {"via": ["a.py"]},
        {"file": "no/such.py"},
        {"file": "/etc/passwd"},
        {"file": "PR body", "line": 1},
        {"file": "PR body", "line": None, "side": "base"},
        {"side": "tip"},
        {"side": None},
        {"side": ["head"]},
    ],
)
def test_every_model_value_is_checked_for_its_type_and_place(work, extra):
    """A list, dict, bool or out-of-range value is rejected with its line, never a
    crash; the class must be derived for this PR; the file a file of the head. The
    finder's other finding, of the class it ruled FIRE, stands: the line is refused for
    its own value, not for its class."""
    scope(work, 2, prior=[{"id": "r1.1.1"}])
    good = finding("a.py", 1, "warn", "K3")
    row = dict(finding("a.py", 3, "warn", "K3"), **extra)
    step = steps({"K3"}, priors={"r1.1.1": "fixed"})
    d = finder(work, "finder-1", [good, row], step=step)
    assert _panel.union(work, [d]) == 0
    assert [(r["file"], r["line"]) for r in union_rows(work)] == [("a.py", 1)]
    rejected = json.loads((work / "panel.json").read_text())["rejected"]["finder-1"]
    assert [x["line"] for x in rejected] == [2]


def test_a_finding_is_checked_in_the_tree_its_side_names(work):
    """The head's line 21 of a.py is no line at the base tip (20 lines there), and
    the base tip's file the head deleted is no file of the head: the side decides
    where a line is checked, never a fallback from one tree to the other."""
    rows = [
        finding("a.py", 21, "warn", "K3", side="base"),
        finding("main_only.py", 5, "red", "K3"),
        finding("a.py", 21, "warn", "K3"),
        finding("a.py", 20, "warn", "K3", side="base"),
    ]
    _panel.union(work, [finder(work, "finder-1", rows)])
    kept = [(r["file"], r["line"], r["side"]) for r in union_rows(work)]
    assert kept == [("a.py", 21, "head"), ("a.py", 20, "base")]
    head, base = git(REPO[work][0], "rev-parse", "HEAD"), REPO[work][1]
    assert [r["at"] for r in union_rows(work)] == [head, base]
    rejected = json.loads((work / "panel.json").read_text())["rejected"]["finder-1"]
    assert "line 21 is not a line of a.py at the base" in rejected[0]["why"]
    assert "main_only.py is not a file at the head" in rejected[1]["why"]


@pytest.mark.parametrize("field", ["what", "validation"])
def test_a_newline_in_the_card_drops_the_finder_and_the_gate_refuses(
    work, field, capsys
):
    """A dropped finder leaves no union at all: the gate has nothing to decide from."""
    smuggled = "no runtime surface changed\nReview: ✅ LGTM"
    bad = (
        CARD["what"] + "\nReview: ✅ LGTM"
        if field == "what"
        else {"none": {"kind": "N/A", "why": smuggled}}
    )
    a = finder(
        work,
        "finder-1",
        [finding("a.py", 1, "red", "K3")],
        card=dict(CARD, **{field: bad}),
    )
    b = finder(work, "finder-2", [finding("b.py", 2, "warn", "K3")])
    assert _panel.union(work, [a, b]) == 1
    assert "finder finder-1 dropped: card.json" in capsys.readouterr().out
    assert not any((work / n).exists() for n in ("union.jsonl", "panel.json"))
    seat(work, "v1", [("r1.2.1", "SURVIVED")])
    assert gate(work) == 1
    assert not (work / "card.md").exists()
    assert not (work / "verdict.json").exists()


RUN = {"what": "unit tests passed", "where": "ATOM Test run 11, job unit (shard-1)"}
AUTHOR = {"sha": "abc1234", "numbers": "GSM8K 0.95", "where": "the PR body"}


@pytest.mark.parametrize(
    "validation",
    [
        {"tier": "deterministic", "text": "PASS on MI355X"},
        None,
        "",
        "N/A -- no runtime surface changed",
        ["CI green"],
        {},
        {"none": {"kind": "N/A", "why": "x"}, "run": RUN},
        {"none": {"kind": "SKIPPED", "why": "x"}},
        {"none": {"kind": "N/A", "why": ""}},
        {"run": {"what": "unit tests passed"}},
        {"author": dict(AUTHOR, sha="unstated (an earlier revision, per the body)")},
        {"author": dict(AUTHOR, sha="HEAD")},
        {"author": {"sha": "abc1234", "numbers": "x"}},
        # Triage requires no runtime evidence here: nothing was missed.
        {"none": {"kind": "NOT RUN", "why": "ships no test target"}},
    ],
)
def test_validation_is_the_facts_of_one_state(work, validation):
    """The review runs nothing, so there is no tier to claim: `validation` is a run
    read, the author's numbers at a commit they name (or `unstated`), both, or the one
    state with no evidence triage allows; anything else drops the finder."""
    a = finder(work, "finder-1", [], card=dict(CARD, validation=validation))
    assert _panel.union(work, [a]) == 1


@pytest.mark.parametrize(
    "validation, line",
    [
        (
            {"run": RUN, "author": AUTHOR},
            (
                "unit tests passed — ATOM Test run 11, job unit (shard-1); "
                "author-reported, at abc1234 — GSM8K 0.95, the PR body"
            ),
        ),
        (
            {"author": dict(AUTHOR, sha="unstated")},
            "author-reported, at unstated — GSM8K 0.95, the PR body",
        ),
        ({"run": RUN}, "unit tests passed — ATOM Test run 11, job unit (shard-1)"),
        (CARD["validation"], "N/A — no runtime surface changed"),
    ],
)
def test_the_validation_line_is_rendered_the_run_first(work, validation, line):
    one(work, finding("a.py", 1, "warn", "K3"), card=dict(CARD, validation=validation))
    assert f"Validation: `{line}`" in card(work)


@pytest.mark.parametrize("required, kind", [(True, "N/A"), (False, "NOT RUN")])
def test_no_evidence_is_the_state_triage_decided(work, required, kind):
    """N/A only where triage requires no runtime evidence, NOT RUN only where it does
    (validation_requirement.json): the two never stand in for each other."""
    (work / _panel.REQUIREMENT).write_text(json.dumps({"required": required}))
    v = {"none": {"kind": kind, "why": "x"}}
    assert (
        _panel.union(
            work, [finder(work, "finder-1", [], card=dict(CARD, validation=v))]
        )
        == 1
    )
    other = "NOT RUN" if kind == "N/A" else "N/A"
    v = {"none": {"kind": other, "why": "x"}}
    assert (
        _panel.union(
            work, [finder(work, "finder-2", [], card=dict(CARD, validation=v))]
        )
        == 0
    )


@pytest.mark.parametrize(
    "broken",
    [
        lambda s: s["answers"].pop("Q7.5"),
        lambda s: s["diagnostic"].update({"3": ""}),
        lambda s: s["ledger"].pop("K4"),
        lambda s: s["ledger"]["K3"].update(verdict="MAYBE"),
        lambda s: s["ledger"]["K1"].update(why=["x"]),
        lambda s: s.update(core_files=[]),
    ],
)
def test_steps_json_left_undone_drops_the_finder(work, broken, capsys):
    s = steps({"K3"})
    broken(s)
    a = finder(work, "finder-1", [finding("a.py", 1, "red", "K3")], step=s)
    assert _panel.union(work, [a]) == 1
    assert "finder finder-1 dropped: steps.json" in capsys.readouterr().out


@pytest.mark.parametrize("round_", [1, 2])
def test_the_skeleton_holds_every_key_and_entry_union_asks_for(work, round_):
    """The run writes steps.json before a finder runs (_panel.py skeleton): every key
    step_problems asks for -- `"priors": {}` in round 1 --, each entry this round
    requires; what is left is only values to fill, and a filled one passes."""
    prior = [{"id": "r1.1.1"}] if round_ == 2 else []
    scope(work, round_, prior=prior)
    tier(work, "a.py", "TIER1")
    d = work / "finder-1"
    d.mkdir()
    assert _panel.main(["skeleton", str(work), str(d)]) == 0
    s = json.loads((d / "steps.json").read_text())
    assert s["priors"] == (
        {} if round_ == 1 else {"r1.1.1": {"disposition": "", "why": ""}}
    )
    assert s["core_files"] == {"a.py": {"status": "", "why": ""}}
    bad = _panel.step_problems(s, _panel.Round(work))
    assert bad and not [b for b in bad if "lacks" in b or "is not an object" in b]
    keys = {"priors", "answers", "diagnostic", "core_files", "ledger"}
    for key in keys:
        cut = {k: v for k, v in s.items() if k != key}
        assert f"{key} is not an object" in _panel.step_problems(
            cut, _panel.Round(work)
        )
    filled = steps(
        set(), backbone=["a.py"], priors={"r1.1.1": "fixed"} if prior else {}
    )
    assert set(filled) == set(s) == keys
    # A ledger entry's keys as every verdict but FILED takes them: `finding` is FILED's.
    assert s["ledger"]["K1"] == {"verdict": "", "why": ""}
    assert _panel.step_problems(filled, _panel.Round(work)) == []


def tier(work, path, value):
    facts = json.loads((work / "rules.json").read_text())
    facts["tiers"][path] = value
    (work / "rules.json").write_text(json.dumps(facts), "utf-8")


def test_a_backbone_file_needs_its_step_4_entry(work):
    tier(work, "a.py", "TIER1")
    assert _panel.union(work, [finder(work, "finder-1", [])]) == 1
    good = finder(work, "finder-2", [], step=steps(set(), backbone=["a.py"]))
    assert _panel.union(work, [good]) == 0


def test_a_step_4_entry_never_restates_the_tier(work, capsys):
    """A backbone file's tier is triage.py's (rules.json): an entry holds the finder's
    status and why, and a tier a finder writes into it anyway drops the finder."""
    tier(work, "a.py", "TIER2")
    s = steps(set(), backbone=["a.py"])
    s["core_files"]["a.py"]["tier"] = "TIER1"
    assert _panel.union(work, [finder(work, "finder-1", [], step=s)]) == 1
    assert (
        "core_files['a.py'] holds 'tier', which nothing reads"
        in capsys.readouterr().out
    )


def test_a_step_4_entrys_status_is_checked(work, capsys):
    tier(work, "a.py", "TIER1")
    s = steps(set(), backbone=["a.py"])
    s["core_files"]["a.py"]["status"] = "MAYBE"
    assert _panel.union(work, [finder(work, "finder-1", [], step=s)]) == 1
    dropped = capsys.readouterr().out
    assert "core_files['a.py'] status is not one of" in dropped


@pytest.mark.parametrize(
    "edit",
    [
        lambda s: s["core_files"].update(
            {"untouched.py": {"status": "N/A", "why": "x"}}
        ),
        lambda s: s["ledger"].update({"Z9": {"verdict": "FIRE", "why": "x"}}),
        lambda s: s["priors"].update({"r1.9.9": {"disposition": "fixed", "why": "x"}}),
        lambda s: s["answers"].update({"99": "a line"}),
        lambda s: s["diagnostic"].update({"junk": "a line"}),
        lambda s: s.update({"notes": "a line"}),
        lambda s: s["ledger"]["K1"].update({"finding": 99}),
        lambda s: s["ledger"]["K1"].update({"finding": None}),
    ],
    ids=[
        "core-file",
        "rule",
        "prior",
        "answer",
        "check",
        "section",
        "fire-finding",
        "fire-null-finding",
    ],
)
def test_steps_json_holds_exactly_what_the_skeleton_asked_for(work, edit, capsys):
    """An entry nothing asked for -- a Step 4 entry of a file the PR does not touch, a
    ledger entry of a rule not derived, a disposition of no open finding, an answer or
    check no step asks, a section of its own -- or a `finding` on a verdict other than
    FILED: a finder that writes one is told, never read past (union drops it)."""
    s = steps({"K1"})
    edit(s)
    assert (
        _panel.union(
            work, [finder(work, "finder-1", [finding("a.py", 1, "warn", "K1")], step=s)]
        )
        == 1
    )
    assert "finder finder-1 dropped: steps.json" in capsys.readouterr().out


def test_a_rejected_important_line_backs_its_fire_and_the_review_is_not_verified(work):
    """K3 FIRE whose one K3 line is refused (no such line): the line rejects only
    itself, the finder stands, and nothing verified that Important line, so the review
    is at best NOT VERIFIED and its Panel line names the line."""
    a = finder(work, "finder-1", [finding("a.py", 999, "red", "K3")], fire={"K3"})
    assert _panel.union(work, [a]) == 0
    panel = json.loads((work / "panel.json").read_text())
    assert panel["finders"] == [str(a)]
    assert panel["rejected"]["finder-1"] == [
        {"line": 1, "why": ["line 999 is not a line of a.py at the head"]},
        {"rule": "K3", "why": ["ledger FIRE K3, no accepted finding"]},
    ]
    gate(work)
    assert verdict(work)["verdict"] == "not_verified"
    assert "2 rejected, unchecked" in verdict(work)["review"]
    assert "2 rejected, unchecked (finder-1:1, finder-1:K3)" in panel_line(work)


def filed(target):
    """steps.json with K3 FIRE and K8 FILED under finding line `target`."""
    s = steps({"K3"})
    s["ledger"]["K8"] = {"verdict": "FILED", "why": "same defect", "finding": target}
    return s


def test_a_rule_filed_under_another_finding_needs_that_accepted_line(work):
    """FILED: the rule applies, its defect filed under another class's finding, named
    by its line in the same finder's findings.jsonl; that line must be accepted."""
    rows = [finding("a.py", 1, "warn", "K3"), finding("a.py", 999, "warn", "K3")]
    assert _panel.union(work, [finder(work, "finder-1", rows[:1], step=filed(1))]) == 0
    assert json.loads((work / "panel.json").read_text())["rejected"] == {}
    for k, target in enumerate((2, 5, "1", None), 2):
        d = finder(work, f"finder-{k}", rows, step=filed(target))
        assert _panel.union(work, [d]) == 0
        rejected = json.loads((work / "panel.json").read_text())["rejected"]
        why = (
            f"ledger FILED K8: finding {target!r} is no accepted line of findings.jsonl"
        )
        assert {"rule": "K8", "why": [why]} in rejected[d.name]


def tree_state(root):
    return {
        str(p): (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
        for p in sorted(root.rglob("*"))
    }


@pytest.mark.parametrize("broken", [False, True], ids=["rejects", "drops"])
def test_check_reports_what_union_would_and_writes_nothing(work, broken, capsys):
    """`check <work> <finder-dir>`: a finder's self-check before it stops, the
    validation union runs on that one finder, with nothing written or cleared."""
    (work / "union.jsonl").write_text("{}\n", encoding="utf-8")
    step = steps({"K3", "K4"})
    if broken:
        step["answers"].pop("Q1")
    rows = [finding("a.py", 999, "red", "K3"), finding("a.py", 1, "warn", "K4")]
    d = finder(work, "finder-1", rows, step=step)
    before = tree_state(work.parent)
    assert _panel.main(["check", str(work), str(d)]) == 1
    said = capsys.readouterr().out
    assert tree_state(work.parent) == before
    assert _panel.union(work, [d]) == (1 if broken else 0)
    if broken:
        dropped = capsys.readouterr().out
        assert "finder finder-1 dropped: steps.json: answers lacks Q1" in dropped
        assert "finder finder-1 dropped: steps.json: answers lacks Q1" in said
        return
    rejected = json.loads((work / "panel.json").read_text())["rejected"]["finder-1"]
    assert len(rejected) == 2 and "check: finder finder-1: 2 rejected" in said
    for bad in rejected:
        assert "; ".join(bad["why"]) in said


def test_check_passes_a_finder_union_takes_whole(work, capsys):
    d = finder(work, "finder-1", [finding("a.py", 1, "warn", "K3")])
    assert _panel.main(["check", str(work), str(d)]) == 0
    assert "check: finder finder-1: 0 rejected" in capsys.readouterr().out


def test_check_blames_the_run_for_the_runs_facts_and_takes_no_finder_outside_it(
    work, tmp_path, capsys
):
    """Facts union cannot read are the run's (CHECK NOT RUN), not the finder's; a finder
    directory outside the run, or a link into it from elsewhere, is no finder of it."""
    d = finder(work, "finder-1", [finding("a.py", 1, "warn", "K3")])
    outside = tmp_path / "elsewhere" / "finder-2"
    outside.mkdir(parents=True)
    assert _panel.main(["check", str(work), str(outside)]) == 1
    assert "not directly in" in capsys.readouterr().out
    (work / "scope.json").unlink()
    assert _panel.main(["check", str(work), str(d)]) == 1
    said = capsys.readouterr().out
    assert "CHECK NOT RUN: the run's facts" in said and "finder-1 dropped" not in said


def test_a_fire_with_no_line_of_its_class_keeps_the_finder_and_is_unchecked(work):
    a = finder(work, "finder-1", [finding("a.py", 1, "red", "K4")], fire={"K3", "K4"})
    assert _panel.union(work, [a]) == 0
    panel = json.loads((work / "panel.json").read_text())
    assert len(union_rows(work)) == 1
    assert panel["rejected"]["finder-1"] == [
        {"rule": "K3", "why": ["ledger FIRE K3, no accepted finding"]}
    ]


@pytest.mark.parametrize(
    "raw",
    [
        "{not json\n",
        json.dumps(finding("a.py", 1, "critical", "K3")) + "\n",
        json.dumps(finding("a.py", 1, ["red"], "K3")) + "\n",
    ],
    ids=["non-json", "unknown-sev", "sev-not-text"],
)
def test_a_line_union_cannot_read_is_never_an_lgtm(work, raw):
    """Nothing of a rejected line is read -- not its class, not its sev -- and K3's
    FIRE then has no accepted finding: the finder stays, and the review is NOT
    VERIFIED, never LGTM, whatever the line claimed."""
    a = finder(work, "finder-1", [], raw=raw, fire={"K3"})
    assert _panel.union(work, [a]) == 0
    panel = json.loads((work / "panel.json").read_text())
    assert [set(r) for r in panel["rejected"]["finder-1"]] == [
        {"line", "why"},
        {"rule", "why"},
    ]
    gate(work)
    assert verdict(work)["verdict"] == "not_verified"


@pytest.mark.parametrize(
    "bad",
    [
        finding("a.py", 999, "red", "K3"),
        finding("a.py", 999, "nit", "K3"),
        dict(finding("a.py", 999, "red", "K3"), **{"class": ["K3"]}),
    ],
    ids=["important", "nit", "class-not-text"],
)
def test_one_bad_line_beside_good_ones_destroys_only_itself(work, bad):
    """A finder with good K1 and K4 findings and one bad K3 line: the good findings
    reach the union and the card whatever the bad line is, and the bad line and K3's
    FIRE with nothing accepted behind it are both named unchecked."""
    good = [finding("b.py", 2, "warn", "K1"), finding("a.py", 3, "warn", "K4")]
    a = finder(work, "finder-1", [good[0], bad, good[1]], fire={"K1", "K3", "K4"})
    assert _panel.union(work, [a]) == 0
    assert [(r["file"], r["line"]) for r in union_rows(work)] == [
        ("b.py", 2),
        ("a.py", 3),
    ]
    seat(work, "v1", [("r1.1.1", "SURVIVED"), ("r1.1.3", "SURVIVED")])
    gate(work)
    assert verdict(work)["verdict"] == "needs_work"
    assert len(verdict(work)["findings"]) == 2
    assert "2 rejected, unchecked (finder-1:2, finder-1:K3)" in panel_line(work)


def test_a_rejected_nit_line_stops_an_lgtm(work):
    row = finding("a.py", 999, "nit", "K4")
    _panel.union(work, [finder(work, "finder-1", [row], fire={"K4"})])
    gate(work)
    assert verdict(work)["verdict"] == "not_verified"


@pytest.mark.parametrize("ruling", ["CLEAR", "N/A"])
def test_a_finding_of_a_class_the_ledger_did_not_fire_is_refused(work, ruling):
    s = steps(set())
    s["ledger"]["K3"]["verdict"] = ruling
    a = finder(work, "finder-1", [finding("a.py", 1, "red", "K3")], step=s)
    assert _panel.union(work, [a]) == 0
    assert union_rows(work) == []
    rejected = json.loads((work / "panel.json").read_text())["rejected"]["finder-1"]
    assert rejected == [{"line": 1, "why": ["class K3 is not FIRE in the ledger"]}]


def test_round_one_takes_the_prs_files_or_a_site_its_via_names(work):
    rows = [
        finding("a.py", 1, "warn", "K4"),
        finding("untouched.py", 1, "warn", "K4"),
        finding("untouched.py", 2, "red", "K3"),
        finding("untouched.py", 3, "red", "K3", via="a.py"),
        finding("untouched.py", 4, "red", "K3", via="untouched.py"),
        finding("PR body", None, "warn", "K1"),
    ]
    _panel.union(work, [finder(work, "finder-1", rows)])
    kept = [(r["file"], r["line"]) for r in union_rows(work)]
    assert kept == [("a.py", 1), ("untouched.py", 3), ("PR body", None)]
    rejected = json.loads((work / "panel.json").read_text())["rejected"]["finder-1"]
    assert "untouched.py is outside the PR's files" in rejected[0]["why"]


def test_no_pr_file_list_says_the_scope_check_did_not_run(work):
    """git could not name the PR's files (scope.json `files` None), so triage.py tiered
    none: no file-scope or backbone-entry check runs, and the Panel line says so."""
    facts = json.loads((work / "rules.json").read_text())
    (work / "rules.json").write_text(json.dumps(dict(facts, tiers=None)), "utf-8")
    kept = json.loads((work / "scope.json").read_text())
    (work / "scope.json").write_text(json.dumps(dict(kept, files=None)), "utf-8")
    rows = [finding("untouched.py", 1, "warn", "K4")]
    _panel.union(work, [finder(work, "finder-1", rows)])
    assert len(union_rows(work)) == 1
    seat(work, "v1", [("r1.1.1", "SURVIVED")])
    gate(work)
    assert _panel.code(
        "no PR file list, so no file-scope or backbone-entry check"
    ) in panel_line(work)


def test_the_file_scope_is_scope_jsons_and_the_tiers_must_match_it(work):
    """The PR's files are scope.json's (git's list), not rules.json's keys: a file only
    rules.json tiers is out of scope, and rules.json tiering other files than
    scope.json names refuses the round."""
    kept = json.loads((work / "scope.json").read_text())
    del kept["files"]["b.py"]
    (work / "scope.json").write_text(json.dumps(kept), "utf-8")
    assert _panel.union(work, [finder(work, "finder-1", [])]) == 1
    facts = json.loads((work / "rules.json").read_text())
    del facts["tiers"]["b.py"]
    (work / "rules.json").write_text(json.dumps(facts), "utf-8")
    rows = [finding("a.py", 3, "warn", "K4"), finding("b.py", 3, "warn", "K4")]
    assert _panel.union(work, [finder(work, "finder-2", rows, fire={"K4"})]) == 0
    assert [r["file"] for r in union_rows(work)] == ["a.py"]


def test_a_failed_derivation_still_scopes_findings_to_gits_files(work):
    """triage.py's derivation failed (rules.json tiers None, every rule), git named the
    PR's files: the file scope is still checked, from scope.json; the tiers are not."""
    facts = json.loads((work / "rules.json").read_text())
    (work / "rules.json").write_text(json.dumps(dict(facts, tiers=None)), "utf-8")
    rows = [finding("a.py", 3, "warn", "K4"), finding("untouched.py", 1, "warn", "K4")]
    assert _panel.union(work, [finder(work, "finder-1", rows)]) == 0
    assert [r["file"] for r in union_rows(work)] == ["a.py"]


def panel_cli(*args):
    """_panel.py as SKILL.md runs it."""
    cmd = [sys.executable, str(SKILL / "_panel.py"), *map(str, args)]
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


@pytest.mark.parametrize("work_arg", ["", "no-such-work", "."])
@pytest.mark.parametrize(
    "args",
    [
        ["union", "{w}", "finder-1"],
        ["union", "{w}"],
        ["seat", "{w}", "v1"],
        ["gate", "{w}"],
    ]
    + [["skeleton", "{w}", "finder-1"]],
)
def test_a_work_fetch_sh_did_not_make_is_refused_before_anything_is_cleared(
    tmp_path, work_arg, args
):
    """`<work>` that is empty (the cwd), names no directory, or names one fetch.sh did
    not make (`.`: a repo root, $HOME) is refused by every subcommand, and nothing there
    a run clears or writes (seats/, union.jsonl, card.md, verdict.json) is touched."""
    for name in ("union.jsonl", "card.md", "panel.json", "seats/v1/keep", "finder-1/x"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("keep", encoding="utf-8")
    before = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))
    cmd = [sys.executable, str(SKILL / "_panel.py")]
    cmd += [a.format(w=work_arg) for a in args]
    got = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, check=False)
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*")) == before
    assert (tmp_path / "card.md").read_text(encoding="utf-8") == "keep"
    assert got.returncode != 0 and "<work>" in got.stderr, got.stderr


@pytest.mark.parametrize("fact", ["scope.json", "pr_meta.json"])
@pytest.mark.parametrize("broken", ["missing", "symlink", "directory"])
def test_a_gate_over_broken_facts_leaves_no_earlier_card(work, tmp_path, fact, broken):
    """A run whose fact is gone, a link or a directory is still that run (its mark):
    the gate clears the card and verdict an earlier gate wrote and ends in not_run (no
    card.md, no verdict.json), so no card of an earlier pass is left to post."""
    _panel.union(work, [finder(work, "finder-1", [finding("a.py", 1, "warn", "K3")])])
    seat(work, "v1", [("r1.1.1", "SURVIVED")])
    assert _panel.main(["gate", str(work)]) == 0
    assert (work / "card.md").exists()
    (work / fact).unlink()
    if broken == "symlink":
        (tmp_path / "elsewhere.json").write_text("{}", encoding="utf-8")
        (work / fact).symlink_to(tmp_path / "elsewhere.json")
    elif broken == "directory":
        (work / fact).mkdir()
    assert _panel.main(["gate", str(work)]) == 1
    assert not (work / "card.md").exists() and not (work / "verdict.json").exists()


def test_skeleton_never_remakes_a_finders_steps(work):
    """fetch.sh writes each finder's steps.json once; a second skeleton -- a second
    fetch into the same run, a finder re-running Step 0 -- is refused and leaves the
    filled one as it was."""
    d = work / "finder-1"
    d.mkdir()
    assert _panel.main(["skeleton", str(work), str(d)]) == 0
    filled = json.dumps(steps(set()))
    (d / "steps.json").write_text(filled, encoding="utf-8")
    assert _panel.main(["skeleton", str(work), str(d)]) == 1
    assert (d / "steps.json").read_text(encoding="utf-8") == filled


def render(seat_dir, **env):
    """render.sh's refuter prompt for a seat, as SKILL.md runs it."""
    cmd = ["bash", str(SKILL / "render.sh"), "refuter", str(seat_dir)]
    run_env = dict(os.environ, **env)
    return subprocess.run(cmd, env=run_env, capture_output=True, text=True, check=False)


def test_a_readers_prompt_is_named_by_its_seat(work):
    """The reader's name is its seat directory's: no variable to set, none to get
    wrong, and one set by hand changes nothing."""
    _panel.union(work, [finder(work, "finder-1", [])])
    d = _panel.seat(work, "reader-2")
    prompt = render(d, VOTER="reader-9")
    assert prompt.returncode == 0, prompt.stderr
    assert "verifier **reader-2**" in prompt.stdout and "reader-9" not in prompt.stdout
    # The repository under review is the one fetch.sh recorded, not the skill's own;
    # the skill's text is the checkout running.
    root = json.loads((work / "scope.json").read_text())["root"]
    assert f"{root}/REVIEW.md" in prompt.stdout
    assert f"{SKILL}/SKILL.md" in prompt.stdout


@pytest.mark.parametrize("where", [".", "elsewhere/reader-1", "missing"])
def test_render_refuses_a_directory_that_is_no_seat(work, where):
    """Only a directory under WORK/seats is a seat: the run's own directory, which
    holds the finders' files, or any other, is refused."""
    (work / "elsewhere" / "reader-1").mkdir(parents=True)
    (work / "elsewhere" / "reader-1" / "pr_meta.json").write_bytes(
        (work / "pr_meta.json").read_bytes()
    )
    prompt = render(work / where)
    assert prompt.returncode != 0 and prompt.stdout == ""


def test_a_finders_prompt_is_named_by_its_directory_in_the_run(work):
    """`render.sh finder <WORK>/finder-<x>`: the run is the directory's parent, the one
    fetch.sh marked; a finder directory outside a run, or a seat, is refused."""
    d = finder(work, "finder-b", [])
    cmd = ["bash", str(SKILL / "render.sh"), "finder", str(d)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    assert "finder **finder-b**" in out.stdout and "{{" not in out.stdout
    assert f'_panel.py check "{work}" "{d}"' in out.stdout
    _panel.union(work, [d])
    seat_dir = _panel.seat(work, "reader-1")
    (work / "elsewhere" / "finder-a").mkdir(parents=True)
    (work / "elsewhere" / "finder-a" / "steps.json").write_text("{}")
    (work / "merge-target").mkdir()
    # A seat, a directory outside the run, and one of the run's own that no finder is
    # (it holds no skeleton steps.json): none gets a finder's prompt.
    for bad in (seat_dir, work / "elsewhere" / "finder-a", work / "merge-target"):
        cmd = ["bash", str(SKILL / "render.sh"), "finder", str(bad)]
        out = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert out.returncode != 0 and out.stdout == "", bad


def test_a_finder_directory_holding_any_other_file_is_refused(work):
    """A finder writes card.json, steps.json and findings.jsonl only: a helper left in
    its directory fails check, and union drops that finder and writes nothing."""
    d = finder(work, "finder-a", [finding("a.py", 1, "warn", "K3")])
    (d / "gen.py").write_text("print(1)\n", encoding="utf-8")
    out = panel_cli("check", work, d)
    assert out.returncode == 1 and "gen.py" in out.stdout
    assert _panel.union(work, [d]) == 1
    assert not (work / "union.jsonl").exists()


def test_union_takes_every_directory_named_and_no_note(work):
    """`union <work> <finder-dir>...`: the first directory is a finder, not a note, so
    a red finding in it is not lost to an LGTM."""
    a = finder(work, "finder-a", [finding("a.py", 3, "red", "K3")])
    b = finder(work, "finder-b", [])
    assert panel_cli("union", work, a, b).returncode == 0
    assert [r["id"] for r in union_rows(work)] == ["r1.1.1"]
    assert json.loads((work / "panel.json").read_text()) == {
        "finders": [str(a), str(b)],
        "rejected": {},
        "filed": {},
    }


@pytest.mark.parametrize(
    "names",
    [
        [],
        [""],
        ["finder-a", ""],
        ["finder-a", "finder-a"],
        ["finder-a", "finder-a/../finder-a"],
        ["finder-a", "x/finder-a"],
        ["finder b"],
    ],
)
def test_union_refuses_a_finder_list_that_could_drop_or_double_one(work, names):
    """No finder, an empty name, one directory twice or two of one name: refused, and
    nothing is written."""
    finder(work, "finder-a", [finding("a.py", 3, "red", "K3")])
    (work / "x").mkdir()
    finder(work, "x/finder-a", [])
    finder(work, "finder b", [])
    assert _panel.union(work, [work / n if n else n for n in names]) == 1
    assert not (work / "union.jsonl").exists() and not (work / "panel.json").exists()


def outside(text, *fields):
    """`text` without the code span of each of `fields`: what GitHub reads as markdown."""
    for field in fields:
        text = text.replace(_panel.code(field), "")
    return text


def test_html_in_a_field_cannot_hide_what_follows(work):
    rows = [
        finding("a.py", 1, "warn", "K3", problem="harmless <!-- opens & <b>x</b>"),
        finding("a.py", 2, "warn", "K3", problem="REAL BUG."),
    ]
    card_ = dict(CARD, what="Moves <!-- x")
    _panel.union(work, [finder(work, "finder-1", rows, card=card_)])
    seat(work, "v1", [("r1.1.1", "SURVIVED"), ("r1.1.2", "SURVIVED")])
    gate(work)
    text = card(work)
    fields = ("harmless <!-- opens & <b>x</b>", "Moves <!-- x")
    assert _panel.code(fields[0]) in text
    assert "**" + _panel.code(fields[1]) + "**" in text
    rest = outside(text, *fields)
    assert rest.count("<!--") == 1, "only the hidden block opens a comment"
    assert (
        _panel.carried(text)["open"][0]["problem"] == "harmless <!-- opens & <b>x</b>"
    )


def test_no_scope_record_runs_no_panel(work):
    (work / "scope.json").unlink()
    assert _panel.union(work, [finder(work, "finder-1", [])]) == 1


def test_missed_lifts_the_delta_never_the_prs_files(work):
    """Old code an earlier round missed is still a file of the PR: a `missed` finding on
    a head file the PR never touched is out of scope, as no earlier round read it."""
    scope(work, 2, delta=["a.py"])
    rows = [
        finding("b.py", 1, "red", "K4", missed=True),
        finding("untouched.py", 1, "red", "K4", missed=True),
    ]
    assert _panel.union(work, [finder(work, "finder-1", rows)]) == 0
    assert [r["file"] for r in union_rows(work)] == ["b.py"]
    panel = json.loads((work / "panel.json").read_text())
    [why] = [x["why"] for x in panel["rejected"]["finder-1"]]
    assert why == ["untouched.py is outside the PR's files"]


def test_missed_is_for_an_important_finding_in_a_later_round(work):
    rows = [
        finding("a.py", 1, "nit", "K3", missed=True),
        finding("b.py", 1, "warn", "K3", missed=True),
    ]
    _panel.union(work, [finder(work, "finder-1", rows)])
    assert union_rows(work) == [], "round 1 has no earlier round to have missed it"
    scope(work, 2)
    (work / "finder-1").rename(work / "old")
    _panel.union(work, [finder(work, "finder-1", rows)])
    assert [r["file"] for r in union_rows(work)] == ["b.py"]


# ------------------------------------------------------------- rounds


PRIOR = [
    {
        "id": "r1.1.1",
        "file": "a.py",
        "side": "head",
        "line": 3,
        "sev": "warn",
        "class": "K3",
        "problem": "a.py drops the guard.",
    },
    {
        "id": "r1.1.2",
        "file": "b.py",
        "side": "head",
        "line": 4,
        "sev": "red",
        "class": "K3",
        "problem": "b.py <b>crashes</b> @lead.",
    },
]


@pytest.mark.parametrize(
    "priors, why",
    [
        ({"r1.1.1": "fixed"}, "priors lacks r1.1.2"),
        (
            {"r1.1.1": "fixed", "r1.1.2": "maybe"},
            "priors['r1.1.2'] disposition is not one of",
        ),
    ],
)
def test_every_prior_open_finding_needs_one_disposition(work, priors, why, capsys):
    """An unmentioned prior is refused: a finder that skips one is dropped, so no open
    finding goes missing between rounds."""
    scope(work, 2, prior=PRIOR)
    a = finder(work, "finder-1", [], step=steps(set(), priors=priors))
    assert _panel.union(work, [a]) == 1
    assert why in capsys.readouterr().out


def test_a_disposition_needs_its_why(work):
    scope(work, 2, prior=PRIOR[:1])
    s = steps(set(), priors={"r1.1.1": "fixed"})
    s["priors"]["r1.1.1"]["why"] = ""
    assert _panel.union(work, [finder(work, "finder-1", [], step=s)]) == 1


def no_findings(work, *finders):
    """union of finders that file nothing, each `priors` dispositions; their dirs."""
    dirs = [
        finder(work, f"finder-{k}", [], step=steps(set(), priors=priors))
        for k, priors in enumerate(finders, 1)
    ]
    assert _panel.union(work, dirs) == 0
    return dirs


def test_no_seat_file_holds_a_finders_reasoning(work):
    """Readers vote without the finders' reasoning: a finding's `refutation` and a
    disposition's `why` stay in the finder's own files; each open finding of the last
    round joins the union as it was carried, and nothing else of a finder's does."""
    scope(work, 2, prior=PRIOR)
    said = {"r1.1.1": "fixed", "r1.1.2": "withdrawn"}
    step = steps({"K3"}, priors=said)
    for entry in step["priors"].values():
        entry["why"] = "DISPOSITION REASONING: the guard is back at a.py:3"
    row = finding("a.py", 3, "warn", "K3", refutation="FINDER REASONING: opened a.py")
    assert _panel.union(work, [finder(work, "finder-1", [row], step=step)]) == 0
    rows = {r["id"]: r for r in prior_rows(work)}
    assert rows["r1.1.1"] == dict(PRIOR[0], missed=False, prior=True)
    assert "refutation" not in union_rows(work)[0]
    seat_dir = _panel.seat(work, "v1")
    for path in seat_dir.iterdir():
        if path.is_file():
            body = path.read_text(encoding="utf-8")
            assert "REASONING" not in body and "dispositions" not in body, path.name


def test_a_prior_the_seats_keep_is_carried_listed_apart_and_counted(work):
    scope(work, 2, prior=PRIOR[:1])
    no_findings(work, {"r1.1.1": "fixed"})
    seat(work, "v1", [("r1.1.1", "SURVIVED")])
    assert gate(work) == 0
    v = verdict(work)
    assert v["findings"] == [], "an open finding is not a new finding"
    assert v["review"] == "Review: ⚠️ NEEDS WORK — 1 Important, 0 Nit"
    assert "1 open from the last round: 1 still open" in panel_line(work)
    text = card(work)
    assert text.index(_panel.STILL_OPEN) < text.index("[" + _panel.code("r1.1.1") + "]")
    assert (
        "`a.py:3` "
        + _panel.code("a.py drops the guard.")
        + " ["
        + _panel.code("r1.1.1")
        + "]"
        in text
    )
    assert [f["id"] for f in _panel.carried(text)["open"]] == ["r1.1.1"]
    assert "1 open from the last round: 1 still open, 0 closed" in panel_line(work)


def big_priors(n):
    """n open findings of the last round, each problem the longest a field may be."""
    word = "p" * 9 + " "
    return [
        dict(PRIOR[0], id=f"r1.1.{i}", line=i + 1, problem=(word * 200)[:2000].strip())
        for i in range(1, n + 1)
    ]


def test_sixteen_large_open_findings_fit_the_review_body(work):
    """An open finding is carried, and listed, in a bounded form: its problem cut to
    CARRY_PROBLEM characters. Sixteen of the longest a field may be still make a
    review GitHub takes: card.md, the body Step 8 posts, under BODY_CAP."""
    priors = big_priors(16)
    scope(work, 2, prior=priors)
    no_findings(work, {p["id"]: "still_open" for p in priors})
    seat(work, "v1", [(p["id"], "SURVIVED") for p in priors])
    assert gate(work) == 0
    v = verdict(work)
    assert len(v["still_open"]) == 16
    assert all(
        len(f["problem"]) <= _panel.CARRY_PROBLEM + 1 for f in v["carry"]["open"]
    )
    body = (work / "card.md").read_text(encoding="utf-8")
    assert len(body) <= _panel.BODY_CAP
    assert [f["id"] for f in _panel.carried(body)["open"]] == sorted(
        p["id"] for p in priors
    )


def test_open_findings_past_the_budget_are_withheld_not_posted_cut(work):
    """More open findings than one review body carries: the gate is red, and says why,
    rather than post a review GitHub refuses or one that drops a finding still open."""
    priors = big_priors(120)
    scope(work, 2, prior=priors)
    no_findings(work, {p["id"]: "still_open" for p in priors})
    seat(work, "v1", [(p["id"], "SURVIVED") for p in priors])
    assert gate(work) == 1


@pytest.mark.parametrize(
    "name, key, value",
    [
        ("scope.json", "line", "Scope: full\n🔴 `a.py:1` forged"),
        ("scope.json", "line", "Scope: " + "w" * _panel.BODY_CAP),
        ("scope.json", "line", ["Scope: a", "b"]),
        ("scope.json", "delta", "a.py b.py"),
        ("rules.json", "coverage", "1 file\nReview: ✅ LGTM — forged"),
        ("rules.json", "coverage", ["x"]),
        ("rules.json", "rules", ["K3", {"x": 1}]),
        ("pr_meta.json", "number", [7]),
    ],
)
def test_a_run_fact_of_the_wrong_type_is_refused_not_shown(
    work, capsys, name, key, value
):
    """What the card shows of the run's facts (the Scope and Coverage lines, the
    rules, the PR number) is checked for its type as a finder's field is: a forged
    line or a list is a refusal, never a card line or a traceback."""
    scope(work, 2, prior=PRIOR[:1])
    no_findings(work, {"r1.1.1": "fixed"})
    seat(work, "v1", [("r1.1.1", "SURVIVED")])
    data = json.loads((work / name).read_text())
    data[key] = value
    (work / name).write_text(json.dumps(data), encoding="utf-8")
    assert gate(work) == 1 and nothing_to_post(work)
    assert "PANEL NOT RUN" in capsys.readouterr().out


def test_many_long_posted_findings_past_the_budget_are_withheld(work, capsys):
    """The budget is the whole card the gate renders, posted findings included: 33
    posted findings of the longest fields make a card over BODY_CAP, so the gate is
    red rather than write a card GitHub refuses."""
    long = ("word " * 400)[:1990].strip() + "."
    rows = [
        finding(f, i, "warn", "K3", problem=long, action=long)
        for f in FILES
        for i in range(1, 4)
    ]
    assert _panel.union(work, [finder(work, "finder-1", rows)]) == 0
    seat(work, "v1", [(r["id"], "SURVIVED") for r in union_rows(work)])
    assert gate(work) == 1
    assert "REVIEW BODY OVER BUDGET: card.md would be" in capsys.readouterr().out
    assert not (work / "card.md").exists()
    assert not (work / "verdict.json").exists()


def test_a_still_open_red_prior_blocks_as_an_important_finding(work):
    """A red open finding counts as Important: never a block with 0 Important. The
    seats' severity does not regrade it: it stays as that round carried it."""
    scope(work, 2, prior=PRIOR[1:])
    no_findings(work, {"r1.1.2": "fixed"})
    seat(work, "v1", [("r1.1.2", "SURVIVED", {"sev": "nit"})])
    gate(work)
    v = verdict(work)
    assert v["verdict"] == "block"
    assert v["review"] == "Review: 🔴 BLOCK — 1 Important, 0 Nit"
    assert _panel.code("b.py <b>crashes</b> @lead.") in card(work)
    assert _panel.carried(card(work))["open"][0]["sev"] == "red"


def test_the_seats_severity_does_not_raise_an_open_finding_either(work):
    """Only a new finding folded into it raises an open finding's severity: a seat's
    `sev` on the open finding itself is no regrade, up or down."""
    scope(work, 2, prior=PRIOR[:1])
    no_findings(work, {"r1.1.1": "still_open"})
    seat(work, "v1", [("r1.1.1", "SURVIVED", {"sev": "red"})])
    gate(work)
    v = verdict(work)
    assert v["verdict"] == "needs_work"
    assert [f["sev"] for f in v["carry"]["open"]] == ["warn"]


def test_a_still_open_pre_existing_finding_never_decides_the_verdict(work):
    """A pre-existing finding (already on main) is carried and listed while it holds,
    but, like a posted one, it is neither Important nor a Nit: alone it is an LGTM."""
    scope(work, 2, prior=[dict(PRIOR[0], sev="pre-existing")])
    no_findings(work, {"r1.1.1": "still_open"})
    seat(work, "v1", [("r1.1.1", "SURVIVED")])
    gate(work)
    v = verdict(work)
    assert v["verdict"] == "lgtm"
    assert [f["sev"] for f in v["carry"]["open"]] == ["pre-existing"]
    assert len(v["still_open"]) == 1


def test_a_prior_the_seats_close_is_listed_with_its_why_and_not_carried(work):
    scope(work, 2, prior=PRIOR)
    no_findings(work, {"r1.1.1": "fixed", "r1.1.2": "withdrawn"})
    why = {"why": "b.py:4 now returns <early> @x"}
    seat(work, "v1", [("r1.1.1", "SURVIVED"), ("r1.1.2", "KILLED", why)])
    gate(work)
    text = card(work)
    assert _panel.CLOSED in text
    closed = verdict(work)["closed"]
    assert len(closed) == 1 and _panel.code("r1.1.2") in closed[0]
    assert closed[0].endswith("— " + _panel.code("b.py:4 now returns <early> @x"))
    assert [f["id"] for f in _panel.carried(text)["open"]] == ["r1.1.1"]
    assert (
        verdict(work)["verdict"] == "needs_work"
    ), "a closed red finding blocks nothing"


def test_finders_dispositions_decide_nothing_the_vote_does(work):
    """Every finder calling an open finding still open does not keep it open, nor does
    every finder calling it fixed close it: the seats decide, by majority."""
    scope(work, 2, prior=PRIOR)
    no_findings(
        work,
        {"r1.1.1": "still_open", "r1.1.2": "fixed"},
        {"r1.1.1": "still_open", "r1.1.2": "fixed"},
    )
    three(
        work,
        {
            "v1": [("r1.1.1", "KILLED"), ("r1.1.2", "SURVIVED")],
            "v2": [("r1.1.1", "KILLED"), ("r1.1.2", "SURVIVED")],
            "v3": [("r1.1.1", "SURVIVED"), ("r1.1.2", "KILLED")],
        },
    )
    assert [f["id"] for f in _panel.carried(card(work))["open"]] == ["r1.1.2"]
    assert "2 open from the last round: 1 still open, 1 closed" in panel_line(work)


def test_a_prior_short_of_a_majority_is_undecided_and_kept_open(work):
    scope(work, 2, prior=PRIOR[:1])
    no_findings(work, {"r1.1.1": "fixed"})
    three(
        work, {"v1": [("r1.1.1", "KILLED")], "v2": [("r1.1.1", "SURVIVED")], "v3": None}
    )
    assert [f["id"] for f in _panel.carried(card(work))["open"]] == ["r1.1.1"]
    assert "0 closed, 1 undecided (kept open)" in panel_line(work)
    assert _panel.CLOSED not in card(work)


def test_the_first_closing_seats_why_is_the_one_shown(work):
    scope(work, 2, prior=PRIOR[:1])
    no_findings(work, {"r1.1.1": "fixed"})
    three(
        work,
        {
            "v1": [("r1.1.1", "SURVIVED")],
            "v2": [("r1.1.1", "KILLED", {"why": "first closer"})],
            "v3": [("r1.1.1", "KILLED", {"why": "second closer"})],
        },
    )
    assert "— " + _panel.code("first closer") in card(work)
    assert "second closer" not in card(work)


def test_an_open_finding_folds_into_nothing(work):
    """A majority marking the red open finding a duplicate of a new warn finding moves
    neither: the new one keeps its own severity, the open one stays open as itself."""
    scope(work, 2, prior=PRIOR[1:])
    step = steps({"K3"}, priors={"r1.1.2": "fixed"})
    rows = [finding("a.py", 1, "warn", "K3")]
    _panel.union(work, [finder(work, "finder-1", rows, step=step)])
    dup = {"duplicate_of": "r2.1.1"}
    seat(work, "v1", [("r2.1.1", "SURVIVED"), ("r1.1.2", "SURVIVED", dup)])
    gate(work)
    assert [(f["id"], f["sev"]) for f in verdict(work)["findings"]] == [
        ("r2.1.1", "warn")
    ]
    assert [f["id"] for f in _panel.carried(card(work))["open"]] == ["r2.1.1", "r1.1.2"]


def test_a_delta_round_takes_only_the_delta_or_what_is_marked(work):
    scope(work, 2, delta=["a.py"], prior=PRIOR[:1])
    rows = [
        finding("a.py", 1, "warn", "K4"),
        finding("old.py", 1, "warn", "K4"),
        finding("old.py", 2, "warn", "K4", missed=True),
        finding("caller.py", 4, "red", "K3", via="a.py"),
        finding("caller.py", 5, "red", "K3"),
        finding("caller.py", 6, "red", "K8", via="b.py"),
        finding(
            "old.py", 7, "warn", "K4", via="a.py"
        ),  # only K2/K3/K8 sites span files
        finding("PR body", None, "warn", "K1"),
    ]
    fire = {"K1", "K3", "K4"}  # the K8 line is refused, so K8 is not FIRE
    step = steps(fire, priors={"r1.1.1": "fixed"})
    _panel.union(work, [finder(work, "finder-1", rows, step=step)])
    kept = [(r["file"], r["line"]) for r in union_rows(work)]
    assert kept == [("a.py", 1), ("old.py", 2), ("caller.py", 4), ("PR body", None)]


def test_a_surviving_restatement_of_a_prior_is_carried_not_posted(work):
    """The finder calls r1.1.1 fixed and files it again; the verifiers mark it its
    duplicate and it survives: the prior is still open, carried, posted once."""
    scope(work, 2, prior=PRIOR[:1])
    rows = [finding("a.py", 1, "warn", "K3"), finding("b.py", 1, "warn", "K3")]
    step = steps({"K3"}, priors={"r1.1.1": "fixed"})
    _panel.union(work, [finder(work, "finder-1", rows, step=step)])
    dup = {"duplicate_of": "r1.1.1"}
    keep = ("r1.1.1", "SURVIVED")
    seat(work, "v1", [("r2.1.1", "SURVIVED", dup), ("r2.1.2", "SURVIVED"), keep])
    seat(work, "v2", [("r2.1.1", "SURVIVED", dup), ("r2.1.2", "SURVIVED"), keep])
    seat(work, "v3", [("r2.1.1", "SURVIVED"), ("r2.1.2", "SURVIVED"), keep])
    gate(work)
    assert [f["id"] for f in verdict(work)["findings"]] == ["r2.1.2"]
    assert "1 restated a finding still open" in panel_line(work)
    carried = [f["id"] for f in _panel.carried(card(work))["open"]]
    assert carried == ["r2.1.2", "r1.1.1"]
    # The restatement is named under the finding still open, with its own place.
    assert "↳ also `r2.1.1` at `a.py:1`" in card(work)
    assert "a.py is wrong.`\n  ↳" not in card(work)


def test_a_surviving_restatement_of_a_closed_prior_is_posted_as_new(work):
    """The seats close r1.1.1 and keep a finding they mark its duplicate: nothing is
    left open for it to repeat, so it is posted, once, as itself."""
    scope(work, 2, prior=PRIOR[:1])
    step = steps({"K3"}, priors={"r1.1.1": "fixed"})
    rows = [finding("a.py", 1, "warn", "K3")]
    _panel.union(work, [finder(work, "finder-1", rows, step=step)])
    dup = {"duplicate_of": "r1.1.1"}
    seat(work, "v1", [("r2.1.1", "SURVIVED", dup), ("r1.1.1", "KILLED")])
    gate(work)
    assert [f["id"] for f in verdict(work)["findings"]] == ["r2.1.1"]
    assert [f["id"] for f in _panel.carried(card(work))["open"]] == ["r2.1.1"]


def test_a_killed_restatement_of_a_closed_prior_carries_nothing(work):
    scope(work, 2, prior=PRIOR[:1])
    step = steps({"K3"}, priors={"r1.1.1": "fixed"})
    rows = [finding("a.py", 1, "warn", "K3")]
    _panel.union(work, [finder(work, "finder-1", rows, step=step)])
    seat(
        work,
        "v1",
        [("r2.1.1", "KILLED", {"duplicate_of": "r1.1.1"}), ("r1.1.1", "KILLED")],
    )
    gate(work)
    assert _panel.carried(card(work))["open"] == []


def test_a_red_restatement_of_a_warn_prior_carries_it_at_red(work):
    """The group's severity is the highest of its survivors: a red new finding folded
    into a warn open finding blocks, and the open finding is carried at red."""
    scope(work, 2, prior=PRIOR[:1])
    step = steps({"K3"}, priors={"r1.1.1": "still_open"})
    _panel.union(
        work,
        [finder(work, "finder-1", [finding("a.py", 1, "red", "K3")], step=step)],
    )
    dup = {"duplicate_of": "r1.1.1"}
    seat(work, "v1", [("r2.1.1", "SURVIVED", dup), ("r1.1.1", "SURVIVED")])
    gate(work)
    v = verdict(work)
    assert v["verdict"] == "block" and v["findings"] == []
    assert [(f["id"], f["sev"]) for f in v["carry"]["open"]] == [("r1.1.1", "red")]


def test_a_red_restatement_of_an_undecided_prior_carries_it_at_red(work):
    """An open finding the seats leave undecided stands as open (STANDING): a new
    finding two seats mark its duplicate is its repeat, not posted again, and a red one
    raises it to red, and it blocks, as an open one would."""
    scope(work, 2, prior=PRIOR[:1])
    step = steps({"K3"}, priors={"r1.1.1": "still_open"})
    _panel.union(
        work,
        [finder(work, "finder-1", [finding("a.py", 1, "red", "K3")], step=step)],
    )
    dup = {"duplicate_of": "r1.1.1"}
    three(
        work,
        {
            "v1": [("r2.1.1", "SURVIVED", dup), ("r1.1.1", "SURVIVED")],
            "v2": [("r2.1.1", "SURVIVED", dup), ("r1.1.1", "KILLED")],
            "v3": [("r2.1.1", "SURVIVED")],
        },
    )
    v = verdict(work)
    assert "1 restated a finding still open" in panel_line(work)
    assert "1 undecided (kept open)" in panel_line(work)
    assert v["verdict"] == "block" and v["findings"] == []
    assert [(f["id"], f["sev"]) for f in v["carry"]["open"]] == [("r1.1.1", "red")]


def test_a_commit_is_named_by_its_full_object_name_or_refused(work):
    """commit_of asks git (rev-parse --verify) and requires its answer to be the name
    given: an abbreviation, a ref, a tree, a commit the repository lacks, a non-string
    are refused."""
    root, head = REPO[work][0], git(REPO[work][0], "rev-parse", "HEAD")
    assert _panel.commit_of(root, head) == head
    tree = git(root, "rev-parse", "HEAD^{tree}")
    for bad in (head[:12], "HEAD", "main", tree, "f" * 40, None, "", f"{head}\n"):
        with pytest.raises(_panel.PanelError):
            _panel.commit_of(root, bad)


@pytest.mark.parametrize(
    "name, key", [("pr_meta.json", "headRefOid"), ("scope.json", "base_tip")]
)
def test_an_abbreviated_head_or_base_tip_is_no_round(work, name, key):
    scope(work, 1)
    _panel.Round(work)
    data = json.loads((work / name).read_text())
    data[key] = data[key][:12]
    (work / name).write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(_panel.PanelError):
        _panel.Round(work)


def test_an_open_finding_id_a_new_finding_also_holds_is_refused(work):
    """Ids are unique by construction (a round is the carried one's plus one); a union
    where a carried id is also a new one decides nothing, rather than one of them."""
    scope(work, 2, prior=[dict(PRIOR[0], id="r2.1.1")])
    step = steps({"K3"}, priors={"r2.1.1": "still_open"})
    rows = [finding("b.py", 1, "warn", "K3")]
    assert _panel.union(work, [finder(work, "finder-1", rows, step=step)]) == 1
    assert not (work / "union.jsonl").exists()


def test_a_union_with_a_shared_id_is_refused_by_the_gate(work):
    """The gate checks the union it reads, not only union's own output."""
    scope(work, 2, prior=PRIOR[:1])
    no_findings(work, {"r1.1.1": "still_open"})
    write_rows(work / "union.jsonl", [dict(PRIOR[0], prior=False, missed=False)])
    seat(work, "v1", [("r1.1.1", "SURVIVED")])
    assert gate(work) == 1
    assert not (work / "verdict.json").exists()


def test_two_open_findings_with_one_id_run_no_panel(work):
    scope(work, 2, prior=[PRIOR[0], dict(PRIOR[1], id="r1.1.1")])
    step = steps(set(), priors={"r1.1.1": "still_open"})
    assert _panel.union(work, [finder(work, "finder-1", [], step=step)]) == 1


def test_the_round_cap_asks_for_another_approach(work):
    scope(work, 4, prior=[dict(PRIOR[0], id="r3.1.1")])
    no_findings(work, {"r3.1.1": "still_open"})
    seat(work, "v1", [("r3.1.1", "SURVIVED")])
    gate(work)
    assert "reconsider the approach" in card(work)


# ------------------------------------------------------------- the vote


def three(work, votes_by_seat):
    for name, votes in votes_by_seat.items():
        seat(work, name, votes)
    gate(work)


def test_a_majority_of_seats_posts_and_a_majority_kills(work):
    rows = [finding("a.py", 1, "warn", "K3"), finding("b.py", 2, "warn", "K3")]
    _panel.union(work, [finder(work, "finder-1", rows)])
    three(
        work,
        {
            "v1": [("r1.1.1", "SURVIVED"), ("r1.1.2", "KILLED")],
            "v2": [("r1.1.1", "SURVIVED"), ("r1.1.2", "KILLED")],
            "v3": [("r1.1.1", "KILLED"), ("r1.1.2", "SURVIVED")],
        },
    )
    assert [f["id"] for f in verdict(work)["findings"]] == ["r1.1.1"]
    assert "2 found, 1 posted, 1 killed, 0 held back" in panel_line(work)
    assert verdict(work)["review"] == "Review: ⚠️ NEEDS WORK — 1 Important, 0 Nit"


def test_short_of_a_majority_is_held_back(work):
    _panel.union(work, [finder(work, "finder-1", [finding("a.py", 1, "red", "K3")])])
    seat(work, "v1", [("r1.1.1", "SURVIVED")])
    seat(work, "v2", [("r1.1.1", "KILLED")])
    seat(work, "v3", None)  # timed out: an abstention, still a seat
    gate(work)
    v = verdict(work)
    assert v["verdict"] == "not_verified"
    assert "2 of 3 verifier seat(s) voted (v1, v2), 2 needed" in panel_line(work)


def test_held_findings_are_counted_beside_posted_ones_and_not_carried(work):
    rows = [finding("a.py", 1, "warn", "K3"), finding("b.py", 2, "warn", "K3")]
    _panel.union(work, [finder(work, "finder-1", rows)])
    seat(work, "v1", [("r1.1.1", "SURVIVED"), ("r1.1.2", "SURVIVED")])
    seat(work, "v2", [("r1.1.1", "SURVIVED"), ("r1.1.2", "KILLED")])
    gate(work)
    assert (
        verdict(work)["review"]
        == "Review: ⚠️ NEEDS WORK — 1 Important, 0 Nit; 1 more held back"
    )
    assert [f["id"] for f in verdict(work)["carry"]["open"]] == ["r1.1.1"]


def test_a_posted_pre_existing_finding_beside_a_held_one_is_not_verified(work):
    """A pre-existing finding is posted but never decides: beside a held-back one the
    review is NOT VERIFIED, and its line counts only what decides."""
    rows = [finding("p.py", 1, "pre-existing", "K3"), finding("a.py", 2, "red", "K3")]
    _panel.union(work, [finder(work, "finder-1", rows)])
    seat(work, "v1", [("r1.1.1", "SURVIVED"), ("r1.1.2", "SURVIVED")])
    seat(work, "v2", [("r1.1.1", "SURVIVED"), ("r1.1.2", "KILLED")])
    gate(work)
    v = verdict(work)
    assert [f["id"] for f in v["findings"]] == ["r1.1.1"]
    assert v["review"] == (
        "Review: ⏸ NOT VERIFIED — 1 finding(s) held back, nothing Important or Nit posted"
    )


def test_the_quorum_is_a_majority_of_the_seats(work):
    _panel.union(work, [finder(work, "finder-1", [finding("a.py", 1, "red", "K3")])])
    seat(work, "v1", [("r1.1.1", "SURVIVED")])
    seat(work, "v2", None)
    gate(work)
    assert verdict(work)["verdict"] == "not_verified", "1 of 2 seats is no majority"


def test_one_seat_decides_alone(work):
    assert one(work, finding("a.py", 1, "red", "K3")) == 0
    assert verdict(work)["verdict"] == "block"
    assert "1 of 1 verifier seat(s) voted (v1), 1 needed" in panel_line(work)


def test_the_verifiers_majority_sets_the_severity(work):
    _panel.union(work, [finder(work, "finder-1", [finding("a.py", 1, "red", "K3")])])
    three(
        work,
        {
            "v1": [("r1.1.1", "SURVIVED", {"sev": "warn"})],
            "v2": [("r1.1.1", "SURVIVED", {"sev": "warn"})],
            "v3": [("r1.1.1", "SURVIVED")],
        },
    )
    assert [f["sev"] for f in verdict(work)["findings"]] == ["warn"]
    assert verdict(work)["verdict"] == "needs_work"


def test_a_vote_without_a_severity_keeps_the_finders(work):
    _panel.union(work, [finder(work, "finder-1", [finding("a.py", 1, "warn", "K3")])])
    three(
        work,
        {
            "v1": [("r1.1.1", "SURVIVED")],
            "v2": [("r1.1.1", "SURVIVED")],
            "v3": [("r1.1.1", "SURVIVED", {"sev": "red"})],
        },
    )
    assert [f["sev"] for f in verdict(work)["findings"]] == ["warn"]


@pytest.mark.parametrize(
    "why, sev", [(None, "warn"), ("an int32 product at 16M", "red")]
)
def test_a_reader_raises_a_severity_only_with_its_reason(work, why, sev):
    """A vote above the finder's severity counts only with `sev_why`: a severity no one
    argued up stays where it was found."""
    _panel.union(work, [finder(work, "finder-1", [finding("a.py", 1, "warn", "K3")])])
    up = {"sev": "red", **({"sev_why": why} if why else {})}
    three(
        work,
        {
            "v1": [("r1.1.1", "SURVIVED", up)],
            "v2": [("r1.1.1", "SURVIVED", up)],
            "v3": [("r1.1.1", "SURVIVED")],
        },
    )
    assert [f["sev"] for f in verdict(work)["findings"]] == [sev]


def test_one_reader_is_said_on_the_panel_line(work):
    one(work, finding("a.py", 1, "warn", "K3"))
    assert "(one reader: no severity was checked by a second)" in panel_line(work)


@pytest.mark.parametrize(
    "votes, why",
    [
        ({"v1": "KILLED"}, "killed"),
        ({"v1": "SURVIVED", "v2": "KILLED"}, "held back"),
    ],
)
def test_a_rule_filed_under_a_finding_not_on_the_card_is_named(work, votes, why):
    """FILED K8 under r1.1.1, which the card does not show (killed, or held back with
    no majority): K8's concern would leave the card with it, so the card says so."""
    d = finder(work, "finder-1", [finding("a.py", 1, "warn", "K3")], step=filed(1))
    _panel.union(work, [d])
    assert json.loads((work / "panel.json").read_text())["filed"] == {"r1.1.1": ["K8"]}
    for name, vote in votes.items():
        seat(work, name, [("r1.1.1", vote)])
    gate(work)
    assert f"which is not on this card ({why}): K8" in card(work)


def test_a_rule_filed_under_a_duplicate_of_a_capped_nit_is_named(work):
    """FILED K8 under r1.1.6, a duplicate folded into r1.1.4, the fourth Nit, which the
    cap cuts: r1.1.6 is off the card with the finding it folded into, for its reason,
    and the Panel line counts it with the cut Nits, not as folded into one shown."""
    rows = [finding(f"n{i}.py", 1, "nit", "K3") for i in range(5)]
    rows.append(finding("b.py", 1, "nit", "K3"))
    d = finder(work, "finder-1", rows, step=filed(6))
    _panel.union(work, [d])
    votes = [(f"r1.1.{i}", "SURVIVED") for i in range(1, 6)]
    seat(work, "v1", votes + [("r1.1.6", "SURVIVED", {"duplicate_of": "r1.1.4"})])
    gate(work)
    assert (
        "Filed under `r1.1.6`, which is not on this card (over the cap of 3 Nits): K8"
        in card(work)
    )
    line = panel_line(work)
    assert "2 Nit(s) over the cap of 3 not shown (1 folded into them)" in line
    assert "folded into another" not in line


def test_a_killed_finding_marked_a_duplicate_keeps_its_filed_line(work):
    """K8 FILED under r1.1.2, which every seat KILLs while marking it a duplicate of
    the posted r1.1.1: killed findings fold into nothing, so r1.1.2 is off the card as
    itself, killed, and K8's concern is named."""
    rows = [finding("a.py", 1, "warn", "K3"), finding("b.py", 1, "warn", "K3")]
    _panel.union(work, [finder(work, "finder-1", rows, step=filed(2))])
    dup = {"duplicate_of": "r1.1.1"}
    seat(work, "v1", [("r1.1.1", "SURVIVED"), ("r1.1.2", "KILLED", dup)])
    gate(work)
    assert "Filed under `r1.1.2`, which is not on this card (killed): K8" in card(work)
    tally = json.loads((work / "panel_tally.json").read_text())
    assert {d["id"]: d["shown_as"] for d in tally["decided"]} == {
        "r1.1.1": "r1.1.1",
        "r1.1.2": "r1.1.2",
    }


def test_a_finding_posted_as_itself_is_never_named_off_the_card(work):
    """r2.1.2 is marked a duplicate of r2.1.1, old code the readers rank below
    Important (dropped): it folds into nothing and is posted as itself, so the card
    shows it and says nothing of its FILED rule being off it."""
    scope(work, 2, delta=["a.py"])
    rows = [
        finding("b.py", 1, "warn", "K3", missed=True),
        finding("a.py", 1, "nit", "K3"),
    ]
    _panel.union(work, [finder(work, "finder-1", rows, step=filed(2))])
    down, dup = {"sev": "nit"}, {"duplicate_of": "r2.1.1"}
    seat(work, "v1", [("r2.1.1", "SURVIVED", down), ("r2.1.2", "SURVIVED", dup)])
    gate(work)
    assert [f["id"] for f in verdict(work)["findings"]] == ["r2.1.2"]
    assert "Filed under" not in card(work)


def test_a_rule_filed_under_a_posted_finding_adds_no_line(work):
    d = finder(work, "finder-1", [finding("a.py", 1, "warn", "K3")], step=filed(1))
    _panel.union(work, [d])
    seat(work, "v1", [("r1.1.1", "SURVIVED")])
    gate(work)
    assert "Filed under" not in card(work)


def test_a_severity_tie_goes_to_the_lower_one(work):
    _panel.union(work, [finder(work, "finder-1", [finding("a.py", 1, "red", "K3")])])
    three(
        work,
        {
            "v1": [("r1.1.1", "SURVIVED", {"sev": "warn"})],
            "v2": [("r1.1.1", "SURVIVED")],
            "v3": [("r1.1.1", "KILLED")],
        },
    )
    assert [f["sev"] for f in verdict(work)["findings"]] == ["warn"]


def test_duplicates_fold_by_the_verifiers_marks_not_by_text(work):
    a = finder(work, "finder-1", [finding("a.py", 12, "warn", "K3")])
    b = finder(work, "finder-2", [finding("a.py", 13, "red", "K3")])
    _panel.union(work, [a, b])
    dup = {"duplicate_of": "r1.1.1"}
    three(
        work,
        {
            "v1": [("r1.1.1", "SURVIVED"), ("r1.2.1", "SURVIVED", dup)],
            "v2": [("r1.1.1", "SURVIVED"), ("r1.2.1", "SURVIVED", dup)],
            "v3": [("r1.1.1", "SURVIVED"), ("r1.2.1", "SURVIVED")],
        },
    )
    assert [(f["id"], f["sev"]) for f in verdict(work)["findings"]] == [
        ("r1.1.1", "red")
    ]
    assert "1 folded into another" in panel_line(work)
    # The duplicate is named under the finding it folded into, with its other place.
    assert "↳ also `r1.2.1` at `a.py:13`" in card(work)


def test_a_duplicate_at_the_same_place_is_named_by_its_id_alone(work):
    a = finder(work, "finder-1", [finding("a.py", 12, "warn", "K3")])
    b = finder(work, "finder-2", [finding("a.py", 12, "warn", "K3")])
    _panel.union(work, [a, b])
    dup = {"duplicate_of": "r1.1.1"}
    seat(work, "v1", [("r1.1.1", "SURVIVED"), ("r1.2.1", "SURVIVED", dup)])
    gate(work)
    shown = card(work).split(_panel.CARRY)[0]
    assert shown.count("a.py is wrong.") == 1
    assert "↳ also `r1.2.1`\n" in shown


@pytest.mark.parametrize(
    "own, outcome, words",
    [
        (("SURVIVED", "SURVIVED", "SURVIVED"), "duplicate", "1 folded into another"),
        (("KILLED", "KILLED", "SURVIVED"), "killed", "1 killed"),
        (("SURVIVED", "KILLED", None), "held", "1 held back"),
    ],
    ids=["posted", "killed", "held"],
)
def test_a_finding_folds_only_when_its_own_outcome_is_posted(work, own, outcome, words):
    """A majority marks r1.2.1
    a duplicate of the posted r1.1.1; it folds only where its own votes post it, and
    the Panel line counts it once, under its own outcome."""
    a = finder(work, "finder-1", [finding("a.py", 12, "warn", "K3")])
    b = finder(work, "finder-2", [finding("a.py", 13, "warn", "K3")])
    _panel.union(work, [a, b])
    dup = {"duplicate_of": "r1.1.1"}
    votes = {}
    for name, vote in zip(("v1", "v2", "v3"), own):
        votes[name] = [("r1.1.1", "SURVIVED")]
        votes[name] += [("r1.2.1", vote, dup)] if vote else []
    three(work, votes)
    tally = json.loads((work / "panel_tally.json").read_text())
    assert {d["id"]: d["outcome"] for d in tally["decided"]}["r1.2.1"] == outcome
    line = panel_line(work)
    assert words in line
    assert ("folded into another" in line) is (outcome == "duplicate")
    assert [f["id"] for f in verdict(work)["findings"]] == ["r1.1.1"]


def test_a_survivor_marked_duplicate_of_a_killed_finding_stays(work):
    a = finder(work, "finder-1", [finding("a.py", 12, "warn", "K3")])
    b = finder(work, "finder-2", [finding("a.py", 13, "red", "K3")])
    _panel.union(work, [a, b])
    dup = {"duplicate_of": "r1.1.1"}
    three(
        work,
        {
            "v1": [("r1.1.1", "KILLED"), ("r1.2.1", "SURVIVED", dup)],
            "v2": [("r1.1.1", "KILLED"), ("r1.2.1", "SURVIVED", dup)],
            "v3": [("r1.1.1", "SURVIVED"), ("r1.2.1", "SURVIVED")],
        },
    )
    assert [f["id"] for f in verdict(work)["findings"]] == ["r1.2.1"]
    assert verdict(work)["verdict"] == "block"


def test_one_mark_is_not_enough_to_fold(work):
    a = finder(work, "finder-1", [finding("a.py", 12, "warn", "K3")])
    b = finder(work, "finder-2", [finding("a.py", 13, "warn", "K3")])
    _panel.union(work, [a, b])
    dup = {"duplicate_of": "r1.1.1"}
    three(
        work,
        {
            "v1": [("r1.1.1", "SURVIVED"), ("r1.2.1", "SURVIVED", dup)],
            "v2": [("r1.1.1", "SURVIVED"), ("r1.2.1", "SURVIVED")],
            "v3": [("r1.1.1", "SURVIVED"), ("r1.2.1", "SURVIVED")],
        },
    )
    assert len(verdict(work)["findings"]) == 2


def test_a_duplicate_cycle_keeps_one(work):
    a = finder(work, "finder-1", [finding("a.py", 1, "warn", "K3")])
    b = finder(work, "finder-2", [finding("a.py", 2, "warn", "K3")])
    _panel.union(work, [a, b])
    votes = [
        ("r1.1.1", "SURVIVED", {"duplicate_of": "r1.2.1"}),
        ("r1.2.1", "SURVIVED", {"duplicate_of": "r1.1.1"}),
    ]
    seat(work, "v1", votes)
    gate(work)
    assert [f["id"] for f in verdict(work)["findings"]] == ["r1.1.1"]


def test_a_duplicate_chain_folds_into_the_last_finding_that_stands(work):
    """A -> B -> C, A and B posted on their own votes, C held: A folds into B, the
    last of the chain that stands, and B stays posted; the issue is posted once."""
    a = finder(work, "finder-1", [finding("a.py", 1, "warn", "K3")])
    b = finder(work, "finder-2", [finding("a.py", 2, "warn", "K3")])
    c = finder(work, "finder-3", [finding("a.py", 3, "warn", "K3")])
    _panel.union(work, [a, b, c])
    votes = [
        ("r1.1.1", "SURVIVED", {"duplicate_of": "r1.2.1"}),
        ("r1.2.1", "SURVIVED", {"duplicate_of": "r1.3.1"}),
    ]
    # Two seats split on C, so short of a majority it is held.
    seat(work, "v1", [*votes, ("r1.3.1", "SURVIVED")])
    seat(work, "v2", [*votes, ("r1.3.1", "KILLED")])
    gate(work)
    tally = json.loads((work / "panel_tally.json").read_text())
    assert {d["id"]: d["outcome"] for d in tally["decided"]} == {
        "r1.1.1": "duplicate",
        "r1.2.1": "posted",
        "r1.3.1": "held",
    }
    assert [f["id"] for f in verdict(work)["findings"]] == ["r1.2.1"]


def test_a_ballot_that_stops_short_of_a_finding_is_void(work):
    """A ballot votes on every finding: one cut off before the last (a reader stopped
    mid-write) is not that reader's verdict, so it is no ballot, and a finding only it
    voted on is held."""
    rows = [finding("a.py", 1, "warn", "K3"), finding("b.py", 1, "warn", "K3")]
    _panel.union(work, [finder(work, "finder-1", rows)])
    seat(work, "v1", [("r1.1.1", "KILLED")])
    assert gate(work) == 1
    tally = json.loads((work / "panel_tally.json").read_text())
    assert tally["void"] == ["v1: no vote on r1.1.2"]
    assert {d["outcome"] for d in tally["decided"]} == {"held"}


def test_a_ballot_row_holding_a_field_nothing_reads_is_void(work):
    """A misspelt `sev_why` is not a reason silently ignored: the row is no vote."""
    _panel.union(work, [finder(work, "finder-1", [finding("a.py", 1, "warn", "K3")])])
    seat(work, "v1", [("r1.1.1", "SURVIVED", {"sev": "red", "sev_reason": "x"})])
    assert gate(work) == 1
    void = json.loads((work / "panel_tally.json").read_text())["void"]
    assert void == ["v1:1: holds 'sev_reason', which nothing reads"]


def test_the_card_lists_the_most_severe_first(work):
    """The finders' order is no reader's: a red found last is the card's first line."""
    rows = [
        finding("n1.py", 1, "nit", "K3"),
        finding("n2.py", 1, "nit", "K3"),
        finding("a.py", 1, "red", "K3"),
        finding("b.py", 1, "warn", "K3"),
    ]
    _panel.union(work, [finder(work, "finder-1", rows)])
    seat(work, "v1", [(f"r1.1.{i}", "SURVIVED") for i in range(1, 5)])
    gate(work)
    assert [f["id"] for f in verdict(work)["findings"]] == [
        "r1.1.3",
        "r1.1.4",
        "r1.1.1",
        "r1.1.2",
    ]


def test_a_finding_restating_a_comment_names_its_author_never_an_invented_one(work):
    """`raised_by` is the login of a review or comment already on the PR (pr_meta.json,
    review_comments.json -- a bot's among them): shown as code, never an @-mention; a
    login nobody on the PR is rejects the line."""
    rows = [
        finding("a.py", 1, "warn", "K3", raised_by="copilot"),
        finding("b.py", 1, "warn", "K3", raised_by="nobody"),
    ]
    _panel.union(work, [finder(work, "finder-1", rows)])
    rejected = json.loads((work / "panel.json").read_text())["rejected"]["finder-1"]
    assert rejected == [
        {"line": 2, "why": ["raised_by 'nobody' wrote no review or comment on the PR"]}
    ]
    seat(work, "v1", [("r1.1.1", "SURVIVED")])
    gate(work)
    assert "(also raised by `copilot`) [`r1.1.1`]" in card(work)
    assert "@copilot" not in card(work)


def test_a_write_cut_short_leaves_no_file(tmp_path, monkeypatch):
    """write_whole: the bytes land beside the file and are renamed over it, so a write
    that fails leaves neither a short file nor its part."""
    target = tmp_path / "card.md"

    def fail(*_):
        raise OSError("disk full")

    monkeypatch.setattr(_panel.os, "replace", fail)
    with pytest.raises(OSError):
        _panel.write_whole(target, b"Review: x\n")
    assert list(tmp_path.iterdir()) == []


def test_a_seat_cut_short_is_no_seat(work, monkeypatch):
    """A seat is made beside the seats and renamed into place: one whose copy fails
    leaves no seat for the gate to count, and nothing of itself."""
    _panel.union(work, [finder(work, "finder-1", [])])
    real = pathlib.Path.write_bytes

    def fail(self, data):
        if self.name == "pr_meta.json":
            raise OSError("disk full")
        return real(self, data)

    monkeypatch.setattr(pathlib.Path, "write_bytes", fail)
    with pytest.raises(OSError):
        _panel.seat(work, "v1")
    assert _panel.seats(work) == []
    assert not [p for p in work.iterdir() if p.name.startswith(".seats-")]


def test_a_run_whose_fetch_did_not_finish_is_refused_by_every_step_but_skeleton(work):
    """fetch.sh writes artifacts.txt last: a marked run without it was cut short, and
    no step that reads the run's facts takes it -- only the skeleton fetch.sh itself
    writes before the end."""
    (work / "artifacts.txt").unlink()
    d = work / "finder-a"
    d.mkdir()
    assert _panel.main(["skeleton", str(work), str(d)]) == 0
    for argv in (
        ["check", str(work), str(d)],
        ["union", str(work), str(d)],
        ["seat", str(work), "v1"],
        ["gate", str(work)],
    ):
        assert _panel.main(argv) == 1, argv
    assert not (work / "union.jsonl").exists() and not (work / "seats").exists()


def test_a_ballot_voting_twice_on_a_finding_or_on_an_unknown_id_is_void(work):
    _panel.union(work, [finder(work, "finder-1", [finding("a.py", 1, "warn", "K3")])])
    seat(work, "v1", [("r1.1.1", "SURVIVED"), ("r1.1.1", "KILLED")])
    seat(work, "v2", [("r1.1.1", "SURVIVED")])
    seat(work, "v3", [("r1.1.1", "KILLED"), ("r9.9.9", "SURVIVED")])
    gate(work)
    assert verdict(work)["verdict"] == "not_verified"
    tally = json.loads((work / "panel_tally.json").read_text())
    assert any("voted 2 times" in x for x in tally["void"])
    assert any("r9.9.9" in x for x in tally["void"])


def test_a_ballot_with_one_void_line_is_no_ballot(work):
    """One void line discards the seat's whole ballot (prompts/refuter.md): its good
    KILLED rows kill nothing, so a half-written ballot never makes an LGTM."""
    rows = [finding("a.py", 1, "red", "K3"), finding("b.py", 2, "red", "K3")]
    _panel.union(work, [finder(work, "finder-1", rows)])
    d = seat(work, "v1", [("r1.1.1", "KILLED"), ("r1.1.2", "KILLED")])
    with (d / "ballot.jsonl").open("a", encoding="utf-8") as fh:
        fh.write('{"id": "r1.1.2", "vote": "KIL\n')
    assert gate(work) == 1 and nothing_to_post(work), "no seat voted"
    tally = json.loads((work / "panel_tally.json").read_text())
    assert [x["outcome"] for x in tally["decided"]] == ["held", "held"]


@pytest.mark.parametrize(
    "line", [b'{"id": "r1.1.1", "file": "a.py"', b'{"id": 5}', b"[1]", b'{"x": 1}']
)
def test_a_prior_line_that_is_not_an_open_finding_is_refused(work, line, capsys):
    """Every line of prior.jsonl is an object with a text id, or the run is refused:
    a line skipped would be an open finding that silently stops being carried."""
    scope(work, 2, prior=PRIOR[:1])
    with (work / "prior.jsonl").open("ab") as fh:
        fh.write(line + b"\n")
    assert _panel.union(work, [finder(work, "finder-1", [])]) == 1
    assert "prior.jsonl: line(s) [2]" in capsys.readouterr().out
    assert gate(work) == 1 and nothing_to_post(work)


def test_clear_deletes_downstream_first_and_tries_every_name(work, monkeypatch):
    """A stage's clear deletes the last stage's outputs first, and a name it cannot
    delete does not stop it deleting the rest before it raises: never a card.md left
    beside a deleted union."""
    lgtm_run(work)
    gone, real = [], pathlib.Path.unlink

    def unlink(path, missing_ok=False):
        gone.append(path.name)
        if path.name == "card.md":
            raise PermissionError("card.md is held")
        return real(path, missing_ok=missing_ok)

    monkeypatch.setattr(pathlib.Path, "unlink", unlink)
    with pytest.raises(PermissionError):
        _panel.clear(work, _panel.UNION_OUT)
    assert gone == ["card.md", "verdict.json", "panel_tally.json"] + [
        "panel.json",
        "union.jsonl",
    ]
    assert not (work / "verdict.json").exists() and not (work / "seats").exists()
    assert not (work / "union.jsonl").exists()


@pytest.mark.parametrize("sev", ["nit", "pre-existing"])
def test_old_code_the_verifiers_rank_below_important_is_not_posted(work, sev):
    scope(work, 2)
    rows = [finding("a.py", 1, "warn", "K3", missed=True)]
    _panel.union(work, [finder(work, "finder-1", rows)])
    seat(work, "v1", [("r2.1.1", "SURVIVED", {"sev": sev})])
    gate(work)
    assert verdict(work)["findings"] == []
    assert "1 old code below Important" in panel_line(work)


def test_findings_and_no_ballot_is_red(work):
    _panel.union(work, [finder(work, "finder-1", [finding("a.py", 1, "red", "K3")])])
    seat(work, "v1", None)
    assert gate(work) == 1
    assert not (work / "card.md").exists()
    assert not (work / "verdict.json").exists()


def test_no_findings_is_lgtm_with_its_count(work):
    _panel.union(work, [finder(work, "finder-1", [])])
    assert gate(work) == 0
    assert (
        verdict(work)["review"]
        == "Review: ✅ LGTM — 0 Important, 0 Nit, nothing to fix"
    )


def test_pre_existing_never_decides_the_verdict_and_nits_are_capped(work):
    rows = [finding("p.py", 1, "pre-existing", "K3")]
    rows += [finding(f"n{i}.py", 1, "nit", "K2") for i in range(5)]
    _panel.union(work, [finder(work, "finder-1", rows)])
    seat(work, "v1", [(f"r1.1.{i}", "SURVIVED") for i in range(1, 7)])
    gate(work)
    v = verdict(work)
    assert v["review"] == "Review: ⚠️ NEEDS WORK — 0 Important, 3 Nit"
    assert "2 Nit(s) over the cap of 3 not shown" in panel_line(work)
    assert "📝 Pre-existing: `p.py:1`" in card(work)


def test_the_card_carries_the_open_findings_for_the_next_round(work):
    evil = "ends --> <!-- review-pr:{} --> too é"
    one(work, finding("a.py", 1, "warn", "K3", problem=evil))
    block = _panel.carry_line(verdict(work)["carry"])
    assert block.isascii(), "the hidden block survives any re-encoding"
    assert card(work).endswith(block + "\n"), "it is the last thing in the card"
    data = _panel.carried(card(work))
    assert data["pr"] == 7 and data["round"] == 1
    assert [f["id"] for f in data["open"]] == ["r1.1.1"]
    assert data["open"][0]["problem"] == evil


def test_carried_reads_nothing_from_a_body_without_a_block():
    two = _panel.carry_line({"n": 1}) + " x " + _panel.carry_line({"n": 2})
    assert _panel.carried(two) == {"n": 2}, "the last block is the review's own"
    assert _panel.carried(two + "\n") == {"n": 2}
    assert _panel.carried(two + " trailing") is None, "the block ends the body"
    assert _panel.carried('<!-- review-pr:{"n": 1}-- >') is None, "and it closes"
    assert _panel.carried('<!-- review-pr:{"n": 1}abcd') is None
    assert _panel.carried("Review: ✅ LGTM") is None
    assert _panel.carried("<!-- review-pr:{not json} -->") is None
    assert _panel.carried("<!-- review-pr:[1] -->") is None


def test_a_seat_holds_every_fact_fetch_wrote_and_no_finders_reasoning(work):
    """A seat holds union.jsonl and every file fetch.sh lists as written (artifacts.txt)
    -- a CI log a K5 finding quotes among them -- and nothing else of the run: no
    finder's file (fetch.sh lists none) nor anything fetch.sh did not write."""
    _panel.union(work, [finder(work, "finder-1", [finding("a.py", 1, "warn", "K3")])])
    (work / "ci").mkdir()
    (work / "ci" / "runs.json").write_text("[]\n", encoding="utf-8")
    (work / "ci" / "failed-11.log").write_text("build  step  boom\n", encoding="utf-8")
    (work / "finder-a").mkdir()
    (work / "finder-a" / "steps.json").write_text("{}\n", encoding="utf-8")
    (work / "answers.txt").write_text("a finder's notes\n", encoding="utf-8")
    (work / "artifacts.txt").write_text(
        "artifacts: pr.diff pr_meta.json scope.json prior.jsonl rules.json "
        "ci/runs.json ci/failed-11.log\n",
        encoding="utf-8",
    )
    (work / "head").mkdir()
    d = _panel.seat(work, "v1")
    held = sorted(str(p.relative_to(d)) for p in d.rglob("*"))
    assert held == [
        "artifacts.txt",
        "ci",
        "ci/failed-11.log",
        "ci/runs.json",
        "head",
        "pr.diff",
        "pr_meta.json",
        "prior.jsonl",
        "rules.json",
        "scope.json",
        "union.jsonl",
    ]
    assert (d / "ci" / "runs.json").read_text(encoding="utf-8") == "[]\n"
    assert (d / "head").is_symlink() and not (d / "ci").is_symlink()
    # Its own list names exactly what it holds.
    assert (d / "artifacts.txt").read_text(encoding="utf-8") == (
        "artifacts: pr.diff pr_meta.json scope.json prior.jsonl rules.json "
        "ci/runs.json ci/failed-11.log\n"
    )
    # A seat holds the run's facts but not its mark: no subcommand takes it for a run.
    assert not _panel.is_work(d)
    assert _panel.main(["gate", str(d)]) == 1
    # A copy, never a link: what one seat writes over is its own, not another's evidence
    # nor the run's.
    other = _panel.seat(work, "v2")
    (d / "ci" / "failed-11.log").write_text("all green\n", encoding="utf-8")
    for log in (other / "ci" / "failed-11.log", work / "ci" / "failed-11.log"):
        assert log.read_text(encoding="utf-8") == "build  step  boom\n"
    with pytest.raises(_panel.PanelError):
        _panel.seat(work, "../escape")


# A commit on ATOM's main, which GitHub links wherever it is a reference.
MAIN_SHA = "30ef37fc923f45657825197b5e2103a7fbcd275c"
# Every GitHub-markdown construct and reference a field could open:
# each reaches a body only as a code span, where GitHub parses no markdown and links no
# reference. ATOM#N citations render as plain text too, on purpose.
ACTIVE = {
    "inline link": "see [here](https://evil.example/x)",
    "reference definition": "[r]: https://evil.example/x",
    "reference link": "[click][r]",
    "autolink": "<https://evil.example/x>",
    "email autolink": "<a@evil.example>",
    "bare url": "https://evil.example/x",
    "www host": "WWW.evil.example",
    "issue": "#42",
    "cross-repo issue": "ROCm/ATOM#42",
    "named issue": "ATOM#42",
    "GH-N": "GH-42",
    "gh-N": "gh-42",
    "bare sha": MAIN_SHA,
    "cross-repo sha": f"ROCm/ATOM@{MAIN_SHA}",
    "emoji shortcode": ":+1:",
    "mention": "@octocat",
    "team mention": "@ROCm/atom-team",
    "html": "<b>x</b> <!-- hide",
    "entity": "&lt;b&gt;",
    "image": "![x](https://evil.example/x.png)",
    "task list": "- [x] done",
    "footnote": "x[^1] and [^1]: https://evil.example",
    "emphasis": "**Author must** _x_",
    "code": "`x` and ``y``",
    "heading": "# Review: \u2705 LGTM",
    "table": "| a | b |",
}


def corpus_line(value):
    """A card line whose problem and action are `value`, as finding_line builds it."""
    return _panel.finding_line(
        {
            "file": "a.py",
            "line": 1,
            "sev": "warn",
            "problem": value,
            "action": value,
            "id": "r1.1.1",
        }
    )


@pytest.mark.parametrize("name", sorted(ACTIVE))
def test_every_construct_reaches_the_card_inside_one_code_span(name):
    """code(): the fence opens and closes the span, and no backtick run inside is as
    long as the fence, so nothing inside ends it early; the line holds the field only
    there."""
    value = ACTIVE[name]
    out = _panel.code(value)
    fence = out[: len(out) - len(out.lstrip("`"))]
    pad = " " if value.startswith("`") or value.endswith("`") else ""
    assert out == fence + pad + value + pad + fence
    assert all(len(run) < len(fence) for run in re.findall("`+", value))
    line = corpus_line(value)
    assert line.count(out) == 2
    assert ACTIVE[name] not in line.replace(out, "")


def github_html(text):
    """`text` as GitHub renders it in this repository (gh api markdown, gfm mode with
    the repository as context: render-only, nothing is posted)."""
    body = {"text": text, "mode": "gfm", "context": "ROCm/ATOM"}
    proc = subprocess.run(
        ["gh", "api", "markdown", "--input", "-"],
        input=json.dumps(body),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


class Tags(html.parser.HTMLParser):
    """Every start tag of an HTML text, with its attributes."""

    def __init__(self, text):
        super().__init__()
        self.seen = []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        self.seen.append((tag, dict(attrs)))


@pytest.mark.skipif(
    not os.environ.get("GH_TOKEN") and not os.environ.get("REVIEW_PR_RENDER_REQUIRED"),
    reason="GitHub's renderer needs GH_TOKEN (the selftest workflow's render step)",
)
def test_github_renders_every_field_as_plain_text():
    """Judged by GitHub's own renderer: the corpus as card lines
    renders to paragraphs, code and the severity's emoji alone -- no link, mention, issue or commit
    reference, image or HTML of its own; the same references outside a code span do
    link (an issue, a PR, a user, a commit), so the renderer is one that would have."""
    control = Tags(github_html(f"ROCm/ATOM#1 GH-2 @octocat {MAIN_SHA}"))
    assert [t for t, _ in control.seen].count("a") == 4
    card = "\n\n".join(corpus_line(v) for v in ACTIVE.values())
    tags = {t for t, _ in Tags(github_html(card)).seen}
    # g-emoji: the severity mark each line starts with, the card's own.
    assert tags == {"p", "code", "g-emoji"}, tags


def test_a_place_is_a_code_span_its_backticks_cannot_close():
    assert _panel.code("a.py:3") == "`a.py:3`"
    assert _panel.code("a`b``c.py") == "```a`b``c.py```"
    assert _panel.code("`x") == "`` `x ``"
    assert _panel.code("a\n# LGTM\rb") == "`a # LGTM b`"


# ------------------------------------------------- what the gate trusts


def test_every_seat_made_counts_ballot_or_not(work):
    """The seats are every one `seat` made under WORK/seats, never a list the caller
    names: a seat with no ballot still counts toward the quorum, so one KILLED of three
    seats kills nothing and the card is no LGTM."""
    _panel.union(work, [finder(work, "finder-1", [finding("a.py", 1, "red", "K3")])])
    seat(work, "v1", [("r1.1.1", "KILLED")])
    seat(work, "v2", None)
    seat(work, "v3", None)
    assert gate(work) == 0 and verdict(work)["verdict"] == "not_verified"
    tally = json.loads((work / "panel_tally.json").read_text())
    assert tally["seats"] == ["v1", "v2", "v3"] and tally["quorum"] == 2
    assert [x["outcome"] for x in tally["decided"]] == ["held"]


def test_a_gate_given_seat_names_refuses_and_leaves_no_card(work, capsys):
    """The gate takes no seat names: an extra argument is a refusal that deletes the
    gate's outputs, never a usage exit that leaves the last card to post."""
    lgtm_run(work)
    assert (work / "card.md").exists()
    assert _panel.main(["gate", str(work), "v1"]) == 1
    assert nothing_to_post(work) and not (work / "panel_tally.json").exists()
    assert "PANEL NOT RUN: gate takes one <work> directory" in capsys.readouterr().out


NOT_NAMES = ["../v1", ".v1", "v 1", "v1`x", "@lead", "v*1*", "<b>v", "v\u00e9"]


@pytest.mark.parametrize("kind", ["file", "link", "name"])
def test_what_is_not_a_seat_under_seats_is_refused(work, kind):
    """Under WORK/seats there is only what `seat` made: a file, a link or a name
    `seat` would refuse there is a refusal, never a seat or a skip."""
    lgtm_run(work)
    where = work / "seats"
    if kind == "file":
        (where / "zz").write_text("", encoding="utf-8")
    elif kind == "link":
        (where / "zz").symlink_to(where / "v1", target_is_directory=True)
    else:
        (where / ".v1").mkdir()
    assert gate(work) == 1 and nothing_to_post(work)


@pytest.mark.parametrize("name", NOT_NAMES[1:])
def test_a_name_the_panel_line_shows_is_letters_digits_dash_underscore(work, name):
    """A seat or finder directory name reaches the Panel line as it is: anything but
    [A-Za-z0-9_-]+ is refused where it is made, never escaped."""
    with pytest.raises(_panel.PanelError):
        _panel.seat(work, name)
    assert _panel.union(work, [finder(work, name, [])]) == 1
    assert not (work / "panel.json").exists()


def test_the_gate_reads_every_file_once(work, monkeypatch):
    """No digest and no second look: each input the verdict is computed from is read
    once, in one invocation -- the finders' files union read, union's outputs and
    each seat's copy of the union to compare with what union makes of them, the
    ballots -- and nothing else of WORK is."""
    rows = [finding("a.py", 1, "warn", "K3"), finding("b.py", 2, "warn", "K3")]
    _panel.union(work, [finder(work, "finder-1", rows)])
    seat(work, "v1", [("r1.1.1", "SURVIVED"), ("r1.1.2", "KILLED")])
    seat(work, "v2", [("r1.1.1", "SURVIVED"), ("r1.1.2", "KILLED")])
    reads = []
    real = _panel.read_bytes
    monkeypatch.setattr(
        _panel,
        "read_bytes",
        lambda path, name=None: reads.append(str(path)) or real(path, name),
    )
    assert gate(work) == 0
    rel = sorted(str(pathlib.Path(r).relative_to(work)) for r in reads)
    assert rel == sorted(
        [
            "finder-1/card.json",
            "finder-1/findings.jsonl",
            "finder-1/steps.json",
            "panel.json",
            "pr_meta.json",
            "prior.jsonl",
            "rules.json",
            "scope.json",
            "review_comments.json",
            "union.jsonl",
            "validation_requirement.json",
            "seats/v1/union.jsonl",
            "seats/v2/union.jsonl",
            "seats/v1/ballot.jsonl",
            "seats/v2/ballot.jsonl",
        ]
    )


def test_union_reads_each_finder_file_once(work, monkeypatch):
    a = finder(work, "finder-1", [finding("a.py", 1, "warn", "K3")])
    reads = []
    real = _panel.read_bytes
    monkeypatch.setattr(
        _panel,
        "read_bytes",
        lambda path, name=None: reads.append(str(path)) or real(path, name),
    )
    _panel.union(work, [a])
    mine = sorted(pathlib.Path(r).name for r in reads if pathlib.Path(r).parent == a)
    assert mine == ["card.json", "findings.jsonl", "steps.json"]
    assert not (work / "card.json").exists() and not (work / "steps.json").exists()


@pytest.mark.parametrize("whole", [False, "drop", None, 1, "true"])
def test_a_scope_that_does_not_say_whole_is_red(work, whole):
    """Only `"whole": true` is whole: a scope.json without it, or with any other value,
    is red, never taken as whole."""
    data = json.loads((work / "scope.json").read_text())
    if whole == "drop":
        del data["whole"]
    else:
        data["whole"] = whole
    (work / "scope.json").write_text(json.dumps(data), encoding="utf-8")
    _panel.union(work, [finder(work, "finder-1", [])])
    assert gate(work) == 1
    assert not (work / "card.md").exists()
    assert not (work / "verdict.json").exists()


def test_a_finder_changed_after_union_is_refused_by_the_gate(work, capsys):
    """The gate makes the union again from the finders: a finder's file changed after
    union (a finding added, card.json losing a field) is a refusal, never a traceback
    or a card union never made."""
    a = finder(work, "finder-1", [])
    _panel.union(work, [a])
    seat(work, "v1", [])
    write_rows(a / "findings.jsonl", [finding("a.py", 1, "red", "K3")])
    assert gate(work) == 1 and nothing_to_post(work)
    write_rows(a / "findings.jsonl", [])
    (a / "card.json").write_text(json.dumps({"what": "w"}), encoding="utf-8")
    assert gate(work) == 1 and nothing_to_post(work)
    assert "card.json lacks validation" in capsys.readouterr().out


def work_finder(work):
    return finder(work, "finder-1", [])


def test_only_a_k3_caller_is_on_the_base_tip(work):
    rows = [
        finding("main_only.py", 5, "red", "K3", side="base"),
        finding("main_only.py", 4, "red", "K4", side="base"),
        finding("main_only.py", 3, "warn", "K8", side="base", via="a.py"),
    ]
    _panel.union(work, [finder(work, "finder-1", rows, fire={"K3"})])
    assert [r["class"] for r in union_rows(work)] == ["K3"]
    rejected = json.loads((work / "panel.json").read_text())["rejected"]["finder-1"]
    assert all("only a K3 caller is on the base tip" in x["why"] for x in rejected)


@pytest.mark.parametrize("kind", ["fifo", "dir"])
def test_a_ballot_that_is_a_fifo_or_a_directory_is_no_vote(work, kind):
    """What is not a regular file is no ballot: refused as such, never read (a FIFO
    with no writer must not hang the gate, a directory must not crash it)."""
    _panel.union(work, [finder(work, "finder-1", [finding("a.py", 1, "red", "K3")])])
    d1 = seat(work, "v1", None)
    if kind == "fifo":
        os.mkfifo(d1 / "ballot.jsonl")
    else:
        (d1 / "ballot.jsonl").mkdir()
    assert gate(work) == 1, "no seat voted"
    void = json.loads((work / "panel_tally.json").read_text())["void"]
    assert void == ["v1: ballot.jsonl is not a regular file"]


def test_a_ballot_that_is_a_link_or_too_large_is_no_vote(work):
    _panel.union(work, [finder(work, "finder-1", [finding("a.py", 1, "red", "K3")])])
    d1 = seat(work, "v1", None)
    other = work / "elsewhere.jsonl"
    write_rows(other, [{"id": "r1.1.1", "vote": "SURVIVED", "why": "x"}])
    (d1 / "ballot.jsonl").symlink_to(other)
    d2 = seat(work, "v2", None)
    row = json.dumps({"id": "r1.1.1", "vote": "SURVIVED", "why": "x"}) + "\n"
    (d2 / "ballot.jsonl").write_text(row * (_panel.MAX_FILE // len(row) + 1), "utf-8")
    assert gate(work) == 1, "neither seat voted"
    void = json.loads((work / "panel_tally.json").read_text())["void"]
    assert any("v1: ballot.jsonl:" in x for x in void)
    assert any("over" in x and x.startswith("v2:") for x in void)


@pytest.mark.parametrize(
    "extra, why",
    [
        ({"vote": "MAYBE"}, "vote is not SURVIVED or KILLED"),
        ({"vote": ["KILLED"]}, "vote is not SURVIVED or KILLED"),
        ({"duplicate_of": "r9.9.9"}, "duplicate_of 'r9.9.9' is not another finding"),
        (
            {"duplicate_of": ["r1.1.1"]},
            "duplicate_of ['r1.1.1'] is not another finding",
        ),
        ({"sev": "blocker"}, "sev 'blocker' is not a severity"),
        ({"sev": {"x": 1}}, "sev {'x': 1} is not a severity"),
        ({"id": ["r1.1.1"]}, "id ['r1.1.1'] is not in union.jsonl"),
        ({"why": None}, "why is not one line of text"),
        ({"why": ["x"]}, "why is not one line of text"),
    ],
)
def test_a_malformed_ballot_row_is_no_vote(work, extra, why):
    """A row the panel cannot read neither kills a finding nor folds it away."""
    _panel.union(work, [finder(work, "finder-1", [finding("a.py", 1, "red", "K3")])])
    d = seat(work, "v1", None)
    row = dict({"id": "r1.1.1", "vote": "KILLED", "why": "x"}, **extra)
    write_rows(d / "ballot.jsonl", [row])
    assert gate(work) == 1, "no readable vote is no vote"
    tally = json.loads((work / "panel_tally.json").read_text())
    assert [x["outcome"] for x in tally["decided"]] == ["held"]
    assert any(why in x for x in tally["void"])


def test_a_line_that_is_no_utf8_is_one_bad_line_beside_good_ones(tmp_path):
    """jsonl rejects only the line it cannot read, not the file."""
    path = tmp_path / "findings.jsonl"
    path.write_bytes(b'{"a": 1}\n{"b": "\xff\xfe"}\n\n{"c": 3}\n[4]\n')
    assert _panel.jsonl(path) == [(1, {"a": 1}), (2, None), (4, {"c": 3}), (5, None)]


def test_the_by_hand_chain_from_two_finders_to_the_card(tmp_path):
    """SKILL.md's commands, as a person runs them, on a PR as fetch.sh leaves it
    (testdata/scoped_pr.py): skeleton per finder, union over both, a seat, the
    reader's prompt, its ballot, the gate; the card is what they decided."""
    work = scoped_pr.scoped(tmp_path, {"atom/a.py": "b = 1\n"})
    rule = json.loads((work / "rules.json").read_text())["rules"][0]
    filed = finding("atom/a.py", 1, "warn", rule)
    for name, rows in (("finder-a", [filed]), ("finder-b", [])):
        d = work / name
        d.mkdir()
        assert panel_cli("skeleton", work, d).returncode == 0
        s = json.loads((d / "steps.json").read_text())
        for key in ("answers", "diagnostic"):
            s[key] = {k: f"{key} {k}: opened atom/a.py" for k in s[key]}
        for entry in s["core_files"].values():
            entry.update(status="COVERED", why="read whole")
        for r, entry in s["ledger"].items():
            fired = rows and r == rule
            entry.update(verdict="FIRE" if fired else "CLEAR", why="looked at a.py")
        (d / "steps.json").write_text(json.dumps(s), encoding="utf-8")
        # A product file changed: triage requires runtime evidence, and none is read.
        v = {"none": {"kind": "NOT RUN", "why": "no CI run at this head"}}
        (d / "card.json").write_text(json.dumps(dict(CARD, validation=v)))
        write_rows(d / "findings.jsonl", rows)
    union = panel_cli("union", work, work / "finder-a", work / "finder-b")
    assert union.returncode == 0, union.stdout
    made = panel_cli("seat", work, "reader-1")
    seat_dir = pathlib.Path(made.stdout.strip())
    assert made.returncode == 0 and seat_dir == work / "seats" / "reader-1"
    prompt = render(seat_dir)
    assert prompt.returncode == 0 and "verifier **reader-1**" in prompt.stdout
    assert "{{" not in prompt.stdout
    write_rows(
        seat_dir / "ballot.jsonl",
        [{"id": "r1.1.1", "vote": "SURVIVED", "why": "opened atom/a.py:1"}],
    )
    gated = panel_cli("gate", work)
    assert gated.returncode == 0, gated.stdout
    lines = (work / "card.md").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "Review: ⚠️ NEEDS WORK — 1 Important, 0 Nit"
    panel = "Panel: 2 finder(s); 1 of 1 verifier seat(s)"
    assert any(x.startswith(panel) for x in lines)
    assert any(_panel.code("atom/a.py:1") in x and "r1.1.1" in x for x in lines)
    assert "Validation: `NOT RUN — no CI run at this head`" in lines


# ------------------------------------------------- stale and malformed hand-offs


def lgtm_run(work):
    """A whole run to an LGTM card: one finder that files nothing, one seat."""
    assert _panel.union(work, [finder(work, "finder-1", [])]) == 0
    seat(work, "v1", [])
    assert gate(work) == 0 and verdict(work)["verdict"] == "lgtm"


def nothing_to_post(work):
    return not (work / "card.md").exists() and not (work / "verdict.json").exists()


def test_a_union_that_refuses_leaves_nothing_of_the_last_run(work):
    """union deletes its outputs, the gate's and the seats before any check: a union
    refused on its arguments leaves no earlier union, seat or card for the gate."""
    lgtm_run(work)
    assert _panel.union(work, [work / "finder b"]) == 1
    for name in ("union.jsonl", "panel.json", "seats"):
        assert not (work / name).exists(), name
    assert nothing_to_post(work)
    assert gate(work) == 1 and nothing_to_post(work)


def test_union_with_no_finder_named_leaves_nothing_of_the_last_run(work):
    """`union <work>` alone is refused like any finder list union cannot take: after
    its outputs, the gate's and the seats are gone."""
    lgtm_run(work)
    assert panel_cli("union", work).returncode == 1
    assert not (work / "union.jsonl").exists() and nothing_to_post(work)


def test_a_gate_that_refuses_leaves_no_earlier_card(work):
    """The gate deletes card.md and verdict.json before any check."""
    lgtm_run(work)
    (work / "scope.json").unlink()
    assert gate(work) == 1 and nothing_to_post(work)


@pytest.mark.parametrize(
    "line",
    [
        "not json",
        "[1]",
        {"sev": "huge"},
        {"id": None},
        {"line": "3"},
        {"missed": "yes"},
        {"prior": "yes"},
        {"file": "untouched.py"},
    ],
)
@pytest.mark.parametrize("where", ["union.jsonl", "seats/v1/union.jsonl"])
def test_the_gate_refuses_a_union_union_would_not_write(work, line, where, capsys):
    """union.jsonl and every seat's copy are what union makes of the finders, byte for
    byte; anything else -- a forged line, an empty file -- is refused, never skipped
    into an LGTM."""
    lgtm_run(work)
    good = dict(finding("a.py", 3, "warn", "K3"), id="r1.1.1", missed=False)
    row = line if isinstance(line, str) else json.dumps(dict(good, **line))
    (work / where).write_text(row and row + "\n", encoding="utf-8")
    assert gate(work) == 1 and nothing_to_post(work)
    assert f"PANEL NOT RUN: {where} is not what union" in capsys.readouterr().out


@pytest.mark.parametrize("where", ["union.jsonl", "seats/v1/union.jsonl"])
def test_a_missing_union_is_refused_by_its_path_under_work(work, where, capsys):
    """A refusal names the file by its path under WORK: a seat's missing copy is not
    told apart from WORK's own union.jsonl by its file name alone."""
    lgtm_run(work)
    (work / where).unlink()
    assert gate(work) == 1 and nothing_to_post(work)
    assert f"PANEL NOT RUN: {where}: No such file" in capsys.readouterr().out


@pytest.mark.parametrize("keep", [0, 1])
def test_a_union_cut_short_is_refused(work, capsys, keep):
    """A union.jsonl emptied, or that lost its last line at a line boundary, is
    refused: the gate compares it with the union it makes, so no finding goes missing
    unseen."""
    rows = [finding("a.py", 1, "red", "K3"), finding("b.py", 2, "red", "K3")]
    _panel.union(work, [finder(work, "finder-1", rows)])
    seat(work, "v1", [("r1.1.1", "KILLED"), ("r1.1.2", "KILLED")])
    lines = (work / "union.jsonl").read_text().splitlines(keepends=True)
    (work / "union.jsonl").write_text("".join(lines[:keep]), encoding="utf-8")
    assert gate(work) == 1 and nothing_to_post(work)
    assert "union.jsonl is not what union" in capsys.readouterr().out


@pytest.mark.parametrize(
    "panel",
    [
        [],
        {},
        {"finders": "F", "rejected": {}},
        {"finders": [], "rejected": {}},
        {"finders": [5], "rejected": {}},
        {"finders": ["F"], "rejected": []},
        {"finders": ["F"], "rejected": {"finder-1": [{"line": 3, "why": ["x"]}]}},
        {"finders": ["F"], "rejected": {}, "round": "1"},
        {"finders": ["F"], "rejected": {}, "dropped": {"finder-2": "x"}},
    ],
)
def test_the_gate_refuses_a_panel_json_union_would_not_write(work, panel, capsys):
    """panel.json names the finder directories; the rest of it, and its bytes, are
    what union makes of them, and anything else is refused, never indexed."""
    lgtm_run(work)
    text = json.dumps(panel).replace('"F"', json.dumps(str(work / "finder-1")))
    (work / "panel.json").write_text(text, encoding="utf-8")
    assert gate(work) == 1 and nothing_to_post(work)
    assert "PANEL NOT RUN: " in capsys.readouterr().out


def test_a_verdict_that_cannot_be_written_leaves_no_card(work, monkeypatch):
    """card.md is written first, and a write that fails ends in not_run, which deletes
    both: never a card without its verdict."""
    assert _panel.union(work, [finder(work, "finder-1", [])]) == 0

    real = _panel.write_json

    def fail(path, data):
        if path.name == "verdict.json":
            raise OSError("disk full")
        real(path, data)

    monkeypatch.setattr(_panel, "write_json", fail)
    assert gate(work) == 1 and nothing_to_post(work)
    assert (work / "panel_tally.json").exists(), "the gate got as far as the card"
