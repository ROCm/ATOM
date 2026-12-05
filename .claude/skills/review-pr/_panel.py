# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The panel: finders' findings, verifiers' ballots, and the verdict they make.

A finder (one agent following SKILL.md, or the interactive reviewer) writes its step
files, `card.json` ({"what", "validation"}) and `findings.jsonl`, one JSON object a
finding:

    {"file": "atom/x.py", "line": 12, "sev": "warn", "class": "K3",
     "problem": "...", "action": "**Author must** ...",
     "prior": "r1.1.2", "missed": true}

`sev` is red | warn | nit | pre-existing; `class` is the rules.txt id; `prior` names
an open finding of the last round that this one re-checks; `missed` marks old code
outside the round's delta, Important only. Every text field is one line. This module
reads model output with json.loads and checks fields, and finds its own hidden block
in a posted review by the block's fixed markers; it parses nothing else.

`union` reads each finder: a finder whose card.json or findings.jsonl is unreadable,
or whose work gates (triage.py, on its own rendered draft) are red, is dropped and the
Panel line says so; a bad finding line is rejected alone. Each kept finding gets the
id `r<round>.<finder>.<line>`; nothing is merged here. `seat` makes a verifier's own
directory with only what a verifier reads. Each verifier writes `ballot.jsonl`, one
{"id", "vote": SURVIVED|KILLED, "why", "sev"?, "duplicate_of"?} a finding, with the
whole union in view. `gate` decides each finding by a majority of the seats: posted on
that many SURVIVED, at the severity most of them gave; killed on that many KILLED;
otherwise held back. A finding that a majority marks `duplicate_of` another is folded
into it; one that restates an open finding of the last round without `prior` is a
repeat and is not posted. It writes verdict.json (the verdict and severity _publish.py
reads) and renders card.md from it.
"""

import collections
import json
import os
import pathlib
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
SEVERITY = {"red": "🔴", "warn": "⚠️", "nit": "📝", "pre-existing": "📝 Pre-existing:"}
# Least to most severe: a tie between severities goes to the lower one.
RANK = ("pre-existing", "nit", "warn", "red")
IMPORTANT = ("red", "warn")
TEXT = ("file", "sev", "class", "problem", "action")
VOTES = ("SURVIVED", "KILLED")
# A PR-text finding has no repo path; it is in every round's scope.
PR_TEXT = ("PR title", "PR body")
# Classes whose site is outside the diff by definition (rules.md K2, K3, K8): in a
# delta round they report what the delta did, not old code.
OUTSIDE = ("K2", "K3", "K8")
MAX_NITS = 3
# From this round an Important finding still open asks for another approach.
ROUND_CAP = 4
FINDINGS = "findings.jsonl"
CARD = "card.json"
UNION = "union.jsonl"
PANEL = "panel.json"
TALLY = "panel_tally.json"
VERDICT = "verdict.json"
DRAFT = "draft.md"
PRIOR = "prior.jsonl"
SCOPE = "scope.json"
SEATS = "seats"
BALLOT = "ballot.jsonl"
# The hidden block the next round reads with json.loads (_scope.py): an HTML comment
# GitHub does not render, at the end of the posted review.
CARRY = "<!-- review-pr:"
CARRY_END = " -->"
# What `union` copies from the first usable finder into WORK, as the run's record.
STEP_FILES = (
    "answers.txt",
    "ai_diagnostic.txt",
    "core_files.txt",
    "verdicts.txt",
    "refutations.txt",
    "late_findings.txt",
)
# A verifier's seat: the findings, the diff, the PR, the rules and the two trees.
SEAT_FILES = (
    UNION,
    PRIOR,
    "pr.diff",
    "pr_meta.json",
    "rules.txt",
    "rules_expanded.txt",
)
SEAT_TREES = ("head", "merge-target")
COVERAGE_TOO_LARGE = (
    "Coverage: BEYOND ONE PASS -- GitHub would not serve this diff (over 20000 "
    "lines). Findings below are a sample, not a sweep."
)


class PanelError(Exception):
    """A finder's or the run's files are missing or malformed; the message says how."""


def read_json(path):
    try:
        return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PanelError(f"{pathlib.Path(path).name}: {exc}") from exc


def jsonl(path):
    """[(line number, object or None)] of a JSON-lines file; None for a bad line."""
    try:
        text = pathlib.Path(path).read_text(encoding="utf-8")
    except (OSError, ValueError) as exc:
        raise PanelError(f"{pathlib.Path(path).name}: {exc}") from exc
    rows = []
    for n, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            row = None
        rows.append((n, row if isinstance(row, dict) else None))
    return rows


def write_jsonl(path, rows):
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    pathlib.Path(path).write_text(text, encoding="utf-8")


def write_json(path, data):
    text = json.dumps(data, indent=1, ensure_ascii=False) + "\n"
    pathlib.Path(path).write_text(text, encoding="utf-8")


def one_line(value):
    """A non-empty string that no line splitter breaks: the card and the posted
    review are built line by line, so a newline in a field would forge a line."""
    return (
        isinstance(value, str) and bool(value.strip()) and value.splitlines() == [value]
    )


class Round:
    """What `_scope.py record` knows of this round: its number, the open findings of
    the last one, and, in a delta round, the files the delta touches."""

    def __init__(self, work):
        work = pathlib.Path(work)
        try:
            kept = read_json(work / SCOPE)
            self.number = int(kept["round"]["round"])
            self.delta = kept.get("delta")
        except (PanelError, KeyError, TypeError, ValueError):
            self.number, self.delta = 1, None
        try:
            rows = [row for _, row in jsonl(work / PRIOR) if row]
        except PanelError:
            rows = []
        self.prior = {r["id"]: r for r in rows if isinstance(r.get("id"), str)}


def problems(finding, rnd):
    """What is wrong with one finding object, as sentences."""
    bad = [f"{k} is not one line of text" for k in TEXT if not one_line(finding.get(k))]
    line = finding.get("line")
    if line is not None and (not isinstance(line, int) or isinstance(line, bool)):
        bad.append("line is not a number or null")
    sev = finding.get("sev")
    if isinstance(sev, str) and sev not in SEVERITY:
        bad.append(f"sev {sev!r} is not one of {', '.join(SEVERITY)}")
    missed, prior = finding.get("missed", False), finding.get("prior")
    if not isinstance(missed, bool):
        bad.append("missed is not true or false")
    if missed and sev not in IMPORTANT:
        bad.append("old code is raised only for an Important finding")
    if missed and rnd.number < 2:
        bad.append("`missed` needs an earlier round")
    if prior is not None and prior not in rnd.prior:
        bad.append(f"prior {prior!r} is not an open finding of the last round")
    where = finding.get("file")
    outside = rnd.delta is not None and where not in rnd.delta + list(PR_TEXT)
    if outside and not (missed or prior) and finding.get("class") not in OUTSIDE:
        bad.append(f"{where} is outside this round's delta; old code is `missed`")
    return bad


def read_finder(finder, rnd):
    """(card.json, [(line number, finding)], [rejections]) of one finder."""
    finder = pathlib.Path(finder)
    card = read_json(finder / CARD)
    if not isinstance(card, dict) or not all(
        one_line(card.get(k)) for k in ("what", "validation")
    ):
        raise PanelError(f"{CARD} needs `what` and `validation`, one line each")
    kept, rejected = [], []
    for n, row in jsonl(finder / FINDINGS):
        bad = ["not a JSON object"] if row is None else problems(row, rnd)
        if bad:
            rejected.append(f"{FINDINGS}:{n}: {'; '.join(bad)}")
        else:
            kept.append((n, row))
    return card, kept, rejected


def finding_line(finding):
    """One card line; the id goes last, where no gate reads a rule id."""
    where, line = finding["file"], finding.get("line")
    anchor = f"`{where}:{line}`" if line else f"`{where}`"
    text = (
        f"{SEVERITY[finding['sev']]} {anchor} {finding['problem']} {finding['action']}"
    )
    if finding.get("prior"):
        text += f" (still open from [{finding['prior']}])"
    if finding.get("missed"):
        text += " (old code, missed in an earlier round)"
    return text + f" [{finding['id']}]"


def review_line(posted, held):
    """(verdict code, the card's Review line) from what is posted and held back."""
    imp = sum(1 for f in posted if f["sev"] in IMPORTANT)
    nit = sum(1 for f in posted if f["sev"] == "nit")
    count = f"{imp} Important, {nit} Nit"
    if any(f["sev"] == "red" for f in posted):
        code, text = "block", f"🔴 BLOCK — {count}"
    elif imp or nit:
        code, text = "needs_work", f"⚠️ NEEDS WORK — {count}"
    elif held:
        code = "not_verified"
        text = f"⏸ NOT VERIFIED — {len(held)} finding(s) held back, none posted"
    else:
        code, text = "lgtm", "✅ LGTM — 0 Important, 0 Nit, nothing to fix"
    if held and (imp or nit):
        text += f"; {len(held)} more held back"
    return code, f"Review: {text}"


def coverage(work):
    """The Coverage line from rules.json, which triage.py writes, or None."""
    try:
        facts = read_json(pathlib.Path(work) / "rules.json")
    except PanelError:
        return None
    if facts.get("too_large"):
        return COVERAGE_TOO_LARGE
    return f"Coverage: {facts['coverage']}" if facts.get("coverage") else None


def verdict_of(work, card, findings, held, notes=(), carry=None):
    """The verdict as data: everything the card and the posted review show."""
    code, review = review_line(findings, held)
    meta = read_json(pathlib.Path(work) / "pr_meta.json")
    return {
        "pr": meta.get("number"),
        "head": meta.get("headRefOid"),
        "verdict": code,
        "severity": "high" if code == "block" else "ok",
        "review": review,
        "what": card["what"],
        "coverage": coverage(work),
        "scope": None,
        "validation": card["validation"],
        "notes": list(notes),
        "findings": [dict(f, text=finding_line(f)) for f in findings],
        "carry": carry,
    }


def carry_line(data):
    """The hidden block. json.dumps emits `<` and `>` only inside strings, where they
    are written \\u003c and \\u003e, so neither marker can occur in its JSON."""
    text = json.dumps(data, ensure_ascii=True, separators=(",", ":"))
    return CARRY + text.replace("<", "\\u003c").replace(">", "\\u003e") + CARRY_END


def carried(body):
    """The last hidden block in a review body, as data, or None."""
    _, mark, rest = (body or "").rpartition(CARRY)
    payload, end, _ = rest.partition(CARRY_END)
    if not mark or not end:
        return None
    try:
        data = json.loads(payload)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def render_card(v):
    """card.md, from the verdict; its first line is the Review line with the count."""
    lines = [v["review"], "", f"**{v['what']}**", ""]
    lines += [x for x in (v["coverage"], v["scope"], v["validation"]) if x]
    lines += v["notes"]
    if v["findings"]:
        lines += [""] + [f["text"] for f in v["findings"]]
    if v.get("carry"):
        lines += ["", carry_line(v["carry"])]
    return "\n".join(lines) + "\n"


def write_verdict(work, v):
    work = pathlib.Path(work)
    write_json(work / VERDICT, v)
    (work / "card.md").write_text(render_card(v), encoding="utf-8")


def project_root():
    proc = subprocess.run(
        ["git", "-C", str(HERE), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() or str(HERE.parents[2])


def run_specs(specs, proj):
    """Run triage.py gates: [(name, exit code, first line, first ten lines)]."""
    env = dict(os.environ, PYTHONUTF8="1")
    res = []
    for name, args in specs:
        proc = subprocess.run(
            [sys.executable, str(HERE / "triage.py"), *args],
            cwd=proj,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        out = (proc.stdout + proc.stderr).strip().split("\n")
        res.append(
            (name, proc.returncode, out[0] or "(no output)", "\n".join(out[:10]))
        )
    return res


def work_specs(finder, work):
    """A finder's work gates, each on its own files and rendered draft."""
    at = {name: str(finder / name) for name in STEP_FILES + (DRAFT,)}
    for path in at.values():
        # A missing artifact rules "this step was not done"; it must not crash.
        pathlib.Path(path).touch(exist_ok=True)
    diff = str(pathlib.Path(work) / "pr.diff")
    card = [at["verdicts.txt"], at["ai_diagnostic.txt"], at["answers.txt"], diff]
    return [
        ("answers", ["answers", at["answers.txt"]]),
        ("diagnostic", ["diagnostic", at["ai_diagnostic.txt"]]),
        ("corefiles", ["corefiles", at["core_files.txt"], diff, project_root()]),
        ("ledger", ["ledger", str(finder / "rules.txt"), at["verdicts.txt"], diff]),
        ("card", ["card", at[DRAFT], *card, at["late_findings.txt"]]),
        ("refutations", ["refutations", at["refutations.txt"], diff, at[DRAFT]]),
    ]


def final_specs(work, proj):
    """The gates on the voted card: the vote itself, then the Scope line."""
    return [("panel", ["panel", str(work)]), ("scope", ["scope", str(work), str(proj)])]


def take_finder(work, finder, k, rnd):
    """(rows, rejections, gate results) of one finder; PanelError drops it."""
    card, kept, rejected = read_finder(finder, rnd)
    rows = [
        dict(
            f,
            id=f"r{rnd.number}.{k}.{n}",
            finder=finder.name,
            missed=f.get("missed", False),
        )
        for n, f in kept
    ]
    draft = verdict_of(work, card, rows, [])
    (finder / DRAFT).write_text(render_card(draft), encoding="utf-8")
    gates = run_specs(work_specs(finder, work), project_root())
    red = [f"{name} ({first})" for name, rc, first, _ in gates if rc != 0]
    if red:
        raise PanelError(f"work gate(s) red: {'; '.join(red)}")
    return rows, rejected, [[name, rc, first] for name, rc, first, _ in gates]


def union(work, note, finders):
    """Every usable finder's findings, with ids; union.jsonl and panel.json."""
    work, rnd = pathlib.Path(work), Round(work)
    used, dropped, rejected, gates, rows = [], {}, {}, {}, []
    for k, finder in enumerate(map(pathlib.Path, finders), 1):
        try:
            found, bad, ran = take_finder(work, finder, k, rnd)
        except PanelError as exc:
            dropped[finder.name] = str(exc)
            continue
        used.append(str(finder))
        rows += found
        gates[finder.name] = ran
        if bad:
            rejected[finder.name] = bad
    write_jsonl(work / UNION, rows)
    panel = {
        "finders": used,
        "dropped": dropped,
        "rejected": rejected,
        "gates": gates,
        "note": note,
        "round": rnd.number,
    }
    write_json(work / PANEL, panel)
    if used and pathlib.Path(used[0]).resolve() != work.resolve():
        for name in STEP_FILES + (CARD,):
            if (pathlib.Path(used[0]) / name).is_file():
                shutil.copyfile(pathlib.Path(used[0]) / name, work / name)
    for name, why in dropped.items():
        print(f"finder {name} dropped: {why}")
    for name, bad in rejected.items():
        print(f"finder {name}: {len(bad)} finding line(s) rejected: {bad[0]}")
    print(f"union: {len(rows)} finding(s) from {len(used)} of {len(finders)} finder(s)")
    return 0 if used else 1


def seat(work, name):
    """A verifier's own directory under WORK/seats, with only what it reads."""
    work = pathlib.Path(work)
    if not one_line(name) or "/" in name or name.startswith("."):
        raise PanelError(f"seat name {name!r} is not a plain name")
    d = work / SEATS / name
    d.mkdir(parents=True, exist_ok=False)
    for f in SEAT_FILES:
        if (work / f).is_file():
            shutil.copyfile(work / f, d / f)
    for t in SEAT_TREES:
        if (work / t).is_dir():
            (d / t).symlink_to((work / t).resolve(), target_is_directory=True)
    return d


def seats(work):
    root = pathlib.Path(work) / SEATS
    return sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []


def ballot(path, ids, prior):
    """({finding id: row}, [void lines]) of one seat; a finding the seat voted on twice
    is void for that seat, and a malformed row is no vote."""
    if not path.is_file():
        return {}, []
    rows, void, count = {}, [], collections.Counter()
    for n, row in jsonl(path):
        why = ballot_problem(row, ids, prior)
        if why:
            void.append(f"{path.parent.name}:{n}: {why}")
            continue
        count[row["id"]] += 1
        rows[row["id"]] = row
    for fid, times in count.items():
        if times > 1:
            del rows[fid]
            void.append(f"{path.parent.name}: {fid} voted {times} times")
    return rows, void


def ballot_problem(row, ids, prior):
    if row is None:
        return "not a JSON object"
    if row.get("id") not in ids:
        return f"id {row.get('id')!r} is not in {UNION}"
    if row.get("vote") not in VOTES:
        return "vote is not SURVIVED or KILLED"
    if row.get("sev") is not None and row["sev"] not in SEVERITY:
        return f"sev {row['sev']!r} is not a severity"
    dup = row.get("duplicate_of")
    if dup is not None and (dup == row["id"] or (dup not in ids and dup not in prior)):
        return f"duplicate_of {dup!r} is not another finding"
    return ""


def majority(values, quorum):
    """The value at least `quorum` of `values` agree on, else None."""
    top = collections.Counter(v for v in values if v).most_common(1)
    return top[0][0] if top and top[0][1] >= quorum else None


def severity_of(finding, alive):
    """The severity most SURVIVED votes gave (a vote without one keeps the finder's);
    a tie goes to the lower severity."""
    count = collections.Counter(b.get("sev") or finding["sev"] for b in alive)
    best = max(count.values())
    return min((s for s, n in count.items() if n == best), key=RANK.index)


def canonical(fid, dups):
    """Follow duplicate_of to the finding that stands; a cycle stands as its least id."""
    seen = []
    while fid in dups and fid not in seen:
        seen.append(fid)
        fid = dups[fid]
    return min(seen[seen.index(fid) :]) if fid in seen else fid


def decide(found, votes, quorum, prior):
    """[(finding, outcome, cast)]: outcome posted | killed | held | duplicate | repeat
    | dropped; a posted finding carries the verifiers' severity."""
    dups = {}
    for f in found:
        marks = [v[f["id"]].get("duplicate_of") for v in votes.values() if f["id"] in v]
        target = majority(marks, quorum)
        if target and target != f.get("prior"):
            dups[f["id"]] = target
    out = []
    for f in found:
        cast = [v[f["id"]] for v in votes.values() if f["id"] in v]
        alive = [b for b in cast if b["vote"] == "SURVIVED"]
        stands = canonical(f["id"], dups)
        if stands in prior:
            outcome = "repeat"
        elif stands != f["id"]:
            outcome = "duplicate"
        elif len(alive) >= quorum:
            f = dict(f, sev=severity_of(f, alive))
            outcome = (
                "dropped" if f["missed"] and f["sev"] not in IMPORTANT else "posted"
            )
        elif len(cast) - len(alive) >= quorum:
            outcome = "killed"
        else:
            outcome = "held"
        out.append((f, outcome, cast))
    return out, dups


def cap_nits(posted):
    """The posted findings with at most MAX_NITS Nits, and how many were cut."""
    kept, nits = [], 0
    for finding in posted:
        nits += finding["sev"] == "nit"
        if finding["sev"] != "nit" or nits <= MAX_NITS:
            kept.append(finding)
    return kept, max(0, nits - MAX_NITS)


def panel_notes(panel, rows, voted, sat, quorum, capped, posted):
    """The card's Panel line, and the round-cap line when it applies."""
    said = collections.Counter(out for _, out, _ in rows)
    line = f"Panel: {len(panel['finders'])} finder(s)"
    line += f" ({panel['note']})" if panel.get("note") else ""
    if panel.get("dropped"):
        line += f", {len(panel['dropped'])} dropped ({', '.join(panel['dropped'])})"
    nrej = sum(len(v) for v in panel.get("rejected", {}).values())
    line += f", {nrej} finding line(s) rejected" if nrej else ""
    line += f"; {len(voted)} of {len(sat)} verifier seat(s) voted"
    line += f" ({', '.join(voted) or 'none'}), {quorum} needed"
    line += (
        f"; {len(rows)} found, {said['posted']} posted, {said['killed']} killed, "
        f"{said['held']} held back"
    )
    for outcome, words in (
        ("duplicate", "folded into another"),
        ("repeat", "restated an open finding without `prior`"),
        ("dropped", "old code below Important"),
    ):
        line += f", {said[outcome]} {words}" if said[outcome] else ""
    line += f", {capped} Nit(s) over the cap of {MAX_NITS} not shown" if capped else ""
    notes = [line]
    still = [f for f in posted if f.get("prior") and f["sev"] in IMPORTANT]
    if panel["round"] >= ROUND_CAP and still:
        notes.append(
            f"Round {panel['round']}: an Important finding is still open after "
            f"{panel['round'] - 1} rounds -- reconsider the approach rather than "
            "patch it again."
        )
    return notes


def gate(work):
    """Step 8: decide every finding and write panel_tally.json, verdict.json, card.md."""
    work = pathlib.Path(work)
    try:
        panel = read_json(work / PANEL)
        found = [row for _, row in jsonl(work / UNION) if row]
        card = read_json(work / CARD)
    except PanelError as exc:
        print(f"PANEL NOT RUN: {exc}; run `_panel.py union` after the finders")
        return 1
    rnd, sat = Round(work), seats(work)
    if not isinstance(card, dict) or not all(
        one_line(card.get(k)) for k in ("what", "validation")
    ):
        print(f"PANEL NOT RUN: {CARD} changed after `union`; run it again")
        return 1
    # union.jsonl is union's output; a row edited since is checked as a finder's would be.
    found = [f for f in found if one_line(f.get("id")) and not problems(f, rnd)]
    ids = {f["id"] for f in found}
    votes, void = {}, []
    for name in sat:
        votes[name], bad = ballot(work / SEATS / name / BALLOT, ids, rnd.prior)
        void += bad
    quorum = len(sat) // 2 + 1
    rows, dups = decide(found, votes, quorum, rnd.prior)
    posted, capped = cap_nits([f for f, out, _ in rows if out == "posted"])
    held = [f for f, out, _ in rows if out == "held"]
    decided = [
        {"id": f["id"], "outcome": o, "stands": canonical(f["id"], dups), "votes": c}
        for f, o, c in rows
    ]
    record = {"seats": sat, "quorum": quorum, "void": void, "decided": decided}
    write_json(work / TALLY, record)
    voted = [name for name in sat if votes.get(name)]
    notes = panel_notes(panel, rows, voted, sat, quorum, capped, posted)
    meta = read_json(work / "pr_meta.json")
    keep = ("id", "file", "line", "sev", "class", "problem")
    carry = {
        "v": 1,
        "pr": meta.get("number"),
        "head": meta.get("headRefOid"),
        "round": rnd.number,
        "open": [{k: f.get(k) for k in keep} for f in posted],
    }
    v = verdict_of(work, card, posted, held, notes, carry)
    write_verdict(work, v)
    if found and not voted:
        # Nothing is posted either way; red says the vote never happened, so the run
        # reports it instead of publishing a card that verified nothing.
        print(f"PANEL NOT VOTED: {len(found)} finding(s) and no verifier ballot")
        return 1
    print(f"PANEL: {v['review']}; {notes[0]}")
    return 0


def main(argv):
    """union <work> <note> <finder-dir>... | seat <work> <name> | gate <work>."""
    if len(argv) >= 4 and argv[0] == "union":
        return union(argv[1], argv[2], argv[3:])
    if len(argv) == 3 and argv[0] == "seat":
        try:
            print(seat(argv[1], argv[2]))
        except (PanelError, OSError) as exc:
            print(f"seat not made: {exc}", file=sys.stderr)
            return 1
        return 0
    if len(argv) == 2 and argv[0] == "gate":
        return gate(argv[1])
    print(main.__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
