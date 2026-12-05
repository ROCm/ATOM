# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The panel: finders' findings, verifiers' votes, and the card they make.

A finder (one agent following SKILL.md with a primary lens, or the interactive
reviewer) writes its step files, `card.json` ({"what", "validation"}) and
`findings.jsonl`, one JSON object a finding:

    {"file": "atom/x.py", "line": 12, "sev": "warn", "class": "K3",
     "problem": "...", "action": "**Author must** ...",
     "prior": "r1.2", "missed": true}

`sev` is red | warn | nit | pre-existing; `class` is the rules.txt id it reports;
`prior` names an open finding of an earlier round it re-checks (the card refers to
it instead of repeating it); `missed` marks old code outside the reviewed delta,
allowed only on an Important finding. These files are model-written JSON: this
module reads them with json.loads and checks fields, and parses nothing else.

`union` takes the findings of every finder whose files are well formed, keyed on
(file, line, class), first finder first, gives each an id `r<round>.<n>`, and
renders each finder's own `draft.md`, which the work gates (card, refutations)
read. Three verifiers then vote on union.jsonl, each writing
`votes/<name>.jsonl` lines {"id", "vote": SURVIVED|KILLED, "why"}. `gate` posts
a finding only with QUORUM SURVIVED votes; a missing or unreadable ballot is an
abstention, and a finding with fewer than QUORUM votes either way is held back,
never posted. It writes independent.txt and the whole card.md, Review line and
count included, so the model types no line of the card's structure; it is red
when there are findings and no ballot at all.
"""

import json
import pathlib
import shutil
import sys

SEVERITY = {"red": "🔴", "warn": "⚠️", "nit": "📝", "pre-existing": "📝 Pre-existing:"}
IMPORTANT = ("red", "warn")
FIELDS = ("file", "sev", "class", "problem", "action")
VERIFIERS = 3
QUORUM = 2
OUTCOMES = ("posted", "killed", "held")
MAX_NITS = 3
# From this round an Important finding still open asks for another approach.
ROUND_CAP = 4
FINDINGS = "findings.jsonl"
CARD = "card.json"
UNION = "union.jsonl"
PANEL = "panel.json"
TALLY = "panel_tally.json"
VOTES = "votes"
DRAFT = "draft.md"
# What `union` copies from the first finder into WORK, as the run's record.
STEP_FILES = (
    "answers.txt",
    "ai_diagnostic.txt",
    "core_files.txt",
    "verdicts.txt",
    "refutations.txt",
    "late_findings.txt",
)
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


def read_jsonl(path):
    """The objects of a JSON-lines file; a line that is not one is an error."""
    try:
        text = pathlib.Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise PanelError(f"{pathlib.Path(path).name}: {exc}") from exc
    rows = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise PanelError(f"{pathlib.Path(path).name}:{n}: {exc}") from exc
        if not isinstance(row, dict):
            raise PanelError(f"{pathlib.Path(path).name}:{n}: not an object")
        rows.append(row)
    return rows


def problems(finding, round_no):
    """What is wrong with one finding object, as sentences."""
    bad = [f"no {k}" for k in FIELDS if not finding.get(k)]
    bad += [
        f"{k} is not text" for k in FIELDS if not isinstance(finding.get(k, ""), str)
    ]
    line = finding.get("line")
    if line is not None and (not isinstance(line, int) or isinstance(line, bool)):
        bad.append("line is not a number or null")
    sev = finding.get("sev")
    if isinstance(sev, str) and sev and sev not in SEVERITY:
        bad.append(f"sev {sev!r} is not one of {', '.join(SEVERITY)}")
    if finding.get("missed") and sev not in IMPORTANT:
        bad.append("old code is raised only for an Important finding")
    if finding.get("missed") and round_no < 2:
        bad.append("`missed` needs an earlier round")
    return bad


def read_finder(finder, round_no):
    """(card.json, findings) of one finder; PanelError names what is wrong."""
    finder = pathlib.Path(finder)
    card = read_json(finder / CARD)
    if not isinstance(card, dict) or not card.get("what") or not card.get("validation"):
        raise PanelError(f"{CARD} needs `what` and `validation`")
    found = read_jsonl(finder / FINDINGS)
    for n, finding in enumerate(found, 1):
        bad = problems(finding, round_no)
        if bad:
            raise PanelError(f"{FINDINGS} finding {n}: {'; '.join(bad)}")
    return card, found


def key(finding):
    return (finding["file"], finding.get("line"), finding["class"])


def merge(lists, round_no):
    """The union of the finders' findings, first finder first, with ids."""
    out, seen = [], {}
    for name, found in lists:
        for finding in found:
            k = key(finding)
            if k in seen:
                seen[k]["found_by"].append(name)
                continue
            row = dict(finding, found_by=[name])
            row["id"] = f"r{round_no}.{len(out) + 1}"
            seen[k] = row
            out.append(row)
    return out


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
    return text + (f" [{finding['id']}]" if finding.get("id") else "")


def counts(posted):
    imp = sum(1 for f in posted if f["sev"] in IMPORTANT)
    nit = sum(1 for f in posted if f["sev"] == "nit")
    return imp, nit


def review_line(posted, held):
    """The card's verdict, from the findings that are posted and held back."""
    imp, nit = counts(posted)
    count = f"{imp} Important, {nit} Nit"
    if any(f["sev"] == "red" for f in posted):
        verdict = f"🔴 BLOCK — {count}"
    elif imp or nit:
        verdict = f"⚠️ NEEDS WORK — {count}"
    elif held:
        verdict = f"⏸ NOT VERIFIED — {len(held)} finding(s) held back, none posted"
    else:
        verdict = "✅ LGTM — nothing to fix"
    if held and (imp or nit):
        verdict += f"; {len(held)} more held back"
    return f"Review: {verdict}"


def coverage(work):
    """rules.txt's coverage line as the card's Coverage line, or None."""
    try:
        text = (pathlib.Path(work) / "rules.txt").read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        if line.strip().startswith("coverage:"):
            return "Coverage:" + line.strip()[len("coverage:") :]
    return COVERAGE_TOO_LARGE if "[diff-too-large" in text else None


def render(work, card, findings, review, notes=()):
    """The card's text; the scope gate adds the Scope line under Coverage."""
    meta = read_json(pathlib.Path(work) / "pr_meta.json")
    head = [
        "",
        f"## ATOM PR #{meta.get('number')} — {meta.get('title', '')}",
        "",
        f"**{card['what']}**",
        "",
        review,
    ]
    cover = coverage(work)
    head += [cover] if cover else []
    head += [card["validation"], *notes]
    body = [finding_line(f) for f in findings]
    return "\n".join(head + ([""] + body if body else [])) + "\n"


def round_of(work):
    try:
        return int(read_json(pathlib.Path(work) / "scope.json")["round"]["round"])
    except (PanelError, KeyError, TypeError, ValueError):
        return 1


def union(work, finders, note=""):
    """Merge the usable finders' findings; write drafts, union.jsonl and panel.json."""
    work, round_no = pathlib.Path(work), round_of(work)
    usable, dropped, lists = [], {}, []
    for finder in map(pathlib.Path, finders):
        try:
            card, found = read_finder(finder, round_no)
        except PanelError as exc:
            dropped[finder.name] = str(exc)
            continue
        review = review_line(found, [])
        draft = render(work, card, found, review)
        (finder / DRAFT).write_text(draft, encoding="utf-8")
        usable.append(str(finder))
        lists.append((finder.name, found))
    merged = merge(lists, round_no)
    rows = "".join(json.dumps(f, ensure_ascii=False) + "\n" for f in merged)
    (work / UNION).write_text(rows, encoding="utf-8")
    panel = {"finders": usable, "dropped": dropped, "note": note, "round": round_no}
    (work / PANEL).write_text(json.dumps(panel, indent=1) + "\n", encoding="utf-8")
    if usable and pathlib.Path(usable[0]).resolve() != work.resolve():
        for name in STEP_FILES + (CARD,):
            src = pathlib.Path(usable[0]) / name
            if src.is_file():
                shutil.copyfile(src, work / name)
    for name, why in dropped.items():
        print(f"finder {name} dropped: {why}")
    print(f"union: {len(merged)} finding(s) from {len(usable)} finder(s)")
    return 0 if usable else 1


def ballots(work):
    """{verifier: {finding id: (vote, why)}}; an unreadable line is no vote."""
    out = {}
    for path in sorted((pathlib.Path(work) / VOTES).glob("*.jsonl")):
        votes = {}
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get("vote") in ("SURVIVED", "KILLED"):
                votes.setdefault(
                    str(row.get("id")), (row["vote"], row.get("why") or "")
                )
        out[path.stem] = votes
    return out


def tally(findings, votes):
    """[(finding, outcome, [(vote, why)])], outcome posted | killed | held."""
    out = []
    for finding in findings:
        cast = [v[finding["id"]] for v in votes.values() if finding["id"] in v]
        alive = sum(1 for vote, _ in cast if vote == "SURVIVED")
        if alive >= QUORUM:
            outcome = "posted"
        elif len(cast) - alive >= QUORUM:
            outcome = "killed"
        else:
            outcome = "held"
        out.append((finding, outcome, cast))
    return out


def independent_lines(rows):
    """independent.txt: one line per finding the verifiers decided."""
    lines = []
    for finding, outcome, cast in rows:
        if outcome == "held":
            continue
        want = "SURVIVED" if outcome == "posted" else "KILLED"
        why = next(w for v, w in cast if v == want) or "no reason given"
        n = sum(1 for v, _ in cast if v == want)
        lines.append(f"{want} -- [{finding['id']}] {n}/{VERIFIERS}: {why}")
    return lines or ["NONE AVAILABLE -- no finding was decided by the verifiers"]


def panel_notes(panel, rows, votes, posted, capped):
    """The card's Panel line, and the round-cap line when it applies."""
    said = {o: sum(1 for _, out, _ in rows if out == o) for o in OUTCOMES}
    voted = [name for name, v in votes.items() if v]
    parts = [f"Panel: {len(panel['finders'])} finder(s)"]
    if panel.get("note"):
        parts.append(f" ({panel['note']})")
    if panel.get("dropped"):
        parts.append(f", {len(panel['dropped'])} dropped")
    parts.append(f"; {len(voted)} of {VERIFIERS} verifiers voted")
    parts.append(f" ({', '.join(voted) or 'none'})")
    parts.append(
        f"; {len(rows)} found, {said['posted']} posted, {said['killed']} killed, "
        f"{said['held']} held back (fewer than {QUORUM} votes)"
    )
    if capped:
        parts.append(f", {capped} Nit(s) over the cap of {MAX_NITS} not shown")
    line = "".join(parts)
    notes = [line]
    still = [f for f in posted if f.get("prior") and f["sev"] in IMPORTANT]
    if panel["round"] >= ROUND_CAP and still:
        notes.append(
            f"Round {panel['round']}: an Important finding is still open after "
            f"{panel['round'] - 1} rounds -- reconsider the approach rather than "
            "patch it again."
        )
    return notes


def cap_nits(posted):
    """The posted findings with at most MAX_NITS Nits, and how many were cut."""
    kept, nits = [], 0
    for finding in posted:
        nits += finding["sev"] == "nit"
        if finding["sev"] != "nit" or nits <= MAX_NITS:
            kept.append(finding)
    return kept, max(0, nits - MAX_NITS)


def gate(work):
    """Step 8: tally the votes and write independent.txt and card.md."""
    work = pathlib.Path(work)
    try:
        panel = read_json(work / PANEL)
        found = read_jsonl(work / UNION)
        card = read_json(work / CARD)
    except PanelError as exc:
        print(f"PANEL NOT RUN: {exc}; run `_panel.py union` after the finders")
        return 1
    votes = ballots(work)
    rows = tally(found, votes)
    posted, capped = cap_nits([f for f, out, _ in rows if out == "posted"])
    held = [f for f, out, _ in rows if out == "held"]
    record = [{"id": f["id"], "outcome": out, "votes": cast} for f, out, cast in rows]
    (work / TALLY).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    lines = independent_lines(rows)
    (work / "independent.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    notes = panel_notes(panel, rows, votes, posted, capped)
    review = review_line(posted, held)
    text = render(work, card, posted, review, notes)
    (work / "card.md").write_text(text, encoding="utf-8")
    if found and not any(votes.values()):
        # Nothing is posted either way; red says the vote never happened, so the run
        # reports it instead of publishing a card that verified nothing.
        print(f"PANEL NOT VOTED: {len(found)} finding(s) and no verifier ballot")
        return 1
    print(f"PANEL: {review}; {notes[0]}")
    return 0


def finder_dirs(work):
    """The finders `union` used, else WORK itself (one finder, the interactive flow)."""
    try:
        return [
            pathlib.Path(d) for d in read_json(pathlib.Path(work) / PANEL)["finders"]
        ]
    except (PanelError, KeyError, TypeError):
        return [pathlib.Path(work)]


def gate_specs(work, proj):
    """[(name, triage.py arguments)] for _lib.run_gates, in order: each finder's
    work against its own draft, then the panel, the verifiers and the scope."""
    work = pathlib.Path(work)
    diff = str(work / "pr.diff")
    specs = []
    for finder in finder_dirs(work) or [work]:
        tag = "" if finder.resolve() == work.resolve() else f"[{finder.name}]"
        for name in STEP_FILES + (DRAFT,):
            # A missing artifact rules "this step was not done"; it must not crash.
            (finder / name).touch(exist_ok=True)
        at = {name: str(finder / name) for name in STEP_FILES + (DRAFT,)}
        specs += [
            (f"answers{tag}", ["answers", at["answers.txt"]]),
            (f"diagnostic{tag}", ["diagnostic", at["ai_diagnostic.txt"]]),
            (f"corefiles{tag}", ["corefiles", at["core_files.txt"], diff, str(proj)]),
            (
                f"ledger{tag}",
                ["ledger", str(finder / "rules.txt"), at["verdicts.txt"], diff],
            ),
            (
                f"card{tag}",
                [
                    "card",
                    at[DRAFT],
                    at["verdicts.txt"],
                    at["ai_diagnostic.txt"],
                    at["answers.txt"],
                    diff,
                    at["late_findings.txt"],
                ],
            ),
            (
                f"refutations{tag}",
                ["refutations", at["refutations.txt"], diff, at[DRAFT]],
            ),
        ]
    for name in ("independent.txt", "card.md"):
        (work / name).touch(exist_ok=True)
    card, indep = str(work / "card.md"), str(work / "independent.txt")
    return specs + [
        ("panel", ["panel", str(work)]),
        ("independent", ["independent", indep, card]),
        ("scope", ["scope", card, str(work), str(proj)]),
    ]


def main(argv):
    """union <work> <note> <finder-dir>... | gate <work>."""
    if len(argv) >= 4 and argv[0] == "union":
        return union(argv[1], argv[3:], argv[2])
    if len(argv) == 2 and argv[0] == "gate":
        return gate(argv[1])
    print(main.__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
