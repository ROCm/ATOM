# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The panel: finders' findings, verifiers' ballots, and the verdict they make.

A finder (one agent following SKILL.md, or the interactive reviewer) writes three JSON
files. `card.json` is {"what": "...", "validation": {"tier": "deterministic" |
"advisory", "text": "..."}}. `findings.jsonl` is one object a finding:

    {"file": "atom/x.py", "line": 12, "sev": "warn", "class": "K3",
     "problem": "...", "action": "**Author must** ...",
     "refutation": "what was opened to kill it, and what it said",
     "prior": "r1.1.2", "missed": true, "via": "atom/y.py"}

`steps.json` holds Steps 2, 4, 5 and 6 as data: {"answers": {"Q1".."Q5", "Q7.5"},
"diagnostic": {"1".."6"}, "core_files": {path: {"tier", "status", "why"}}, "ledger":
{rule id: {"verdict": FIRE|CLEAR|N/A, "why"}}}.

Every value a model wrote is checked for its type here, at the one place each file is
read: a text field is one line of at most MAX_FIELD characters, `line` an int (never a
bool) within the file at the head or the base tip, `sev`, `class`, `tier`, `status` and
`verdict` one of a fixed set (`class` one of the rules derived for this PR, rules.json),
`file` a path one of those two trees holds, or the PR text. Nothing here parses text: the
files are read with json.loads, git answers which files exist, and the hidden block of a
posted review is found by its fixed markers.

`union` reads each finder: one whose card.json or steps.json is unreadable or
incomplete is dropped and the Panel line says so; a bad finding line is rejected alone.
Each kept finding gets the id `r<round>.<finder>.<line>`; nothing is merged here. union
records the sha256 of every file `gate` reads in panel.json. `seat` makes a verifier's
own directory with only what a verifier reads. Each verifier writes `ballot.jsonl`, one
{"id", "vote": SURVIVED|KILLED, "why", "sev"?, "duplicate_of"?} a finding. After the
verifiers exit, `seal` records the seats that were launched and each ballot's sha256 in
panel_state.json, with panel.json's digest as union left it (held by the caller, not
re-read from disk). `gate` refuses to decide anything when a digest no longer matches:
an agent with a shell can write any file under WORK, so the gate trusts no listing of
WORK and no file changed after its writer finished.

`gate` decides each finding by a majority of the sealed seats: posted on that many
SURVIVED, at the severity most of them gave; killed on that many KILLED; otherwise held
back. A finding a majority marks `duplicate_of` another folds into it only when that
one is posted; the group takes the highest of its survivors' severities. One that
restates an open finding of the last round without `prior` is a repeat and is not
posted. It writes verdict.json (what _publish.py posts) and renders card.md from it,
every model field with `<`, `>` and `&` written as entities.
"""

import collections
import hashlib
import html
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
# A finding's text fields, each required, and the optional ones.
TEXT = ("file", "sev", "class", "problem", "action", "refutation")
OPTIONAL_TEXT = ("prior", "via")
FIELDS = TEXT + OPTIONAL_TEXT + ("line", "missed")
# One field longer than this is not a finding line; GitHub caps a whole review at 65536.
MAX_FIELD = 2000
VOTES = ("SURVIVED", "KILLED")
# A PR-text finding has no repo path and no line; it is in every round's scope.
PR_TEXT = ("PR title", "PR body")
# Classes whose site is outside the diff by definition (rules.md K2, K3, K8): in a
# delta round such a site is taken when `via` names the delta file that makes it wrong.
OUTSIDE = ("K2", "K3", "K8")
ANSWERS = ("Q1", "Q2", "Q3", "Q4", "Q5", "Q7.5")
CHECKS = ("1", "2", "3", "4", "5", "6")
TIERS = ("TIER1", "TIER2", "TIER3")
STATUSES = ("COVERED", "GAP", "N/A")
LEDGER = ("FIRE", "CLEAR", "N/A")
VALIDATION = ("deterministic", "advisory")
MAX_NITS = 3
# From this round an Important finding still open asks for another approach.
ROUND_CAP = 4
FINDINGS = "findings.jsonl"
CARD = "card.json"
STEPS = "steps.json"
UNION = "union.jsonl"
PANEL = "panel.json"
STATE = "panel_state.json"
TALLY = "panel_tally.json"
VERDICT = "verdict.json"
PRIOR = "prior.jsonl"
SCOPE = "scope.json"
RULES = "rules.json"
META = "pr_meta.json"
SEATS = "seats"
BALLOT = "ballot.jsonl"
# Every file `gate` reads besides the ballots; union records each one's sha256.
GATE_INPUTS = (UNION, CARD, PRIOR, SCOPE, RULES, META, "pr.diff")
# The hidden block the next round reads with json.loads (_scope.py): an HTML comment
# GitHub does not render, at the end of the posted review.
CARRY = "<!-- review-pr:"
CARRY_END = " -->"
# A verifier's seat: the findings, the diff, the PR, the rules and the two trees.
SEAT_FILES = (UNION, PRIOR, "pr.diff", META, "rules.txt", "rules_expanded.txt")
SEAT_TREES = ("head", "merge-target")
COVERAGE_TOO_LARGE = (
    "Coverage: BEYOND ONE PASS -- GitHub would not serve this diff (over 20000 "
    "lines). Findings below are a sample, not a sweep."
)


class PanelError(Exception):
    """A finder's or the run's files are missing or malformed; the message says how."""


class GitError(Exception):
    """git could not answer; the message names the command."""


def git(root, *args, stdin=None):
    """stdout of git in `root`, with no system or global config and no inherited
    GIT_* variable, so the caller's environment cannot change what it prints."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, LC_ALL="C")
    proc = subprocess.run(
        ["git", "-C", str(root), *args],
        input=stdin,
        capture_output=True,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        raise GitError(f"git {args[0]} failed: {err[0] if err else proc.returncode}")
    return proc.stdout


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


def digest(path):
    """sha256 of a file, or None when there is none."""
    try:
        return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def text(value):
    """A non-empty string of at most MAX_FIELD characters that no line splitter breaks:
    the card and the posted review are built line by line, so a newline in a field
    would forge a line."""
    return (
        isinstance(value, str)
        and bool(value.strip())
        and len(value) <= MAX_FIELD
        and value.splitlines() == [value]
    )


def plain_name(name):
    return text(name) and "/" not in name and not name.startswith(".")


def esc(value):
    """A model's text for markdown: `<`, `>` and `&` written as entities, so no field
    opens an HTML comment that hides what follows it on GitHub."""
    return html.escape(value, quote=False)


class Round:
    """What a finding is checked against: this round (scope.json, from _scope.py), the
    last round's open findings (prior.jsonl), the rules and backbone files derived for
    this PR (rules.json), and the head and base tip in the repository scope.json names.
    """

    def __init__(self, work):
        work = pathlib.Path(work)
        kept, facts, meta = (read_json(work / n) for n in (SCOPE, RULES, META))
        try:
            self.number = kept["round"]["round"]
            self.delta, self.root = kept["delta"], kept["root"]
            self.trees = (meta["headRefOid"], kept["base_tip"])
            self.rules, self.backbone = facts["rules"], facts["backbone"]
        except (KeyError, TypeError) as exc:
            raise PanelError(f"{SCOPE}, {RULES} or {META} lacks {exc}") from exc
        if type(self.number) is not int or self.number < 1:
            raise PanelError(f"{SCOPE}: round {self.number!r} is not a round")
        if not all(isinstance(t, str) and t for t in self.trees):
            raise PanelError(f"{META} or {SCOPE} names no head or base tip")
        try:
            for tree in self.trees:
                git(self.root, "cat-file", "-e", f"{tree}^{{commit}}")
        except (GitError, OSError, TypeError) as exc:
            raise PanelError(
                f"the head or base tip is not in {self.root}: {exc}"
            ) from exc
        if self.delta is not None and not all(map(text, self.delta)):
            raise PanelError(f"{SCOPE}: delta is not a list of paths")
        if not isinstance(self.rules, list) or not isinstance(self.backbone, list):
            raise PanelError(f"{RULES}: rules and backbone are not lists")
        rows = [row for _, row in jsonl(work / PRIOR) if row]
        self.prior = {r["id"]: r for r in rows if text(r.get("id"))}
        self.seen = {}

    def site(self, path):
        """(commit, line count) of `path` at the head, else at the base tip (a K3
        caller the base gained), or None where neither tree holds it as a file."""
        if path not in self.seen:
            self.seen[path] = None
            for tree in self.trees:
                try:
                    blob = git(self.root, "cat-file", "blob", f"{tree}:{path}")
                except GitError:
                    continue
                ends = blob.endswith(b"\n") or not blob
                self.seen[path] = (tree, blob.count(b"\n") + (not ends))
                break
        return self.seen[path]


def problems(finding, rnd):
    """What is wrong with one finding object, as sentences."""
    bad = [f"{k} is not one line of text" for k in TEXT if not text(finding.get(k))]
    bad += [
        f"{k} is not one line of text"
        for k in OPTIONAL_TEXT
        if finding.get(k) is not None and not text(finding[k])
    ]
    if bad:
        return bad
    where, line, sev = finding["file"], finding.get("line"), finding["sev"]
    missed, prior = finding.get("missed", False), finding.get("prior")
    if sev not in SEVERITY:
        bad.append(f"sev {sev!r} is not one of {', '.join(SEVERITY)}")
    if finding["class"] not in rnd.rules:
        bad.append(f"class {finding['class']!r} is not a rule derived for this PR")
    if line is not None and type(line) is not int:
        bad.append("line is not a number or null")
    elif where in PR_TEXT:
        bad += ["the PR text has no line"] if line is not None else []
    elif rnd.site(where) is None:
        bad.append(f"{where} is a file of neither the head nor the base tip")
    elif line is not None and not 1 <= line <= rnd.site(where)[1]:
        bad.append(f"line {line} is not a line of {where}")
    if type(missed) is not bool:
        bad.append("missed is not true or false")
    elif missed and (sev not in IMPORTANT or rnd.number < 2):
        bad.append("`missed` is old code, Important, from round 2")
    if prior is not None and prior not in rnd.prior:
        bad.append(f"prior {prior!r} is not an open finding of the last round")
    outside = rnd.delta is not None and where not in rnd.delta + list(PR_TEXT)
    if outside and not (missed or prior):
        if finding["class"] not in OUTSIDE:
            bad.append(f"{where} is outside this round's delta; old code is `missed`")
        elif finding.get("via") not in rnd.delta:
            bad.append(f"{where} is outside the delta; `via` names no delta file")
    return bad


def card_problem(card, work):
    """Why card.json is unusable, or ''."""
    if not isinstance(card, dict) or not text(card.get("what")):
        return f"{CARD} needs `what`, one line"
    v = card.get("validation")
    if (
        not isinstance(v, dict)
        or v.get("tier") not in VALIDATION
        or not text(v.get("text"))
    ):
        return f"{CARD} needs `validation` with a `tier` of {VALIDATION} and a `text`"
    if v["tier"] == "deterministic" and not (work / "validation_report.json").is_file():
        return "`deterministic` validation needs a validation_report.json in WORK"
    return ""


def entries(steps, key, names, shape):
    """Problems of one section of steps.json: an object holding every one of `names`,
    each value of `shape` (a text, or an object of enum fields and a `why`)."""
    section = steps.get(key)
    if not isinstance(section, dict):
        return [f"{key} is not an object"]
    bad = [f"{key} lacks {n}" for n in names if n not in section]
    for name, value in section.items():
        if shape is None:
            ok = text(value)
        else:
            ok = isinstance(value, dict) and text(value.get("why"))
            ok = ok and all(value.get(k) in allowed for k, allowed in shape.items())
        if not ok:
            bad.append(
                f"{key}[{name!r}] is not {'one line' if shape is None else shape}"
            )
    return bad


def step_problems(steps, classes, rnd):
    """What steps.json leaves undone: an answer, a check, a backbone file or a derived
    rule without its entry, or a rule ruled FIRE with no finding of that class."""
    if not isinstance(steps, dict):
        return [f"{STEPS} is not an object"]
    bad = entries(steps, "answers", ANSWERS, None)
    bad += entries(steps, "diagnostic", CHECKS, None)
    bad += entries(
        steps, "core_files", rnd.backbone, {"tier": TIERS, "status": STATUSES}
    )
    bad += entries(steps, "ledger", rnd.rules, {"verdict": LEDGER})
    ledger = steps.get("ledger") if isinstance(steps.get("ledger"), dict) else {}
    bad += [
        f"ledger has {r}, not derived for this PR" for r in ledger if r not in rnd.rules
    ]
    fired = [
        r
        for r, v in ledger.items()
        if isinstance(v, dict) and v.get("verdict") == "FIRE"
    ]
    bad += [
        f"{r} is FIRE with no finding of that class" for r in fired if r not in classes
    ]
    return bad


def read_finder(finder, work, rnd):
    """(card, [(line number, finding)], [rejections]) of one finder; PanelError drops it."""
    card = read_json(finder / CARD)
    why = card_problem(card, work)
    if why:
        raise PanelError(why)
    kept, rejected, classes = [], [], set()
    for n, row in jsonl(finder / FINDINGS):
        bad = ["not a JSON object"] if row is None else problems(row, rnd)
        if row is not None and isinstance(row.get("class"), str):
            classes.add(row["class"])
        if bad:
            rejected.append(f"{FINDINGS}:{n}: {'; '.join(bad)}")
        else:
            kept.append((n, {k: row[k] for k in FIELDS if k in row}))
    bad = step_problems(read_json(finder / STEPS), classes, rnd)
    if bad:
        raise PanelError(f"{STEPS}: {'; '.join(bad[:3])}" + (" ..." if bad[3:] else ""))
    return card, kept, rejected


def finding_line(finding):
    """One card line, every model field escaped; the id goes last."""
    where, line = esc(finding["file"]), finding.get("line")
    anchor = f"`{where}:{line}`" if line else f"`{where}`"
    out = f"{SEVERITY[finding['sev']]} {anchor} {esc(finding['problem'])}"
    out += f" {esc(finding['action'])}"
    if finding.get("prior"):
        out += f" (still open from [{esc(finding['prior'])}])"
    if finding.get("missed"):
        out += " (old code, missed in an earlier round)"
    return out + f" [{finding['id']}]"


def review_line(posted, held):
    """(verdict code, the card's Review line) from what is posted and held back."""
    imp = sum(1 for f in posted if f["sev"] in IMPORTANT)
    nit = sum(1 for f in posted if f["sev"] == "nit")
    count = f"{imp} Important, {nit} Nit"
    if any(f["sev"] == "red" for f in posted):
        code, line = "block", f"🔴 BLOCK — {count}"
    elif imp or nit:
        code, line = "needs_work", f"⚠️ NEEDS WORK — {count}"
    elif held:
        code = "not_verified"
        line = f"⏸ NOT VERIFIED — {len(held)} finding(s) held back, none posted"
    else:
        code, line = "lgtm", "✅ LGTM — 0 Important, 0 Nit, nothing to fix"
    if held and (imp or nit):
        line += f"; {len(held)} more held back"
    return code, f"Review: {line}"


def coverage(work):
    """The Coverage line from rules.json, which triage.py writes, or None."""
    try:
        facts = read_json(pathlib.Path(work) / RULES)
    except PanelError:
        return None
    if facts.get("too_large"):
        return COVERAGE_TOO_LARGE
    return f"Coverage: {facts['coverage']}" if facts.get("coverage") else None


def verdict_of(work, card, findings, held, notes, carry):
    """The verdict as data: everything the card and the posted review show."""
    code, review = review_line(findings, held)
    meta = read_json(pathlib.Path(work) / META)
    v = card["validation"]
    return {
        "pr": meta.get("number"),
        "head": meta.get("headRefOid"),
        "verdict": code,
        "severity": "high" if code == "block" else "ok",
        "review": review,
        "what": esc(card["what"]),
        "coverage": coverage(work),
        "scope": None,
        "validation": f"Validation ({v['tier']}): {esc(v['text'])}",
        "notes": list(notes),
        "findings": [dict(f, text=finding_line(f)) for f in findings],
        "carry": carry,
    }


def carry_line(data):
    """The hidden block. json.dumps emits `<` and `>` only inside strings, where they
    are written \\u003c and \\u003e, so neither marker can occur in its JSON."""
    out = json.dumps(data, ensure_ascii=True, separators=(",", ":"))
    return CARRY + out.replace("<", "\\u003c").replace(">", "\\u003e") + CARRY_END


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


def final_specs(work, proj):
    """The gates on the voted card: the vote itself, then the Scope line."""
    return [("panel", ["panel", str(work)]), ("scope", ["scope", str(work), str(proj)])]


def take_finder(work, finder, k, rnd):
    """(rows, rejections) of one finder; PanelError drops it."""
    _, kept, rejected = read_finder(finder, work, rnd)
    rows = []
    for n, f in kept:
        at = None if f["file"] in PR_TEXT else rnd.site(f["file"])[0]
        fid = f"r{rnd.number}.{k}.{n}"
        rows.append(
            dict(f, id=fid, finder=finder.name, missed=f.get("missed", False), at=at)
        )
    return rows, rejected


def union(work, note, finders):
    """Every usable finder's findings, with ids; union.jsonl and panel.json."""
    work = pathlib.Path(work)
    try:
        rnd = Round(work)
    except PanelError as exc:
        print(f"PANEL NOT RUN: {exc}")
        return 1
    used, dropped, rejected, rows = [], {}, {}, []
    for k, finder in enumerate(map(pathlib.Path, finders), 1):
        try:
            found, bad = take_finder(work, finder, k, rnd)
        except PanelError as exc:
            dropped[finder.name] = str(exc)
            continue
        used.append(str(finder))
        rows += found
        if bad:
            rejected[finder.name] = bad
    write_jsonl(work / UNION, rows)
    if used and pathlib.Path(used[0]).resolve() != work.resolve():
        for name in (CARD, STEPS):
            shutil.copyfile(pathlib.Path(used[0]) / name, work / name)
    panel = {
        "finders": used,
        "dropped": dropped,
        "rejected": rejected,
        "note": note,
        "round": rnd.number,
        "inputs": {name: digest(work / name) for name in GATE_INPUTS},
    }
    write_json(work / PANEL, panel)
    for name, why in dropped.items():
        print(f"finder {name} dropped: {why}")
    for name, bad in rejected.items():
        print(f"finder {name}: {len(bad)} finding line(s) rejected: {bad[0]}")
    print(f"union: {len(rows)} finding(s) from {len(used)} of {len(finders)} finder(s)")
    return 0 if used else 1


def seat(work, name):
    """A verifier's own directory under WORK/seats, with only what it reads."""
    work = pathlib.Path(work)
    if not plain_name(name):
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


def seal(work, panel_digest, names):
    """After the verifiers exit: the seats launched and each ballot's sha256, beside the
    digest panel.json had when union wrote it."""
    work = pathlib.Path(work)
    bad = [n for n in names if not plain_name(n)]
    if bad or len(set(names)) != len(names):
        raise PanelError(f"seat names {names!r} are not distinct plain names")
    seats = {n: digest(work / SEATS / n / BALLOT) for n in names}
    write_json(work / STATE, {"panel": panel_digest, "seats": seats})


def verified(work):
    """(panel.json, the sealed seat names) when every file gate reads is the one its
    writer left; PanelError naming the first that is not."""
    state = read_json(work / STATE)
    try:
        want, seats = state["panel"], dict(state["seats"])
    except (KeyError, TypeError, ValueError) as exc:
        raise PanelError(f"{STATE} is malformed ({exc})") from exc
    if digest(work / PANEL) != want:
        raise PanelError(f"{PANEL} changed after union")
    panel = read_json(work / PANEL)
    for name, sha in panel["inputs"].items():
        if digest(work / name) != sha:
            raise PanelError(f"{name} changed after union")
    for name, sha in seats.items():
        if not plain_name(name) or digest(work / SEATS / name / BALLOT) != sha:
            raise PanelError(f"{name}'s ballot changed after its verifier exited")
    return panel, list(seats)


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
    """Why one ballot row is no vote, or ''; every value's type is checked first."""
    if row is None:
        return "not a JSON object"
    fid, sev, dup = row.get("id"), row.get("sev"), row.get("duplicate_of")
    if not isinstance(fid, str) or fid not in ids:
        return f"id {fid!r} is not in {UNION}"
    if not isinstance(row.get("vote"), str) or row["vote"] not in VOTES:
        return "vote is not SURVIVED or KILLED"
    if not text(row.get("why")):
        return "why is not one line of text"
    if sev is not None and (not isinstance(sev, str) or sev not in SEVERITY):
        return f"sev {sev!r} is not a severity"
    if dup is not None and (not isinstance(dup, str) or dup not in ids | set(prior)):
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


def own_outcome(f, cast, quorum):
    """(outcome, severity) of one finding from its own votes alone."""
    alive = [b for b in cast if b["vote"] == "SURVIVED"]
    if len(alive) >= quorum:
        return "posted", severity_of(f, alive)
    if len(cast) - len(alive) >= quorum:
        return "killed", f["sev"]
    return "held", f["sev"]


def decide(found, votes, quorum, prior):
    """([(finding, outcome, cast)], duplicate marks): outcome posted | killed | held |
    duplicate | repeat | dropped. A duplicate folds only into a posted finding, which
    then takes the highest severity among the group's survivors."""
    cast = {
        f["id"]: [v[f["id"]] for v in votes.values() if f["id"] in v] for f in found
    }
    own = {f["id"]: own_outcome(f, cast[f["id"]], quorum) for f in found}
    dups = {}
    for f in found:
        target = majority([b.get("duplicate_of") for b in cast[f["id"]]], quorum)
        if target and target != f.get("prior"):
            dups[f["id"]] = target
    stands = {f["id"]: canonical(f["id"], dups) for f in found}
    group = collections.defaultdict(list)
    for f in found:
        if own[f["id"]][0] == "posted":
            group[stands[f["id"]]].append(own[f["id"]][1])
    final = {}
    for f in found:
        outcome, sev = own[f["id"]]
        if outcome == "posted":
            if stands[f["id"]] == f["id"]:
                sev = max(group[f["id"]], key=RANK.index)
            if f["missed"] and sev not in IMPORTANT:
                outcome = "dropped"
        final[f["id"]] = (outcome, sev)
    out = []
    for f in found:
        outcome, sev = final[f["id"]]
        top = stands[f["id"]]
        if top in prior:
            outcome = "repeat"
        elif top != f["id"] and final.get(top, ("",))[0] == "posted":
            outcome = "duplicate"
        out.append((dict(f, sev=sev), outcome, cast[f["id"]]))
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
    line += f" ({esc(panel['note'])})" if panel.get("note") else ""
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
        panel, sat = verified(work)
        found = [row for _, row in jsonl(work / UNION) if row]
        card, rnd = read_json(work / CARD), Round(work)
        meta = read_json(work / META)
    except PanelError as exc:
        for name in (VERDICT, "card.md"):
            (work / name).unlink(missing_ok=True)
        print(f"PANEL NOT RUN: {exc}")
        return 1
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
    write_json(
        work / TALLY, {"seats": sat, "quorum": quorum, "void": void, "decided": decided}
    )
    voted = [name for name in sat if votes.get(name)]
    notes = panel_notes(panel, rows, voted, sat, quorum, capped, posted)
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
    """union <work> <note> <finder-dir>... | seat <work> <name> | digest <file>
    | seal <work> <panel.json digest> [<seat name>...] | gate <work>."""
    try:
        if len(argv) >= 4 and argv[0] == "union":
            return union(argv[1], argv[2], argv[3:])
        if len(argv) == 3 and argv[0] == "seat":
            print(seat(argv[1], argv[2]))
            return 0
        if len(argv) == 2 and argv[0] == "digest":
            print(digest(argv[1]) or "-")
            return 0
        if len(argv) >= 3 and argv[0] == "seal":
            seal(argv[1], argv[2], argv[3:])
            return 0
        if len(argv) == 2 and argv[0] == "gate":
            return gate(argv[1])
    except (PanelError, OSError) as exc:
        print(f"{argv[0]} failed: {exc}", file=sys.stderr)
        return 1
    print(main.__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
