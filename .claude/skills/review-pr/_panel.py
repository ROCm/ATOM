# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The panel: finders' findings, verifiers' ballots, and the verdict they make.

A finder (one agent following SKILL.md, or the interactive reviewer) writes three JSON
files. `card.json` is {"what": "...", "validation": "..."}: the Validation line, which
names a run someone else made (CI at this head, the PR's numbers) or why there is none;
nothing here runs one. `findings.jsonl` is one object a finding:

    {"file": "atom/x.py", "side": "head", "line": 12, "sev": "warn", "class": "K3",
     "problem": "...", "action": "**Author must** ...",
     "refutation": "what was opened to kill it, and what it said",
     "missed": true, "via": "atom/y.py"}

`side` names the tree the line is in: the PR's head, or -- for a K3 caller the base
gained, which no line of the diff shows, and for nothing else -- the base tip.
`steps.json` holds Steps 1a, 2, 4, 5 and 6 as data: {"priors": {open id: {"disposition":
fixed|still_open|withdrawn, "why"}}, "answers": {"Q1".."Q5", "Q7.5"}, "diagnostic":
{"1".."6"}, "core_files": {path: {"tier", "status", "why"}}, "ledger": {rule id:
{"verdict": FIRE|CLEAR|N/A, "why"}}}. `priors` holds exactly the ids of prior.jsonl, the
last round's open findings: `why` is the evidence a fixed one is fixed, the reason one
is withdrawn, or what still holds. A disposition decides nothing: it is what the finder
hands the verifiers, beside the open finding it is about.

Every value a model wrote is checked for its type here, at the one place each file is
read: a text field is one line of at most MAX_FIELD characters, `line` an int (never a
bool) within the file at its side's tree, `sev`, `class`, `side`, `tier`, `status`,
`verdict` and `disposition` one of a fixed set (`class` one of the rules derived for
this PR, rules.json), `file` a path of that tree, or the PR text. A finding is in scope
when its file is one of the PR's (round 1: scope.json `files`, git's list) or of the
delta (later rounds), or, for a K2,
K3 or K8 site, its `via` names one; a later round also takes old code marked `missed`.
A ledger FIRE needs a finding line of that class -- accepted, or rejected with a class
that is one line of text -- and a finding needs its class ruled FIRE. A rejected line
rejects only itself: the finder's other lines stand, and a rejected line of an Important
severity leaves the review at best NOT VERIFIED, its Panel line naming the rejection
(nothing checked it, so a clean card would claim what nobody verified). Each `core_files` entry is a file of the PR, at the tier triage.py
gave it (rules.json `tiers`). Nothing here parses text: the files are read with
json.loads and git answers which files exist; the hidden block of a posted review is
the text after its one fixed marker.

What the agents wrote is read through read_bytes: never through a link, only a regular
file, at most MAX_FILE bytes. The agents run sandboxed (run_one.sh, _sandbox.sh): each
can write only its own directory, so the run's facts (scope.json, rules.json,
pr_meta.json, prior.jsonl, written before any agent ran), union.jsonl and the seats of
the others are this module's and the script's alone.

`union` reads each finder once: one whose card.json or steps.json is unreadable or
incomplete is dropped and the Panel line says so; a bad finding line is rejected alone.
Each kept finding gets the id `r<round>.<finder>.<line>`, the finder's number being its
place on the command line; nothing is merged here. Each open finding of the last round
joins the union too, as it was carried (`"prior": true`), with every usable finder's
disposition of it. `seat` makes a verifier's own
directory with only what a verifier reads. Each verifier writes `ballot.jsonl`, one
{"id", "vote": SURVIVED|KILLED, "why", "sev"?, "duplicate_of"?} a finding.

`gate` is told which seats were launched, reads every file it decides from once, in one
invocation, and decides from those bytes: a finding is posted on a majority of the seats
SURVIVED, at the severity most of them gave; killed on a majority KILLED; otherwise held
back. A finding a majority marks `duplicate_of` another folds into it only when that
one is posted; the group takes the highest of its survivors' severities. An open finding
of the last round is decided by the same vote: still open on a majority SURVIVED, at
the severity it was carried with; closed on a majority KILLED, the card naming it with
the first closing vote's `why`; short of a majority, undecided and kept open. A new
finding that would be posted but restates one still open is a repeat: that one is
carried, not posted again, at the highest of its own severity and the repeats'. Ids
are unique: `union` and `gate` refuse a union in which two findings share one. The
card lists the open ones apart from the new findings,
counted in the Review line by their severity, and the hidden block holds them for the
next round. It writes verdict.json (what _publish.py posts), with
the Scope line scope.json recorded, and renders card.md from it, every model field
escaped (esc).
"""

import collections
import contextlib
import json
import os
import pathlib
import re
import secrets
import stat
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _identity

SEVERITY = {"red": "🔴", "warn": "⚠️", "nit": "📝", "pre-existing": "📝 Pre-existing:"}
# Least to most severe: a tie between severities goes to the lower one.
RANK = ("pre-existing", "nit", "warn", "red")
IMPORTANT = ("red", "warn")
# A finding's text fields, each required, and the optional ones.
TEXT = ("file", "sev", "class", "problem", "action", "refutation")
OPTIONAL_TEXT = ("via",)
SIDES = ("head", "base")
FIELDS = (*TEXT, *OPTIONAL_TEXT, "side", "line", "missed")
# One field longer than this is not a finding line; GitHub caps a whole review at 65536.
MAX_FIELD = 2000
# No file an agent writes and this module reads is larger than this.
MAX_FILE = 4 << 20
VOTES = ("SURVIVED", "KILLED")
# A PR-text finding has no repo path and no line; it is in every round's scope.
PR_TEXT = ("PR title", "PR body")
# Classes whose site is outside the diff by definition (rules.md K2, K3, K8): such a
# site is taken when `via` names the file of this round that makes it wrong.
OUTSIDE = ("K2", "K3", "K8")
# The one class whose site may be on the base tip: a caller the base gained (rules.md K3).
BASE_SIDE = "K3"
ANSWERS = ("Q1", "Q2", "Q3", "Q4", "Q5", "Q7.5")
CHECKS = ("1", "2", "3", "4", "5", "6")
TIERS = ("TIER1", "TIER2", "TIER3")
STATUSES = ("COVERED", "GAP", "N/A")
LEDGER = ("FIRE", "CLEAR", "N/A")
DISPOSITIONS = ("fixed", "still_open", "withdrawn")
MAX_NITS = 3
# From this round an Important finding still open asks for another approach.
ROUND_CAP = 4
FINDINGS = "findings.jsonl"
CARD = "card.json"
STEPS = "steps.json"
UNION = "union.jsonl"
PANEL = "panel.json"
TALLY = "panel_tally.json"
VERDICT = "verdict.json"
PRIOR = "prior.jsonl"
SCOPE = "scope.json"
RULES = "rules.json"
META = "pr_meta.json"
SEATS = "seats"
# The fields of a finding the hidden block carries to the next round.
CARRIED = ("id", "file", "side", "line", "sev", "class", "problem")
# A carried finding's problem, and the card line of one still open or closed, is cut to
# this many characters: the open findings ride in every later review's body.
CARRY_PROBLEM = 300
# GitHub refuses a review body over 65536 characters, and with it the whole review.
BODY_CAP = 60000
# What of BODY_CAP the lines saying what was cut may take (_publish.capped).
NOTE_RESERVE = 2000
# What the vote makes of an open finding of the last round, by its own outcome.
PRIOR_OUTCOME = {"posted": "open", "killed": "closed", "held": "undecided"}
# The outcomes an open finding of the last round stays open under: carried, folded
# into, and repeated, alike.
STANDING = tuple(v for k, v in PRIOR_OUTCOME.items() if k != "killed")
BALLOT = "ballot.jsonl"
# The hidden block the next round reads with json.loads (_scope.py): an HTML comment
# GitHub does not render, the last thing in the posted review.
CARRY = "<!-- review-pr:"
CARRY_END = " -->"
# A verifier's seat: the findings, the diff, the PR, the rules and the two trees.
SEAT_FILES = (UNION, PRIOR, "pr.diff", META, "rules.txt", "rules_expanded.txt")
SEAT_TREES = ("head", "merge-target")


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


def read_bytes(path):
    """A file's bytes, opened without following a link, and only a regular file of at
    most MAX_FILE bytes."""
    name = pathlib.Path(path).name
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        raise PanelError(f"{name}: {exc.strerror}") from exc
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise PanelError(f"{name} is not a regular file")
    with os.fdopen(fd, "rb") as fh:
        data = fh.read(MAX_FILE + 1)
    if len(data) > MAX_FILE:
        raise PanelError(f"{name} is over {MAX_FILE} bytes")
    return data


def read_json(path):
    try:
        return json.loads(read_bytes(path).decode("utf-8"))
    except ValueError as exc:
        raise PanelError(f"{pathlib.Path(path).name}: {exc}") from exc


def jsonl(path):
    """[(line number, object or None)] of a JSON-lines file; None for a bad line."""
    try:
        text = read_bytes(path).decode("utf-8")
    except ValueError as exc:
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
    """`rows` as JSON lines (write_json's encoding)."""
    text = "".join(json.dumps(r, ensure_ascii=True) + "\n" for r in rows)
    pathlib.Path(path).write_text(text, encoding="ascii")


def write_json(path, data):
    """Every JSON file the skill writes, ASCII: a path is git's bytes, read with
    surrogateescape (_scope.fields), and a name that is no UTF-8 holds lone surrogates
    no UTF-8 writer encodes; `\\udcXX` escapes keep them, and json.loads gives them back
    as the same string."""
    text = json.dumps(data, indent=1, ensure_ascii=True) + "\n"
    pathlib.Path(path).write_text(text, encoding="ascii")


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


# Every ASCII punctuation character: CommonMark lets a backslash escape each of them
# and makes the escaped one a literal, so with all of them escaped no field opens a link,
# a reference definition, an image, emphasis, code, HTML, an entity, a heading or a list
# item. An allowlist of what stays plain (letters, digits, space, any non-ASCII), not a
# list of constructs: one missed construct cannot reopen markdown.
MD_PUNCT = frozenset("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
# What GitHub links in plain text after markdown is parsed (escapes already undone): a
# mention, an issue or PR reference (`#N`, `owner/repo#N`, `ATOM#N` too), a bare URL
# and a www. host. A zero-width joiner breaks each, so a field links to nothing.
ZWJ = "\u200d"
UNLINKED = (("@", "@" + ZWJ), ("#", "#" + ZWJ), ("://", ":" + ZWJ + "//"))


def esc(value):
    """A model's text for markdown on GitHub, as plain text: every ASCII punctuation
    character backslash-escaped (MD_PUNCT) and every GitHub reference broken (UNLINKED,
    and `www.` in any case). A path that is no UTF-8 (git_stdio) shows its bytes as
    `\\udcXX`: a posted body is UTF-8."""
    shown = value.encode("utf-8", "backslashreplace").decode("utf-8")
    for found, broken in UNLINKED:
        shown = shown.replace(found, broken)
    shown = re.sub(r"(?i)(www)\.", lambda m: m.group(1) + ZWJ + ".", shown)
    return "".join("\\" + c if c in MD_PUNCT else c for c in shown)


def code(value):
    """`value` as one inline code span: nothing in it is markdown, so it is shown as
    it is but for backticks, which the fence outruns (one more than its longest run),
    padded with a space where it begins or ends with one, and line breaks, each a space
    (a line break would end the span's line and let the next open a block)."""
    shown = " ".join(value.encode("utf-8", "backslashreplace").decode().splitlines())
    fence = "`" * (max(map(len, re.findall("`+", shown)), default=0) + 1)
    pad = " " if shown[:1] == "`" or shown[-1:] == "`" else ""
    return f"{fence}{pad}{shown}{pad}{fence}"


def git_stdio():
    """stdout and stderr of a script that prints the PR's paths: a path read with
    surrogateescape (_scope.fields) is written back as the bytes git named it by, never
    a UnicodeEncodeError."""
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="surrogateescape")


@contextlib.contextmanager
def commands_stopped():
    """While open, nothing printed is a workflow command: GitHub's ::stop-commands::
    and the random token that resumes them, for output that quotes the PR or an agent
    (_run_lib.sh's log_untrusted, for a file)."""
    token = secrets.token_hex(16)
    print(f"::stop-commands::{token}", flush=True)
    try:
        yield
    finally:
        print(f"::{token}::", flush=True)


def short(value, limit):
    """`value` cut to at most `limit` characters at a word, with an ellipsis when cut."""
    if len(value) <= limit:
        return value
    return value[:limit].rsplit(" ", 1)[0] + "…"


def carried_fields(finding):
    """The fields of a finding the hidden block carries, its problem cut to
    CARRY_PROBLEM characters."""
    keep = {k: finding.get(k) for k in CARRIED}
    if isinstance(keep["problem"], str):
        keep["problem"] = short(keep["problem"], CARRY_PROBLEM)
    return keep


def distinct(rows, where):
    """PanelError when two rows share an id: a vote, a fold and the carried block are
    keyed by id, so a shared one would decide two findings as one."""
    seen = collections.Counter(r["id"] for r in rows)
    twice = sorted(fid for fid, n in seen.items() if n > 1)
    if twice:
        raise PanelError(f"{where}: id(s) {twice} name more than one finding")


def commit_of(root, oid):
    """`oid` when it is the full object name of a commit in `root`, as git rev-parse
    --verify answers for it; PanelError otherwise -- an abbreviation, a ref name, a
    tree, anything git does not resolve to that very name."""
    try:
        got = git(
            root, "rev-parse", "--verify", "--end-of-options", f"{oid}^{{commit}}"
        )
    except (GitError, OSError) as exc:
        raise PanelError(f"{oid!r} is not a commit in {root}: {exc}") from exc
    if got.decode().strip() != oid:
        raise PanelError(f"{oid!r} is not the full name of a commit in {root}")
    return oid


class Round:
    """What a finding is checked against, each file read once: this round (scope.json,
    from _scope.py: the round, the delta, the Scope line), the rules and each PR file's
    tier derived for this PR (rules.json, triage.py), the PR (pr_meta.json), the last
    round's open findings (prior.jsonl), and the head and base tip in the repository
    scope.json names."""

    def __init__(self, work):
        work = pathlib.Path(work)
        self.kept, self.facts, self.meta = (
            read_json(work / n) for n in (SCOPE, RULES, META)
        )
        try:
            self.number = self.kept["round"]["round"]
            self.delta, self.root = self.kept["delta"], self.kept["root"]
            self.trees = {
                "head": self.meta["headRefOid"],
                "base": self.kept["base_tip"],
            }
            self.rules, self.tiers = self.facts["rules"], self.facts["tiers"]
        except (KeyError, TypeError) as exc:
            raise PanelError(f"{SCOPE}, {RULES} or {META} lacks {exc}") from exc
        if type(self.number) is not int or self.number < 1:
            raise PanelError(f"{SCOPE}: round {self.number!r} is not a round")
        for tree in self.trees.values():
            commit_of(self.root, tree)
        if self.delta is not None and not all(map(text, self.delta)):
            raise PanelError(f"{SCOPE}: delta is not a list of paths")
        if not isinstance(self.rules, list):
            raise PanelError(f"{RULES}: rules is not a list")
        # The PR's files are scope.json's, git's list (_scope.py); None when git could
        # not name them, and then the file-scope and tier checks cannot run. triage.py
        # tiers exactly those paths, or none when its derivation failed.
        files = self.kept.get("files")
        if files is not None and not (
            isinstance(files, dict) and all(isinstance(p, str) and p for p in files)
        ):
            raise PanelError(f"{SCOPE}: files is not a map of path to its change")
        if self.tiers is not None and not (
            isinstance(self.tiers, dict)
            and all(t in TIERS for t in self.tiers.values())
            and set(self.tiers) == set(files or ())
        ):
            raise PanelError(
                f"{RULES}: tiers is not a tier for each of {SCOPE}'s files"
            )
        self.files = None if files is None else list(files)
        self.backbone = [p for p, t in (self.tiers or {}).items() if t != "TIER3"]
        rows = [row for _, row in jsonl(work / PRIOR) if row]
        rows = [r for r in rows if text(r.get("id"))]
        distinct(rows, PRIOR)
        self.prior = {r["id"]: r for r in rows}
        self.seen = {}

    def site(self, path, side):
        """The line count of `path` in `side`'s tree, or None where it is no file."""
        key = (path, side)
        if key not in self.seen:
            try:
                blob = git(self.root, "cat-file", "blob", f"{self.trees[side]}:{path}")
            except GitError:
                blob = None
            if blob is None:
                self.seen[key] = None
            else:
                ends = blob.endswith(b"\n") or not blob
                self.seen[key] = blob.count(b"\n") + (not ends)
        return self.seen[key]


def out_of_scope(finding, rnd):
    """Why a finding is outside this round's files, or []: the PR's files in round 1,
    the delta's later (None when unknown: no check)."""
    scope = rnd.delta if rnd.delta is not None else rnd.files
    where = finding["file"]
    if scope is None or where in scope or where in PR_TEXT:
        return []
    if finding.get("missed"):
        return []
    span = "this round's delta" if rnd.delta is not None else "the PR's files"
    if finding["class"] not in OUTSIDE:
        old = "; old code is `missed`" if rnd.delta is not None else ""
        return [f"{where} is outside {span}{old}"]
    if finding.get("via") not in scope:
        return [f"{where} is outside {span}; `via` names none of them"]
    return []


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
    side, missed = finding.get("side"), finding.get("missed", False)
    if sev not in SEVERITY:
        bad.append(f"sev {sev!r} is not one of {', '.join(SEVERITY)}")
    if finding["class"] not in rnd.rules:
        bad.append(f"class {finding['class']!r} is not a rule derived for this PR")
    if not isinstance(side, str) or side not in SIDES:
        bad.append("side is not head or base")
    elif side == "base" and finding["class"] != BASE_SIDE:
        bad.append(f"only a {BASE_SIDE} caller is on the base tip")
    elif line is not None and type(line) is not int:
        bad.append("line is not a number or null")
    elif where in PR_TEXT:
        bad += ["the PR text has no line"] if line is not None else []
        bad += ["the PR text is the head's"] if side != "head" else []
    elif rnd.site(where, side) is None:
        bad.append(f"{where} is not a file at the {side}")
    elif line is not None and not 1 <= line <= rnd.site(where, side):
        bad.append(f"line {line} is not a line of {where} at the {side}")
    if type(missed) is not bool:
        bad.append("missed is not true or false")
    elif missed and (sev not in IMPORTANT or rnd.number < 2):
        bad.append("`missed` is old code, Important, from round 2")
    return bad or out_of_scope(finding, rnd)


def ruled(ledger, cls):
    """The ledger's verdict on `cls`, or None."""
    entry = ledger.get(cls)
    return entry.get("verdict") if isinstance(entry, dict) else None


def card_problem(card):
    """Why card.json is unusable, or ''."""
    if not isinstance(card, dict) or not text(card.get("what")):
        return f"{CARD} needs `what`, one line"
    if not text(card.get("validation")):
        return f"{CARD} needs `validation`, one line"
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


def core_problems(core, rnd):
    """Each Step 4 entry must be a file of this PR, at the tier triage.py gave it."""
    if rnd.tiers is None or not isinstance(core, dict):
        return []
    bad = []
    for path, entry in core.items():
        if path not in rnd.tiers:
            bad.append(f"core_files has {path!r}, not a file of this PR")
        elif isinstance(entry, dict) and entry.get("tier") != rnd.tiers[path]:
            bad.append(
                f"core_files[{path!r}] is {entry.get('tier')}, triage.py says "
                f"{rnd.tiers[path]}"
            )
    return bad


def step_problems(steps, classes, rnd):
    """What steps.json leaves undone: a prior open finding without its disposition, an
    answer, a check, a backbone file or a derived rule without its entry, an entry for
    nothing asked (no file of the PR, at another tier, no prior id, a rule not derived),
    or a rule ruled FIRE with no finding line of that class (`classes`: the classes of
    the lines accepted and of those rejected whose class is one line of text)."""
    if not isinstance(steps, dict):
        return [f"{STEPS} is not an object"]
    bad = entries(steps, "priors", list(rnd.prior), {"disposition": DISPOSITIONS})
    priors = steps.get("priors") if isinstance(steps.get("priors"), dict) else {}
    bad += [
        f"priors has {n!r}, not an open finding of the last round"
        for n in priors
        if n not in rnd.prior
    ]
    bad += entries(steps, "answers", ANSWERS, None)
    bad += entries(steps, "diagnostic", CHECKS, None)
    bad += entries(
        steps, "core_files", rnd.backbone, {"tier": TIERS, "status": STATUSES}
    )
    bad += core_problems(steps.get("core_files"), rnd)
    bad += entries(steps, "ledger", rnd.rules, {"verdict": LEDGER})
    ledger = steps.get("ledger") if isinstance(steps.get("ledger"), dict) else {}
    bad += [
        f"ledger has {r!r}, not derived for this PR"
        for r in ledger
        if r not in rnd.rules
    ]
    bad += [
        f"{r!r} is FIRE with no finding of that class"
        for r in ledger
        if ruled(ledger, r) == "FIRE" and r not in classes
    ]
    return bad


def read_finder(finder, work, rnd):
    """(card, steps, [(line number, finding)], [{"line", "why": [sentences], "class",
    "sev"}]) of one finder, each of its files read once; PanelError drops it. A
    rejection's class and sev are the line's own where each is one line of text, else
    None."""
    card, steps = read_json(finder / CARD), read_json(finder / STEPS)
    why = card_problem(card)
    if why:
        raise PanelError(why)
    ledger = steps.get("ledger") if isinstance(steps, dict) else None
    ledger = ledger if isinstance(ledger, dict) else {}
    kept, rejected = [], []
    for n, row in jsonl(finder / FINDINGS):
        bad = ["not a JSON object"] if row is None else problems(row, rnd)
        if not bad and ruled(ledger, row["class"]) != "FIRE":
            bad = [f"class {row['class']} is not FIRE in the ledger"]
        if bad:
            said = {k: (row or {}).get(k) for k in ("class", "sev")}
            said = {k: v if text(v) else None for k, v in said.items()}
            rejected.append({"line": n, "why": bad, **said})
        else:
            kept.append((n, {k: row[k] for k in FIELDS if k in row}))
    classes = {f["class"] for _, f in kept} | {r["class"] for r in rejected}
    bad = step_problems(steps, classes - {None}, rnd)
    if bad:
        raise PanelError(f"{STEPS}: {'; '.join(bad[:3])}" + (" ..." if bad[3:] else ""))
    return card, steps, kept, rejected


def finding_line(finding):
    """One card line, every model field escaped, the place a code span; the id goes
    last."""
    where, line = finding["file"], finding.get("line")
    anchor = code(f"{where}:{line}" if line else where)
    if finding.get("side") == "base":
        anchor += " (base tip)"
    out = f"{SEVERITY[finding['sev']]} {anchor} {esc(finding['problem'])}"
    out += f" {esc(finding['action'])}"
    if finding.get("missed"):
        out += " (old code, missed in an earlier round)"
    return out + f" [{finding['id']}]"


def unchecked(panel):
    """The finding lines union rejected at an Important severity, as `finder:line`:
    nothing verified them, so the review cannot say there is nothing to fix."""
    return [
        f"{name}:{r['line']}"
        for name, rows in sorted((panel.get("rejected") or {}).items())
        for r in rows
        if r.get("sev") in IMPORTANT
    ]


def review_line(posted, held, still, rejected=()):
    """(verdict code, the card's Review line) from what is posted, held back and still
    open from an earlier round; the count is of both, each by its severity. An
    Important line union `rejected` (unchecked) makes it at best NOT VERIFIED."""
    imp = sum(1 for f in posted + still if f.get("sev") in IMPORTANT)
    nit = sum(1 for f in posted + still if f.get("sev") == "nit")
    count = f"{imp} Important, {nit} Nit"
    if still:
        count += f"; {len(still)} still open from an earlier round, each counted by its severity"
    if any(f.get("sev") == "red" for f in posted + still):
        code, line = "block", f"🔴 BLOCK — {count}"
    elif imp or nit or still:
        code, line = "needs_work", f"⚠️ NEEDS WORK — {count}"
    elif held or rejected:
        code = "not_verified"
        why = [f"{len(held)} finding(s) held back"] if held else []
        why += [f"{len(rejected)} Important line(s) rejected"] if rejected else []
        line = f"⏸ NOT VERIFIED — {', '.join(why)}, none posted"
    else:
        code, line = "lgtm", "✅ LGTM — 0 Important, 0 Nit, nothing to fix"
    if held and (imp or nit or still):
        line += f"; {len(held)} more held back"
    return code, f"Review: {line}"


def coverage(facts):
    """The Coverage line from rules.json, which triage.py writes, or None."""
    return f"Coverage: {facts['coverage']}" if facts.get("coverage") else None


def verdict_of(rnd, card, findings, held, priors, notes, carry, rejected=()):
    """The verdict as data: everything the card and the posted review show. `priors`
    is (still open, [(closed, why)]) of the last round's open findings; `rejected` the
    Important lines union rejected (unchecked)."""
    still, closed = priors
    code, review = review_line(findings, held, still, rejected)
    return {
        "pr": rnd.meta.get("number"),
        "head": rnd.meta.get("headRefOid"),
        "verdict": code,
        "severity": "high" if code == "block" else "ok",
        "review": review,
        "what": esc(card["what"]),
        "coverage": coverage(rnd.facts),
        "scope": rnd.kept.get("line"),
        "validation": f"Validation: {esc(card['validation'])}",
        "notes": list(notes),
        "findings": [dict(f, text=finding_line(f)) for f in findings],
        "still_open": [still_line(f) for f in still],
        "closed": [f"{still_line(f)} — {esc(why)}" for f, why in closed],
        "carry": carry,
    }


def marker(pr, head):
    """The line the bot writes in a review it posts, for a reader; nothing reads it."""
    return f"{_identity.login()} review pr={pr} head={head}"


def head_lines(v):
    """The top of a review body: the Review line, what the PR does, Coverage, Scope,
    Validation and the notes. Never cut."""
    lines = [v.get("coverage"), v.get("scope"), v["validation"], *v.get("notes", [])]
    return [v["review"], f"**{v['what']}**", *(x for x in lines if x)]


def uncuttable(v):
    """The end of a review body no cut may drop: the findings still open from an earlier
    round, those closed this round, the marker and the hidden block the next round reads.
    The gate budgets it with head_lines; _publish.build_body ends every body with it."""
    parts = []
    if v.get("still_open"):
        parts.append("\n".join([STILL_OPEN, *v["still_open"]]))
    if v.get("closed"):
        parts.append("\n".join([CLOSED, *v["closed"]]))
    parts.append(f"<!-- {marker(v['pr'], v['head'])} -->")
    if v.get("carry"):
        # Last, so the next round finds it after its one marker (carried).
        parts.append(carry_line(v["carry"]))
    return "\n\n".join(parts)


def carry_line(data):
    """The hidden block. json.dumps emits `<` and `>` only inside strings, where they
    are written \\u003c and \\u003e, so neither marker can occur in its JSON."""
    out = json.dumps(data, ensure_ascii=True, separators=(",", ":"))
    return CARRY + out.replace("<", "\\u003c").replace(">", "\\u003e") + CARRY_END


def carried(body):
    """The hidden block a review body ends with, as data, or None: the text after its
    last marker, which must close it, read with json.loads."""
    _, mark, rest = (body or "").rstrip().rpartition(CARRY)
    if not mark or not rest.endswith(CARRY_END):
        return None
    try:
        data = json.loads(rest[: -len(CARRY_END)])
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def still_line(prior):
    """One card line for a finding of an earlier round still open: its own words, as
    that round's hidden block carried them, escaped."""
    where, line = str(prior.get("file")), prior.get("line")
    anchor = code(f"{where}:{line}" if type(line) is int else where)
    sev = SEVERITY.get(prior.get("sev"), SEVERITY["warn"])
    problem = esc(short(str(prior.get("problem")), CARRY_PROBLEM))
    return f"{sev} {anchor} {problem} [{esc(str(prior['id']))}]"


STILL_OPEN = "**Still open from an earlier round:**"
CLOSED = "**Closed this round:**"


def render_card(v):
    """card.md, from the verdict; its first line is the Review line with the count."""
    lines = [v["review"], "", f"**{v['what']}**", ""]
    lines += [x for x in (v["coverage"], v["scope"], v["validation"]) if x]
    lines += v["notes"]
    if v["findings"]:
        lines += [""] + [f["text"] for f in v["findings"]]
    if v.get("still_open"):
        lines += ["", STILL_OPEN] + v["still_open"]
    if v.get("closed"):
        lines += ["", CLOSED] + v["closed"]
    if v.get("carry"):
        lines += ["", carry_line(v["carry"])]
    return "\n".join(lines) + "\n"


def write_verdict(work, v):
    work = pathlib.Path(work)
    write_json(work / VERDICT, v)
    (work / "card.md").write_text(render_card(v), encoding="utf-8")


def take_finder(work, finder, k, rnd):
    """(card, steps, rows, rejections) of finder k; PanelError drops it."""
    card, steps, kept, rejected = read_finder(finder, work, rnd)
    rows = []
    for n, f in kept:
        at = None if f["file"] in PR_TEXT else rnd.trees[f["side"]]
        fid = f"r{rnd.number}.{k}.{n}"
        rows.append(
            dict(f, id=fid, finder=finder.name, missed=f.get("missed", False), at=at)
        )
    return card, steps, rows, rejected


def prior_item(prior):
    """An open finding of the last round as the vote takes it: its fields as that
    round's block carried them, never `missed`, marked `prior`."""
    keep = carried_fields(prior)
    sev = keep["sev"] if keep["sev"] in SEVERITY else "warn"
    return dict(keep, sev=sev, missed=False, prior=True)


def union(work, note, finders):
    """Every usable finder's findings, with ids; union.jsonl and panel.json, and the
    first usable finder's card.json and steps.json as union read them. An empty
    argument is a finder that did not finish: it keeps its number."""
    work = pathlib.Path(work)
    try:
        rnd = Round(work)
    except PanelError as exc:
        print(f"PANEL NOT RUN: {exc}")
        return 1
    used, dropped, rejected, rows, first = [], {}, {}, [], None
    said = collections.defaultdict(list)
    for k, name in enumerate(finders, 1):
        if not name:
            continue
        finder = pathlib.Path(name)
        try:
            card, steps, found, bad = take_finder(work, finder, k, rnd)
        except PanelError as exc:
            dropped[finder.name] = str(exc)
            continue
        used.append(str(finder))
        first = first or (card, steps)
        rows += found
        for fid, entry in steps["priors"].items():
            said[fid].append(dict(entry, finder=finder.name))
        if bad:
            rejected[finder.name] = bad
    rows += [
        dict(prior_item(f), dispositions=said[fid]) for fid, f in rnd.prior.items()
    ]
    try:
        distinct(rows, UNION)
    except PanelError as exc:
        print(f"PANEL NOT RUN: {exc}")
        return 1
    write_jsonl(work / UNION, rows)
    if first:
        write_json(work / CARD, first[0])
        write_json(work / STEPS, first[1])
    if rnd.files is None:
        note = "; ".join(
            x for x in (note, "no PR file list, so no file-scope or tier check") if x
        )
    panel = {
        "finders": used,
        "dropped": dropped,
        "rejected": rejected,
        "note": note,
        "round": rnd.number,
    }
    write_json(work / PANEL, panel)
    for name, why in dropped.items():
        print(f"finder {name} dropped: {why}")
    for name, bad in rejected.items():
        first = f"{FINDINGS}:{bad[0]['line']}: {'; '.join(bad[0]['why'])}"
        print(f"finder {name}: {len(bad)} finding line(s) rejected: {first}")
    print(
        f"union: {len(rows) - len(rnd.prior)} finding(s) from {len(used)} of "
        f"{len(finders)} finder(s), and {len(rnd.prior)} open of the last round"
    )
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
            (d / f).write_bytes((work / f).read_bytes())
    for t in SEAT_TREES:
        if (work / t).is_dir():
            (d / t).symlink_to((work / t).resolve(), target_is_directory=True)
    return d


def ballot(path, ids):
    """({finding id: row}, [void lines]) of one seat; a finding the seat voted on twice
    is void for that seat, and a malformed row is no vote."""
    seat_name = path.parent.name
    if not os.path.lexists(path):
        return {}, []
    try:
        lines = jsonl(path)
    except PanelError as exc:
        return {}, [f"{seat_name}: {exc}"]
    rows, void, count = {}, [], collections.Counter()
    for n, row in lines:
        why = ballot_problem(row, ids)
        if why:
            void.append(f"{seat_name}:{n}: {why}")
            continue
        count[row["id"]] += 1
        rows[row["id"]] = row
    for fid, times in count.items():
        if times > 1:
            del rows[fid]
            void.append(f"{seat_name}: {fid} voted {times} times")
    return rows, void


def ballot_problem(row, ids):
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
    if dup is not None and (not isinstance(dup, str) or dup not in ids):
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


def decide(found, votes, quorum):
    """([(finding, outcome, cast)], duplicate marks) of the new findings and the open
    ones of the last round (`prior`). A new one is posted | killed | held | duplicate |
    repeat | dropped: a finding folds only where its own votes post it, and only into a
    posted finding (a duplicate) or an open finding of the last round still open (a
    repeat of it) -- a killed or held one stays killed or held; the one it folds into takes the highest
    severity among its own and the folded survivors'. An open one of the last round is
    open | closed | undecided (PRIOR_OUTCOME), folds into nothing, and is carried at the
    severity prior.jsonl carried it with, or a higher one folded into it."""
    cast = {
        f["id"]: [v[f["id"]] for v in votes.values() if f["id"] in v] for f in found
    }
    own = {f["id"]: own_outcome(f, cast[f["id"]], quorum) for f in found}
    dups = {}
    for f in found:
        target = majority([b.get("duplicate_of") for b in cast[f["id"]]], quorum)
        if target and not f.get("prior"):
            dups[f["id"]] = target
    stands = {f["id"]: canonical(f["id"], dups) for f in found}
    # The severities of the new findings that survived, by the finding each stands as.
    group = collections.defaultdict(list)
    for f in found:
        if own[f["id"]][0] == "posted" and not f.get("prior"):
            group[stands[f["id"]]].append(own[f["id"]][1])
    final = {}
    for f in found:
        outcome, sev = own[f["id"]]
        if f.get("prior"):
            outcome, sev = PRIOR_OUTCOME[outcome], f["sev"]
        if stands[f["id"]] == f["id"] and outcome in ("posted", *STANDING):
            sev = max([sev, *group[f["id"]]], key=RANK.index)
        if outcome == "posted" and f["missed"] and sev not in IMPORTANT:
            outcome = "dropped"
        final[f["id"]] = (outcome, sev)
    out = []
    for f in found:
        outcome, sev = final[f["id"]]
        top = final.get(stands[f["id"]], ("",))[0]
        if outcome == "posted" and top in STANDING:
            outcome = "repeat"
        elif outcome == "posted" and stands[f["id"]] != f["id"] and top == "posted":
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


def panel_notes(panel, rows, voted, sat, quorum, capped, still):
    """The card's Panel line, and the round-cap line when it applies."""
    said = collections.Counter(out for _, out, _ in rows)
    new = [f for f, _, _ in rows if not f.get("prior")]
    line = f"Panel: {len(panel['finders'])} finder(s)"
    line += f" ({esc(panel['note'])})" if panel.get("note") else ""
    if panel.get("dropped"):
        line += f", {len(panel['dropped'])} dropped ({', '.join(panel['dropped'])})"
    nrej = sum(len(v) for v in panel.get("rejected", {}).values())
    line += f", {nrej} finding line(s) rejected" if nrej else ""
    imp = unchecked(panel)
    # Finder names are the run's own plain names (plain_name), and the lines numbers.
    line += f" ({len(imp)} Important, unchecked: {', '.join(imp)})" if imp else ""
    line += f"; {len(voted)} of {len(sat)} verifier seat(s) voted"
    line += f" ({', '.join(voted) or 'none'}), {quorum} needed"
    line += (
        f"; {len(new)} found, {said['posted']} posted, {said['killed']} killed, "
        f"{said['held']} held back"
    )
    for outcome, words in (
        ("duplicate", "folded into another"),
        ("repeat", "restated a finding still open"),
        ("dropped", "old code below Important"),
    ):
        line += f", {said[outcome]} {words}" if said[outcome] else ""
    line += f", {capped} Nit(s) over the cap of {MAX_NITS} not shown" if capped else ""
    if len(rows) > len(new):
        line += (
            f"; {len(rows) - len(new)} open from the last round: {said['open']} still "
            f"open, {said['closed']} closed, {said['undecided']} undecided (kept open)"
        )
    notes = [line]
    if panel["round"] >= ROUND_CAP and any(f.get("sev") in IMPORTANT for f in still):
        notes.append(
            f"Round {panel['round']}: an Important finding is still open after "
            f"{panel['round'] - 1} rounds -- reconsider the approach rather than "
            "patch it again."
        )
    return notes


def priors_after(rnd, rows):
    """(still open, [(closed, why)]) of the last round's open findings, each as that
    round's block carried it, by id: open or undecided is still open, at the severity
    the vote left it (decide); a closed one carries the `why` of the first seat that
    voted it KILLED."""
    still, closed = [], []
    for f, out, cast in sorted(rows, key=lambda r: r[0]["id"]):
        if out in STANDING:
            still.append(dict(rnd.prior[f["id"]], sev=f["sev"]))
        elif out == "closed":
            why = next(b["why"] for b in cast if b["vote"] == "KILLED")
            closed.append((rnd.prior[f["id"]], why))
    return still, closed


def not_run(work, why):
    for name in (VERDICT, "card.md"):
        (work / name).unlink(missing_ok=True)
    print(f"PANEL NOT RUN: {why}")
    return 1


def gate(work, sat):
    """Step 8, in one pass over bytes read once: decide every finding from the ballots
    of the seats `sat` (the ones launched), and write panel_tally.json, verdict.json
    and card.md. Red when no seat voted on a finding, or the Scope line is not whole."""
    work = pathlib.Path(work)
    if len(set(sat)) != len(sat) or not all(map(plain_name, sat)):
        return not_run(work, f"seat names {sat!r} are not distinct plain names")
    try:
        rnd = Round(work)
        found = [row for _, row in jsonl(work / UNION) if row and not row.get("prior")]
        card, panel = read_json(work / CARD), read_json(work / PANEL)
    except PanelError as exc:
        return not_run(work, exc)
    # The last round's open findings are decided from prior.jsonl, the run's own, by
    # the same vote; the union shows them to the verifiers.
    found += [prior_item(f) for f in rnd.prior.values()]
    try:
        distinct(found, UNION)
    except PanelError as exc:
        return not_run(work, exc)
    ids = {f["id"] for f in found}
    votes, void = {}, []
    for name in sat:
        votes[name], bad = ballot(work / SEATS / name / BALLOT, ids)
        void += bad
    quorum = len(sat) // 2 + 1
    rows, dups = decide(found, votes, quorum)
    posted, capped = cap_nits([f for f, out, _ in rows if out == "posted"])
    held = [f for f, out, _ in rows if out == "held"]
    decided = [
        {"id": f["id"], "outcome": o, "stands": canonical(f["id"], dups), "votes": c}
        for f, o, c in rows
    ]
    write_json(
        work / TALLY,
        {"seats": list(sat), "quorum": quorum, "void": void, "decided": decided},
    )
    voted = [name for name in sat if votes.get(name)]
    still, closed = priors_after(rnd, rows)
    notes = panel_notes(panel, rows, voted, sat, quorum, capped, still)
    carry = {
        "v": 1,
        "pr": rnd.meta.get("number"),
        "head": rnd.meta.get("headRefOid"),
        "round": rnd.number,
        "open": [carried_fields(f) for f in posted + still],
    }
    v = verdict_of(
        rnd, card, posted, held, (still, closed), notes, carry, unchecked(panel)
    )
    write_verdict(work, v)
    fixed = len("\n\n".join([*head_lines(v), uncuttable(v)]))
    if fixed > BODY_CAP - NOTE_RESERVE:
        print(
            f"REVIEW BODY OVER BUDGET: what no cut may drop (the head lines, the still-open "
            f"and closed lists, the marker and the hidden block) takes {fixed} characters, "
            f"over {BODY_CAP - NOTE_RESERVE} of a review body"
        )
        return 1
    if found and not voted:
        # Nothing is posted either way; red says the vote never happened, so the run
        # reports it instead of publishing a card that verified nothing.
        print(f"PANEL NOT VOTED: {len(found)} finding(s) and no verifier ballot")
        return 1
    if rnd.kept.get("whole") is not True:
        print(f"SCOPE NOT WHOLE: {v['scope']}")
        return 1
    print(f"PANEL: {v['review']}; {notes[0]}")
    return 0


def skeleton(rnd):
    """steps.json as the run writes it into a finder's directory before the finder
    runs: every key step_problems asks for, with every entry this round requires (a
    disposition per open finding of the last round -- `{}` in round 1 --, the answers,
    the checks, a backbone file's entry at triage.py's tier, a verdict per derived rule),
    each value empty for the finder to fill. The one list of steps.json's keys: SKILL.md
    names none of them by heart."""
    return {
        "priors": {fid: {"disposition": "", "why": ""} for fid in rnd.prior},
        "answers": dict.fromkeys(ANSWERS, ""),
        "diagnostic": dict.fromkeys(CHECKS, ""),
        "core_files": {
            p: {"tier": rnd.tiers[p], "status": "", "why": ""} for p in rnd.backbone
        },
        "ledger": {r: {"verdict": "", "why": ""} for r in rnd.rules},
    }


def main(argv):
    """union <work> <note> <finder-dir or ''>... | seat <work> <name>
    | gate <work> [<seat name>...] | skeleton <work> <finder-dir>."""
    try:
        if len(argv) == 3 and argv[0] == "skeleton":
            write_json(pathlib.Path(argv[2]) / STEPS, skeleton(Round(argv[1])))
            return 0
        if len(argv) >= 4 and argv[0] == "union":
            return union(argv[1], argv[2], argv[3:])
        if len(argv) == 3 and argv[0] == "seat":
            print(seat(argv[1], argv[2]))
            return 0
        if len(argv) >= 2 and argv[0] == "gate":
            return gate(argv[1], argv[2:])
    except (PanelError, OSError) as exc:
        print(f"{argv[0]} failed: {exc}", file=sys.stderr)
        return 1
    print(main.__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
