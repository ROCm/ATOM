"""Guard the prompts and the wiring the review runs on.

Drift is two of the checks below; the rest assert the run budget, the OWNERS wiring, the
runner label, the notified handoff and the workflow's grants. A refusal is not
necessarily drift: each check prints its own line, and the callers show the whole
output. That the bot's own comments start no review is not read from the gate job's
`if:` here: queue_gate.py refuses them, and queue_gate_test.py runs that refusal.

prompts/worker.md and prompts/refuter.md quote SKILL.md verbatim (the Step 8 Output rules and
the Step 7.7 text). If SKILL.md changes and the copies do not, they drift silently and the
agents start working from a stale standard. This check extracts each quoted block from SKILL.md
(between unique start/end anchors) and asserts it appears verbatim in the prompt. Any drift, or
a moved anchor, exits non-zero. Run it in preflight and at the start of run_one.sh.

Nothing here reads a source file with a pattern: the workflow is read with
yaml.safe_load, a Python module's constants with `ast`, and _run_lib.sh's default by
sourcing it in bash. A property behaviour tests already pin is not checked here again
(the fail classes: _notify.py routes an unknown one to the bot owner, _notify_test.py;
the review's event and write calls: _publish_test.py).

Layout-independent: the prompts sit in `prompts/` next to this file, wherever it lives, and
SKILL.md is always at <repo>/.claude/skills/review-pr/SKILL.md.
"""

import ast
import os
import pathlib
import subprocess
import sys

import _atom_checks
import _ci
import _rules_data

HERE = pathlib.Path(__file__).resolve().parent


def _skill_md():
    """SKILL.md sits next to this file; do not ask git where the repo root is.

    `git rev-parse --show-toplevel` returns an empty string outside a checkout, and
    Path("", ".claude", ...) is then a RELATIVE path resolved against the caller's cwd.
    So the drift check died with FileNotFoundError on a clean `git archive HEAD` export
    -- which is exactly how a reviewer is told to verify this PR, and the one place the
    check absolutely has to work. It passed everywhere it was tried because every trial
    was inside a git checkout.
    """
    return (HERE / "SKILL.md").read_text(encoding="utf-8")


# (prompt file relative to HERE, start anchor, end anchor) — anchors are unique lines in SKILL.md.
CHECKS = [
    (
        "prompts/refuter.md",
        "## Step 7.7 — Independent refutation",
        "`rules.md` § Refutation has why.",
    ),
    (
        "prompts/worker.md",
        "**Output rules (strictly enforced):**",
        '- `⚠️ The benchmark may not include setup cost` — no "Author must" conclusion',
    ),
]


def extract(text, start, end):
    i = text.find(start)
    if i < 0:
        return None
    j = text.find(end, i)
    if j < 0:
        return None
    return text[i : j + len(end)]


WORKFLOW = HERE.parents[2] / ".github" / "workflows" / "atom-review-bot.yml"
# The jobs these checks read in it.
REVIEW_JOB, GATE_JOB, REPORT_JOB = "review", "gate", "report"


def _workflow():
    """atom-review-bot.yml, read with yaml.safe_load; (None, why) when it cannot be.
    The selftest lane installs PyYAML and checks the tree; a runner without it skips
    these checks on a tree that lane already checked."""
    y = _atom_checks._yaml()
    if y is None:
        return None, "PyYAML is not installed"
    if not WORKFLOW.exists():
        return None, f"no {WORKFLOW.name}"
    return y.safe_load(WORKFLOW.read_text(encoding="utf-8")), ""


def _skip(name, why):
    print(f"⏭️  {name}: skipped — {why}")
    return 0


def _constant(path, name):
    """The value of `name = <constant>` at the top level of a Python file, or None."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Constant)
            and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
        ):
            return node.value.value
    return None


def _notify_mod():
    import importlib.util

    spec = importlib.util.spec_from_file_location("_notify", HERE / "_notify.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_budget():
    """ATOM_RUN_BUDGET's default, as _run_lib.sh sets it when sourced with none set."""
    env = {k: v for k, v in os.environ.items() if k != "ATOM_RUN_BUDGET"}
    out = subprocess.run(
        [
            "bash",
            "-c",
            '. "$1" && printf %s "$ATOM_RUN_BUDGET"',
            "-",
            str(HERE / "_run_lib.sh"),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return int(out.stdout) if out.returncode == 0 and out.stdout.isdigit() else None


def check_budget_fits(wf):
    """The run budget and the job's timeout-minutes live in different files, and a budget that
    does not fit is silently useless: the job is killed mid-agent with no classified status --
    the exact failure the budget was added to prevent. Keep the two in step."""
    budget = _run_budget()
    minutes = wf["jobs"][REVIEW_JOB].get("timeout-minutes")
    if budget is None or type(minutes) is not int:
        print("❌ cannot read ATOM_RUN_BUDGET or the review job's timeout-minutes")
        return 1
    cap = minutes * 60
    if budget >= cap:
        print(f"❌ ATOM_RUN_BUDGET={budget}s does not fit the review job's {cap}s cap")
        return 1
    print(f"✅ run budget fits the job cap: {budget}s < {cap}s")
    return 0


def check_owners():
    """watchdog.py, lost_review.py and queue_gate.py each hardcode the owner they page (OWNER)
    rather than reading _notify.py's table: they exist to speak precisely when the review job (and
    _notify.py with it) never ran at all, so they cannot depend on anything that only works
    inside that job. That duplication is deliberate, but it drifts from that table in silence
    if nobody checks it: the next owner updates OWNERS and still never hears that the
    runner is down, or that a review vanished."""
    owners = _notify_mod().OWNERS
    bad = 0
    for filename, cls in (
        ("watchdog.py", "env"),
        ("lost_review.py", "flow"),
        ("queue_gate.py", "env"),
    ):
        got, default = _constant(HERE / filename, "OWNER"), owners[cls][0]
        if got != default:
            print(
                f"❌ {filename} pages {got!r}, but OWNERS' {cls} class is {default!r}"
            )
            bad += 1
            continue
        print(f"✅ {filename} matches OWNERS' {cls} class: {default}")
    return 1 if bad else 0


def check_notified_handoff(wf):
    """The report job stays quiet when the review job says it already spoke. That answer travels
    _notify.py -> step output -> job output -> the report job's env, and every link is a string
    that something else has to spell the same way. Break one and nothing errors: the flag simply
    arrives empty, the report fires on every failed review, and the duplicate notice looks like
    the bot being broken rather than the wiring being broken. _notify_test.py pins the first
    link, the flag _notify.py writes."""
    review, report = wf["jobs"][REVIEW_JOB], wf["jobs"][REPORT_JOB]
    report_env = {}
    for step in report.get("steps") or []:
        report_env.update(step.get("env") or {})
    links = [
        (
            "the review job has a step to write it",
            any(s.get("id") == "notify" for s in review.get("steps") or []),
        ),
        (
            "the review job exports it",
            (review.get("outputs") or {}).get("notified")
            == "${{ steps.notify.outputs.notified }}",
        ),
        (
            "the report job reads it",
            report_env.get("NOTIFIED") == "${{ needs.review.outputs.notified }}",
        ),
    ]
    broken = [name for name, found in links if not found]
    if broken:
        print("❌ the notified handoff is broken at: {}".format("; ".join(broken)))
        return 1
    print("✅ notified handoff intact: _notify.py -> step -> job output -> report")
    return 0


def check_runner_label_matches(wf):
    """watchdog.py's RUNNER_LABEL must be the label the review job actually runs on.

    This replaces a check that required the label to be exclusive to this workflow. That was
    never a property the review needed -- the runner serialises work by itself, and queueing
    behind another workflow is fine -- it was propping up a box_busy() that counted only this
    workflow's runs. The cost of propping it up was the whole product: run_one.sh takes any
    refusal here as fatal, so one unrelated workflow adopting the label stopped every review
    in the repo. aiter#8255 lost 2026-11-18 to exactly that, under a message about prompt
    drift. box_busy() asks about the label now, so the ban is unnecessary; what still has to
    hold is that the two agree.
    """
    runs_on = wf["jobs"][REVIEW_JOB].get("runs-on")
    if not (
        isinstance(runs_on, list) and len(runs_on) == 2 and runs_on[0] == "self-hosted"
    ):
        print(f"❌ the review job runs on {runs_on!r}, not [self-hosted, <label>]")
        return 1
    label, watched = runs_on[1], _constant(HERE / "watchdog.py", "RUNNER_LABEL")
    if watched != label:
        print(
            f"❌ watchdog.py's RUNNER_LABEL {watched!r} is not the review job's "
            f"label {label!r}; box_busy would watch the wrong box and page about a healthy one"
        )
        return 1
    print(f"✅ watchdog.py watches the label the review job runs on: '{label}'")
    return 0


def check_no_write_grants(wf):
    """_publish.py's only closure against posting with excess write access is its missing
    `--post` flag: on the self-hosted box it posts with the bot's own token over plain curl,
    so GITHUB_TOKEN's scope does not stop it. That holds only while the workflow grants no
    `issues` or `pull-requests` write anywhere, at the top or on a job; a grant would put a
    second token with that reach in the job. So none is allowed."""
    scopes = [("the workflow", wf.get("permissions"))]
    scopes += [(f"job {n}", j.get("permissions")) for n, j in wf["jobs"].items()]
    granted = [
        f"{where}: {key}: write"
        for where, perms in scopes
        if isinstance(perms, dict)
        for key in ("issues", "pull-requests")
        if perms.get(key) == "write"
    ]
    if granted or any(p == "write-all" for _, p in scopes):
        print(
            f"❌ atom-review-bot.yml grants write: {granted or 'write-all'} -- "
            "_publish.py's missing --post is no longer its only closure"
        )
        return 1
    print(
        "✅ atom-review-bot.yml grants no issues/pull-requests write anywhere; "
        "_publish.py's missing --post is its only closure, as documented"
    )
    return 0


ENV_START, ENV_END = "/.env <<EOF\n", "\nEOF\n"


def check_env_blocks():
    """Each runner `.env` block of RUNNER-SETUP.md (between ENV_START and ENV_END, the
    heredoc every block writes) sets every machine variable preflight.sh lists
    (`--machine-vars`, the one list): the block is read by bash itself, as a runner's
    .env is a list of assignments, and each variable must come out non-empty."""
    names = subprocess.run(
        ["bash", str(HERE / "preflight.sh"), "--machine-vars"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    text = (HERE / "RUNNER-SETUP.md").read_text(encoding="utf-8")
    blocks, at = [], text.find(ENV_START)
    while at >= 0:
        end = text.find(ENV_END, at)
        blocks.append(text[at + len(ENV_START) : end + 1])
        at = text.find(ENV_START, end)
    probe = (
        'set -a; . /dev/stdin; for v in "$@"; do [ -n "${!v:-}" ] || echo "$v"; done'
    )
    bad = 0
    for k, block in enumerate(blocks, 1):
        missing = subprocess.run(
            ["bash", "-c", probe, "probe", *names],
            input=block,
            capture_output=True,
            text=True,
            env={"PATH": os.environ.get("PATH", "")},
            check=False,
        ).stdout.split()
        if missing:
            print(f"❌ RUNNER-SETUP.md .env block {k} lacks {', '.join(missing)}")
            bad += 1
    if len(blocks) < 2 or not names:
        print(f"❌ RUNNER-SETUP.md: {len(blocks)} .env block(s), {names} machine vars")
        return 1
    if not bad:
        print(f"✅ each of the {len(blocks)} runner .env blocks sets {' '.join(names)}")
    return bad


def check_ci_evidence():
    """The agents read the CI evidence fetch.sh put in WORK/ci (_ci.py): K5's record in
    _rules_data.RULES names its manifest, the workflow and the artifacts _ci.py fetches;
    and no rule record, prompt or SKILL.md asks an agent for a command its sandbox cannot
    complete (_ci.SANDBOX_UNREACHABLE: those reach GitHub's storage hosts, not
    api.github.com). Read off the records' fields and the files' text, each a string."""
    k5 = next(r for r in _rules_data.RULES if r["id"] == "K5")["body"]
    want = [f"{_ci.CI_DIR}/{_ci.MANIFEST}", _ci.WORKFLOW, *_ci.ARTIFACTS]
    bad = [f"K5 does not name {w!r}" for w in want if w not in k5]
    texts = {
        f"{kind} {r.get('id') or r.get('key')}": "\n".join(
            v for v in r.values() if isinstance(v, str)
        )
        for kind, records in (
            ("rule", _rules_data.RULES),
            ("family", _rules_data.CATEGORIES),
        )
        for r in records
    }
    texts["_rules_data.PREAMBLE"] = _rules_data.PREAMBLE
    texts["SKILL.md"] = _skill_md()
    for sub in ("prompts", "references"):
        for doc in sorted((HERE / sub).glob("*.md")):
            texts[f"{sub}/{doc.name}"] = doc.read_text(encoding="utf-8")
    bad += [
        f"{where} asks for `{cmd}`, which no agent's sandbox can complete"
        for where, text in texts.items()
        for cmd in _ci.SANDBOX_UNREACHABLE
        if cmd in text
    ]
    for line in bad:
        print(f"❌ {line}")
    if not bad:
        print(
            f"✅ K5 reads {want[0]}; no rule, prompt or SKILL.md asks for "
            f"{' / '.join(_ci.SANDBOX_UNREACHABLE)}"
        )
    return len(bad)


def main():
    skill = _skill_md()
    bad = 0
    for prompt, start, end in CHECKS:
        block = extract(skill, start, end)
        prompt_text = (HERE / prompt).read_text(encoding="utf-8")
        if block is None:
            print(f"❌ {prompt}: SKILL.md anchors not found — {start!r} .. {end!r}")
            bad += 1
        elif block in prompt_text:
            print(
                f"✅ {prompt}: quoted block matches SKILL.md verbatim ({len(block)} chars)"
            )
        else:
            print(
                f"❌ {prompt}: quoted block DRIFTED from SKILL.md — re-copy the section verbatim"
            )
            bad += 1
    bad += check_owners()
    bad += check_env_blocks()
    bad += check_ci_evidence()
    wf, why = _workflow()
    if wf is None:
        _skip("the workflow checks", why)
    else:
        bad += check_budget_fits(wf)
        bad += check_notified_handoff(wf)
        bad += check_runner_label_matches(wf)
        bad += check_no_write_grants(wf)
        bad += _atom_checks.check_publish_has_bot_env(wf)
    print(f"{'OK' if bad == 0 else 'REFUSED'}: {bad} check(s) failed")
    return bad


if __name__ == "__main__":
    sys.exit(main())
