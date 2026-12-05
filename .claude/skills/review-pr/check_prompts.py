"""Guard the prompts and the wiring the review runs on.

Drift is two of the checks below; the rest assert the fail classes, the run budget, the
OWNERS wiring, the gate's identity exclusions, the runner label, _publish.py's permission
closure and the citation gating. A refusal is not necessarily drift -- the callers quote
the ❌ line, so say which check refused.

prompts/worker.md and prompts/refuter.md quote SKILL.md verbatim (the Step 8 Output rules and
the Step 7.7 text). If SKILL.md changes and the copies do not, they drift silently and the
agents start working from a stale standard. This check extracts each quoted block from SKILL.md
(between unique start/end anchors) and asserts it appears verbatim in the prompt. Any drift, or
a moved anchor, exits non-zero. Run it in preflight and at the start of run_one.sh.

Layout-independent: the prompts sit in `prompts/` next to this file, wherever it lives, and
SKILL.md is always at <repo>/.claude/skills/review-pr/SKILL.md.
"""

import pathlib
import re
import sys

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


def _missing(*paths):
    """Return the subset of paths that do not exist. Used to make checks tolerant of
    not-yet-built infrastructure (run_one.sh, the workflow YAML, _notify.py, watchdog.py,
    lost_review.py, queue_gate.py): a missing file means 'not yet time to check', not a
    drift. A file that DOES exist but is internally inconsistent must still fail loudly --
    that mismatch is the entire reason each check exists."""
    return [p for p in paths if not p.exists()]


def check_fail_classes():
    """run_one.sh tags each failure with `fail <class> ...`; _notify.py owns the class->owner
    map. Assert every class run_one can emit is known to _notify.py, so a failure never routes
    to nobody and run_one.sh / _notify.py cannot drift apart."""
    import importlib.util

    miss = _missing(HERE / "run_one.sh", HERE / "_notify.py")
    if miss:
        print(f"⏭️  check_fail_classes: skipped — not yet built: "
              f"{[p.name for p in miss]}")
        return 0

    run_one = (HERE / "run_one.sh").read_text(encoding="utf-8")
    emitted = set(re.findall(r"\bfail\s+([a-z]+)\s+[0-9]", run_one))
    spec = importlib.util.spec_from_file_location("_notify", HERE / "_notify.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    known = set(mod.OWNERS)
    unknown = emitted - known
    if unknown:
        print(f"\u274c run_one.sh emits fail classes unknown to _notify.py: {sorted(unknown)}")
        return 1
    print(f"\u2705 fail classes consistent: run_one {sorted(emitted)} \u2286 _notify.py {sorted(known)}")
    return 0


WORKFLOW = HERE.parents[2] / ".github" / "workflows" / "atom-review-bot.yml"
FETCH = HERE / "fetch.sh"
WORKER = HERE / "prompts" / "worker.md"


def _notify_mod():
    import importlib.util
    spec = importlib.util.spec_from_file_location("_notify", HERE / "_notify.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_budget_fits():
    """The run budget and the job's timeout-minutes live in different files, and a budget that
    does not fit is silently useless: the job is killed mid-agent with no classified status --
    the exact failure the budget was added to prevent. Keep the two in step."""
    miss = _missing(HERE / "run_one.sh", WORKFLOW)
    if miss:
        print(f"⏭️  check_budget_fits: skipped — not yet built: "
              f"{[p.name for p in miss]}")
        return 0
    run_one = (HERE / "run_one.sh").read_text(encoding="utf-8")
    wf = WORKFLOW.read_text(encoding="utf-8")
    m = re.search(r'^: "\$\{ATOM_RUN_BUDGET:=(\d+)\}"', run_one, re.M)
    j = re.search(r"^  review:.*?^    timeout-minutes: (\d+)", wf, re.M | re.S)
    if not m or not j:
        print("\u274c cannot read ATOM_RUN_BUDGET or the review job's timeout-minutes")
        return 1
    budget, cap = int(m.group(1)), int(j.group(1)) * 60
    if budget >= cap:
        print(f"\u274c ATOM_RUN_BUDGET={budget}s does not fit the review job's {cap}s cap")
        return 1
    print(f"\u2705 run budget fits the job cap: {budget}s < {cap}s")
    return 0


def check_owner_fallbacks():
    """watchdog.py, lost_review.py and queue_gate.py each hardcode their own fallback owner
    rather than reading _notify.py's table: they exist to speak precisely when the review job (and
    _notify.py with it) never ran at all, so they cannot depend on anything that only works
    inside that job. That duplication is deliberate, but it drifts from that table in silence
    if nobody checks it: the next owner updates OWNERS and still never hears that the
    runner is down, or that a review vanished.

    There is no repo-variable override channel
    channel for these three scripts' fallback -- Task 7 removed the workflow's OWNER_OVERRIDE
    for the map, so this only compares each hardcoded login against OWNERS."""
    miss = _missing(HERE / "_notify.py", HERE / "watchdog.py",
                     HERE / "lost_review.py", HERE / "queue_gate.py")
    if miss:
        print(f"\u23ed\ufe0f  check_owner_fallbacks: skipped \u2014 not yet built: "
              f"{[p.name for p in miss]}")
        return 0
    owners = _notify_mod().OWNERS
    rows = [
        ("watchdog.py", "env",
         r'OWNER_OVERRIDE"\) or ""\)\.strip\(\) or "([A-Za-z0-9-]+)"'),
        ("lost_review.py", "flow",
         r'OWNER_OVERRIDE"\) or ""\)\.strip\(\) or "([A-Za-z0-9-]+)"'),
        ("queue_gate.py", "env",
         r'OWNER_OVERRIDE"\) or ""\)\.strip\(\) or "([A-Za-z0-9-]+)"'),
    ]
    bad = 0
    for filename, cls, pattern in rows:
        m = re.search(pattern, (HERE / filename).read_text(encoding="utf-8"))
        default = owners[cls][0]
        if not m:
            print(f"\u274c cannot read {filename}'s owner fallback")
            bad += 1
            continue
        if m.group(1) != default:
            print(f"\u274c {filename} pages '{m.group(1)}', but OWNERS' {cls} class is "
                  f"'{default}'")
            bad += 1
            continue
        print(f"\u2705 {filename} matches OWNERS' {cls} class: {default}")
    return 1 if bad else 0


def check_no_self_trigger():
    """The bot's own comments are issue_comment events like any other. Without an explicit
    exclusion every card and queue notice starts a run of this workflow, which is gated off a
    moment later -- but only after taking a hosted-runner slot the real requests are waiting
    for. The guard is one line and leaves no trace when removed, so assert it."""
    miss = _missing(WORKFLOW)
    if miss:
        print(f"\u23ed\ufe0f  check_no_self_trigger: skipped \u2014 not yet built: "
              f"{[p.name for p in miss]}")
        return 0
    wf = WORKFLOW.read_text(encoding="utf-8")
    # Assert the property, not one spelling of it: EVERY account this bot has spoken as
    # must be excluded. Pinning a single login is what made swapping the account unsafe --
    # the guard would still name the old one, the token would belong to the new one, and
    # each card the bot posted would start a run that posts a card.
    import _identity

    unguarded = [who for who in _identity.KNOWN if who not in wf]
    if unguarded or "vars.ATOM_BOT_LOGIN" not in wf:
        print("\u274c the gate does not exclude the bot's own comments; every notice it posts "
              "will start a run that competes with real requests"
              + (f" (missing: {unguarded})" if unguarded else " (no vars.ATOM_BOT_LOGIN)"))
        return 1
    print("\u2705 the gate excludes every identity this bot has spoken as")
    return 0


def check_publish_has_bot_env():
    """The publish step must carry the bot token, or it posts nothing and says so late.

    _publish.py falls back to ~/.git-credentials when ATOM_BOT_TOKEN(_FILE) is unset, and
    the runner has no such file -- gh is authenticated under GH_CONFIG_DIR and the .env is
    machine facts only. So a publish step without the mapping finishes the entire review
    and then fails at the last line, and the PR gets a "nothing was posted" notice instead
    of a card. Every run. The port dropped the mapping aiter's workflow carries on this
    exact step, five sibling steps kept theirs, and nothing compared them.
    """
    miss = _missing(WORKFLOW)
    if miss:
        print(f"\u23ed\ufe0f  check_publish_has_bot_env: skipped \u2014 not yet built: "
              f"{[q.name for q in miss]}")
        return 0
    wf = WORKFLOW.read_text(encoding="utf-8")
    m = re.search(r"\n(      - name: [^\n]*post the review card[^\n]*\n(?:.*?\n)*?)      - name: ", wf)
    if not m:
        print("\u274c no publish step found in the workflow to check")
        return 1
    step = m.group(1)
    missing = [v for v in ("ATOM_BOT_TOKEN", "ATOM_BOT_LOGIN") if v not in step]
    if missing:
        print(f"\u274c the publish step does not map {missing} -- it would run the whole "
              "review and then fail to post, every time")
        return 1
    print("\u2705 the publish step maps the bot token and login")
    return 0


def check_prompt_artifacts():
    """Every artifact the worker prompt promises is one fetch.sh actually writes.

    check_prompts has always compared prompt text against SKILL.md. That misses the
    contract that matters more at run time: the prompt tells the worker what is in $WORK,
    and nothing checked that against the code that fills $WORK. worker.md named
    struct_abi.txt, which no step has ever produced -- so every review began from a
    prompt that lied about its own inputs, and the worker either hunted a file that was
    never there or silently did without. fetch.sh's own comment states the rule it then
    kept only for itself: "Naming a file that was not written sends the reviewer looking
    for it."

    The authority is fetch.sh's `artifacts:` line, which is what the run prints.
    """
    miss = _missing(FETCH, WORKER)
    if miss:
        print(f"\u23ed\ufe0f  check_prompt_artifacts: skipped \u2014 not yet built: "
              f"{[q.name for q in miss]}")
        return 0
    fetch = FETCH.read_text(encoding="utf-8")
    m = re.search(r'echo "artifacts: (.*?)"\n', fetch, re.S)
    if not m:
        print("\u274c fetch.sh no longer prints an `artifacts:` line to check against")
        return 1
    produced = set(re.findall(r"[A-Za-z0-9_]+\.(?:txt|json)", m.group(1)))
    # Only the Materials paragraph -- the one that says what $WORK HOLDS. Filenames appear
    # elsewhere in the prompt for the opposite reason (independent.txt is named to tell the
    # worker NOT to write it), and a check that cannot tell a promise from a prohibition
    # reports the prompt's clearest instruction as a defect.
    worker = WORKER.read_text(encoding="utf-8")
    held = re.search(r"`\{\{WORK\}\}` holds all of Step 1's output:(.*?)\n\n", worker, re.S)
    if not held:
        print("\u274c worker.md no longer states what {{WORK}} holds, so nothing pins the "
              "prompt to the artifacts Step 1 writes")
        return 1
    promised = set(re.findall(r"`([A-Za-z0-9_]+\.(?:txt|json))`", held.group(1)))
    phantom = sorted(promised - produced)
    if phantom:
        print(f"\u274c worker.md promises {phantom}, which Step 1 never writes -- the worker "
              "will hunt for a file that is not there")
        return 1
    print(f"\u2705 every artifact the worker prompt names is one Step 1 writes ({len(promised)})")
    return 0


def check_notified_handoff():
    """The report job stays quiet when the review job says it already spoke. That answer travels
    _notify.py -> step output -> job output -> the report job's env, and every link is a string
    that something else has to spell the same way. Break one and nothing errors: the flag simply
    arrives empty, the report fires on every failed review, and the duplicate notice looks like
    the bot being broken rather than the wiring being broken."""
    miss = _missing(WORKFLOW, HERE / "_notify.py")
    if miss:
        print(f"\u23ed\ufe0f  check_notified_handoff: skipped \u2014 not yet built: "
              f"{[p.name for p in miss]}")
        return 0
    wf = WORKFLOW.read_text(encoding="utf-8")
    notify = (HERE / "_notify.py").read_text(encoding="utf-8")
    links = [
        ("_notify.py writes the flag", 'fh.write("notified=true' in notify),
        ("the review job has a step to write it", re.search(r"^\s+id: notify\s*$", wf, re.M)),
        ("the review job exports it",
         re.search(r"^\s+notified: \$\{\{ steps\.notify\.outputs\.notified \}\}", wf, re.M)),
        ("the report job reads it",
         re.search(r"^\s+NOTIFIED: \$\{\{ needs\.review\.outputs\.notified \}\}", wf, re.M)),
    ]
    broken = [name for name, found in links if not found]
    if broken:
        print("\u274c the notified handoff is broken at: %s" % "; ".join(broken))
        return 1
    print("\u2705 notified handoff intact: _notify.py -> step -> job output -> report")
    return 0


def check_runner_label_matches():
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
    miss = _missing(WORKFLOW)
    if miss:
        print(f"\u23ed\ufe0f  check_runner_label_matches: skipped \u2014 not yet built: "
              f"{[p.name for p in miss]}")
        return 0
    wf = WORKFLOW.read_text(encoding="utf-8")
    m = re.search(r"runs-on: \[self-hosted, ([A-Za-z0-9_-]+)\]", wf)
    if not m:
        print("\u274c cannot read the review job's runner label")
        return 1
    label = m.group(1)
    wd = (HERE / "watchdog.py").read_text(encoding="utf-8")
    w = re.search(r'^RUNNER_LABEL = "([^"]+)"', wd, re.M)
    if not w:
        print("\u274c watchdog.py has no RUNNER_LABEL to compare")
        return 1
    if w.group(1) != label:
        print(f"\u274c watchdog.py's RUNNER_LABEL {w.group(1)!r} is not the review job's "
              f"label {label!r}; box_busy would watch the wrong box and page about a healthy one")
        return 1
    print(f"\u2705 watchdog.py watches the label the review job runs on: '{label}'")
    return 0


def check_publish_needs_post_flag():
    """_publish.py's only closure against posting with excess write access is its missing
    `--post` flag: on the self-hosted box it falls back to ~/.git-credentials, a human PAT
    with repo write access, and posts over plain curl -- so GITHUB_TOKEN permission scoping
    does not stop it from posting at all. Today the workflow grants the review job only
    `contents: read`, so that fallback never has write access to use. If the workflow is ever
    changed to grant `issues: write` or `pull-requests: write` anywhere, GITHUB_TOKEN stops
    being irrelevant to _publish.py's reach, and the invocation MUST pass --post explicitly
    -- or there is a silent gap between what the token in scope can do and what the one call
    site that would use it was actually told to do."""
    miss = _missing(WORKFLOW, HERE / "_publish.py", HERE / "run_one.sh")
    if miss:
        print(f"⏭️  check_publish_needs_post_flag: skipped — not yet built: "
              f"{[p.name for p in miss]}")
        return 0
    wf = WORKFLOW.read_text(encoding="utf-8")
    run_one = (HERE / "run_one.sh").read_text(encoding="utf-8")
    granted = re.search(r"^\s*(issues|pull-requests):\s*write\s*$", wf, re.M)
    invocations = re.findall(r"[^\n]*_publish\.py[^\n]*", wf) \
        + re.findall(r"[^\n]*_publish\.py[^\n]*", run_one)
    has_post = any("--post" in line for line in invocations)
    if granted and not has_post:
        print(f"❌ atom-review-bot.yml grants '{granted.group(0).strip()}' somewhere, "
              f"but _publish.py is never invoked with --post -- GITHUB_TOKEN scoping is no "
              f"longer the only thing standing between a job and a post, and _publish.py's "
              f"missing-flag default (dry-run) must now be an explicit match, not an "
              f"accident")
        return 1
    if granted:
        print("✅ atom-review-bot.yml grants write, and _publish.py is invoked with "
              "--post to match it")
        return 0
    print("✅ atom-review-bot.yml grants no issues/pull-requests write anywhere; "
          "_publish.py's missing --post is its only closure, as documented")
    return 0


def check_publish_review_is_advisory():
    """The card goes up as a PR review, and a review carries an `event`. COMMENT leaves the
    bot advisory; APPROVE or REQUEST_CHANGES would make it a merge gate -- which is a
    different thing from what the workflow's `contents: read` was reasoned about, and a
    change no one would see in a diff that only touches a JSON literal. Pin the event, and
    pin that the one POST in the file is the review call."""
    miss = _missing(HERE / "_publish.py")
    if miss:
        print(f"⏭️  check_publish_review_is_advisory: skipped — not yet built: "
              f"{[p.name for p in miss]}")
        return 0
    src = (HERE / "_publish.py").read_text(encoding="utf-8")
    bad = 0
    for verdict in ("APPROVE", "REQUEST_CHANGES"):
        if f'"{verdict}"' in src or f"'{verdict}'" in src:
            print(f"❌ _publish.py names {verdict}; this bot is advisory and must only ever "
                  f"send event COMMENT -- a review that gates merge changes what the "
                  f"workflow's permissions mean")
            bad += 1
    posts = re.findall(r'_api\(\s*f?"([^"]+)"\s*,\s*method="POST"', src)
    if posts != ["pulls/{pr}/reviews"]:
        print(f"❌ _publish.py's POST call sites are {posts}; expected exactly one, "
              f"pulls/{{pr}}/reviews -- the card is published as a review with inline "
              f"comments, not as a top-level issue comment")
        bad += 1
    if '"event": "COMMENT"' not in src:
        print("❌ _publish.py does not set event COMMENT on the review it builds")
        bad += 1
    if not bad:
        print("✅ _publish.py posts exactly one review, event COMMENT, never APPROVE/"
              "REQUEST_CHANGES")
    return bad


def _verdict(findings):
    """A verdict.json as _panel.py writes it, carrying these finding lines."""
    return {"review": "Review: x", "what": "x", "validation": "Validation (advisory): x",
            "findings": [{"text": f} for f in findings]}


def check_range_anchor_shape():
    """A span anchor is a second way to fail an all-or-nothing call, and it is invisible in
    a diff that only edits a dict literal. GitHub spells a span as start_line..line with a
    side for each end; it refuses the whole review -- summary and every other comment with
    it -- if start_line is not strictly below line, if its side is missing, or if the span
    reaches outside the hunk. So build a review over a synthetic diff whose file has two
    hunks, and assert the shape of what comes out rather than the source that produced it.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location("_publish", HERE / "_publish.py")
    pub = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pub)
    diff = (
        "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n"
        "@@ -10,2 +10,4 @@\n ten\n+eleven\n+twelve\n thirteen\n"
        "@@ -50,1 +50,2 @@\n fifty\n+fiftyone\n"
    )
    card = _verdict([
        "\u26a0\ufe0f x.py:11-13 is a span inside one hunk.",
        "\U0001f534 x.py:11-51 is a span across the gap between two hunks.",
        "\U0001f4dd x.py:900-910 is a span the diff never reaches.",
    ])
    cs = pub.build_review("1", card, diff, set(), "a" * 40)["comments"]
    bad = []
    for c in cs:
        if "start_line" in c:
            if not c["start_line"] < c["line"]:
                bad.append(f"start_line {c['start_line']} is not below line {c['line']}")
            if c.get("start_side") != c.get("side"):
                bad.append(f"span on {c['path']} names side {c.get('side')!r} but "
                           f"start_side {c.get('start_side')!r}")
        elif "start_side" in c:
            bad.append(f"{c['path']}:{c['line']} carries start_side with no start_line")
    spans = [c for c in cs if "start_line" in c]
    if len(spans) != 1 or (spans and (spans[0]["start_line"], spans[0]["line"]) != (11, 13)):
        bad.append(f"expected exactly the one in-hunk span 11-13, got "
                   f"{[(c['start_line'], c['line']) for c in spans]} -- a span across the "
                   f"gap between hunks is refused like any line outside the diff")
    if bad:
        print("\u274c _publish.py builds a span anchor GitHub will not take: %s"
              % "; ".join(bad))
        return 1
    print("\u2705 span anchors well formed: start_line < line, matching sides, inside one hunk")
    return 0


def check_unanchorable_citations_are_linked():
    """The other half of the same change: a citation GitHub will not take a comment on gets
    a blob permalink in the summary instead of bare `path:line` text. It is pinned to the
    head SHA -- a branch link drifts off the code it was written about, which is a wrong
    anchor arriving late. And it is gated exactly as anchoring is, because a link to the
    wrong code is worse than no link."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_publish", HERE / "_publish.py")
    pub = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pub)
    diff = "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -10,2 +10,3 @@\n ten\n+eleven\n twelve\n"
    card = _verdict(["\U0001f4dd x.py:900 is context this PR does not touch."])
    sha = "b" * 40
    want = f"/blob/{sha}/x.py#L900"
    bad = []
    body = pub.build_review("1", card, diff, set(), sha)["body"]
    if want not in body:
        bad.append("an out-of-diff citation got no permalink pinned to the head SHA")
    if "x.py:900 is context" not in body:
        bad.append("the human-readable citation was replaced rather than added to")
    # flagged -> no link, and no checker at all -> no link
    if "/blob/" in pub.build_review("1", card, diff, {"x.py:900"}, sha)["body"]:
        bad.append("a citation check_citations.py flagged was still linked")
    if "/blob/" in pub.build_review("1", card, diff, None, sha)["body"]:
        bad.append("a card the checker never ran on was still linked")
    if bad:
        print("\u274c _publish.py's permalinks are not gated as anchors are: %s" % "; ".join(bad))
        return 1
    print("\u2705 out-of-diff citations linked to the head SHA, and only when the checker vouched")
    return 0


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
            print(f"✅ {prompt}: quoted block matches SKILL.md verbatim ({len(block)} chars)")
        else:
            print(f"❌ {prompt}: quoted block DRIFTED from SKILL.md — re-copy the section verbatim")
            bad += 1
    bad += check_fail_classes()
    bad += check_budget_fits()
    bad += check_owner_fallbacks()
    bad += check_no_self_trigger()
    bad += check_prompt_artifacts()
    bad += check_publish_has_bot_env()
    bad += check_notified_handoff()
    bad += check_runner_label_matches()
    bad += check_publish_needs_post_flag()
    bad += check_publish_review_is_advisory()
    bad += check_range_anchor_shape()
    bad += check_unanchorable_citations_are_linked()
    print(f"{'OK' if bad == 0 else 'REFUSED'}: {bad} check(s) failed")
    return bad


if __name__ == "__main__":
    sys.exit(main())
