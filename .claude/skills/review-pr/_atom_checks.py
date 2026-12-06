# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM's own checks that check_prompts.py runs, kept out of that vendored file so they
are linted like the rest of ATOM's code: the publish step's token and the job's one
login, and where _publish.py anchors a finding."""

import pathlib

HERE = pathlib.Path(__file__).resolve().parent
WORKFLOW = HERE.parents[2] / ".github" / "workflows" / "atom-review-bot.yml"


def _yaml():
    """PyYAML, or None. The selftest lane installs it and runs every check below that
    reads YAML; a runner without it skips them, on a tree that lane already checked."""
    try:
        import yaml
    except ImportError:
        return None
    return yaml


def check_publish_has_bot_env():
    """The publish step must carry the bot token, and the review job one login.

    Without the token mapping the step finishes the entire review and then fails at the
    last line, and the PR gets a "nothing was posted" notice instead of a card. The login
    is read twice in the job -- the review step counts the rounds by it (_scope.py), the
    publish step posts and marks as it -- so it is set once, on the job, from the repo
    variable; a step that sets its own is a second source that can disagree, as the
    runner's .env once did for the review step alone.
    """
    y = _yaml()
    if y is None or not WORKFLOW.exists():
        why = "PyYAML is not installed" if y is None else f"no {WORKFLOW.name}"
        print(f"\u23ed\ufe0f  check_publish_has_bot_env: skipped \u2014 {why}")
        return 0
    job = y.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["review"]
    steps = job.get("steps") or []
    bad = []
    if (job.get("env") or {}).get("ATOM_BOT_LOGIN") != "${{ vars.ATOM_BOT_LOGIN }}":
        bad.append(
            "the review job does not set ATOM_BOT_LOGIN from vars.ATOM_BOT_LOGIN"
        )
    own = [st.get("name") for st in steps if "ATOM_BOT_LOGIN" in (st.get("env") or {})]
    if own:
        bad.append(f"{own} set their own ATOM_BOT_LOGIN, a second source for the login")
    publish = [st for st in steps if "_publish.py" in str(st.get("run", ""))]
    if not publish or any(
        "ATOM_BOT_TOKEN" not in (st.get("env") or {}) for st in publish
    ):
        bad.append(
            "the publish step does not map ATOM_BOT_TOKEN -- it would run the "
            "whole review and then fail to post, every time"
        )
    if bad:
        print("\u274c " + "; ".join(bad))
        return 1
    print("\u2705 the publish step maps the bot token; the review job has one login")
    return 0


def check_anchors_are_structured():
    """GitHub decides where a finding lands, from its own file and line. Post a verdict
    to a fake GitHub that takes a thread on one line only, and assert: a thread is
    offered only for a line of the head, at the finding's own file and line whatever its
    text names; a refused one is stated in the summary beside its permalink; a base-tip
    finding is never offered and links the base tip; the PR text is neither."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_publish", HERE / "_publish.py")
    pub = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pub)
    head, base = "b" * 40, "a" * 40
    findings = [
        {
            "file": "x.py",
            "side": "head",
            "line": 11,
            "at": head,
            "problem": "p",
            "text": "x.py:11 see y.py:3",
        },
        {
            "file": "x.py",
            "side": "head",
            "line": 900,
            "at": head,
            "problem": "p",
            "text": "x.py:900 is context",
        },
        {
            "file": "z.py",
            "side": "base",
            "line": 4,
            "at": base,
            "problem": "p",
            "text": "z.py:4 a caller main gained",
        },
        {
            "file": "PR body",
            "side": "head",
            "line": None,
            "at": None,
            "problem": "p",
            "text": "x.py:10 body",
        },
    ]
    v = {
        "review": "Review: x",
        "what": "x",
        "validation": "Validation (advisory): x",
        "head": head,
        "findings": findings,
    }
    offered, sent = [], {}

    def api(path, method="GET", body=None):
        if method == "POST" and path == "pulls/1/reviews":
            return {"id": 1, "node_id": "R"}
        if method == "POST":
            sent.update(body)
            return {"html_url": "u"}
        return []

    def graphql(query, variables):
        if "path" not in variables:  # the review's threads, read back: none
            return {"data": {"node": {"comments": {"nodes": []}}}}
        offered.append((variables["path"], variables["line"]))
        if offered[-1] == ("x.py", 11):
            return {"data": {"addPullRequestReviewThread": {"thread": {"id": "T"}}}}
        return {
            "data": {"addPullRequestReviewThread": None},
            "errors": [{"path": ["addPullRequestReviewThread"], "message": "line"}],
        }

    pub._api, pub._graphql, pub.TOK = api, graphql, "t"
    pub._user = lambda: {"login": pub.BOT}
    ok, _ = pub.do_post("1", v)
    body = sent.get("body", "")
    bad = []
    if not ok or offered != [("x.py", 11), ("x.py", 900)]:
        bad.append(f"threads offered at {offered}")
    if f"/blob/{head}/x.py#L900" not in body or "x.py:900 is context" not in body:
        bad.append("a refused finding is not stated beside its permalink")
    if f"/blob/{base}/z.py#L4" not in body:
        bad.append("a base-tip finding is not linked at the base tip")
    if body.count("/blob/") != 2 or "- `x.py:11`" not in body:
        bad.append("the PR text was linked, or the thread is not indexed")
    if bad:
        print(
            f"\u274c _publish.py anchors from other than file/side/line: {'; '.join(bad)}"
        )
        return 1
    print("\u2705 GitHub decides each thread, at the finding's own file and line")
    return 0
