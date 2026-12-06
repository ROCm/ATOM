# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The check of ATOM's review workflow that check_prompts.py runs: the publish step's
token and the job's one login. PyYAML's optional import, which check_prompts.py reads the
workflow with, sits here beside it.
"""


def _yaml():
    """PyYAML, or None. The selftest lane installs it and runs every check that reads
    YAML; a runner without it skips them, on a tree that lane already checked."""
    try:
        import yaml
    except ImportError:
        return None
    return yaml


def check_publish_has_bot_env(wf):
    """The publish step must carry the bot token, and the review job one login, in the
    workflow `wf` (atom-review-bot.yml, as yaml.safe_load read it).

    Without the token mapping the step finishes the entire review and then fails at the
    last line, and the PR gets a "nothing was posted" notice instead of a card. The login
    is read twice in the job -- the review step counts the rounds by it (_scope.py), the
    publish step posts and marks as it -- so it is set once, on the job, from the repo
    variable; a step that sets its own is a second source that can disagree, as the
    runner's .env once did for the review step alone.
    """
    job = wf["jobs"]["review"]
    steps = job.get("steps") or []
    bad = []
    if (job.get("env") or {}).get("ATOM_BOT_LOGIN") != "${{ vars.ATOM_BOT_LOGIN }}":
        bad.append(
            "the review job does not set ATOM_BOT_LOGIN from vars.ATOM_BOT_LOGIN"
        )
    own = [st.get("name") for st in steps if "ATOM_BOT_LOGIN" in (st.get("env") or {})]
    if own:
        bad.append(f"{own} set their own ATOM_BOT_LOGIN, a second source for the login")
    publish = [st for st in steps if st.get("id") == "publish"]
    if not publish or any(
        "ATOM_BOT_TOKEN" not in (st.get("env") or {}) for st in publish
    ):
        bad.append(
            "the publish step does not map ATOM_BOT_TOKEN -- it would run the "
            "whole review and then fail to post, every time"
        )
    if bad:
        print("❌ " + "; ".join(bad))
        return 1
    print("✅ the publish step maps the bot token; the review job has one login")
    return 0
