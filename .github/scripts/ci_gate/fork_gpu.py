# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Evaluate fork GPU requests and recheck authorization before install and report."""

import json
import os
from pathlib import Path

from .decide import _path_matches, is_authorized
from .evaluate import FORK_GPU_CONTEXT as CONTEXT
from .evaluate import StatusWriter, event_targets
from .github_api import GitHub
from .state import load_pr

WORKFLOW = Path(__file__).resolve().parents[2] / "workflows/atom-gpu-unit-test.yaml"


def eligible(gh, number):
    state = load_pr(gh, number)
    if state:
        pr = state.pr
        if (
            pr.is_open
            and pr.base_ref == "main"
            and pr.head_repo
            and pr.head_repo.lower() != pr.base_repo.lower()
        ):
            return pr
    return None


def latest(gh, head):
    # The relay's own head is main. The status records the tested fork SHA.
    rows = gh.rest_pages(f"repos/{gh.repo}/commits/{head}/statuses", None, {}, 1000)
    for row in rows:
        if row["context"] == CONTEXT:
            return row
    if len(rows) == 1000:
        raise ValueError("Status history truncated")
    return {}


def decide(gh, pr, paths, url, retry=False):
    row = latest(gh, pr.head_sha)
    if row.get("state") in ("success", "failure") and not (
        retry and row.get("target_url") == url
    ):
        return
    writer = StatusWriter(gh, prefix="")

    def publish(state, message):
        current = {}
        if row.get("target_url") == url:
            current[CONTEXT] = (row["state"], row["description"])
        writer.write(pr.head_sha, CONTEXT, current, (state, message), url)

    if pr.changed.complete and not any(
        _path_matches(pattern, path) for path in pr.changed.paths for pattern in paths
    ):
        publish("success", "No GPU test paths changed")
    elif pr.draft:
        publish("pending", "Waiting for the draft to be ready for review")
    elif not is_authorized(pr):
        publish("pending", "Waiting for approval on this head")
    else:
        merge = gh.rest_optional(f"repos/{gh.repo}/commits/refs/pull/{pr.number}/merge")
        live = gh.rest("GET", f"repos/{gh.repo}/pulls/{pr.number}")
        if live["head"]["sha"] != pr.head_sha:
            return
        if not merge or [p["sha"] for p in merge["parents"]] != [
            live["base"]["sha"],
            pr.head_sha,
        ]:
            publish(
                "error",
                "Merge missing or stale. Resolve conflicts or rerun after GitHub refreshes the merge",
            )
            return
        publish("pending", "Approved GPU run requested")
        return merge["sha"]


def report(gh, head, url, merge, result):
    """Publish both suites' outcome only while this run owns the status."""
    if latest(gh, head).get("target_url") == url:
        state = "success" if result == "success" else "failure"
        message = f"GPU and compile-only tests on merge {merge[:12]}: {result}"
        StatusWriter(gh, prefix="").write(head, CONTEXT, {}, (state, message), url)


def main():
    env = os.environ
    gh = GitHub(env["GH_TOKEN"], env["GITHUB_REPOSITORY"])
    url = f"{env['GITHUB_SERVER_URL']}/{gh.repo}/actions/runs/{env['GITHUB_RUN_ID']}"
    if "RECHECK_PR" in env:
        pr = eligible(gh, int(env["RECHECK_PR"]))
        if (
            not pr
            or pr.head_sha != env["HEAD_SHA"]
            or pr.draft
            or not is_authorized(pr)
        ):
            raise SystemExit("Approval no longer valid for this PR head")
        if "RESULT" in env:
            report(gh, pr.head_sha, url, env["MERGE_SHA"], env["RESULT"])
        return

    import yaml

    paths = yaml.load(WORKFLOW.read_text(), Loader=yaml.BaseLoader)["on"][
        "pull_request"
    ]["paths"]
    if env["GITHUB_EVENT_NAME"] == "schedule":
        numbers = [int(env["GPU_PR"])]
    else:
        event = json.loads(Path(env["GITHUB_EVENT_PATH"]).read_text())
        numbers = event_targets(gh, env["GITHUB_EVENT_NAME"], event, "") or []
    for number in numbers:
        pr = eligible(gh, number)
        if pr:
            merge = decide(gh, pr, paths, url, int(env["GITHUB_RUN_ATTEMPT"]) > 1)
            if merge:
                with open(env["GITHUB_OUTPUT"], "a") as out:
                    print(
                        f"head={pr.head_sha}\nnumber={number}\nmerge={merge}", file=out
                    )


if __name__ == "__main__":
    main()
