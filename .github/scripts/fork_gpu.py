"""Decide on a hosted runner, using only default-branch code and live API data."""

import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path


def api(path, pages=False):
    url = (
        f"{os.environ['GITHUB_API_URL']}/repos/{os.environ['GITHUB_REPOSITORY']}/{path}"
    )
    items = []
    page = 1
    while True:
        request = urllib.request.Request(
            f"{url}&page={page}" if pages else url,
            headers={"Authorization": "Bearer " + os.environ["GH_TOKEN"]},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.load(response)
        if not pages:
            return result
        items.extend(result)
        if len(result) < 100:
            return items
        page += 1


def relevant(files):
    # Read the trusted workflow's path list so both entry points stay in sync.
    import yaml

    workflow = Path(".github/workflows/atom-gpu-unit-test.yaml")
    paths = yaml.load(workflow.read_text(), Loader=yaml.BaseLoader)["on"][
        "pull_request"
    ]["paths"]
    for item in files:
        for name in (item["filename"], item.get("previous_filename", "")):
            for path in paths:
                if path.endswith("/**"):
                    if name.startswith(path[:-2]):
                        return True
                elif name == path:
                    return True
    return False


def approved(reviews, sha, get):
    latest = {}
    for review in reviews:
        if review["state"] != "COMMENTED" and review["user"]:
            latest[review["user"]["login"]] = review
    for login, review in latest.items():
        if review["state"] == "APPROVED" and review["commit_id"] == sha:
            try:
                perms = get(f"collaborators/{login}/permission")["user"]["permissions"]
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    error.close()
                    continue
                raise
            if perms.get("admin") or perms.get("maintain"):
                return True
    return False


def still_approved(number, head, get=api):
    path = f"pulls/{number}"
    reviews = get(f"{path}/reviews?per_page=100", True)
    pr = get(path)
    return (
        pr["state"] == "open"
        and not pr["draft"]
        and pr["base"]["ref"] == "main"
        and pr["head"]["sha"] == head
        and approved(reviews, head, get)
    )


def decide(number, get=api):
    path = f"pulls/{number}"
    pr = get(path)
    if pr["state"] != "open" or pr["base"]["ref"] != "main":
        return {}
    repo = pr["head"]["repo"]
    if not repo or not repo["fork"] or repo["id"] == pr["base"]["repo"]["id"]:
        return {}
    sha = pr["head"]["sha"]
    files = get(f"{path}/files?per_page=100", True)
    if len(files) != pr["changed_files"]:
        raise ValueError("Incomplete PR file list")
    if not relevant(files):
        state = "skip"
    elif pr["draft"] or not approved(
        get(f"{path}/reviews?per_page=100", True), sha, get
    ):
        state = "wait"
    else:
        state = "run"
    result = {"head": sha, "state": state, "number": number}
    if state == "run":
        merge = get(f"commits/refs/pull/{number}/merge")
        if [p["sha"] for p in merge["parents"]] != [pr["base"]["sha"], sha]:
            raise ValueError("Stale PR merge commit")
        result["merge"] = merge["sha"]
    if get(path)["head"]["sha"] != sha:
        raise ValueError("PR changed during authorization")
    return result


def report():
    """A retry keeps its run ID even when the prior attempt was terminal."""
    repo = os.environ["GITHUB_REPOSITORY"]
    head = os.environ["HEAD_SHA"]
    url = f"{os.environ['GITHUB_SERVER_URL']}/{repo}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
    context = "Fork GPU unit tests"
    # GitHub lists statuses newest first. Only the first matching context
    # owns the result, including when only the GPU job was re-run.
    statuses = api(f"commits/{head}/statuses?per_page=100", True)
    owner = next((s["target_url"] for s in statuses if s["context"] == context), None)
    if owner != url:
        print("This run no longer owns the fork GPU status")
        return
    result = os.environ["RESULT"]
    state = "success" if result == "success" else "failure"
    merge = os.environ["MERGE_SHA"][:12]
    subprocess.run(
        [
            "gh",
            "api",
            f"repos/{repo}/statuses/{head}",
            "-f",
            f"context={context}",
            "-f",
            f"state={state}",
            "-f",
            f"description=GPU and compile-only tests on merge {merge}: {result}",
            "-f",
            f"target_url={url}",
        ],
        check=True,
    )


def main():
    if "RECHECK_PR" in os.environ:
        valid = still_approved(int(os.environ["RECHECK_PR"]), os.environ["HEAD_SHA"])
        if not valid:
            raise SystemExit("Approval no longer valid for this PR head")
        raise SystemExit(0)
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    run = event.get("workflow_run")
    if run:
        match = re.fullmatch(r"review-relay #([1-9][0-9]*)", run["display_title"])
        if not match or run["event"] != "pull_request_review":
            raise SystemExit(0)
        number = int(match[1])
    else:
        number = event["number"]
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        for key, value in decide(number, api).items():
            print(f"{key}={value}", file=output)


if __name__ == "__main__":
    if sys.argv[1:] == ["--report"]:
        report()
    else:
        main()
