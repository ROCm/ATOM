"""Decide on a hosted runner, using only default-branch code and live API data."""

import json
import os
import re
import subprocess
from pathlib import Path


def api(path, pages=False):
    cmd = ["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}"]
    if pages:
        cmd.extend(["--paginate", "--slurp"])
    result = json.loads(subprocess.check_output(cmd))
    return [item for page in result for item in page] if pages else result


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
            perms = get(f"collaborators/{login}/permission")["user"]["permissions"]
            if perms.get("admin") or perms.get("maintain"):
                return True
    return False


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


if __name__ == "__main__":
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    run = event.get("workflow_run")
    if run:
        match = re.fullmatch(r"review-relay #([0-9]+)", run["display_title"])
        if not match or run["event"] != "pull_request_review":
            raise SystemExit(0)
        number = int(match[1])
    else:
        number = event["number"]
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        for key, value in decide(number).items():
            print(f"{key}={value}", file=output)
