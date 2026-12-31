# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Reads a PR's current state and its runs from the GitHub API into the inputs
of decide(). Nothing is taken from an event payload."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from .decide import (
    Attempt,
    ChangedPaths,
    Job,
    PullRequest,
    Run,
    is_authorized,
    run_definition,
    speaks_for,
)
from .deps import declared_dependencies
from .github_api import GitHub, GitHubError
from .suites import Suite

_MAX_FILES = 3000  # what the PR files endpoint returns at most
# Every declared dependency is checked; a body's length bounds how many.
_DEPENDENCIES_PER_QUERY = 50
_MAX_RUNS = 200  # runs of one commit listed; far more than a commit gets
_READ_ATTEMPTS = 3  # reads of a PR whose head moves while it is read

_PR_QUERY = """
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      number state isDraft baseRefName headRefOid title body reviewDecision changedFiles
      headRepository { nameWithOwner }
      labels(first: 100) { totalCount nodes { name } }
      timelineItems(last: 1, itemTypes: [BASE_REF_CHANGED_EVENT, AUTOMATIC_BASE_CHANGE_SUCCEEDED_EVENT]) {
        nodes {
          ... on BaseRefChangedEvent { createdAt }
          ... on AutomaticBaseChangeSucceededEvent { createdAt }
        }
      }
    }
  }
}
"""


@dataclass(frozen=True)
class PrState:
    pr: PullRequest
    dependency_notes: tuple[str, ...]  # declared but not holding: why


def timestamp(value: str) -> float:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def load_pr(gh: GitHub, number: int) -> PrState | None:
    """The PR's state, its file list that of the head it names (the files
    endpoint takes no commit: a push between the two reads would pair the new
    head's files with the old head); None when there is no such PR."""
    for _ in range(_READ_ATTEMPTS):
        node = _pr_node(gh, number)
        if node is None:
            return None
        changed = _changed_paths(gh, number, node["changedFiles"])
        again = _pr_node(gh, number)
        if again is not None and again["headRefOid"] == node["headRefOid"]:
            return _pr_state(gh, number, node, changed)
    raise GitHubError(0, f"pull {number}", "its head kept moving while it was read")


def approved_head(gh: GitHub, pr: PullRequest) -> bool:
    """Require the shared approval decision plus a write review of this SHA."""
    # GitHub can retain a stale approval across pushes. Also require a
    # qualifying review on the exact commit that will enter the GPU pool.
    if pr.draft or not is_authorized(pr):
        return False
    reviews = gh.rest_pages(
        f"repos/{gh.repo}/pulls/{pr.number}/reviews", None, {}, 10000
    )
    if len(reviews) >= 10000:
        raise ValueError("Review history truncated")
    for review in reversed(reviews):
        if review["state"] != "APPROVED" or review["commit_id"] != pr.head_sha:
            continue
        if not review.get("user"):
            continue
        login = review["user"]["login"]
        role = gh.rest_optional(f"repos/{gh.repo}/collaborators/{login}/permission")
        if role and role["user"]["permissions"]["push"]:
            return True
    return False


def _pr_node(gh: GitHub, number: int) -> dict | None:
    data = gh.graphql(_PR_QUERY, {"owner": gh.owner, "name": gh.name, "number": number})
    return data["repository"]["pullRequest"]


def _pr_state(gh: GitHub, number: int, node: dict, changed: ChangedPaths) -> PrState:
    base_changes = node["timelineItems"]["nodes"]
    open_deps, notes = _dependencies(gh, number, node)
    pr = PullRequest(
        number=number,
        is_open=node["state"] == "OPEN",
        draft=node["isDraft"],
        base_ref=node["baseRefName"],
        head_sha=node["headRefOid"],
        head_repo=(node.get("headRepository") or {}).get("nameWithOwner", ""),
        base_repo=gh.repo,
        labels=_labels(gh, number, node["labels"]),
        review_decision=node["reviewDecision"] or "",
        changed=changed,
        last_base_change_at=(
            timestamp(base_changes[-1]["createdAt"]) if base_changes else None
        ),
        open_dependencies=open_deps,
    )
    return PrState(pr, notes)


def _labels(gh: GitHub, number: int, page: dict) -> frozenset[str]:
    """All the PR's labels: one missed could be the one that authorizes heavy
    CI or asks for a suite, so a first page that is not all is read whole."""
    if page["totalCount"] <= len(page["nodes"]):
        return frozenset(label["name"] for label in page["nodes"])
    listed = gh.rest_pages(
        f"repos/{gh.repo}/issues/{number}/labels", None, {}, page["totalCount"]
    )
    return frozenset(label["name"] for label in listed)


def _changed_paths(gh: GitHub, number: int, changed_files: int) -> ChangedPaths:
    files = gh.rest_pages(f"repos/{gh.repo}/pulls/{number}/files", None, {}, _MAX_FILES)
    paths = {f["filename"] for f in files} | {
        f["previous_filename"] for f in files if f.get("previous_filename")
    }
    return ChangedPaths(tuple(sorted(paths)), complete=len(files) >= changed_files)


def _declared_by(node: dict, own_number: int, repo: str) -> tuple[int, ...]:
    """The dependencies a PR declares in its title or its body: two texts,
    each read on its own, so no declaration runs from one into the other."""
    found = {
        n
        for text in (node["title"], node["body"] or "")
        for n in declared_dependencies(text, own_number, repo)
    }
    return tuple(sorted(found))


def _dependencies(
    gh: GitHub, number: int, node: dict
) -> tuple[tuple[int, ...], tuple[str, ...]]:
    declared = _declared_by(node, number, gh.repo)
    found: dict[str, dict | None] = {}
    for start in range(0, len(declared), _DEPENDENCIES_PER_QUERY):
        batch = declared[start : start + _DEPENDENCIES_PER_QUERY]
        fields = " ".join(
            f"d{n}: issueOrPullRequest(number: {n}) {{ __typename ... on PullRequest {{ state title body }} }}"
            for n in batch
        )
        query = f"query($owner: String!, $name: String!) {{ repository(owner: $owner, name: $name) {{ {fields} }} }}"
        found |= gh.graphql(query, {"owner": gh.owner, "name": gh.name})["repository"]
    holding: list[int] = []
    notes: list[str] = []
    for n in declared:
        node = found.get(f"d{n}")
        if node is None or node["__typename"] != "PullRequest":
            notes.append(f"#{n} is not a PR here")
        elif node["state"] == "MERGED":
            continue
        elif node["state"] == "CLOSED":
            notes.append(f"#{n} was closed without merging")
        elif number in _declared_by(node, n, gh.repo):
            notes.append(f"#{n} declares this PR back (a cycle)")
        else:
            holding.append(n)
    return tuple(holding), tuple(notes)


def load_runs(gh: GitHub, pr: PullRequest, suite: Suite) -> tuple[Run, ...]:
    """Every run of the suite's workflow that speaks for the PR's head, each
    with every attempt read: the evidence decide() weighs, attempt by attempt
    in the order they started."""
    listed = gh.rest_pages(
        f"repos/{gh.repo}/actions/workflows/{suite.workflow_file}/runs",
        "workflow_runs",
        {"head_sha": pr.head_sha},
        _MAX_RUNS,
    )
    return tuple(
        _run(gh, item, timestamp(item["created_at"]), suite)
        for item in listed
        if speaks_for(
            pr, item["event"], item["head_sha"], timestamp(item["created_at"])
        )
    )


def _run(gh: GitHub, item: dict, created: float, suite: Suite) -> Run:
    """One run and every attempt of it: the run's own fields describe its
    latest attempt; an earlier one is read from its attempt."""
    run_id = item["id"]
    latest_number = item["run_attempt"]
    earlier = tuple(
        _attempt(
            gh,
            run_id,
            n,
            gh.rest("GET", f"repos/{gh.repo}/actions/runs/{run_id}/attempts/{n}"),
        )
        for n in range(1, latest_number)
    )
    attempts = earlier + (_attempt(gh, run_id, latest_number, item),)
    return Run(
        run_id=run_id,
        event=item["event"],
        head_sha=item["head_sha"],
        created_at=created,
        attempts=attempts,
        definition=run_definition(
            (job.name for attempt in attempts for job in attempt.jobs), suite
        ),
    )


def _attempt(gh: GitHub, run_id: int, number: int, fields: dict) -> Attempt:
    """An attempt from its fields (a run's, for its latest; an attempt's) and
    its jobs."""
    jobs = tuple(
        Job(job["name"], job["conclusion"] or job["status"])
        for job in gh.rest_pages(
            f"repos/{gh.repo}/actions/runs/{run_id}/attempts/{number}/jobs",
            "jobs",
            {},
            500,
        )
    )
    return Attempt(
        number,
        (fields.get("triggering_actor") or {}).get("login", ""),
        _attempt_status(fields),
        jobs,
        fields.get("conclusion") or "",
        # Its own start: an attempt carries one (`run_started_at`; measured).
        timestamp(fields.get("run_started_at") or fields["created_at"]),
    )


def _attempt_status(item: dict) -> str:
    # A fork run waiting for approval reads completed / action_required
    # (measured); GitHub's documentation lists action_required as a status too.
    if "action_required" in (item.get("conclusion"), item.get("status")):
        return "action_required"
    if item["status"] == "completed":
        return "completed"
    return (
        "queued"
        if item["status"] in ("queued", "waiting", "requested", "pending")
        else "in_progress"
    )
