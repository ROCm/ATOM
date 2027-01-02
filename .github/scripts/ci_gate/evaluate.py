# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The evaluator (ci-evaluator.yaml), shadow phase. Three commands:

  resolve        the PRs an event names, or the scheduled pass selects; writes
                 `prs` (a JSON list) to GITHUB_OUTPUT (the resolve job)
  evaluate PR    write every suite's Status for one PR from decide() (the
                 evaluate job)
  error PR       write error on one PR's Statuses: the evaluate job's step
                 that runs when the evaluation failed

Each PR is evaluated in its own job, in a concurrency group of that PR, so
one PR is never evaluated twice at once and a failure stays with its PR.
Statuses carry PREVIEW and are not required yet; the actions a decision asks
for (re-run, cancel, dependency hold) are only reported.

Run from .github/scripts:
  python3 -m ci_gate.evaluate {resolve | evaluate PR | error PR}
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import dataclass, field

from . import decide as d
from .github_api import GitHub, GitHubError
from .refs import lone_number
from .state import load_pr, load_runs
from .suites import SUITES, SUITES_BY_WORKFLOW_FILE, Suite

FORK_GPU_CONTEXT = "Fork GPU unit tests"
PREVIEW = "[preview] "
RELAY_WORKFLOW_FILE = "ci-review-relay.yaml"
RELAY_TITLE_PREFIX = "review-relay #"
_DESCRIPTION_LIMIT = 140
# Per scheduled pass: up to four Status writes a PR, under the secondary
# limit of 500 content-creating requests an hour at one pass per 10 minutes.
_DEFAULT_MAX_PRS = 20
_MAX_MATRIX_JOBS = 256  # GitHub's limit on the jobs one matrix generates
_MAX_CONTEXTS = 1000  # Status contexts read on one commit; far more than any has
_PASS_PERIOD_S = 600  # the scheduled pass's cron period (ci-evaluator.yaml)

_RECONCILE_QUERY = """
query($owner: String!, $name: String!, $after: String) {
  repository(owner: $owner, name: $name) {
    pullRequests(states: OPEN, first: 100, after: $after) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number isDraft reviewDecision
        commits(last: 1) { nodes { commit { status { contexts { context state } } } } }
      }
    }
  }
}
"""


class InputError(ValueError):
    pass


def parse_pr_number(text: str) -> int:
    """A PR number as a person types it (refs.lone_number: `3862`, `#3862`,
    `PR#3862`, `GH-3862`)."""
    number = lone_number(text)
    if number is None:
        raise InputError(f"not a PR number: {text!r}")
    return number


@dataclass
class StatusWriter:
    gh: GitHub
    dry_run: bool = False  # decide and report, write nothing
    written: int = 0
    prefix: str = PREVIEW

    def write(
        self,
        sha: str,
        context: str,
        current: dict[str, tuple[str, str]],
        status: tuple[str, str],
        target_url: str,
    ) -> str:
        state, description = status
        text = (self.prefix + description)[:_DESCRIPTION_LIMIT]
        if current.get(context) == (state, text):
            return "unchanged"
        self.written += 1
        if self.dry_run:
            return "dry run: would write"
        self.gh.rest(
            "POST",
            f"repos/{self.gh.repo}/statuses/{sha}",
            body={
                "state": state,
                "context": context,
                "description": text,
                "target_url": target_url,
            },
        )
        return "written"


@dataclass
class Report:
    rows: list[str] = field(default_factory=list)

    def add(
        self,
        pr: int,
        suite: Suite,
        decision: str,
        old_gate: str,
        action: str,
        write: str,
    ) -> None:
        self.rows.append(
            f"| #{pr} | {suite.key} | {decision} | {old_gate} | {action} | {write} |"
        )

    def render(self) -> str:
        head = "| PR | suite | new Status | old gate | action (not taken) | write |\n|---|---|---|---|---|---|"
        return "\n".join([head, *self.rows]) if self.rows else "Nothing written."


# ---- resolve ---------------------------------------------------------------


def event_targets(
    gh: GitHub, event_name: str, payload: dict, dispatch_input: str
) -> list[int] | None:
    """PR numbers an event names; None for the scheduled pass."""
    if event_name == "pull_request_target":
        return [int(payload["pull_request"]["number"])]
    if event_name == "workflow_dispatch":
        return [parse_pr_number(dispatch_input)] if dispatch_input.strip() else None
    if event_name == "schedule":
        return None
    if event_name != "workflow_run":
        return []
    run = payload["workflow_run"]
    workflow_file = run.get("path", "").rsplit("/", 1)[-1].split("@", 1)[0]
    if workflow_file == RELAY_WORKFLOW_FILE:
        try:
            return [
                parse_pr_number(
                    run.get("display_title", "").removeprefix(RELAY_TITLE_PREFIX)
                )
            ]
        except InputError:
            return []
    if (
        workflow_file not in SUITES_BY_WORKFLOW_FILE
        or run.get("event") not in d.PR_EVENTS
    ):
        return []
    return prs_with_commit(gh, run.get("head_sha", ""))


def prs_with_commit(gh: GitHub, sha: str) -> list[int]:
    """Open PRs that contain the commit, found by the commit itself: a run's
    repository and branch name do not identify a fork PR (its review runs
    report the base repository). A PR that only contains the commit is
    evaluated too, harmlessly: evaluation reads the PR afresh."""
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        return []
    found = gh.rest(
        "GET",
        "search/issues",
        {"q": f"repo:{gh.repo} is:pr is:open {sha}", "per_page": 100},
    )
    return [item["number"] for item in found["items"]]


def _rotation(ring: list[int], step: int, pass_index: int) -> list[int]:
    """`ring` sorted, then rotated by `step` for each `pass_index`: its first
    `step` are a window that moves by `step`, so over ceil(len(ring) / step)
    consecutive indices each is among its first `step` at least once."""
    ring = sorted(ring)
    start = (pass_index * step) % len(ring) if ring else 0
    return ring[start:] + ring[:start]


def select_for_pass(
    *,
    approved_missing: list[int],
    approved: list[int],
    missing: list[int],
    other: list[int],
    limit: int,
    pass_index: int,
) -> list[int]:
    """At most `limit` PRs for one scheduled pass, without state kept between
    passes, from four disjoint lists: approved PRs missing a Status, the other
    approved PRs, the other PRs missing a Status, and the rest. Three kinds
    have slots of their own whenever they have PRs, so none waits on
    another: the approved PRs that have their Statuses, the PRs missing a
    Status (approved ones first) and the rest. A window's step depends only
    on `limit` and its own kind (a kind smaller than its window is taken
    whole), so it moves the same way whatever the other kinds hold.
    - The rest (`other`): a window of half the pass, so over
      ceil(len(other) / window) consecutive indices each is taken.
    - Approved PRs that have their Statuses: once the Statuses are required,
      one a lost event left out of date holds an approved PR until a pass
      takes it. A window of half the other half of the pass, so over
      ceil(len(approved) / window) consecutive indices each is taken; slots
      the PRs missing a Status leave take more of them.
    - PRs missing a Status: the rest of the slots, the approved ones first,
      each newest first. Evaluating a PR writes its Statuses, so a PR is in
      this kind for about one pass."""
    # Half each, so with a limit of 3 or more each of the three kinds gets a
    # slot.
    window = min(len(other), limit // 2)
    slots = limit - window
    approved_step = (limit - limit // 2) // 2
    approved_order = _rotation(approved, approved_step, pass_index)
    missing_order = sorted(approved_missing, reverse=True) + sorted(
        missing, reverse=True
    )
    picked = approved_order[:approved_step]
    picked += missing_order[: slots - len(picked)]
    picked += approved_order[approved_step:][: slots - len(picked)]
    return picked + _rotation(other, window, pass_index)[:window]


def reconcile_targets(gh: GitHub, limit: int, pass_index: int) -> list[int]:
    """The open non-draft PRs, whatever their base (a PR moved off main has a
    Status to correct), as select_for_pass picks them for this
    pass. Every one is a candidate: a Status depends on the PR's text, its
    runs and its dependencies, which this page does not show, so after a lost
    event any Status may be out of date."""
    kinds: dict[tuple[bool, bool], list[int]] = {
        (is_approved, is_missing_a_status): []
        for is_approved in (True, False)
        for is_missing_a_status in (True, False)
    }
    pending_gpu = []
    after = None
    while True:
        data = gh.graphql(
            _RECONCILE_QUERY, {"owner": gh.owner, "name": gh.name, "after": after}
        )
        page = data["repository"]["pullRequests"]
        for node in page["nodes"]:
            if node["isDraft"]:
                continue
            is_approved = node["reviewDecision"] == "APPROVED"
            if is_approved and any(
                c["context"] == FORK_GPU_CONTEXT and c.get("state") == "PENDING"
                for c in _contexts(node)
            ):
                pending_gpu.append(node["number"])
            kinds[is_approved, _misses_a_status(node)].append(node["number"])
        if not page["pageInfo"]["hasNextPage"]:
            break
        after = page["pageInfo"]["endCursor"]
    # Thread resolution can authorize a pending fork without a new review.
    # Wake one per pass. The GPU policy rechecks it under the usual PR lock.
    if pending_gpu:
        number = _rotation(pending_gpu, 1, pass_index)[0]
        _append("GITHUB_OUTPUT", f"gpu_pr={number}\n")
    return select_for_pass(
        approved_missing=kinds[True, True],
        approved=kinds[True, False],
        missing=kinds[False, True],
        other=kinds[False, False],
        limit=limit,
        pass_index=pass_index,
    )


def _contexts(node: dict) -> list[dict]:
    commits = node["commits"]["nodes"]
    status = (commits[0]["commit"]["status"] or {}) if commits else {}
    return status.get("contexts", [])


def _misses_a_status(node: dict) -> bool:
    """Only an order for the pass: a PR read wrongly here is still evaluated
    from the PR itself, and the others keep their fixed window."""
    written = {c["context"] for c in _contexts(node)}
    return any(suite.status_context not in written for suite in SUITES)


# ---- evaluate --------------------------------------------------------------


def _old_gate(gh: GitHub, sha: str, suite: Suite) -> str:
    """The old gate's result, shown beside the decision for comparison only:
    when it cannot be read, the report says why and the decision stands."""
    try:
        runs = gh.rest(
            "GET",
            f"repos/{gh.repo}/commits/{sha}/check-runs",
            {"check_name": suite.old_gate_job, "filter": "latest", "per_page": 10},
        )["check_runs"]
    except GitHubError as exc:
        return f"unreadable ({exc})"[:120]
    if not runs:
        return "none"
    latest = max(runs, key=lambda r: r.get("started_at") or "")
    return latest.get("conclusion") or latest.get("status") or "?"


def _current_statuses(gh: GitHub, sha: str) -> dict[str, tuple[str, str]]:
    """The commit's latest Status of each context, every page of them: a
    context missed here would be written again on every pass."""
    statuses = gh.rest_pages(
        f"repos/{gh.repo}/commits/{sha}/status", "statuses", {}, _MAX_CONTEXTS
    )
    return {s["context"]: (s["state"], s["description"] or "") for s in statuses}


def evaluate_pr(
    gh: GitHub, number: int, writer: StatusWriter, report: Report, run_url: str
) -> None:
    state = load_pr(gh, number)
    if state is None:
        print(f"PR #{number} does not exist; nothing to evaluate.")
        return
    pr = state.pr
    current = _current_statuses(gh, pr.head_sha)
    now = time.time()
    notes = "; ".join(state.dependency_notes)
    for suite in SUITES:
        decision = d.decide_without_runs(pr, suite)
        if decision is None:
            decision = d.decide(pr, load_runs(gh, pr, suite), suite, now)
        action = (
            decision.action
            if decision.action == d.ACT_NONE
            else f"{decision.action} {decision.run_id or ''}".strip()
        )
        if decision.status is None:
            report.add(number, suite, "(not written)", "-", action, "-")
            continue
        verdict, description = decision.status
        if notes and verdict != d.SUCCESS:
            description = f"{description} (not holding: {notes})"
        target = (
            f"https://github.com/{gh.repo}/pull/{pr.open_dependencies[0]}"
            if pr.open_dependencies
            else run_url
        )
        result = writer.write(
            pr.head_sha, suite.status_context, current, (verdict, description), target
        )
        report.add(
            number,
            suite,
            f"{verdict}: {description}",
            _old_gate(gh, pr.head_sha, suite),
            action,
            result,
        )


def write_error(gh: GitHub, number: int, writer: StatusWriter, run_url: str) -> None:
    """Make a failed evaluation visible on the PR: error over whatever its
    Statuses said, a success included. A Status stands for an evaluation of
    the PR as it is; when that fails, an earlier success may no longer hold
    (a new dependency, a base change), and transient failures were already
    retried (github_api.py)."""
    pr = gh.rest_optional(f"repos/{gh.repo}/pulls/{number}")
    if pr is None or pr["state"] != "open" or pr["draft"]:
        return
    sha = pr["head"]["sha"]
    current = _current_statuses(gh, sha)
    for suite in SUITES:
        writer.write(
            sha,
            suite.status_context,
            current,
            ("error", "Evaluator error; the next pass retries"),
            run_url,
        )


# ---- commands --------------------------------------------------------------


def _append(path_variable: str, text: str) -> None:
    path = os.environ.get(path_variable)
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(text)


def resolve(gh: GitHub) -> list[int]:
    with open(os.environ["GITHUB_EVENT_PATH"], encoding="utf-8") as handle:
        payload = json.load(handle)
    targets = event_targets(
        gh, os.environ["GITHUB_EVENT_NAME"], payload, os.environ.get("CI_GATE_PR", "")
    )
    if targets is None:
        targets = reconcile_targets(
            gh,
            parse_pass_size(os.environ.get("CI_GATE_MAX_PRS", "")),
            pass_index=int(time.time() // _PASS_PERIOD_S),
        )
    return sorted(set(targets))


def parse_pass_size(text: str) -> int:
    """How many PRs a scheduled pass evaluates: an ASCII number from 3 (a
    slot each for the rotation, an approved PR and a PR missing a Status) to
    the jobs a matrix holds (each PR is a job of the evaluate matrix), or the
    default when unset."""
    if not text.strip():
        return _DEFAULT_MAX_PRS
    if not re.fullmatch(r"[1-9][0-9]*", text.strip()) or not (
        3 <= int(text) <= _MAX_MATRIX_JOBS
    ):
        raise InputError(
            f"CI_GATE_MAX_PRS must be a number from 3 to {_MAX_MATRIX_JOBS}: {text!r}"
        )
    return int(text)


def _run_url(gh: GitHub) -> str:
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    return f"{server}/{gh.repo}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}"


def _writer(gh: GitHub) -> StatusWriter:
    return StatusWriter(gh, dry_run=os.environ.get("CI_GATE_DRY_RUN") == "1")


def evaluate(gh: GitHub, number: int) -> None:
    writer = _writer(gh)
    report = Report()
    evaluate_pr(gh, number, writer, report, _run_url(gh))
    summary = f"## CI evaluator (shadow): PR #{number}\n\nStatuses written: {writer.written}.\n\n{report.render()}\n"
    print(summary)
    _append("GITHUB_STEP_SUMMARY", summary)


def main(argv: list[str]) -> int:
    """`resolve`; `evaluate PR`; `error PR`, which the workflow runs when the
    evaluate step failed, so the failure shows on the PR."""
    gh = GitHub(os.environ["GH_TOKEN"], os.environ["GITHUB_REPOSITORY"])
    command, args = (argv[0], argv[1:]) if argv else ("", [])
    try:
        if command == "resolve" and not args:
            prs = resolve(gh)
            print(f"PRs to evaluate: {prs}")
            _append("GITHUB_OUTPUT", f"prs={json.dumps(prs)}\n")
            return 0
        if command == "evaluate" and len(args) == 1:
            evaluate(gh, parse_pr_number(args[0]))
            return 0
        if command == "error" and len(args) == 1:
            write_error(gh, parse_pr_number(args[0]), _writer(gh), _run_url(gh))
            return 0
    except InputError as exc:
        print(f"::error::{exc}", file=sys.stderr)
        return 1
    print(
        "usage: python3 -m ci_gate.evaluate {resolve | evaluate PR | error PR}",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
