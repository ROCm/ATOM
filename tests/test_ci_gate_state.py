# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""How the gate reads a PR and its runs (ci_gate/state.py), on a fake GitHub."""

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / ".github" / "scripts"))

from ci_gate import decide as d
from ci_gate import fork_gpu
from ci_gate.github_api import GitHubError
from ci_gate.state import load_pr, load_runs
from ci_gate.suites import SUITES

HEAD = "a" * 40
SUITE = SUITES[0]


class FakeGitHub:
    repo = "ROCm/ATOM"
    owner = "ROCm"
    name = "ATOM"

    def __init__(
        self,
        *,
        pr=None,
        files=(),
        deps=None,
        runs=(),
        jobs=None,
        pr_reads=None,
        labels=(),
    ):
        self.pr = pr
        self.labels = [{"name": name} for name in labels]  # the REST list
        # Successive PR reads, for a head that moves while it is read.
        self.pr_reads = list(pr_reads or [])
        self.files = list(files)
        self.deps = deps or {}
        self.runs = list(runs)
        self.jobs = jobs or {}
        self.dependency_queries = 0

    def graphql(self, query, variables):
        if "pullRequest(number" in query:
            node = self.pr_reads.pop(0) if self.pr_reads else self.pr
            return {"repository": {"pullRequest": node}}
        self.dependency_queries += 1
        asked = [int(n) for n in re.findall(r"\bd(\d+):", query)]
        return {"repository": {f"d{n}": self.deps.get(n) for n in asked}}

    def rest_pages(self, path, key, params, limit):
        if path.endswith("/files"):
            return self.files[:limit]
        if path.endswith("/labels"):
            return self.labels[:limit]
        if "/actions/workflows/" in path:
            return self.runs[:limit]
        run_id = int(path.split("/actions/runs/")[1].split("/")[0])
        return self.jobs.get(run_id, [])

    def rest(self, method, path, params=None, body=None):
        if "/attempts/" in path:
            return {
                "triggering_actor": {"login": "someone"},
                "status": "completed",
                "conclusion": "failure",
                "created_at": "2026-11-02T00:00:00Z",
                "run_started_at": "2026-11-02T00:00:00Z",
            }
        raise AssertionError(path)


def pr_node(**changes):
    node = {
        "number": 7,
        "state": "OPEN",
        "isDraft": False,
        "baseRefName": "main",
        "headRefOid": HEAD,
        "title": "x",
        "body": "",
        "reviewDecision": None,
        "changedFiles": 1,
        "headRepository": {"nameWithOwner": "ROCm/ATOM"},
        "labels": {"totalCount": 0, "nodes": []},
        "timelineItems": {"nodes": []},
    }
    node.update(changes)
    return node


def test_gpu_eligibility():
    fork = {"nameWithOwner": "dev/ATOM"}
    for changes in (
        {"baseRefName": "release"},
        {"state": "CLOSED"},
        {"headRepository": None},
        {"headRepository": {"nameWithOwner": "rocm/atom"}},
    ):
        node = pr_node(**{"headRepository": fork, **changes})
        assert fork_gpu.eligible(FakeGitHub(pr=node), 7) is None
    assert fork_gpu.eligible(FakeGitHub(pr=pr_node(headRepository=fork)), 7).number == 7


@pytest.mark.parametrize("reporting", [False, True])
def test_gpu_recheck_sees_same_head_dismissal(monkeypatch, reporting):
    approved = pr_node(
        headRepository={"nameWithOwner": "dev/ATOM"}, reviewDecision="APPROVED"
    )
    gh = FakeGitHub(pr_reads=[approved, dict(approved, reviewDecision=None)])
    monkeypatch.setattr(fork_gpu, "GitHub", lambda *_: gh)
    for key, value in {
        "RECHECK_PR": "7",
        "HEAD_SHA": HEAD,
        "GH_TOKEN": "test",
        "GITHUB_REPOSITORY": gh.repo,
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_RUN_ID": "1",
    }.items():
        monkeypatch.setenv(key, value)
    if reporting:
        monkeypatch.setenv("RESULT", "success")
        monkeypatch.setenv("MERGE_SHA", "merge")
    with pytest.raises(SystemExit, match="Approval no longer valid"):
        fork_gpu.main()


def test_a_missing_pr_is_none():
    assert load_pr(FakeGitHub(pr=None), 7) is None


def test_a_push_while_the_pr_is_read_is_read_again():
    # The files endpoint takes no commit: the list must be the head's it is
    # paired with, so a head that moved in between is read afresh.
    old, new = pr_node(headRefOid="b" * 40), pr_node()
    state = load_pr(FakeGitHub(pr=new, pr_reads=[old, new, new]), 7)
    assert state.pr.head_sha == HEAD


def test_a_head_that_keeps_moving_is_an_error_not_a_guess():
    moving = [pr_node(headRefOid=c * 40) for c in "bcdefg"]
    with pytest.raises(GitHubError):
        load_pr(FakeGitHub(pr=pr_node(), pr_reads=moving), 7)


def test_labels_past_the_first_page_are_read():
    # The label that asks for a suite may be the 101st.
    many = [f"area:{i}" for i in range(100)] + ["ci:vllm"]
    first_page = {"totalCount": 101, "nodes": [{"name": n} for n in many[:100]]}
    gh = FakeGitHub(pr=pr_node(labels=first_page), labels=many)
    assert "ci:vllm" in load_pr(gh, 7).pr.labels


def test_a_base_that_never_changed_bounds_no_run():
    assert load_pr(FakeGitHub(pr=pr_node()), 7).pr.last_base_change_at is None


def test_a_rename_counts_both_paths():
    files = [{"filename": "docs/moved.py", "previous_filename": "atom/moved.py"}]
    state = load_pr(FakeGitHub(pr=pr_node(), files=files), 7)
    assert state.pr.changed.paths == ("atom/moved.py", "docs/moved.py")
    assert state.pr.changed.complete


def test_a_file_list_shorter_than_the_pr_is_incomplete():
    files = [{"filename": "docs/a.md"}]
    state = load_pr(FakeGitHub(pr=pr_node(changedFiles=3001), files=files), 7)
    assert not state.pr.changed.complete


def test_a_dependency_that_is_not_a_pr_here_does_not_hold():
    # A GraphQL NOT_FOUND leaves the field null (github_api.py).
    gh = FakeGitHub(
        pr=pr_node(body="Depends on #8636 and #12"),
        deps={
            8636: None,
            12: {"__typename": "PullRequest", "state": "OPEN", "title": "", "body": ""},
        },
    )
    state = load_pr(gh, 7)
    assert state.pr.open_dependencies == (12,)
    assert state.dependency_notes == ("#8636 is not a PR here",)


@pytest.mark.parametrize(
    "title",
    [
        "fix: decode hang when blocked by KV lock",
        "fix: the hang this was blocked by",  # ends at the keyword
    ],
)
def test_a_declaration_in_the_title_does_not_run_into_the_body(title):
    opened = {"__typename": "PullRequest", "state": "OPEN", "title": "", "body": ""}
    gh = FakeGitHub(
        pr=pr_node(title=title, body="Follow-up to #3800"), deps={3800: opened}
    )
    assert load_pr(gh, 7).pr.open_dependencies == ()


def test_a_declaration_in_either_the_title_or_the_body_holds():
    opened = {"__typename": "PullRequest", "state": "OPEN", "title": "", "body": ""}
    gh = FakeGitHub(
        pr=pr_node(title="Stacked on #12", body="Depends on #13"),
        deps={12: opened, 13: opened},
    )
    assert load_pr(gh, 7).pr.open_dependencies == (12, 13)


def test_a_cycle_is_read_the_same_way():
    # #12's title mentions "blocked by" and its body names this PR: no cycle.
    other = {
        "__typename": "PullRequest",
        "state": "OPEN",
        "title": "fix: hang when blocked by a lock",
        "body": "See #7",
    }
    state = load_pr(FakeGitHub(pr=pr_node(body="Depends on #12"), deps={12: other}), 7)
    assert state.pr.open_dependencies == (12,)


def test_every_declared_dependency_is_checked_however_many():
    merged = {"__typename": "PullRequest", "state": "MERGED", "title": "", "body": ""}
    opened = {**merged, "state": "OPEN"}
    numbers = range(100, 221)  # more than one query holds
    deps = {n: merged for n in numbers} | {220: opened}
    body = "Depends on " + ", ".join(f"#{n}" for n in numbers)
    gh = FakeGitHub(pr=pr_node(body=body), deps=deps)
    state = load_pr(gh, 7)
    # The newest is often the one not merged yet.
    assert state.pr.open_dependencies == (220,)
    assert gh.dependency_queries > 1


def test_a_dependency_cycle_does_not_hold():
    back = {
        "__typename": "PullRequest",
        "state": "OPEN",
        "title": "",
        "body": "Depends on #7",
    }
    state = load_pr(FakeGitHub(pr=pr_node(body="Depends on #12"), deps={12: back}), 7)
    assert state.pr.open_dependencies == ()


def run_item(run_id, event, created="2026-11-02T00:00:00Z", repo="ROCm/ATOM"):
    return {
        "id": run_id,
        "event": event,
        "head_sha": HEAD,
        "head_repository": {"full_name": repo},
        "created_at": created,
        # The latest attempt's start: a re-run's is after the run's creation.
        "run_started_at": "2026-11-02T01:00:00Z",
        "run_attempt": 1,
        "status": "completed",
        "conclusion": "success",
        "triggering_actor": {"login": "a"},
    }


@pytest.mark.parametrize(
    "status, conclusion",
    [("completed", "action_required"), ("action_required", None)],
    ids=["measured", "documented"],
)
def test_a_run_waiting_for_approval_reads_as_such(status, conclusion):
    item = {**run_item(1, "pull_request"), "status": status, "conclusion": conclusion}
    state = load_pr(FakeGitHub(pr=pr_node()), 7)
    (run,) = load_runs(FakeGitHub(runs=[item]), state.pr, SUITE)
    assert run.latest.status == "action_required"


@pytest.mark.parametrize(
    "jobs, definition",
    [
        ([], d.DEFINITION_UNKNOWN),  # cancelled before any job started
        ([{"name": "ATOM Test Gate", "conclusion": "success"}], d.DEFINITION_OLD),
        ([{"name": SUITE.result_job, "conclusion": "success"}], d.DEFINITION_NEW),
    ],
    ids=["no-job", "old-jobs", "new-jobs"],
)
def test_a_runs_definition_is_read_from_its_jobs(jobs, definition):
    state = load_pr(FakeGitHub(pr=pr_node()), 7)
    item = run_item(1, "pull_request")
    (run,) = load_runs(FakeGitHub(runs=[item], jobs={1: jobs}), state.pr, SUITE)
    assert run.definition == definition


@pytest.mark.parametrize("listed_order", [(7, 9), (9, 7)])
def test_every_attempt_of_every_run_is_read_with_its_own_start(listed_order):
    # `gh pr create --label` starts an opened and a labeled run in one second;
    # either may have been re-run. decide() weighs every attempt, in the order
    # the attempts started.
    jobs = [{"name": SUITE.result_job, "conclusion": "success", "status": "x"}]
    items = [{**run_item(n, "pull_request"), "run_attempt": 2} for n in listed_order]
    state = load_pr(FakeGitHub(pr=pr_node()), 7)
    runs = load_runs(FakeGitHub(runs=items, jobs={7: jobs, 9: jobs}), state.pr, SUITE)
    assert sorted(r.run_id for r in runs) == [7, 9]
    for run in runs:
        first, latest = run.attempts
        assert (first.triggering_actor, first.status, first.conclusion) == (
            "someone",
            "completed",
            "failure",
        )
        assert first.jobs == latest.jobs != ()
        assert latest.triggering_actor == "a"
        assert latest.started_at - first.started_at == 3600


def test_only_runs_speaking_for_the_head_are_read():
    runs = [
        run_item(1, "pull_request"),
        run_item(2, "pull_request_review"),
        run_item(3, "workflow_dispatch"),
        run_item(
            4, "pull_request", created="2026-10-01T00:00:00Z"
        ),  # before the base change
        # A fork PR's review run reports the base repository: still its head.
        run_item(5, "pull_request_review", repo="ROCm/ATOM"),
    ]
    state = load_pr(
        FakeGitHub(
            pr=pr_node(timelineItems={"nodes": [{"createdAt": "2026-10-15T00:00:00Z"}]})
        ),
        7,
    )
    read = load_runs(FakeGitHub(runs=runs), state.pr, SUITE)
    assert sorted(r.run_id for r in read) == [1, 2, 5]
    assert {r.event for r in read} == {"pull_request", "pull_request_review"}
