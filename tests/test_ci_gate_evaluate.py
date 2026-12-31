# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The heavy-CI gate's evaluator (ci_gate/evaluate.py, shadow phase) against a
fake GitHub: which PRs an event names, which the scheduled pass picks, what it
writes for one PR, and that it takes no action."""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / ".github" / "scripts"))

from ci_gate import decide as d
from ci_gate import evaluate as ev
from ci_gate.suites import SUITES

ATOM_TEST = SUITES[0]
HEAD = "a" * 40


class FakeGitHub:
    repo = "ROCm/ATOM"
    owner = "ROCm"
    name = "ATOM"

    def __init__(
        self,
        *,
        pr=None,
        files=(),
        runs=None,
        jobs=None,
        statuses=(),
        pages=(),
        pulls=(),
        pr_rest=None,
    ):
        self.pr = pr
        self.files = list(files)
        self.runs = runs or {}  # workflow file -> run items
        self.jobs = jobs or {}  # run id -> job items
        self.statuses = list(statuses)
        self.pages = list(pages)
        self.pulls = list(pulls)
        self.pr_rest = pr_rest
        self.posts: list[tuple[str, dict]] = []
        self.searches: list[str] = []

    def rest(self, method, path, params=None, body=None):
        if method == "POST":
            self.posts.append((path, body))
            return {}
        if path == "search/issues":
            self.searches.append(params["q"])
            return {"items": self.pulls}
        if "/actions/workflows/" in path:
            return {
                "workflow_runs": self.runs.get(
                    path.split("/actions/workflows/")[1].split("/")[0], []
                )
            }
        if path.endswith("/check-runs"):
            return {"check_runs": [{"conclusion": "success", "started_at": "x"}]}
        raise AssertionError(f"unexpected GET {path}")

    def rest_optional(self, path, params=None):
        return self.pr_rest

    def rest_pages(self, path, key, params, limit):
        if path.endswith("/files"):
            return self.files
        if path.endswith("/status"):
            assert key == "statuses"
            return self.statuses[:limit]
        if "/actions/workflows/" in path:
            return self.runs.get(path.split("/actions/workflows/")[1].split("/")[0], [])
        return self.jobs.get(int(path.split("/actions/runs/")[1].split("/")[0]), [])

    def graphql(self, query, variables):
        if "pullRequests(" in query:
            page = self.pages.pop(0)
            # GitHub returns only the fields a query names: one the code reads
            # that the query does not name fails here as it would there.
            for node in page["nodes"]:
                assert all(key in query for key in node), (sorted(node), query)
            return {"repository": {"pullRequests": page}}
        return {"repository": {"pullRequest": self.pr}}


def hours_ago(hours: float) -> str:
    """A GitHub timestamp ``hours`` before now. evaluate_pr decides on the
    wall clock (a run older than decide.RERUN_WINDOW_S is not re-run), so a
    fixed date would change the verdict once it ages past the window."""
    when = datetime.now(timezone.utc) - timedelta(hours=hours)
    return when.strftime("%Y-%m-%dT%H:%M:%SZ")


def pr_node(**changes):
    node = {
        "number": 7,
        "state": "OPEN",
        "isDraft": False,
        "baseRefName": "main",
        "headRefOid": HEAD,
        "createdAt": hours_ago(2),
        "title": "feat: x",
        "body": "",
        "reviewDecision": "APPROVED",
        "changedFiles": 2,
        "headRepository": {"nameWithOwner": "ROCm/ATOM"},
        "labels": {"totalCount": 0, "nodes": []},
        "timelineItems": {"nodes": []},
    }
    node.update(changes)
    return node


# Core and plugin code: every suite but ATOMesh tests it.
FILES = [{"filename": "atom/x.py"}, {"filename": "atom/plugin/common.py"}]


def run_item(run_id, event="pull_request"):
    return {
        "id": run_id,
        "event": event,
        "head_sha": HEAD,
        "head_repository": {"full_name": "ROCm/ATOM"},
        "created_at": hours_ago(1),
        "run_attempt": 1,
        "status": "completed",
        "conclusion": "success",
        "triggering_actor": {"login": "author"},
    }


def job(name, conclusion="success"):
    return {"name": name, "conclusion": conclusion, "status": "completed"}


# ---- input -------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, number",
    [
        ("3862", 3862),
        ("#3862", 3862),
        (" 12 ", 12),
        # The forms a dependency may take (refs.py): one grammar for both.
        ("PR#3862", 3862),
        ("GH-3862", 3862),
    ],
)
def test_pr_numbers_as_people_type_them(text, number):
    assert ev.parse_pr_number(text) == number


@pytest.mark.parametrize(
    "text",
    [
        "",
        "abc",
        "#",
        "0",
        "-3",
        "38 62",
        "²",
        "٣٨",
        "012",
        "#012",
        "2147483648",
        "SPR#5",
        "#12 #13",
        "ROCm/ATOM#12",  # names a repository: not a number alone
    ],
)
def test_anything_else_is_refused(text):
    with pytest.raises(ev.InputError):
        ev.parse_pr_number(text)


# ---- which PRs an event names ----------------------------------------------------


def test_pull_request_target_names_its_pr():
    assert ev.event_targets(
        FakeGitHub(), "pull_request_target", {"pull_request": {"number": 12}}, ""
    ) == [12]


def test_dispatch_names_its_input_or_runs_the_scheduled_pass():
    assert ev.event_targets(FakeGitHub(), "workflow_dispatch", {}, "#34") == [34]
    assert ev.event_targets(FakeGitHub(), "workflow_dispatch", {}, " ") is None
    assert ev.event_targets(FakeGitHub(), "schedule", {}, "") is None
    with pytest.raises(ev.InputError):
        ev.event_targets(FakeGitHub(), "workflow_dispatch", {}, "abc")


def test_relay_run_names_the_pr_in_its_title():
    run = {
        "path": ".github/workflows/ci-review-relay.yaml",
        "display_title": "review-relay #56",
    }
    assert ev.event_targets(
        FakeGitHub(), "workflow_run", {"workflow_run": run}, ""
    ) == [56]
    run["display_title"] = "review-relay #56; rm -rf /"
    assert (
        ev.event_targets(FakeGitHub(), "workflow_run", {"workflow_run": run}, "") == []
    )


@pytest.mark.parametrize(
    "event, traced",
    [
        ("pull_request", True),
        ("pull_request_review", True),
        ("workflow_dispatch", False),
    ],
)
def test_a_suite_run_is_traced_to_prs_only_when_it_speaks_for_one(event, traced):
    # A fork PR's review run reports the base repository and the fork's branch
    # name: only the commit identifies the PR.
    run = {
        "path": ".github/workflows/atom-test.yaml",
        "event": event,
        "head_sha": HEAD,
        "head_branch": "feat",
        "head_repository": {"owner": {"login": "ROCm"}},
    }
    gh = FakeGitHub(pulls=[{"number": 78}])
    assert ev.event_targets(gh, "workflow_run", {"workflow_run": run}, "") == (
        [78] if traced else []
    )
    if traced:
        assert gh.searches == [f"repo:ROCm/ATOM is:pr is:open {HEAD}"]


def test_no_search_without_a_full_commit():
    run = {
        "path": ".github/workflows/atom-test.yaml",
        "event": "pull_request",
        "head_sha": "abc",
    }
    assert (
        ev.event_targets(FakeGitHub(), "workflow_run", {"workflow_run": run}, "") == []
    )


def test_same_named_workflow_that_is_not_a_suite_is_ignored():
    run = {"path": ".github/workflows/atom-mmstar-ci.yaml", "event": "schedule"}
    assert (
        ev.event_targets(FakeGitHub(), "workflow_run", {"workflow_run": run}, "") == []
    )


# ---- the scheduled pass -----------------------------------------------------------


def page_entry(number, suites, draft=False, review_decision=None):
    contexts = [{"context": s.status_context} for s in suites]
    return {
        "number": number,
        "isDraft": draft,
        "reviewDecision": review_decision,
        "commits": {"nodes": [{"commit": {"status": {"contexts": contexts}}}]},
    }


def select(limit, pass_index, approved_missing=(), approved=(), missing=(), other=()):
    return ev.select_for_pass(
        approved_missing=list(approved_missing),
        approved=list(approved),
        missing=list(missing),
        other=list(other),
        limit=limit,
        pass_index=pass_index,
    )


def test_thread_resolution_wakes_pending_gpu_without_push(tmp_path, monkeypatch):
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    node = page_entry(7, ())
    status = {"context": ev.FORK_GPU_CONTEXT, "state": "PENDING"}
    node["commits"]["nodes"][0]["commit"]["status"]["contexts"].append(status)

    def scan():
        page = {"pageInfo": {"hasNextPage": False}, "nodes": [node]}
        ev.reconcile_targets(FakeGitHub(pages=[page]), limit=10, pass_index=0)

    scan()
    assert not output.exists()
    node["reviewDecision"] = "APPROVED"
    scan()
    assert output.read_text() == "gpu_pr=7\n"
    status["state"] = "SUCCESS"
    scan()
    assert output.read_text() == "gpu_pr=7\n"


def test_scheduled_gpu_handoff_rotates_pending_forks(tmp_path, monkeypatch):
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    nodes = [page_entry(n, (), review_decision="APPROVED") for n in (7, 9)]
    for node in nodes:
        contexts = node["commits"]["nodes"][0]["commit"]["status"]["contexts"]
        contexts.append({"context": ev.FORK_GPU_CONTEXT, "state": "PENDING"})
    page = {"pageInfo": {"hasNextPage": False}, "nodes": nodes}
    for index in range(4):
        ev.reconcile_targets(FakeGitHub(pages=[page]), limit=10, pass_index=index)
    assert output.read_text().splitlines() == ["gpu_pr=7", "gpu_pr=9"] * 2


def test_scheduled_pass_takes_approved_then_missing_then_every_other():
    pages = [
        {
            "pageInfo": {"hasNextPage": True, "endCursor": "c1"},
            "nodes": [
                # Whatever a Status says, a lost event may have outdated it.
                page_entry(5, SUITES),
                page_entry(3, SUITES),
                page_entry(9, SUITES[:1]),  # missing the others
                page_entry(2, SUITES, review_decision="APPROVED"),
                page_entry(12, SUITES[:1], review_decision="APPROVED"),
                # GitHub's decision alone counts: null (an approval with a
                # review thread open) is not approved.
                page_entry(11, SUITES),
            ],
        },
        {
            "pageInfo": {"hasNextPage": False, "endCursor": None},
            "nodes": [
                page_entry(8, ()),
                page_entry(4, (), draft=True),
                page_entry(7, (), review_decision="CHANGES_REQUESTED"),
                page_entry(6, (), draft=True, review_decision="APPROVED"),
            ],
        },
    ]
    assert ev.reconcile_targets(FakeGitHub(pages=pages), limit=10, pass_index=0) == [
        2,
        12,
        9,
        8,
        7,
        3,
        5,
        11,
    ]


def test_prs_missing_a_status_come_newest_first_after_the_approved():
    assert select(2, 0, missing=[30, 10, 20]) == [30, 20]
    picked = select(4, 0, missing=[30, 10, 20], other=[5, 6])
    assert picked[:2] == [30, 20] and len(picked) == 4
    picked = select(6, 0, approved=[40, 50], missing=[30, 10, 20], other=[5, 6])
    assert picked == [40, 30, 20, 10, 5, 6]


def test_approved_prs_take_the_slots_no_pr_missing_a_status_takes():
    approved = [41, 42, 43, 44]
    assert select(6, 0, approved=approved, other=[5, 6]) == [41, 42, 43, 44, 5, 6]
    picked = select(6, 1, approved=approved, missing=[30], other=[5, 6])
    assert picked == [42, 30, 43, 44, 5, 6]


def test_each_window_moves_forward_by_its_size():
    assert select(4, 1, other=[1, 2, 3, 4, 5, 6]) == [3, 4]
    assert select(20, 1, approved=range(1, 13), other=range(100, 200))[:5] == [
        6,
        7,
        8,
        9,
        10,
    ]


def test_an_approved_pr_missing_a_status_comes_first_of_those_missing_one():
    picked = select(
        6, 0, approved_missing=[60, 70], approved=[41, 42], missing=[30], other=[5, 6]
    )
    assert picked == [41, 70, 60, 30, 5, 6]
    picked = select(6, 0, approved_missing=[60], missing=[30, 31, 32, 33], other=[5, 6])
    assert picked == [60, 33, 32, 31, 5, 6]
    # Before a newer PR that is not approved.
    assert select(
        3, 0, approved_missing=[10], approved=[40], missing=[30], other=[5]
    ) == [
        40,
        10,
        5,
    ]
    approved = range(2000, 2030)
    for pass_index in range(7):
        picked = select(
            20,
            pass_index,
            approved_missing=[1999],
            approved=approved,
            missing=range(1000, 1050),
            other=range(1, 100),
        )
        assert picked[5] == 1999
        # It takes no slot from the approved PRs' window, which moves as
        # it would without it.
        without = select(
            20,
            pass_index,
            approved=approved,
            missing=range(1000, 1050),
            other=range(1, 100),
        )
        assert picked[:5] == without[:5]


@pytest.mark.parametrize("approved_missing", [(), range(300, 305)])
@pytest.mark.parametrize("limit", [3, 4, 20])
def test_a_pass_of_any_size_takes_every_kind_and_no_more(limit, approved_missing):
    picked = select(
        limit,
        5,
        approved_missing=approved_missing,
        approved=range(200, 230),
        missing=range(1, 40),
        other=range(100, 130),
    )
    assert len(picked) <= limit
    assert any(200 <= p < 230 for p in picked)
    assert any(100 <= p < 130 for p in picked)
    # PRs missing a Status, the approved ones first.
    assert any(p < 40 or p >= 300 for p in picked)


@pytest.mark.parametrize("text, size", [("", 20), ("3", 3), (" 30 ", 30), ("256", 256)])
def test_the_pass_size_is_a_number_of_three_or_more(text, size):
    assert ev.parse_pass_size(text) == size


@pytest.mark.parametrize(
    "text", ["0", "1", "2", "-1", "ten", "01", "２", "257"]  # 257: past a matrix's jobs
)
def test_a_pass_size_too_small_or_not_a_number_is_refused(text):
    with pytest.raises(ev.InputError, match="a number from 3 to 256"):
        ev.parse_pass_size(text)


MISSING_PER_PASS = pytest.mark.parametrize(
    "missing_per_pass",
    [
        lambda p: 0,
        lambda p: 9 if p % 2 == 0 else 19,  # a varying count once skipped some
        lambda p: 50,  # more missing than fit
        lambda p: (p * 7) % 23,
    ],
    ids=["none", "alternating", "flooded", "varying"],
)


@MISSING_PER_PASS
@pytest.mark.parametrize("num_approved", [0, 3, 30])
def test_every_other_pr_is_reached_within_a_bounded_number_of_passes(
    missing_per_pass, num_approved
):
    others = list(range(1, 23))
    approved = list(range(2000, 2000 + num_approved))
    limit = 20
    window = limit // 2
    seen: set[int] = set()
    for pass_index in range(-(-len(others) // window)):
        missing = range(1000, 1000 + missing_per_pass(pass_index))
        picked = select(
            limit, pass_index, approved=approved, missing=missing, other=others
        )
        assert len(picked) <= limit
        seen.update(p for p in picked if p < 1000)
    assert seen == set(others)


@MISSING_PER_PASS
@pytest.mark.parametrize("approved_missing", [(), (1999,)], ids=["", "one-missing"])
@pytest.mark.parametrize(
    "others_per_pass",
    [lambda p: 99, lambda p: 20 if p % 2 == 0 else 0],
    ids=["many-others", "others-come-and-go"],
)
def test_every_approved_pr_is_reached_within_a_bounded_number_of_passes(
    missing_per_pass, approved_missing, others_per_pass
):
    approved = list(range(2000, 2023))
    limit = 20
    # Half the slots the others' half of the pass leaves, however many
    # others there are and however many PRs miss a Status.
    approved_window = (limit - limit // 2) // 2
    seen: set[int] = set()
    for pass_index in range(-(-len(approved) // approved_window)):
        picked = select(
            limit,
            pass_index,
            approved_missing=approved_missing,
            approved=approved,
            missing=range(1000, 1000 + missing_per_pass(pass_index)),
            other=range(1, 1 + others_per_pass(pass_index)),
        )
        assert len(picked) <= limit
        seen.update(p for p in picked if p >= 2000)
    assert seen == set(approved)


# ---- what it writes for one PR ---------------------------------------------------


def test_writer_marks_preview_truncates_and_skips_unchanged():
    gh = FakeGitHub()
    writer = ev.StatusWriter(gh)
    assert writer.write(HEAD, "C", {}, ("pending", "x" * 300), "u") == "written"
    path, body = gh.posts[0]
    assert path == f"repos/ROCm/ATOM/statuses/{HEAD}"
    assert (
        body["description"].startswith(ev.PREVIEW) and len(body["description"]) == 140
    )
    same = {"C": ("pending", body["description"])}
    assert writer.write(HEAD, "C", same, ("pending", "x" * 300), "u") == "unchanged"


def test_dry_run_posts_nothing():
    gh = FakeGitHub()
    assert (
        ev.StatusWriter(gh, dry_run=True).write(HEAD, "C", {}, ("pending", "x"), "u")
        == "dry run: would write"
    )
    assert not gh.posts


def test_evaluation_writes_every_suite_and_takes_no_action():
    gh = FakeGitHub(
        pr=pr_node(),
        files=FILES,
        runs={
            "atom-test.yaml": [run_item(101, "pull_request_review")],
            "atom-sglang-test.yaml": [run_item(202)],
        },
        jobs={
            101: [
                job(ATOM_TEST.old_signal_job),
                job("Accuracy (m1)"),
                job(ATOM_TEST.old_gate_job),
            ],
            202: [job(SUITES[1].not_run_job)],
        },
    )
    report = ev.Report()

    ev.evaluate_pr(gh, 7, ev.StatusWriter(gh), report, "https://run")

    written = {body["context"]: body for _, body in gh.posts}
    assert all(path.endswith(f"/statuses/{HEAD}") for path, _ in gh.posts)  # no re-run
    assert (
        written[ATOM_TEST.status_context]["state"] == "success"
    )  # proved by the approval run
    assert written[SUITES[1].status_context]["description"] == ev.PREVIEW + "Re-running"
    assert any(f"{d.ACT_RERUN} 202" in row for row in report.rows)
    assert (
        written[SUITES[2].status_context]["description"] == ev.PREVIEW + d.PUSH_NEEDED
    )


def test_a_pr_that_does_not_exist_writes_nothing():
    gh = FakeGitHub(pr=None)
    ev.evaluate_pr(gh, 7, ev.StatusWriter(gh), ev.Report(), "u")
    assert not gh.posts


def test_a_failed_evaluation_shows_as_error_over_a_success_too():
    # The success may no longer hold (a dependency added since): a failure
    # to re-evaluate must not leave it standing.
    statuses = [
        {"context": ATOM_TEST.status_context, "state": "success", "description": "ok"}
    ]
    gh = FakeGitHub(
        statuses=statuses,
        pr_rest={"state": "open", "draft": False, "head": {"sha": HEAD}},
    )

    ev.write_error(gh, 7, ev.StatusWriter(gh), "https://run")

    contexts = {body["context"] for _, body in gh.posts}
    assert contexts == {s.status_context for s in SUITES}
    assert all(body["state"] == "error" for _, body in gh.posts)


@pytest.mark.parametrize(
    "pr_rest", [None, {"state": "closed", "draft": False, "head": {"sha": HEAD}}]
)
def test_no_error_is_written_where_no_status_belongs(pr_rest):
    gh = FakeGitHub(pr_rest=pr_rest)
    ev.write_error(gh, 7, ev.StatusWriter(gh), "u")
    assert not gh.posts
