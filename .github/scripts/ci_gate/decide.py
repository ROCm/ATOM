# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The heavy-CI decision for one PR and suite: pure functions over the PR's
current state and its runs. The evaluator writes the Status from it; the
executor's plan job (after cutover) takes only the plan.

Two steps: whether the gate applies to the PR at all (`decide` returns no
Status for a closed PR or a draft), then the gate's verdict.

Invariant I1: a Status is success only when a run that speaks for the PR's
head (`speaks_for`) proved heavy CI passed on it merged into main, or the
PR does not require the suite (`requires_suite`).
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass

from .suites import PRODUCT_DIRS, Suite

MAX_ATTEMPTS = 50
RERUN_WINDOW_S = 30 * 24 * 3600

# Runs of a PR's own code: a manual dispatch may use other inputs, and
# schedule / push runs test a branch, so none of them speaks for a PR.
PR_EVENTS = frozenset({"pull_request", "pull_request_review"})

PENDING = "pending"
SUCCESS = "success"
FAILURE = "failure"

PLAN_HEAVY = "heavy"
PLAN_SMOKE = "smoke"
PLAN_NONE = "none"

ACT_NONE = "none"
ACT_RERUN = "rerun"
ACT_CANCEL_ALL = "cancel_all_runs"
ACT_HOLD = "dependency_hold"

WAITING_BASE = "Waiting: base is"
WAITING_APPROVAL = "Waiting for approval or a ci label"
WAITING_FORK_APPROVAL = "Waiting for a maintainer to approve the fork run"
BLOCKED = "⛔ BLOCKED by unmerged"
RUNNING = "Running"
PUSH_NEEDED = "No valid CI run on this commit: push to start one"
RERUN_OR_PUSH = "Authorized; re-run the workflow from the Actions tab, or push"
CI_REVIEW_NEEDED = (
    "Passed, but this PR changes its own CI definition: needs an approved review"
)
STALE_MERGE = (
    "No valid CI run on this commit (merge commit not against main): push to start one"
)

_ACTIVE = ("queued", "in_progress")


@dataclass(frozen=True)
class ChangedPaths:
    """Every path a PR adds, removes or renames from / to. Incomplete when
    the file list was cut short: then nothing can be ruled out."""

    paths: tuple[str, ...]
    complete: bool


@dataclass(frozen=True)
class Job:
    name: str
    conclusion: str  # success | failure | skipped | cancelled | ...


@dataclass(frozen=True)
class Attempt:
    number: int
    triggering_actor: str
    status: str  # queued | in_progress | completed | action_required | ...
    jobs: tuple[Job, ...] = ()
    conclusion: str = ""  # of a completed attempt: success | failure | cancelled | ...
    started_at: float = 0.0  # its own start (a re-run starts after its run)

    def job(self, name: str) -> Job | None:
        return next((j for j in self.jobs if j.name == name), None)


@dataclass(frozen=True)
class Run:
    run_id: int
    event: str
    head_sha: str
    created_at: float
    attempts: tuple[Attempt, ...]
    definition: str  # DEFINITION_OLD / _NEW / _UNKNOWN (run_definition)

    @property
    def latest(self) -> Attempt:
        return self.attempts[-1]


# Which workflow a run ran, as far as its jobs tell. Nothing else says: a PR
# run's definition is its merge commit's, which no run field records.
DEFINITION_NEW = "new"  # one of this design's aggregate jobs
DEFINITION_OLD = "old"  # jobs, none of them: the pre-cutover workflow
DEFINITION_UNKNOWN = "unknown"  # no job (cancelled before any started)


def run_definition(job_names, suite: Suite) -> str:
    """The definition a run's jobs (of all its attempts) show."""
    names = set(job_names)
    if names & {suite.result_job, suite.not_run_job, suite.stale_merge_job}:
        return DEFINITION_NEW
    return DEFINITION_OLD if names else DEFINITION_UNKNOWN


@dataclass(frozen=True)
class PullRequest:
    number: int
    is_open: bool
    draft: bool
    base_ref: str
    head_sha: str
    head_repo: str
    base_repo: str
    labels: frozenset[str]
    review_decision: str
    changed: ChangedPaths
    last_base_change_at: float | None  # None: the base never changed
    open_dependencies: tuple[int, ...]


@dataclass(frozen=True)
class Decision:
    status: tuple[str, str] | None  # (state, description); None: write nothing
    plan: str
    action: str = ACT_NONE
    run_id: int | None = None


def speaks_for(pr: PullRequest, event: str, head_sha: str, created_at: float) -> bool:
    """Whether a run tested the PR's current head as the PR: a PR event, of
    the head commit (a commit is its content, whichever repository a run
    reports: a fork PR's review runs report the base repository), and, when
    the base changed, created after the last change (an earlier run's merge
    commit may be against the old base; a run in the same second may be
    too)."""
    return (
        event in PR_EVENTS
        and head_sha == pr.head_sha
        and (pr.last_base_change_at is None or created_at > pr.last_base_change_at)
    )


def attempt_order(run: Run, attempt: Attempt) -> tuple[float, int, int]:
    """Attempts' order in time, oldest first: by their own start, a re-run's
    after its run's creation; then by run id and number (GitHub's times are
    to the second; a later run has a larger id)."""
    return (attempt.started_at, run.run_id, attempt.number)


def decide(
    pr: PullRequest, runs: tuple[Run, ...], suite: Suite, now: float
) -> Decision:
    without_runs = decide_without_runs(pr, suite)
    if without_runs is not None:
        return without_runs
    return _verdict_from_runs(pr, runs, suite, now)


def decide_without_runs(pr: PullRequest, suite: Suite) -> Decision | None:
    """The decision when the PR alone settles it; None when it rests on the
    runs (the caller then reads them)."""
    if not pr.is_open:
        return Decision(None, PLAN_NONE, ACT_CANCEL_ALL)
    if pr.draft:
        return Decision(None, PLAN_NONE)
    if pr.base_ref != "main":
        return Decision((PENDING, f"{WAITING_BASE} {pr.base_ref}"), PLAN_NONE)
    if pr.open_dependencies:
        deps = " ".join(f"#{n}" for n in pr.open_dependencies)
        return Decision((PENDING, f"{BLOCKED} {deps}"), PLAN_NONE, ACT_HOLD)
    if not requires_suite(pr, suite):
        return Decision((SUCCESS, "Not required for this change"), PLAN_NONE)
    return None


def requires_suite(pr: PullRequest, suite: Suite) -> bool:
    """Whether the PR needs the suite's pass: its change may affect what the
    suite tests, or it carries a label of the suite, which asks for the suite
    whatever the change (a core change the plugin suites leave to main)."""
    return bool(pr.labels & suite.labels) or needs_suite(pr.changed, suite)


def _verdict_from_runs(
    pr: PullRequest, runs: tuple[Run, ...], suite: Suite, now: float
) -> Decision:
    # Every attempt of every run that speaks for the head is evidence, in the
    # order the attempts started (attempt_order: a re-run of an older run is
    # later than a newer run's first attempt). One that proves something is
    # never hidden by a later one that proves nothing (a re-run still going or
    # cancelled, a comment review's run, a no-op label's): a pass anywhere
    # proves the head; any attempt still going or waiting for a fork approval
    # may yet; else the latest failure decides, and the latest smoke test
    # that ran.
    judged = sorted(
        (
            (run, attempt, evidence(attempt, run.definition, suite))
            for run in runs
            if speaks_for(pr, run.event, run.head_sha, run.created_at)
            for attempt in run.attempts
        ),
        key=lambda entry: attempt_order(entry[0], entry[1]),
    )
    passed = next((run for run, _, ev in judged if ev.kind == PASS), None)
    if passed is not None:
        if (
            changes_ci_definition(pr.changed, suite)
            and pr.review_decision != "APPROVED"
        ):
            # The run that passed ran this PR's own CI definition.
            return Decision((PENDING, CI_REVIEW_NEEDED), PLAN_NONE)
        return Decision((SUCCESS, f"Passed (run {passed.run_id})"), PLAN_NONE)

    authorized = is_authorized(pr, suite)
    plan = PLAN_HEAVY if authorized else PLAN_SMOKE
    running = [run for run, _, ev in judged if ev.reason == RUNNING_REASON]
    if authorized and running:
        return Decision((PENDING, f"{RUNNING} (run {running[-1].run_id})"), PLAN_HEAVY)
    if authorized and any(ev.reason == APPROVAL_REASON for _, _, ev in judged):
        return Decision((PENDING, WAITING_FORK_APPROVAL), PLAN_HEAVY)
    failed = [run for run, _, ev in judged if ev.kind == FAIL]
    if failed:
        return Decision((FAILURE, f"Failed (run {failed[-1].run_id})"), plan)
    if authorized:
        # What moves it on is a re-run of the run whose attempt came last (it
        # is that run's latest), or a push.
        latest, _, latest_evidence = judged[-1] if judged else (None, None, NO_RUN)
        return _authorized(pr, latest, latest_evidence, now)
    smoked = [attempt for _, attempt, _ in judged if _smoke_conclusion(attempt, suite)]
    if smoked and _smoke_conclusion(smoked[-1], suite) == "failure":
        return Decision((FAILURE, "Smoke test failed"), PLAN_SMOKE)
    return Decision((PENDING, WAITING_APPROVAL), PLAN_SMOKE)


def is_authorized(pr: PullRequest, suite: Suite | None = None) -> bool:
    """A job without a suite label requires the repository approval decision."""
    return pr.review_decision == "APPROVED" or (
        suite is not None and bool(pr.labels & suite.labels)
    )


def _authorized(
    pr: PullRequest, latest: Run | None, ev: Evidence, now: float
) -> Decision:
    """An authorized PR without a verdict: why, and what moves it on."""
    if latest is None:
        return Decision((PENDING, PUSH_NEEDED), PLAN_HEAVY)
    if ev.reason == STALE_MERGE_REASON:
        # A re-run keeps the run's merge commit: only a push helps.
        return Decision((PENDING, STALE_MERGE), PLAN_HEAVY)
    if latest.definition != DEFINITION_NEW:
        # A pre-cutover run re-runs its own gate, which can still run heavy
        # CI; never re-run automatically a run that is, or may be, one.
        return Decision((PENDING, RERUN_OR_PUSH), PLAN_HEAVY)
    if _can_rerun(pr, latest, now):
        return Decision((PENDING, "Re-running"), PLAN_HEAVY, ACT_RERUN, latest.run_id)
    return Decision((PENDING, RERUN_OR_PUSH), PLAN_HEAVY)


@dataclass(frozen=True)
class Evidence:
    """What one attempt of a run proves about heavy CI on its commit: PASS,
    FAIL, or NONE with the reason it proves nothing."""

    kind: str
    reason: str = ""


PASS = "pass"
FAIL = "fail"
NONE = "none"
RUNNING_REASON = "running"
APPROVAL_REASON = "waiting for fork approval"
CANCELLED_REASON = "cancelled"
NOT_RUN_REASON = "heavy CI not run"
STALE_MERGE_REASON = "merge commit not against main"
NO_RUN = Evidence(NONE, "no run")


def evidence(attempt: Attempt, definition: str, suite: Suite) -> Evidence:
    """What one attempt proves. Only a job that ended in success or failure
    proves anything; one skipped, cancelled or absent proves nothing."""
    if attempt.status in _ACTIVE:
        return Evidence(NONE, RUNNING_REASON)
    if attempt.status == "action_required":
        return Evidence(NONE, APPROVAL_REASON)
    if attempt.conclusion == "cancelled":
        # A cancelled attempt's jobs fail on their cancelled needs.
        return Evidence(NONE, CANCELLED_REASON)
    if definition == DEFINITION_OLD:
        return _old_definition_evidence(attempt, suite)
    verdict = _verdict(attempt.job(suite.result_job))
    if verdict is not None:
        return Evidence(verdict)
    if attempt.job(suite.stale_merge_job) is not None:
        return Evidence(NONE, STALE_MERGE_REASON)
    return Evidence(NONE, NOT_RUN_REASON)


def _verdict(job: Job | None) -> str | None:
    """PASS or FAIL as a job ended; None when it proves neither."""
    conclusion = job.conclusion if job is not None else ""
    return {"success": PASS, "failure": FAIL}.get(conclusion)


def _old_definition_evidence(attempt: Attempt, suite: Suite) -> Evidence:
    """A pre-cutover attempt, read as its own gate read it: heavy CI was
    required when the gate opened (its signal job ran), and the gate job's
    end is the verdict."""
    if _verdict(attempt.job(suite.old_signal_job)) is None:
        return Evidence(NONE, NOT_RUN_REASON)
    verdict = _verdict(attempt.job(suite.old_gate_job))
    return Evidence(verdict) if verdict is not None else Evidence(NONE, NOT_RUN_REASON)


def changes_ci_definition(changed: ChangedPaths, suite: Suite) -> bool:
    """Whether the PR may change how the suite's run tests it, not only what
    it tests: a path of the suite's run definition (`ci_definition_globs`:
    its workflow, the actions, scripts, Dockerfiles and data it uses, how the
    product is installed) outside the product code. Whether such a change asks
    for the suite is another matter (`needs_suite`). An incomplete file list
    may."""
    return not changed.complete or any(
        not path.startswith(PRODUCT_DIRS)
        and any(_path_matches(g, path) for g in suite.ci_definition_globs)
        for path in changed.paths
    )


def _smoke_conclusion(attempt: Attempt, suite: Suite) -> str:
    """The attempt's smoke test outcome, "success" or "failure"; "" when it
    did not run one to an end."""
    if suite.smoke_job is None or attempt.status != "completed":
        return ""
    smoke = attempt.job(suite.smoke_job)
    conclusion = smoke.conclusion if smoke is not None else ""
    return conclusion if conclusion in ("success", "failure") else ""


def _can_rerun(pr: PullRequest, run: Run, now: float) -> bool:
    """A run is re-run automatically at most once: not if any re-run of it
    (an attempt after the first, which its event started) was started by an
    automation account, whichever one writes for the gate."""
    return (
        pr.head_repo == pr.base_repo
        and run.latest.number < MAX_ATTEMPTS
        and now - run.created_at < RERUN_WINDOW_S
        and not any(_is_automation(a.triggering_actor) for a in run.attempts[1:])
    )


def _is_automation(login: str) -> bool:
    """A GitHub App or Actions account: GitHub names them `<name>[bot]`."""
    return login.endswith("[bot]")


def _path_matches(pattern: str, path: str) -> bool:
    # The old ci-gate's matching (check_heavy_ci_gate.sh), kept as is.
    if pattern == "**/*.md":
        return path.endswith(".md")
    if pattern.endswith("/**"):
        prefix = pattern[:-3].rstrip("/")
        return path == prefix or path.startswith(prefix + "/")
    return fnmatch.fnmatchcase(path, pattern)


def needs_suite(changed: ChangedPaths, suite: Suite) -> bool:
    """Whether the change may affect what the suite tests: true unless every
    path is known and none is one the suite tests."""
    if not changed.complete:
        return True
    return any(_relevant_to(path, suite) for path in changed.paths)


def _relevant_to(path: str, suite: Suite) -> bool:
    return (
        not suite.include_globs
        or any(_path_matches(g, path) for g in suite.include_globs)
    ) and not any(_path_matches(g, path) for g in suite.ignore_globs)


def plan_for_executor(
    decision: Decision, event_base_ref: str, event_draft: bool, merge_base_in_main: bool
) -> str:
    """The executor's plan: the decision's plan, refused when the run's own
    event or merge commit is not a commit against main."""
    if event_draft or event_base_ref != "main" or not merge_base_in_main:
        return PLAN_NONE
    return decision.plan


def result_job_name(suite: Suite, plan: str, merge_base_in_main: bool) -> str:
    """The executor's aggregate job name: the only record, per attempt, of
    whether it set out to prove heavy CI."""
    if plan == PLAN_HEAVY:
        return suite.result_job
    return suite.not_run_job if merge_base_in_main else suite.stale_merge_job
