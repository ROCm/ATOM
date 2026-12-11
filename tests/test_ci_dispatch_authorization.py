# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Only maintainers may manually run a workflow that reaches a self-hosted
runner. What an unauthorized manual run could do is take a self-hosted runner,
write with its token or use a secret, so in every such workflow, a manual run
whose authorization fails must run no job but on a GitHub-hosted runner, and
each either starts with the canonical authorization step
(.github/scripts/authorize_dispatch_step.yaml), failing there, or holds
neither a writing token nor a secret. Checked as that property, by GitHub's
rules for when a job runs (github_job_conditions.py), so no workflow or job
can be added without it."""

import re
from functools import cache
from pathlib import Path

import pytest
import yaml
from github_job_conditions import UNKNOWN, runner, simulate

REPO = Path(__file__).resolve().parent.parent
WORKFLOWS = REPO / ".github" / "workflows"
STEP = yaml.safe_load(
    (REPO / ".github" / "scripts" / "authorize_dispatch_step.yaml").read_text()
)
# The repository's default workflow permissions (measured): write.
DEFAULT_PERMISSIONS = "write-all"
_STATUS_FUNCTION = re.compile(r"\b(?:always|failure|cancelled)\s*\(")
_SECRET = re.compile(r"\bsecrets\.(?!GITHUB_TOKEN\b)\w+")


@cache
def _workflow(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _triggers(workflow: dict) -> dict:
    on = workflow.get(True, workflow.get("on")) or {}
    return (
        {on: None}
        if isinstance(on, str)
        else on if isinstance(on, dict) else dict.fromkeys(on)
    )


# GitHub's own Linux runner labels; anything else (`ubuntu-gpu`, a group, an
# expression left unknown) may be self-hosted.
_HOSTED_LABEL = re.compile(r"ubuntu-(?:latest|\d{2}\.\d{2})(?:-arm)?")


def _github_hosted(runs_on) -> bool:
    return isinstance(runs_on, str) and bool(_HOSTED_LABEL.fullmatch(runs_on))


@cache
def _reaches_self_hosted(name: str) -> bool:
    """Whether a job of the workflow, or of a local workflow it calls, may run
    on a runner that is not GitHub-hosted (an expression counts as one)."""
    for job in _workflow(name)["jobs"].values():
        uses = job.get("uses", "")
        if uses.startswith("./.github/workflows/"):
            if _reaches_self_hosted(uses.rsplit("/", 1)[1]):
                return True
        elif not _github_hosted(job.get("runs-on")):
            return True
    return False


def _guarded_workflows() -> list[str]:
    names = sorted(p.name for p in WORKFLOWS.glob("*.y*ml"))
    return [
        n
        for n in names
        if "workflow_dispatch" in _triggers(_workflow(n)) and _reaches_self_hosted(n)
    ]


def _authorizes_first(job: dict) -> bool:
    """Whether the job does nothing but fail when the authorization fails:
    on a GitHub-hosted runner, the step first, and no later step that runs
    past a failure."""
    steps = job.get("steps") or []
    return (
        _github_hosted(job.get("runs-on"))
        and bool(steps)
        and steps[0] == STEP
        and not any(_STATUS_FUNCTION.search(str(s.get("if", ""))) for s in steps[1:])
    )


def _has_power(job: dict, workflow: dict) -> bool:
    """Whether the job can act beyond reading: a token that writes, or a
    secret (a registry, a dashboard, a model hub)."""
    permissions = job.get(
        "permissions", workflow.get("permissions", DEFAULT_PERMISSIONS)
    )
    if isinstance(permissions, str):
        writes = permissions == "write-all"
    else:
        writes = any(level == "write" for level in (permissions or {}).values())
    return writes or bool(_SECRET.search(yaml.safe_dump(job)))


def _harm_in_unauthorized_run(workflow: dict) -> dict[str, str]:
    """The jobs that may run in a manual run whose authorization fails and
    could take a self-hosted runner or write, each with how."""
    outcome = simulate(workflow, "workflow_dispatch", _authorizes_first)
    outcomes = {job_id: result for job_id, (_, result) in outcome.items()}
    harm = {}
    for job_id, (runs, _) in outcome.items():
        if runs is False:
            continue
        job = workflow["jobs"][job_id]
        if "uses" in job:
            harm[job_id] = "calls a workflow"
        elif not _github_hosted(runner(job, "workflow_dispatch", outcomes)):
            harm[job_id] = "may take a self-hosted runner"
        elif not _authorizes_first(job) and _has_power(job, workflow):
            harm[job_id] = "can write or use secrets"
    return harm


@pytest.mark.parametrize("name", _guarded_workflows())
def test_an_unauthorized_manual_run_takes_no_runner_and_writes_nothing(name):
    harm = _harm_in_unauthorized_run(_workflow(name))
    assert not harm, (
        f"{name}: these jobs run when the authorization fails: {harm}. Start "
        "them with the authorization step on a GitHub-hosted runner, make them "
        "need a job's success, or drop their write permissions"
    )


def test_the_guarded_set_is_not_empty():
    # A broken detector would make the test above vacuous.
    guarded = set(_guarded_workflows())
    assert {"atom-test.yaml", "atom-release.yaml"} <= guarded
    # Every job on a GitHub-hosted runner (#3849): nothing to guard.
    assert "atomrl-unit-tests.yaml" not in guarded


def test_the_model_finds_each_way_past_a_failed_authorization():
    # Guards the property test against a model that finds nothing.
    hosted = {"runs-on": "ubuntu-latest"}
    workflow = {
        "jobs": {
            "authorize": {**hosted, "steps": [STEP]},
            "gpu": {"needs": "authorize", "runs-on": "gpu"},
            "report": {**hosted, "needs": ["gpu"], "if": "always()"},
            "upload": {
                **hosted,
                "needs": ["gpu"],
                "if": "always() && (github.event_name == 'schedule' || inputs.up)",
            },
            "after": {
                **hosted,
                "needs": ["gpu"],
                "if": "always() && needs.gpu.result == 'success'",
            },
            "on_output": {
                "needs": ["authorize"],
                "if": "always() && needs.authorize.outputs.go == 'true'",
                "runs-on": "gpu",
            },
            "push_only": {
                "needs": ["gpu"],
                "if": "always() && github.event_name == 'push'",
                "runs-on": "gpu",
            },
            "picked": {
                "needs": ["authorize"],
                "if": "always()",
                "runs-on": "${{ needs.authorize.outputs.big == 'true' && 'gpu' || 'ubuntu-latest' }}",
                "permissions": {"contents": "read"},
            },
            "read_only": {
                **hosted,
                "needs": ["gpu"],
                "if": "always()",
                "permissions": {},
            },
            "with_secret": {
                **hosted,
                "needs": ["gpu"],
                "if": "always()",
                "permissions": {},
                "steps": [{"run": "login", "env": {"T": "${{ secrets.HF }}"}}],
            },
            "lookalike_label": {
                "needs": ["gpu"],
                "if": "always()",
                "runs-on": "ubuntu-gpu",
            },
        }
    }
    assert _harm_in_unauthorized_run(workflow) == {
        "report": "can write or use secrets",  # the repository default
        "upload": "can write or use secrets",  # the input is unknown
        "with_secret": "can write or use secrets",
        "lookalike_label": "may take a self-hosted runner",
    }
    assert (
        simulate(workflow, "workflow_dispatch", _authorizes_first)["upload"][0]
        is UNKNOWN
    )


@pytest.mark.parametrize(
    "authorize",
    [
        # A job that continues on error reads as a success downstream.
        {"runs-on": "ubuntu-latest", "steps": [STEP], "continue-on-error": True},
        # A later step that runs past a failure acts after all.
        {
            "runs-on": "ubuntu-latest",
            "steps": [STEP, {"if": "always()", "run": "deploy"}],
        },
    ],
    ids=["continue-on-error", "step-past-failure"],
)
def test_an_authorization_that_does_not_stop_the_run_is_found(authorize):
    workflow = {
        "jobs": {
            "authorize": authorize,
            "gpu": {"needs": "authorize", "runs-on": "gpu"},
        }
    }
    assert _harm_in_unauthorized_run(workflow).get("gpu") == (
        "may take a self-hosted runner"
    )
