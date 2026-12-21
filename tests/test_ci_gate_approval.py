# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ci_gate/approval.py: whether a PR is approved, for the heavy-CI gate and
the evaluator, where GitHub leaves its review decision null."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / ".github" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from ci_gate.approval import review_decision


def node(decision, *writer_reviews):
    return {
        "reviewDecision": decision,
        "latestOpinionatedReviews": {"nodes": [{"state": s} for s in writer_reviews]},
    }


@pytest.mark.parametrize(
    "decision", ["APPROVED", "CHANGES_REQUESTED", "REVIEW_REQUIRED"]
)
def test_githubs_decision_stands_where_it_gives_one(decision):
    # Even where the writers' reviews would read otherwise.
    assert review_decision(node(decision, "APPROVED", "CHANGES_REQUESTED")) == decision


@pytest.mark.parametrize(
    "writer_reviews, decision",
    [
        (("APPROVED",), "APPROVED"),
        (("APPROVED", "APPROVED"), "APPROVED"),
        (("APPROVED", "CHANGES_REQUESTED"), "CHANGES_REQUESTED"),
        (("CHANGES_REQUESTED",), "CHANGES_REQUESTED"),
        ((), "REVIEW_REQUIRED"),
    ],
)
def test_a_null_decision_is_read_from_the_writers_latest_reviews(
    writer_reviews, decision
):
    # GitHub leaves it null while a review thread is unresolved.
    assert review_decision(node(None, *writer_reviews)) == decision


def test_the_module_prints_the_decision_of_the_node_on_stdin():
    printed = subprocess.run(
        [sys.executable, "-m", "ci_gate.approval"],
        input=json.dumps(node(None, "APPROVED")),
        capture_output=True,
        text=True,
        check=True,
        cwd=SCRIPTS,
    ).stdout
    assert printed == "APPROVED\n"
