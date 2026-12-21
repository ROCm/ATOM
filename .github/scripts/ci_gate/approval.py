# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Whether a PR is approved, for the heavy-CI gate and the evaluator alike.

GitHub's `reviewDecision` is null while a review thread is unresolved and
the ruleset requires resolved threads, even when a writer approved the head:
that is the ruleset's merge condition, not the reviews' verdict. Whether heavy
CI may run depends on the reviews alone, so where GitHub leaves the decision
null the latest review of each writer decides it.

Run from .github/scripts:
  python3 -m ci_gate.approval < pull-request.json
reads a pullRequest node holding REVIEW_FIELDS and prints its decision.
"""

from __future__ import annotations

import json
import sys

# The fields of a GraphQL pullRequest node that review_decision reads.
REVIEW_FIELDS = (
    "reviewDecision "
    "latestOpinionatedReviews(first: 100, writersOnly: true) { nodes { state } }"
)


def review_decision(node: dict) -> str:
    """APPROVED, CHANGES_REQUESTED or REVIEW_REQUIRED: GitHub's decision where
    it gives one; else any writer's latest review requesting changes holds it
    back, and one approving it approves it."""
    if node["reviewDecision"]:
        return node["reviewDecision"]
    states = {review["state"] for review in node["latestOpinionatedReviews"]["nodes"]}
    if "CHANGES_REQUESTED" in states:
        return "CHANGES_REQUESTED"
    if "APPROVED" in states:
        return "APPROVED"
    return "REVIEW_REQUIRED"


if __name__ == "__main__":
    print(review_decision(json.load(sys.stdin)))
