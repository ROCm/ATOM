# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The GitHub expression model the dispatch authorization and relevance
checks rest on (github_job_conditions.py), against GitHub's rules."""

import pytest
from github_job_conditions import UNKNOWN, evaluate


class _Known:
    """A run where only the event is known."""

    def lookup(self, name):
        return "workflow_dispatch" if name == "github.event_name" else UNKNOWN

    def call(self, name, args):
        return {"always": True, "cancelled": False}.get(name, UNKNOWN)


@pytest.mark.parametrize(
    "expression, value",
    [
        # `!` binds tighter than a comparison: (!'') == true.
        ("!'' == true", True),
        ("!('' == true)", UNKNOWN),  # a string against a bool: not modelled
        # Comparisons bind tighter than &&, && tighter than ||.
        (
            "github.event_name == 'push' || github.event_name == 'workflow_dispatch'",
            True,
        ),
        ("false && true || true", True),
        ("true || false && false", True),
        # && and || give an operand; an unknown one stays unknown unless the
        # other settles the truth.
        ("inputs.x && false", False),
        ("inputs.x || true", UNKNOWN),
        ("!cancelled() && inputs.x", UNKNOWN),
        # Strings compare case-insensitively.
        ("github.event_name == 'WORKFLOW_DISPATCH'", True),
        ("${{ always() }}", True),
    ],
)
def test_expressions_evaluate_by_githubs_rules(expression, value):
    assert evaluate(expression, _Known()) == value
