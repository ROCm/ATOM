# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""PR references in text (ci_gate/refs.py), as GitHub writes them."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / ".github" / "scripts"))

from ci_gate.refs import Reference, references


def test_the_three_forms_in_order():
    text = "ROCm/ATOM#1, then #2 and https://github.com/rocm/aiter/pull/3."
    assert references(text) == [
        Reference("ROCm/ATOM", 1),
        Reference(None, 2),
        Reference("rocm/aiter", 3),
    ]


@pytest.mark.parametrize(
    "text, numbers",
    [
        ("PR#12", [12]),  # as people write one
        ("pr #12", [12]),
        ("GH-12", [12]),  # GitHub's other autolinked form
        ("#12/#13", [12, 13]),
        ("#12, #13 and GH-14", [12, 13, 14]),
    ],
)
def test_references_by_number_as_github_links_and_people_write_them(text, numbers):
    assert [r.number for r in references(text)] == numbers
    assert all(r.repo is None for r in references(text))


@pytest.mark.parametrize(
    "text",
    [
        "abc#6",
        "a/b/c#7",
        "##8",
        "#9x",
        "C#",
        "SPR#5",  # PR only as a word of its own
        "XGH-12",
        "foo-GH-3",
        # Past a PR number's range (GraphQL Int): a run id pasted in a body.
        "#19234567890",
        "#2147483648",
        "https://github.com/ROCm/ATOM/pull/99999999999",
    ],
)
def test_not_references(text):
    assert references(text) == []


def test_the_largest_pr_number_is_a_reference():
    assert references("#2147483647") == [Reference(None, 2**31 - 1)]


def test_owner_repo_form_names_another_repository():
    assert references("see path/x#7") == [Reference("path/x", 7)]


def test_repository_names_compare_case_insensitively():
    assert Reference("rocm/atom", 1).is_in("ROCm/ATOM")
    assert Reference(None, 1).is_in("ROCm/ATOM")
    assert not Reference("ROCm/aiter", 1).is_in("ROCm/ATOM")
