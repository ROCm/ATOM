# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""References to pull requests in text, as GitHub links them (`#N`, `GH-N`,
`owner/repo#N`, `https://github.com/owner/repo/pull/N` or `/issues/N`, which
GitHub redirects to the PR) and as people write them (`PR#N`). Owner and
repository names compare case-insensitively, as GitHub resolves them. A PR
number typed alone (a manual run's input) is one of these forms by number
(`lone_number`): one grammar for both."""

from __future__ import annotations

import re
from dataclasses import dataclass

_NAME = r"[A-Za-z0-9_.-]+"
MAX_PR_NUMBER = 2**31 - 1  # a PR number is a GraphQL Int


# A reference to this repository by number as GitHub links one (`#N`,
# `GH-N`) or as people write one (`PR#N`); never inside a word (`C#`,
# `abc#6`) or after another `#` (a heading's `##8`).
_BARE = (
    r"(?<![\w#])(?:PR ?)?#(?P<bare_number>[0-9]+)|(?<![\w-])GH-(?P<gh_number>[0-9]+)"
)
# owner/repo#N may not start inside a word, a path or another reference.
_REFERENCE = re.compile(
    rf"(?:https?://github\.com/(?P<url_repo>{_NAME}/{_NAME})/(?:pull|issues)/(?P<url_number>[0-9]+)"
    rf"|(?<![\w./-])(?P<slug_repo>{_NAME}/{_NAME})#(?P<slug_number>[0-9]+)"
    rf"|{_BARE})"
    r"(?!\w)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Reference:
    repo: str | None  # None: a bare #N, which means this repository
    number: int

    def is_in(self, repo: str) -> bool:
        return self.repo is None or self.repo.lower() == repo.lower()


def lone_number(text: str) -> int | None:
    """The PR number a text is, alone, as a person types one: `3862` or any
    reference to this repository by number (`#3862`, `PR#3862`, `GH-3862`),
    in ASCII digits with no leading zero; None for anything else."""
    text = text.strip()
    match = _REFERENCE.fullmatch(text)
    digits = (
        text
        if re.fullmatch(r"[0-9]+", text)
        else (match and (match["bare_number"] or match["gh_number"])) or ""
    )
    if not digits or digits.startswith("0") or int(digits) > MAX_PR_NUMBER:
        return None
    return int(digits)


def references(text: str) -> list[Reference]:
    """Every reference in `text`, in order. A number past what a PR number
    can be (GitHub's GraphQL Int, 32 bits) is not one: `#19234567890` is a
    run id pasted beside the text."""
    found = []
    for match in _REFERENCE.finditer(text):
        groups = match.groupdict()
        if groups["url_number"]:
            ref = Reference(groups["url_repo"], int(groups["url_number"]))
        elif groups["slug_number"]:
            ref = Reference(groups["slug_repo"], int(groups["slug_number"]))
        else:
            ref = Reference(None, int(groups["bare_number"] or groups["gh_number"]))
        if ref.number <= MAX_PR_NUMBER:
            found.append(ref)
    return found
