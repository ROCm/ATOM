# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Shared logic for the orchestration layer (_gates.py, _collect.py).

In python rather than shell, for reliability: shell grep/wc/ls can be hijacked by a
function or alias, and a check that silently returns an empty value is more dangerous
than no check -- it makes everything look like it passed.

This does only ops: whether an artifact exists, whether the gate passed, what is
missing. It does not judge whether a finding is correct, nor touch severity -- that is
the review-pr skill's job.
"""

import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent

# What a report is made of. A missing required file is a collection failure; a missing
# optional file is just noted.
REQUIRED = [
    "card.md",
    # The verdict as data, written by _panel.py's gate: _publish.py posts from it, never
    # from card.md's text.
    "verdict.json",
    # What the finder wrote, as data: the card's two fields and Steps 2, 4, 5 and 6.
    "card.json",
    "steps.json",
    "rules.txt",
    "pr_meta.json",
]
OPTIONAL = [
    # Why validation did not run, kept with the report rather than only in the scratch
    # dir: "validation was not applicable" and "validation was required and skipped" are
    # different facts about a PR, and a reader auditing the archive months later cannot
    # tell them apart from the card alone.
    "auto_validation_outcome.txt",
    # The diff the review read.
    "pr.diff",
    # The validator's own report. Kept because a non-PASS verdict is only diagnosable
    # from its findings, and the scratch dir that held it is deleted on a clean run.
    "auto_validation_report.json",
    # Which entrypoint ran each side, and whether the refutation was cross-family.
    # Optional because a run that died before the agents ran has nothing to record.
    "agents.txt",
    # The Scope line fetch.sh recorded and the round it read, beside the card.
    "scope.json",
    # The panel's record: every finder's findings, which finders counted, every seat's
    # vote on each, so a posted, killed or held-back finding can be audited; and the
    # last round's open findings it was checked against.
    "union.jsonl",
    "prior.jsonl",
    "reviews.jsonl",
    "rules.json",
    "panel.json",
    "panel_tally.json",
]


def nonempty(p):
    try:
        return pathlib.Path(p).stat().st_size > 0
    except OSError:
        return False


def pr_meta(work):
    """(number, title) from WORK/pr_meta.json, or (None, None)."""
    try:
        d = json.loads(
            (pathlib.Path(work) / "pr_meta.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return None, None
    num = d.get("number") or d.get("pr")
    title = (d.get("title") or "").replace("\n", " ").strip()
    return num, title


def run_gates(work, seats):
    """Run the gate on the voted card: [(name, exit code, first line, first ten
    lines)]. One gate, _panel.py's: it decides the vote of the seats named, writes
    verdict.json and card.md with the Scope line fetch.sh recorded, and goes red when
    no seat voted or the scope is not whole. Each finder's files were checked when
    `_panel.py union` took them."""
    proc = subprocess.run(
        [sys.executable, str(HERE / "_panel.py"), "gate", str(work), *seats],
        capture_output=True,
        text=True,
        check=False,
    )
    out = (proc.stdout + proc.stderr).strip().split("\n")
    return [("panel", proc.returncode, out[0] or "(no output)", "\n".join(out[:10]))]
