# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Copy a gated WORK dir's report into reports/PR-<pr>/: _collect.py <WORK_DIR> [PR].

It copies what the gate wrote and runs nothing: the gate's own output (WORK/gates.out,
which run_one.sh writes) becomes GATES.txt, so the verdict _publish.py posts is the one
the gate decided, not a second run's.

`_collect.py reviewed <WORK_DIR>` is the other way a run ends well: its head was already
reviewed (run_one.sh reviewed_stop), no agent ran and no verdict was made. It writes
REVIEWED, naming that head, in reports/PR-<pr>/, so _publish.py tells this run from one
that ended with no verdict (a FAIL). It removes an earlier run's verdict.json, which
_publish.py would otherwise post: a verdict, where there is one, is what decides.
"""

import json
import pathlib
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPORTS = HERE / "reports"
# The record of a run that stopped at a head already reviewed.
REVIEWED = "reviewed.json"
VERDICT = "verdict.json"

# What a report is made of. A missing required file is a collection failure; a missing
# optional file is just noted.
REQUIRED = [
    "card.md",
    # The verdict as data, written by _panel.py's gate: _publish.py posts from it, never
    # from card.md's text.
    "verdict.json",
    # What the finder wrote, as data: the card's two fields and Steps 1a, 2, 4, 5 and 6.
    "card.json",
    "steps.json",
    "rules.txt",
    "pr_meta.json",
]
OPTIONAL = [
    # The diff the review read.
    "pr.diff",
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
    """WORK/pr_meta.json, or None."""
    try:
        d = json.loads(
            (pathlib.Path(work) / "pr_meta.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def reviewed(work):
    """reports/PR-<pr>/REVIEWED for a run that stopped at a head already reviewed: the
    PR and the head, from WORK/pr_meta.json; its verdict.json, an earlier run's, gone.
    """
    meta = pr_meta(work) or {}
    pr, head = meta.get("number"), meta.get("headRefOid")
    if not pr or not head:
        sys.exit(
            f"cannot record an already-reviewed head: {work}/pr_meta.json names none"
        )
    out = REPORTS / f"PR-{pr}"
    out.mkdir(parents=True, exist_ok=True)
    (out / VERDICT).unlink(missing_ok=True)
    (out / REVIEWED).write_text(json.dumps({"pr": pr, "head": head}), encoding="utf-8")
    return 0


def main(argv):
    if len(argv) == 2 and argv[0] == "reviewed":
        return reviewed(argv[1])
    if not argv:
        sys.exit("usage: _collect.py <WORK_DIR> [PR_number] | reviewed <WORK_DIR>")
    work = pathlib.Path(argv[0])
    num = (pr_meta(work) or {}).get("number")
    pr = argv[1] if len(argv) > 1 else (str(num) if num else None)
    if not pr:
        sys.exit(
            f"cannot read PR number ({work}/pr_meta.json missing or corrupt); pass it "
            f"explicitly: _collect.py {work} <PR_number>"
        )
    missing = [f for f in REQUIRED if not nonempty(work / f)]
    if missing:
        # Validate before making the dir: a refused collect must not leave an empty dir,
        # or it gets picked up by the report index.
        sys.exit(
            f"refusing to collect: {work} is missing required artifacts "
            f"{', '.join(missing)}.\n{work} is an incomplete WORK dir (fetch likely "
            "failed) -- re-run the review."
        )
    out = REPORTS / f"PR-{pr}"
    out.mkdir(parents=True, exist_ok=True)
    copied = 0
    for f in REQUIRED + OPTIONAL:
        if nonempty(work / f):
            shutil.copy2(work / f, out / f)
            copied += 1
        elif f in OPTIONAL:
            (out / f).unlink(missing_ok=True)
    # GATES.txt is this report's credibility receipt: the gate's own output, as it ran.
    if nonempty(work / "gates.out"):
        shutil.copy2(work / "gates.out", out / "GATES.txt")
    else:
        (out / "GATES.txt").write_text(
            "no gate output was recorded for this report (WORK/gates.out is missing); "
            "do not treat it as a conclusion\n",
            encoding="utf-8",
        )
    print(f"  collected into {out}  ({copied} items)")
    # reports/ is gitignored: a card is published to the PR, not committed to the repo.
    print(
        f"  ↳ not published yet: python3 _publish.py {pr} --post (dry-run without --post)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
