# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Copy a gated WORK dir's report into reports/PR-<pr>/: _collect.py <WORK_DIR> [PR].

It copies what the gate wrote and runs nothing: the gate's own output (WORK/gates.out,
which run_one.sh tees) becomes GATES.txt, so the verdict _publish.py posts is the one
the gate decided, not a second run's.
"""

import pathlib
import shutil
import sys

import _lib

HERE = pathlib.Path(__file__).resolve().parent
if len(sys.argv) < 2:
    sys.exit("usage: _collect.py <WORK_DIR> [PR_number]")
W = pathlib.Path(sys.argv[1])
num, _ = _lib.pr_meta(W)
pr = sys.argv[2] if len(sys.argv) > 2 else (str(num) if num else None)
if not pr:
    sys.exit(
        f"cannot read PR number ({W}/pr_meta.json missing or corrupt); pass it "
        f"explicitly: _collect.py {W} <PR_number>"
    )

missing = [f for f in _lib.REQUIRED if not _lib.nonempty(W / f)]
if missing:
    # Validate before making the dir: a refused collect must not leave an empty dir, or it
    # gets picked up by the report index.
    sys.exit(
        f"refusing to collect: {W} is missing required artifacts {', '.join(missing)}.\n"
        f"{W} is an incomplete WORK dir (fetch likely failed) -- re-run the review."
    )

D = HERE / "reports" / f"PR-{pr}"
D.mkdir(parents=True, exist_ok=True)
copied = 0
for f in _lib.REQUIRED + _lib.OPTIONAL:
    if _lib.nonempty(W / f):
        shutil.copy2(W / f, D / f)
        copied += 1
    elif f in _lib.OPTIONAL:
        (D / f).unlink(missing_ok=True)
# GATES.txt is this report's credibility receipt: the gate's own output, as it ran.
if _lib.nonempty(W / "gates.out"):
    shutil.copy2(W / "gates.out", D / "GATES.txt")
else:
    (D / "GATES.txt").write_text(
        "no gate output was recorded for this report (WORK/gates.out is missing); "
        "do not treat it as a conclusion\n",
        encoding="utf-8",
    )
print(f"  collected into {D}  ({copied} items)")
# reports/ is gitignored: a card is published to the PR, not committed to the repo.
print(
    f"  ↳ not published yet: python3 _publish.py {pr} --post (dry-run without --post)."
)
