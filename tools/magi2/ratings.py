# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""Collect blind ratings for one set of judge.py --blind pairs.

python tools/magi2/ratings.py template pairs/key.json votes --run-id B1
python tools/magi2/ratings.py report pairs/key.json votes --run-id B1

Use a fresh directory and a unique run ID per duration and seed set.
Give each reviewer their CSV, prompts and left/right MP4s with audio.
Keep key.json private. For each dimension enter L or R for the better
side, T for tie, NA if unassessable (explain in notes). For a severe
defect enter L, R or BOTH in severe_side with timestamp_s and notes.
Collect all sheets under their original names before revealing the key.
The JSON report counts wins and losses from the new version's perspective.
Exit 0 means a complete report, not automatic quality approval.
"""

import argparse
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

DIMENSIONS = ("visual", "audio", "sync", "prompt")
FIELDS = (
    "run_id",
    "pair_id",
    "reviewer",
    *DIMENSIONS,
    "severe_side",
    "timestamp_s",
    "notes",
)


def load_key(path):
    key = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(key, dict) or not key:
        raise ValueError("expected a nonempty judge.py key")
    for name, sides in key.items():
        if not name or sides not in (
            {"left": "new", "right": "ref"},
            {"left": "ref", "right": "new"},
        ):
            raise ValueError(f"invalid pair {name!r}")
    return key


def template(key, folder, run, reviewers):
    folder.mkdir(parents=True, exist_ok=False)
    for reviewer in reviewers:
        with (folder / f"{reviewer}.csv").open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            for name in random.sample(list(key), len(key)):
                writer.writerow({"run_id": run, "pair_id": name, "reviewer": reviewer})


def read_sheet(path, key, run, reviewer):
    rows = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != list(FIELDS):
            raise ValueError(f"{path}: unexpected columns")
        for row in reader:
            where = f"{path}:{reader.line_num}"
            name = row["pair_id"]
            if None in row or None in row.values():
                raise ValueError(f"{where}: malformed row")
            if row["run_id"] != run or row["reviewer"] != reviewer:
                raise ValueError(f"{where}: wrong run or reviewer")
            if name not in key or name in rows:
                raise ValueError(f"{where}: unknown or duplicate pair {name!r}")
            for dim in DIMENSIONS:
                if row[dim] not in ("L", "R", "T", "NA"):
                    raise ValueError(f"{where}: missing or invalid {dim} vote")
            severe = row["severe_side"]
            if severe not in ("", "L", "R", "BOTH"):
                raise ValueError(f"{where}: invalid severe_side")
            if (severe or any(row[d] == "NA" for d in DIMENSIONS)) and not row[
                "notes"
            ].strip():
                raise ValueError(f"{where}: explain NA or severe defect in notes")
            if severe or row["timestamp_s"]:
                t = float(row["timestamp_s"] or "nan")
                if not math.isfinite(t) or t < 0:
                    raise ValueError(f"{where}: expected nonnegative timestamp_s")
            rows[name] = row
    if missing := key.keys() - rows.keys():
        raise ValueError(f"{path}: missing pairs {sorted(missing)}")
    return rows


def report(key, folder, run, reviewers):
    if {p.name for p in folder.glob("*.csv")} != {f"{r}.csv" for r in reviewers}:
        raise ValueError("expected exactly one CSV per reviewer")
    sheets = [read_sheet(folder / f"{r}.csv", key, run, r) for r in reviewers]
    pairs = {}
    counts = {d: Counter() for d in DIMENSIONS}
    for name, sides in key.items():
        rows = [s[name] for s in sheets]
        labels = {"L": sides["left"], "R": sides["right"]}
        outcomes = {"new": "win", "ref": "loss", "T": "tie", "NA": "NA"}
        majority = {}
        for dim in DIMENSIONS:
            votes = Counter(outcomes[labels.get(r[dim], r[dim])] for r in rows)
            best, n = votes.most_common(1)[0]
            decision = best if n * 2 > len(rows) else "unresolved"
            majority[dim] = {"votes": votes, "decision": decision}
            counts[dim][decision] += 1
        severe = Counter()
        for row in rows:
            side = row["severe_side"]
            if side:
                severe.update(["new", "ref"] if side == "BOTH" else [labels[side]])
        pairs[name] = {
            "dimensions": majority,
            "severe_votes": severe,
            "severe_majority": [s for s, n in severe.items() if n * 2 > len(rows)],
            "annotations": [r for r in rows if r["notes"]],
            "sides": sides,
        }
    return {"run_id": run, "reviewers": len(sheets), "counts": counts, "pairs": pairs}


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("action", choices=("template", "report"))
    p.add_argument("key", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--run-id", required=True)
    p.add_argument("--reviewers", type=int, default=3, help="panel size (minimum 3)")
    args = p.parse_args(argv)
    if args.reviewers < 3 or not args.run_id.strip():
        p.error("expected at least three reviewers and a nonempty run ID")
    reviewers = [f"r{i+1}" for i in range(args.reviewers)]
    try:
        key = load_key(args.key)
        if args.action == "template":
            template(key, args.folder, args.run_id, reviewers)
        else:
            data = report(key, args.folder, args.run_id, reviewers)
            print(json.dumps(data, indent=2))
    except (OSError, ValueError, csv.Error) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
