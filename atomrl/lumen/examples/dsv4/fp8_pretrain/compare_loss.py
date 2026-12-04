#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Compare two pretraining runs from their Megatron logs (the last node's, which prints the losses), or summarize one.

Writes train.csv and valid.csv (one row per iteration, the runs side by side) and summary.json to --out, and prints
the summary. Two runs: the mean absolute difference of the per-step training loss, MTP loss and validation loss.
Each run: its first and last training metrics (lm loss, MTP loss, indexer KL and top-k coverage when logged) and its
validation losses.

    python3 compare_loss.py $RUNS_DIR/logs/BF16_RUN/node3.log $RUNS_DIR/logs/FP8_RUN/node3.log \
        --out $RUNS_DIR/compare/BF16_RUN-vs-FP8_RUN
    python3 compare_loss.py DENSE_LOG SPARSE_LOG --labels dense sparse --out ...
    python3 compare_loss.py WARMUP_LOG --labels warmup --out ...
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

TRAIN = re.compile(r" iteration\s+(\d+)/\s*\d+ \|(.*)")
VALID = re.compile(
    r" validation loss at iteration (\d+)(?: on validation set)? \| lm loss value: (\S+) \|"
)
FIELD = re.compile(r" ([a-z][a-z0-9_ -]*?): +([-+0-9.eE]+|nan|inf) \|")
LOSS, MTP_LOSS = "lm loss", "mtp_1 loss"
# Training metrics reported per run and per iteration, when the log has them.
METRICS = (LOSS, MTP_LOSS, "indexer kl", "indexer top-k coverage", "grad norm")


def parse_log(path: Path) -> tuple[dict[int, dict[str, float]], dict[int, float]]:
    """Per-iteration training fields, and the validation loss per iteration (the first report of each)."""
    train: dict[int, dict[str, float]] = {}
    valid: dict[int, float] = {}
    for line in path.read_text(errors="replace").splitlines():
        if m := TRAIN.search(line):
            train[int(m[1])] = {k: float(v) for k, v in FIELD.findall(m[2])}
        elif m := VALID.search(line):
            valid.setdefault(int(m[1]), float(m[2]))
    return train, valid


def _column(metric: str) -> str:
    return metric.replace(" ", "_").replace("-", "_")


def _run_summary(log: Path, train: dict, valid: dict) -> dict:
    steps = sorted(i for i in train if LOSS in train[i])
    if not steps:
        raise ValueError(f"{log} has no iteration with an lm loss")

    def at(i):
        return {m: train[i][m] for m in METRICS if m in train[i]}

    return {
        "log": str(log),
        "first": {"iteration": steps[0], **at(steps[0])},
        "last": {"iteration": steps[-1], **at(steps[-1])},
        "valid_loss": {str(i): valid[i] for i in sorted(valid)},
        "skipped_or_nan_iterations": sum(
            train[i].get("number of skipped iterations", 0)
            + train[i].get("number of nan iterations", 0)
            for i in train
        ),
    }


def _mae(
    a: dict, b: dict, steps: list[int], metric: str
) -> tuple[float, int, float] | None:
    steps = [i for i in steps if metric in a[i] and metric in b[i]]
    if not steps:
        return None
    diffs = [abs(a[i][metric] - b[i][metric]) for i in steps]
    worst = max(range(len(steps)), key=diffs.__getitem__)
    return sum(diffs) / len(diffs), steps[worst], diffs[worst]


def compare(logs: list[Path], out: Path, labels: list[str] | None = None) -> dict:
    labels = labels or (["bf16", "fp8"] if len(logs) == 2 else ["run"])
    if len(labels) != len(logs) or len(logs) not in (1, 2):
        raise ValueError("pass one or two logs, and one label per log")
    runs = [parse_log(log) for log in logs]
    summaries = {
        label: _run_summary(log, *run)
        for label, log, run in zip(labels, logs, runs, strict=True)
    }
    trains = [train for train, _ in runs]
    valids = [valid for _, valid in runs]
    if len(logs) == 2:
        steps = sorted(
            i
            for i in trains[0].keys() & trains[1].keys()
            if all(LOSS in t[i] for t in trains)
        )
        if not steps:
            raise ValueError("no iteration has an lm loss in both logs")
    else:
        steps = sorted(i for i in trains[0] if LOSS in trains[0][i])
    metrics = [m for m in METRICS if any(m in t[i] for t in trains for i in steps)]

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "train.csv", "w", newline="") as f:
        w = csv.writer(f)
        header = ["iteration"]
        for m in metrics:
            header += [f"{label}_{_column(m)}" for label in labels]
            if len(logs) == 2 and m in (LOSS, MTP_LOSS):
                header.append(f"{_column(m)}_abs_diff")
        w.writerow([h.replace("lm_loss", "loss") for h in header])
        for i in steps:
            row = [i]
            for m in metrics:
                values = [t[i].get(m) for t in trains]
                row += values
                if len(logs) == 2 and m in (LOSS, MTP_LOSS):
                    row.append(
                        abs(values[0] - values[1]) if None not in values else None
                    )
            w.writerow(row)
    valid_steps = sorted(set.intersection(*(set(v) for v in valids)))
    with open(out / "valid.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "iteration",
                *(f"{label}_loss" for label in labels),
                *(["abs_diff"] if len(logs) == 2 else []),
            ]
        )
        for i in valid_steps:
            values = [v[i] for v in valids]
            w.writerow(
                [i, *values, *([abs(values[0] - values[1])] if len(logs) == 2 else [])]
            )

    summary = {"runs": summaries}
    if len(logs) == 2:
        loss_mae, worst, worst_diff = _mae(*trains, steps, LOSS)
        mtp = _mae(*trains, steps, MTP_LOSS)
        valid_diffs = [abs(valids[0][i] - valids[1][i]) for i in valid_steps]
        summary.update(
            {
                "train_steps_compared": len(steps),
                "train_steps_missing": sorted(
                    (trains[0].keys() | trains[1].keys()) - set(steps)
                ),
                "train_loss_mae": loss_mae,
                "train_loss_max_abs_diff": {"iteration": worst, "value": worst_diff},
                "mtp_loss_mae": mtp[0] if mtp else None,
                "valid_steps_compared": valid_steps,
                "valid_loss_mae": (
                    sum(valid_diffs) / len(valid_diffs) if valid_diffs else None
                ),
                "skipped_or_nan_iterations": {
                    k: s["skipped_or_nan_iterations"] for k, s in summaries.items()
                },
            }
        )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("logs", type=Path, nargs="+", help="one or two node logs")
    p.add_argument(
        "--labels", nargs="+", help="a name per log (default: bf16 fp8, or run)"
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(compare(a.logs, a.out, a.labels), indent=2))


if __name__ == "__main__":
    main()
