#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Judge and summarize train-inference consistency runs from their training logs.

A consistency run (``ATOMRL_CONSISTENT=1``) passes when, on every logged step, the
mismatch metrics between the trainer's logprob and the rollout's logprob are
exactly zero. This script reads the per-step ``callbacks: step=N key=value ...``
lines of a log and reports, per arm:

* how many steps were logged and on how many of them any mismatch metric is not 0;
* the mean of the mismatch metrics;
* rollout throughput (tok/GPU/s), and the rollout / old-logprob / actor-update /
  step times.

With both ``--base`` and ``--cons`` it also prints the consistent-over-baseline
ratios. Exit status: 0 when the consistent arm is zero on every step, 1 when it
is not (or when a metric is missing, which is never read as zero), 2 on a usage
or parse error.

    python3 summarize_consistency.py --cons CONS.log --base BASE.log --seqs 8

``--seqs`` is the number of sequences generated per step (prompts per step x
responses per prompt); without it the tok/GPU/s column is left out.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path
from statistics import mean

# Metrics the consistent arm must hold at exactly 0. ``abs_diff`` is required in the log.
MISMATCH_KEYS = (
    "mismatch/abs_diff",
    "mismatch/k3_kl",
    "mismatch/chi2_token",
    "mismatch/chi2_seq",
    "mismatch/frac_abs_gt_0.1",
)
REQUIRED_KEY = "mismatch/abs_diff"
TIMING_KEYS = {
    "gen": "timing_s/gen",
    "olp": "timing_s/old_log_prob",
    "upd": "timing_s/update_actor",
    "step": "timing_s/step",
}
RESP_MEAN_KEY = "response_length/mean"

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_STEP_LINE = re.compile(r"callbacks: step=(\d+)\b")
_KV = re.compile(r"(?:^|\s)([A-Za-z_][\w/.\-]*)=(\S+)")


def parse_log(path: Path) -> dict[int, dict[str, float]]:
    """Return ``{step: {key: value}}`` from the ``callbacks: step=`` lines of a log.

    A step logged twice keeps its last line. Values that are not numbers are skipped.
    """
    steps: dict[int, dict[str, float]] = {}
    with open(path, errors="replace") as f:
        for line in f:
            m = _STEP_LINE.search(line)
            if not m:
                continue
            body = _ANSI.sub("", line[m.start() :])
            rec: dict[str, float] = {}
            for key, val in _KV.findall(body):
                try:
                    rec[key] = float(val)
                except ValueError:
                    pass
            steps[int(m.group(1))] = rec
    return steps


def summarize(
    steps: dict[int, dict[str, float]],
    seqs: int | None,
    gpus: int,
    warmup: int = 1,
) -> dict:
    """Aggregate one arm.

    The mismatch metrics cover every logged step, so a non-zero first step still fails.
    The timing means leave out the first ``warmup`` steps, which carry CUDA graph capture
    and compilation (233 s on the first step of one consistent run, against 15 s after it).
    """
    kept = [steps[s] for s in sorted(steps)]
    out: dict = {
        "steps": len(kept),
        "missing": [],
        "nonzero_steps": 0,
        "warmup": warmup,
    }
    if not kept:
        return out
    present = [k for k in MISMATCH_KEYS if all(k in r for r in kept)]
    out["missing"] = [k for k in MISMATCH_KEYS if k not in present]
    out["nonzero_steps"] = sum(
        1 for r in kept if any(r[k] != 0 or math.isnan(r[k]) for k in present)
    )
    for k in present:
        out[k] = mean(r[k] for r in kept)
    timed = kept[warmup:] if len(kept) > warmup else kept
    out["timed_steps"] = len(timed)
    for name, key in TIMING_KEYS.items():
        vals = [r[key] for r in timed if key in r]
        out[name] = mean(vals) if vals else float("nan")
    if seqs and all(RESP_MEAN_KEY in r and r.get("timing_s/gen") for r in timed):
        out["tok_gpu_s"] = mean(
            seqs * r[RESP_MEAN_KEY] / r["timing_s/gen"] / gpus for r in timed
        )
    return out


def passed(arm: dict, expect_steps: int | None = None) -> tuple[bool, str]:
    """The consistent arm passes iff it logged steps, has the required metric, and is 0 on all."""
    if not arm["steps"]:
        return False, "no step lines in the log"
    if expect_steps is not None and arm["steps"] < expect_steps:
        return False, f"logged {arm['steps']} of {expect_steps} steps"
    if REQUIRED_KEY in arm["missing"]:
        return False, f"{REQUIRED_KEY} is not in the log (absent is not zero)"
    if arm["nonzero_steps"]:
        return (
            False,
            f"{arm['nonzero_steps']} of {arm['steps']} steps have a non-zero mismatch metric",
        )
    return True, f"all {arm['steps']} steps are exactly 0"


def _fmt(x, spec: str) -> str:
    return (
        "n/a"
        if x is None or (isinstance(x, float) and math.isnan(x))
        else format(x, spec)
    )


def print_arm(name: str, arm: dict) -> None:
    print(
        f"[{name}] steps logged: {arm['steps']}, steps with a non-zero mismatch: {arm['nonzero_steps']}"
    )
    if not arm["steps"]:
        return
    if arm["missing"]:
        print(f"  not in log: {', '.join(arm['missing'])}")
    for k in MISMATCH_KEYS:
        if k in arm:
            print(f"  {k:28s} mean {arm[k]:.3e}")
    print(f"  timing over {arm['timed_steps']} steps (first {arm['warmup']} left out)")
    print(
        f"  rollout {_fmt(arm['gen'], '.2f')} s | old_logprob {_fmt(arm['olp'], '.2f')} s | "
        f"update_actor {_fmt(arm['upd'], '.2f')} s | step {_fmt(arm['step'], '.2f')} s | "
        f"tok/GPU/s {_fmt(arm.get('tok_gpu_s'), '.1f')}"
    )


def print_ratio(base: dict, cons: dict) -> None:
    print("[consistent / baseline]")
    if "tok_gpu_s" in base and "tok_gpu_s" in cons:
        print(f"  rollout throughput  {cons['tok_gpu_s'] / base['tok_gpu_s']:.3f}x")
    for label, key in (
        ("rollout time", "gen"),
        ("old_logprob time", "olp"),
        ("update_actor time", "upd"),
        ("step time", "step"),
    ):
        b, c = base[key], cons[key]
        if not (math.isnan(b) or math.isnan(c)) and b:
            print(f"  {label:19s} {c / b:.3f}x")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--cons", required=True, type=Path, help="log of the ATOMRL_CONSISTENT=1 arm"
    )
    p.add_argument(
        "--base", type=Path, help="log of the ATOMRL_CONSISTENT=0 arm (optional)"
    )
    p.add_argument(
        "--seqs", type=int, help="sequences generated per step (for tok/GPU/s)"
    )
    p.add_argument("--gpus", type=int, default=8, help="rollout GPUs (default 8)")
    p.add_argument(
        "--steps",
        type=int,
        help="the consistent arm must have logged at least this many steps",
    )
    p.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="leave the first N steps out of the timing means (default 1); mismatch uses all steps",
    )
    args = p.parse_args(argv)

    arms = {}
    for name, path in (("consistent", args.cons), ("baseline", args.base)):
        if path is None:
            continue
        if not path.is_file():
            print(f"error: {name} log not found: {path}", file=sys.stderr)
            return 2
        arms[name] = summarize(parse_log(path), args.seqs, args.gpus, args.warmup)
        print_arm(name, arms[name])
    if "baseline" in arms and arms["baseline"]["steps"]:
        if not arms["baseline"]["nonzero_steps"]:
            print(
                "note: the baseline arm is also exactly 0; check that it ran with ATOMRL_CONSISTENT=0"
            )
        if arms["consistent"]["steps"]:
            print_ratio(arms["baseline"], arms["consistent"])

    ok, why = passed(arms["consistent"], args.steps)
    print(f"{'PASS' if ok else 'FAIL'}: consistent arm: {why}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
