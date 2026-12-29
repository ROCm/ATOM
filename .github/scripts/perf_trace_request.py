#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Opt-in GPU trace collection of a benchmark recipe, requested in a PR body.

Tags (same-repo PRs only; the workflow passes the body in an environment
variable, never into a script):

  [perf-trace:<accuracy model_name>=<benchmark cell>]
      After the accuracy job of that model, relaunch its server with the
      benchmark recipe of <benchmark cell> (prefix + suffix in
      .github/benchmark/models.json, e.g. kimi-k3-dspark) and profile a sweep.
      Also pulls a nightly-only accuracy model into the PR matrix.
  [perf-trace-sweep:<input_len>,<output_len>,<concurrency>,...]
      The sweep; default 8192,1024,1,8,128,256.
  [perf-trace-only]
      Run only the accuracy jobs a perf-trace tag names.

Usage:
  perf_trace_request.py matrix            # stdin: models_accuracy.json -> filtered JSON
  perf_trace_request.py recipe <model>    # GITHUB_OUTPUT lines for one matrix job
"""

import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catalog import load_variants

TRACE_TAG = re.compile(r"\[perf-trace:([^\]=]+)=([A-Za-z0-9._-]+)\]")
SWEEP_TAG = re.compile(r"\[perf-trace-sweep:([0-9, ]+)\]")
ONLY_TAG = "[perf-trace-only]"
DEFAULT_SWEEP = (8192, 1024, (1, 8, 128, 256))
CATALOG = Path(__file__).resolve().parents[1] / "benchmark" / "models.json"


def requested_cells(body: str) -> dict[str, str]:
    """Accuracy model_name -> benchmark cell, from the PR body's tags."""
    return {name.strip(): cell for name, cell in TRACE_TAG.findall(body or "")}


def requested_sweep(body: str) -> tuple[int, int, tuple[int, ...]]:
    """(input_len, output_len, concurrencies) of the sweep."""
    match = SWEEP_TAG.search(body or "")
    if not match:
        return DEFAULT_SWEEP
    values = [int(v) for v in match.group(1).replace(" ", "").split(",") if v]
    if len(values) < 3 or min(values) <= 0:
        raise ValueError(
            "[perf-trace-sweep:...] needs input_len,output_len and at least one "
            f"positive concurrency, got {match.group(1)!r}"
        )
    return values[0], values[1], tuple(values[2:])


def filter_matrix(
    models: list[dict], allowed_levels: set[str], body: str
) -> list[dict]:
    """The PR's accuracy matrix with the perf-trace requests applied."""
    cells = requested_cells(body)
    unknown = set(cells) - {m["model_name"] for m in models}
    if unknown:
        raise ValueError(f"perf-trace names no accuracy model: {sorted(unknown)}")
    if ONLY_TAG in (body or ""):
        return [m for m in models if m["model_name"] in cells]
    return [
        m
        for m in models
        if m.get("test_level", "nightly") in allowed_levels or m["model_name"] in cells
    ]


def recipe(cell: str) -> dict:
    """The benchmark recipe of one cell (model prefix + variant suffix)."""
    for variant in load_variants(CATALOG):
        if variant["prefix"] + variant["suffix"] == cell:
            return variant
    raise ValueError(f"no benchmark cell {cell!r} in {CATALOG}")


def main(argv: list[str]) -> int:
    body = os.environ.get("PR_BODY", "")
    if argv[:1] == ["matrix"]:
        levels = set(os.environ["ALLOWED_LEVELS"].split(","))
        models = json.load(sys.stdin)
        if os.environ.get("SAME_REPO_PR") != "true":
            body = ""
        json.dump(filter_matrix(models, levels, body), sys.stdout)
        return 0
    if argv[:1] == ["recipe"] and len(argv) == 2:
        cell = requested_cells(body).get(argv[1])
        if cell is None:
            print("enabled=false")
            return 0
        variant = recipe(cell)
        input_len, output_len, concurrencies = requested_sweep(body)
        lines = {
            "enabled": "true",
            "cell": cell,
            "model_path": variant["path"],
            "server_args": variant["args"],
            "input_len": input_len,
            "output_len": output_len,
            "concurrencies": ",".join(map(str, concurrencies)),
        }
        for key, value in lines.items():
            print(f"{key}={value}")
        # Multi-line env vars as a heredoc block (GITHUB_OUTPUT syntax).
        print("env_vars<<PERF_TRACE_ENV_EOF")
        print(variant["env_vars"])
        print("PERF_TRACE_ENV_EOF")
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
