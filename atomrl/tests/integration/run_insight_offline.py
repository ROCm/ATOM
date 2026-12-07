# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU acceptance probe for thousand-step and optional large-trace workloads.

Run with PYTHONPATH=atomrl:
    python atomrl/tests/integration/run_insight_offline.py --steps 1000
    python atomrl/tests/integration/run_insight_offline.py --steps 1000 --kernels 1000000

The reported time excludes fixture creation. No training or GPUs are required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sqlite3
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

from atomrl.insight.api.dataset import KernelInterval
from atomrl.insight.api.events import InsightEvent
from atomrl.insight.core.analysis_runner import run_analysis
from atomrl.insight.core.dataset_builder import build_dataset
from atomrl.insight.core.registry import builtin_registry
from atomrl.insight.core.schema import event_line, header_line


def main() -> None:
    """Generate known populations and report time, record count and Python memory."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--kernels", type=int, default=0)
    parser.add_argument(
        "--sqlite", action="store_true", help="Read kernels from a private SQLite copy"
    )
    args = parser.parse_args()
    if args.steps < 1 or args.kernels < 0:
        parser.error("steps must be positive and kernels nonnegative")
    registry = builtin_registry()
    with tempfile.TemporaryDirectory(prefix="insight-offline-scale-") as temporary:
        directory = Path(temporary)
        sequence = 0
        with (directory / "events.controller.jsonl").open(
            "w", encoding="utf-8"
        ) as stream:
            stream.write(header_line("scale", 0, "controller") + "\n")

            def emit(kind, name, step, stamp, attrs, start=None, end=None):
                nonlocal sequence
                record = InsightEvent(
                    1,
                    kind,
                    name,
                    "scale",
                    0,
                    "controller",
                    sequence,
                    stamp,
                    stamp,
                    step,
                    start,
                    end,
                    "wall" if start is not None else None,
                    attrs,
                )
                sequence += 1
                stream.write(event_line(record) + "\n")

            emit("run", "started", None, 0, {})
            for step in range(args.steps):
                start = step * 10_000_000_000
                emit(
                    "rollout_round",
                    "round",
                    step,
                    start + 1_000_000_000,
                    {"tokens_generated": 1000, "tokens_kept": 800},
                )
                emit(
                    "batch",
                    "",
                    step,
                    start + 2_000_000_000,
                    {
                        "batch_id": step,
                        "response_tokens": 800,
                        "admitted_tokens": 600,
                        "prompt_tokens": 100,
                    },
                )
                emit(
                    "update",
                    "started",
                    step,
                    start + 6_000_000_000,
                    {"update_id": step, "batch_id": step, "policy_version": step},
                )
                emit(
                    "update",
                    "completed",
                    step,
                    start + 9_000_000_000,
                    {"update_id": step, "batch_id": step, "policy_version": step + 1},
                )
                emit(
                    "weight_sync",
                    "completed",
                    step,
                    start + 9_500_000_000,
                    {"sync_id": step, "activated_version": step + 1, "duration_s": 0.5},
                )
                emit(
                    "span",
                    "rl.stage.gen",
                    step,
                    start + 6_000_000_000,
                    {},
                    start,
                    start + 6_000_000_000,
                )
                emit(
                    "span",
                    "rl.stage.update_actor",
                    step,
                    start + 9_000_000_000,
                    {},
                    start + 6_000_000_000,
                    start + 9_000_000_000,
                )
                emit(
                    "span",
                    "rl.stage.update_weights",
                    step,
                    start + 9_500_000_000,
                    {},
                    start + 9_000_000_000,
                    start + 9_500_000_000,
                )
                emit(
                    "step",
                    "",
                    step,
                    start + 10_000_000_000 - 1,
                    {
                        "metrics": {
                            "timing_s/step": 10,
                            "reward/accuracy": step / args.steps,
                        }
                    },
                )
        artifacts = [{"producer": "rtl"}] if args.kernels else []
        if args.sqlite and args.kernels:
            database = directory / "trace.db"
            connection = sqlite3.connect(database)
            connection.executescript(
                "CREATE TABLE rocpd_string(id INTEGER PRIMARY KEY,string TEXT); CREATE TABLE rocpd_op(gpuId INTEGER,start INTEGER,end INTEGER,description_id INTEGER);"
            )
            connection.executemany(
                "INSERT INTO rocpd_string VALUES(?,?)", [(1, "gemm"), (2, "rccl")]
            )
            connection.executemany(
                "INSERT INTO rocpd_op VALUES(?,?,?,?)",
                (
                    (0, i * 1000, i * 1000 + 700, 1 if i % 2 else 2)
                    for i in range(args.kernels)
                ),
            )
            connection.commit()
            connection.close()
            artifacts = [
                {
                    "path": "trace.db",
                    "producer": "rtl",
                    "size_bytes": database.stat().st_size,
                    "sha256": hashlib.sha256(database.read_bytes()).hexdigest(),
                    "metadata": {"source_id": "controller", "finalized": True},
                }
            ]
        (directory / "manifest.json").write_text(
            json.dumps(
                {
                    "run_id": "scale",
                    "attempt_id": 0,
                    "artifacts": artifacts,
                    "controller": {"host": "fixture", "boot_id": "fixture"},
                    "sources": {
                        "actor": {
                            "host": "fixture",
                            "role": "actor",
                            "gpus": [{"uuid": "test-gpu"}],
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        (directory / "health.json").write_text('{"state":"complete"}', encoding="utf-8")
        tracemalloc.start()
        start = time.perf_counter()
        data = build_dataset(directory, registry, traces=args.sqlite)
        read_s = time.perf_counter() - start
        if args.kernels and not args.sqlite:
            data._kernels = [
                KernelInterval(
                    "gemm" if i % 2 else "rccl",
                    "controller",
                    0,
                    i * 1000,
                    i * 1000 + 700,
                    "wall",
                )
                for i in range(args.kernels)
            ]
        analysis_start = time.perf_counter()
        results = run_analysis(data, registry)
        analysis_s = time.perf_counter() - analysis_start
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert (
            results["goodput"].values["metrics"]["rl.token.committed"]["value"]
            == args.steps * 600
        )
        assert not any(item.reason == "analyzer_error" for item in results.values())
        assert len(data.kernel_intervals()) == args.kernels
        if args.sqlite and args.kernels:
            assert (
                hashlib.sha256(database.read_bytes()).hexdigest()
                == artifacts[0]["sha256"]
            )
        output = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "steps": args.steps,
            "events": sequence,
            "kernels": args.kernels,
            "kernel_input": "sqlite" if args.sqlite else "in_memory",
            "input_bytes": sum(p.stat().st_size for p in directory.iterdir()),
            "read_s": read_s,
            "analysis_s": analysis_s,
            "python_peak_bytes": peak,
            "thousand_step_gate_passed": (
                read_s + analysis_s < 60
                if not args.kernels and args.steps == 1000
                else None
            ),
        }
        sys.stdout.write(json.dumps(output, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
