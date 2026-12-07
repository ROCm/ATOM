# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU-only command line for offline Insight analysis."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from atomrl.insight.api.analysis import CompareOptions
from atomrl.insight.api.reporting import ReportContext
from atomrl.insight.core.analysis_runner import run_analysis
from atomrl.insight.core.comparison_runner import compare_runs
from atomrl.insight.core.dataset_builder import build_dataset
from atomrl.insight.core.registry import builtin_registry
from atomrl.insight.core.report_model import encode_json
from atomrl.insight.core.status import inspect_status

LOGGER = logging.getLogger(__name__)


def step_range(value: str) -> tuple[int, int]:
    """Parse inclusive native step indices."""
    try:
        start, end = map(int, value.split(":"))
        if start < 0 or end < start:
            raise ValueError
        return start, end
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected inclusive nonnegative A:B") from exc


def parser() -> argparse.ArgumentParser:
    """Expose RFC commands plus explicit output and budget controls."""
    root = argparse.ArgumentParser(prog="python -m atomrl.insight")
    sub = root.add_subparsers(dest="command", required=True)
    for name in ("report", "timeline", "compare", "status"):
        command = sub.add_parser(name)
        command.add_argument(
            "run_dir", type=Path, nargs="+" if name == "compare" else None
        )
        command.add_argument("--attempt", type=int)
        command.add_argument("--steps", type=step_range)
        if name == "status":
            command.add_argument("--stale-seconds", type=float, default=30)
            command.add_argument("--stall-seconds", type=float)
            continue
        command.add_argument("--out-dir", type=Path)
        command.add_argument("--strict", action="store_true")
        if name == "timeline":
            command.add_argument("-o", "--output", type=Path)
            command.add_argument("--kernels", type=step_range)
            continue
        if name == "report":
            command.add_argument("--analyzers")
        command.add_argument("--rollout-capacity", type=float)
        command.add_argument("--format", default="json,markdown")
        command.add_argument("--metric")
        command.add_argument("--target", type=float)
        command.add_argument("--smoothing", type=int, default=1)
        command.add_argument("--direction", choices=("min", "max"), default="max")
        if name == "compare":
            command.add_argument(
                "--mode",
                choices=("steps", "wall", "gpu_hours", "tokens", "quality"),
                default="steps",
            )
            command.add_argument("--common-steps", action="store_true")
            command.add_argument("--budget", type=float)
    return root


def main(argv: Sequence[str] | None = None) -> int:
    """Return nonzero on invalid input, or incomplete results in strict mode."""
    args = parser().parse_args(argv)
    registry = builtin_registry()
    try:
        paths = args.run_dir if isinstance(args.run_dir, list) else [args.run_dir]
        datasets = [
            build_dataset(
                path,
                registry,
                attempt=args.attempt,
                steps=args.steps,
                traces=args.command != "status",
            )
            for path in paths
        ]
        if args.command == "status":
            sys.stdout.write(
                encode_json(
                    inspect_status(
                        datasets[0],
                        stale_s=args.stale_seconds,
                        stall_s=args.stall_seconds,
                    )
                )
                + "\n"
            )
            return 0
        options = {}
        if args.command != "timeline":
            options = {
                "rollout": {"rollout_capacity": args.rollout_capacity},
                "learning": {
                    "metric": args.metric,
                    "target": args.target,
                    "smoothing": args.smoothing,
                    "direction": args.direction,
                },
            }
        if args.command == "compare":
            datasets, comparison = compare_runs(
                datasets,
                registry,
                CompareOptions(
                    args.mode,
                    args.common_steps,
                    args.metric,
                    args.target,
                    args.budget,
                    args.smoothing,
                    args.direction,
                ),
                options,
            )
            results = {"comparison": comparison}
        else:
            selected = (
                args.analyzers.split(",")
                if args.command == "report" and args.analyzers
                else None
            )
            results = run_analysis(datasets[0], registry, selected, options)
        out = args.out_dir or paths[0].parent / (paths[0].name + "-insight-report")
        context = ReportContext(datasets, results)
        output_location = (
            (args.output or out / "timeline.json")
            if args.command == "timeline"
            else out
        )
        if any(
            output_location.resolve().is_relative_to(Path(data.attempt_dir).resolve())
            for data in datasets
        ):
            raise ValueError("output must be outside the input attempt directory")
        if args.command == "timeline":
            output = args.output or out / "timeline.json"
            registry.create(
                "reporter",
                "perfetto",
                {"filename": output.name, "kernels": args.kernels},
            ).render(context, output.parent)
        else:
            for name in args.format.split(","):
                registry.create("reporter", name, {}).render(context, out)
        return (
            1
            if args.strict and any(result.status != "ok" for result in results.values())
            else 0
        )
    except (ValueError, RuntimeError, OSError) as exc:
        LOGGER.error("%s", exc)
        return 2
