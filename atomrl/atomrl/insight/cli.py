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
# The Perfetto timeline is part of a report: it's the view people open first.
DEFAULT_FORMATS = "json,markdown,html,perfetto"
COMPARE_FORMATS = "json,markdown,html"
REPORT_SUBDIR = "report"


def check_output(location: Path, attempt_dirs: Sequence[str]) -> None:
    """Inside an attempt directory, only its ``report`` subdirectory is writable."""
    target = location.resolve()
    for attempt in attempt_dirs:
        root = Path(attempt).resolve()
        if target.is_relative_to(root) and not target.is_relative_to(
            root / REPORT_SUBDIR
        ):
            raise ValueError(
                f"output {location} is inside the attempt directory {attempt}; "
                f"only its {REPORT_SUBDIR}/ subdirectory may be written"
            )


def fail(message: str) -> int:
    """Report an error on stderr and return the error exit code."""
    sys.stderr.write(f"error: {message}\n")
    return 2


def names(value: str) -> list[str]:
    """Split a comma-separated option, allowing spaces and a trailing comma."""
    return [name.strip() for name in value.split(",") if name.strip()]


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
        command.add_argument(
            "--verbose",
            action="store_true",
            help="print the traceback of an unexpected error",
        )
        if name == "status":
            command.add_argument("--stale-seconds", type=float, default=30)
            command.add_argument("--stall-seconds", type=float)
            continue
        command.add_argument("--steps", type=step_range)
        command.add_argument("--out-dir", type=Path)
        command.add_argument("--strict", action="store_true")
        if name == "timeline":
            command.add_argument("-o", "--output", type=Path)
            command.add_argument("--kernels", type=step_range)
            continue
        if name == "report":
            command.add_argument("--analyzers")
        command.add_argument("--rollout-capacity", type=float)
        command.add_argument(
            "--format",
            # A comparison has no single timeline.
            default=DEFAULT_FORMATS if name == "report" else COMPARE_FORMATS,
        )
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
    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    try:
        return run(args)
    except (ValueError, RuntimeError, OSError) as exc:
        return fail(str(exc))
    except Exception as exc:
        LOGGER.debug("unexpected error", exc_info=True)
        return fail(f"unexpected {type(exc).__name__}: {exc}")


def run(args: argparse.Namespace) -> int:
    """Execute one parsed command."""
    registry = builtin_registry()
    paths = args.run_dir if isinstance(args.run_dir, list) else [args.run_dir]
    if args.command == "compare" and len(paths) < 2:
        raise ValueError("compare needs at least two run directories")
    datasets = [
        build_dataset(
            path,
            registry,
            attempt=args.attempt,
            # status describes the attempt as it is now, not a step window.
            steps=None if args.command == "status" else args.steps,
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
            names(args.analyzers)
            if args.command == "report" and args.analyzers
            else None
        )
        if selected and "comparison" in selected:
            # It compares runs (compare()); it has no single-run analyze().
            raise ValueError(
                "comparison isn't a report analyzer; use the compare command"
            )
        results = run_analysis(datasets[0], registry, selected, options)
    # RFC layout: <attempt_dir>/report/ (compare: report/compare/ of the first run).
    out = args.out_dir or Path(datasets[0].attempt_dir) / REPORT_SUBDIR
    if args.command == "compare" and not args.out_dir:
        out = out / "compare"
    context = ReportContext(datasets, results)
    output_location = (
        (args.output or out / "timeline.json") if args.command == "timeline" else out
    )
    check_output(output_location, [data.attempt_dir for data in datasets])
    if args.command == "timeline":
        output = args.output or out / "timeline.json"
        registry.create(
            "reporter",
            "perfetto",
            {"filename": output.name, "kernels": args.kernels},
        ).render(context, output.parent)
    else:
        for name in names(args.format):
            registry.create("reporter", name, {}).render(context, out)
    return (
        1
        if args.strict and any(result.status != "ok" for result in results.values())
        else 0
    )
