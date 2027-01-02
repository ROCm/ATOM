# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`doctor analyze <run dir>` writes scorecard.json and prints the scorecard;
`import`, `chains` and `scrapes` build a run directory (see README.md).

Exit statuses: 0; 1 for a judgment that is not met (`gate`: a cell failed,
or with `--update-baseline` a cell has no card with a verdict; `ab`: no
conclusion); 2, with one line, for an input that cannot be read; 3, with a
traceback, for a fault of the tool itself, so that no fault reads as a
judgment."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import traceback
from pathlib import Path

from . import ab, compare, gate, importer, rundir, scorecard


def analyze(args) -> int:
    run = args.run.resolve()
    card = scorecard.analyze(run, jobs=args.jobs)
    print(scorecard.write(card, run.name, args.output or run), end="")
    return 0


def run_gate(args) -> int:
    if args.update_baseline:
        old = gate.read_baseline(args.baseline) if args.baseline.is_file() else None
        # Nothing is written when the old file or a card cannot be read.
        new, changes, left = gate.update(args.cards, old)
        args.baseline.write_text(json.dumps(new, indent=2) + "\n")
        count = sum(
            len(e) for policies in new["cells"].values() for e in policies.values()
        )
        print("\n".join(changes))
        print(
            f"{args.baseline}: {count} numbers; to be reviewed before it is committed"
        )
        if left:
            print(
                f"doctor gate: {args.baseline} is written without {', '.join(left)}: "
                "no card of the cell has a verdict",
                file=sys.stderr,
            )
        return 1 if left else 0
    result = gate.judge(args.cards, gate.read_baseline(args.baseline))
    text = gate.render(result)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "gate.json").write_text(json.dumps(result, indent=2) + "\n")
        (args.output / "gate.md").write_text(text)
    print(json.dumps(result, indent=2) if args.json else text, end="")
    return 0 if result["pass"] else 1


def run_plan(args) -> int:
    result, text = ab.run(args.plan, args.dry_run, args.jobs)
    print(text, end="")
    return 0 if result is None or result["conclusion"] is not None else 1


def compare_runs(args) -> int:
    result = compare.compare(args.cards)
    text = compare.render(result)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "comparison.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        (args.output / "comparison.txt").write_text(text)
    print(json.dumps(result, indent=2, allow_nan=False) if args.json else text, end="")
    return 0


def pairs(given: list, option: str, form: str) -> dict:
    """The `<a>=<b>` arguments of a repeated option, as a dict."""
    for pair in given:
        if "=" not in pair:
            raise rundir.RunError(f"{option} {pair}: expected {form}")
    return dict(pair.split("=", 1) for pair in given)


def import_run(args) -> int:
    given = pairs(args.set, "--set", "<key>=<value>")
    missing = importer.import_run(args.source, args.out, args.requests, given)
    print(f"{args.out / 'config.md'}:")
    print(rundir.read_block(args.out / "config.md"), end="")
    if missing:
        print(
            f"the run block lacks {', '.join(missing)}: pass --set <key>=<value>",
            file=sys.stderr,
        )
        return 2
    return 0


def chains(args) -> int:
    rows = rundir.read_requests(args.run)
    path = args.run / "bench" / "chains.jsonl.gz"
    # Written beside the file and moved over it at the end: a dataset that
    # cannot be read leaves the chains the run has as they were.
    partial = path.with_name(path.name + ".partial")
    try:
        with gzip.open(partial, "wt") as handle:
            count = 0
            for row in importer.agentx_chains(
                rows, importer.agentx_traces(rows, args.dataset)
            ):
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
                count += "request_id" in row
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    print(f"{count} of {len(rows)} requests have a chain")
    return 0


def scrapes(args) -> int:
    names = pairs(args.name, "--name", "<endpoint URL>=<file name>")
    print(" ".join(importer.aiperf_scrapes(args.export, args.out, names, args.step)))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="doctor", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser(
        "analyze", help="the routing scorecard of a run directory"
    )
    command.add_argument(
        "run", type=Path, help="run directory (config.md, metrics/, bench/, router/)"
    )
    command.add_argument(
        "--output",
        type=Path,
        help="where scorecard.json and scorecard.txt go (default: the run directory)",
    )
    command.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="processes for the replay, one level each (default: 1)",
    )
    command.set_defaults(run_command=analyze)
    command = commands.add_parser(
        "compare", help="the scorecards of several runs side by side"
    )
    command.add_argument(
        "cards",
        nargs="+",
        metavar="[CONFIG=]DIR",
        help="a directory with scorecard.json; runs of one configuration are its rounds, "
        "the first configuration is the baseline",
    )
    command.add_argument(
        "--output", type=Path, help="where comparison.json and comparison.txt go"
    )
    command.add_argument(
        "--json", action="store_true", help="print the JSON instead of the text"
    )
    command.set_defaults(run_command=compare_runs)
    command = commands.add_parser(
        "ab", help="run an A/B plan: the noise, the rounds, their comparison"
    )
    command.add_argument("plan", type=Path, help="the plan file (JSON)")
    command.add_argument(
        "--dry-run", action="store_true", help="print the schedule and run nothing"
    )
    command.add_argument("--jobs", type=int, help="processes for each replay")
    command.set_defaults(run_command=run_plan)
    command = commands.add_parser(
        "gate", help="judge the scorecards of a scenario matrix against a baseline file"
    )
    command.add_argument(
        "cards",
        nargs="+",
        metavar="DIR",
        help="a directory with scorecard.json; the cards of one scenario and policy "
        "are its first measurement and its retries, in this order",
    )
    command.add_argument(
        "--baseline", type=Path, required=True, help="the baseline file"
    )
    command.add_argument("--output", type=Path, help="where gate.json and gate.md go")
    command.add_argument(
        "--json", action="store_true", help="print the JSON instead of the markdown"
    )
    command.add_argument(
        "--update-baseline",
        action="store_true",
        help="write the baseline file from the cards instead of judging them",
    )
    command.set_defaults(run_command=run_gate)
    command = commands.add_parser(
        "import", help="build a run directory from a delivered one"
    )
    command.add_argument(
        "source",
        type=Path,
        help="directory with metrics/, bench/ and a free-text config.md",
    )
    command.add_argument(
        "--out", type=Path, required=True, help="the run directory to create"
    )
    command.add_argument(
        "--requests",
        type=Path,
        help="per-request client output (default: found under bench/)",
    )
    command.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="a key of the run block",
    )
    command.set_defaults(run_command=import_run)
    command = commands.add_parser(
        "chains", help="add bench/chains.jsonl.gz from the AgentX trace dataset"
    )
    command.add_argument("run", type=Path)
    command.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="directory of the dataset's .arrow files",
    )
    command.set_defaults(run_command=chains)
    command = commands.add_parser(
        "scrapes", help="scrape files from aiperf's server_metrics_export.json"
    )
    command.add_argument("export", type=Path)
    command.add_argument(
        "--out", type=Path, required=True, help="directory for <name>.prom.gz"
    )
    command.add_argument(
        "--name",
        action="append",
        default=[],
        metavar="URL=NAME",
        help="file name of an endpoint",
    )
    command.add_argument(
        "--step", type=float, default=2.0, help="seconds between scrapes"
    )
    command.set_defaults(run_command=scrapes)
    args = parser.parse_args(argv)
    try:
        return args.run_command(args)
    except rundir.RunError as problem:
        print(f"doctor {args.command}: {problem}", file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001
        # A fault of the tool, not of its input: never the 1 of a judgment.
        traceback.print_exc()
        return 3
