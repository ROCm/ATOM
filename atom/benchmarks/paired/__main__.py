# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Command-line entry point for paired evaluations."""

import argparse
import asyncio
import json
from pathlib import Path

from .report import compare
from .runner import read, run


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    evaluate = commands.add_parser("run")
    evaluate.add_argument("suite", choices=["multimodal", "automation", "deepswe"])
    evaluate.add_argument(
        "--input", type=Path, help="media manifest or DeepSWE tasks directory"
    )
    evaluate.add_argument("--url", help="API base including /v1")
    evaluate.add_argument("--model")
    evaluate.add_argument(
        "--revision", help="identity of the deployed weights, template and server"
    )
    evaluate.add_argument("--output", type=Path)
    evaluate.add_argument("--limit", type=positive)
    evaluate.add_argument("--repeats", type=positive, default=1)
    evaluate.add_argument("--seed", type=int, default=0)
    evaluate.add_argument("--temperature", type=float, default=0)
    evaluate.add_argument("--workers", type=positive, default=1)
    evaluate.add_argument("--max-tokens", type=positive, default=2048)
    evaluate.add_argument(
        "--turns", type=positive, help="agent turn limit (default 30)"
    )
    evaluate.add_argument(
        "--timeout",
        type=positive,
        default=300,
        help="elapsed seconds per chat request, including streams (default 300)",
    )
    evaluate.add_argument(
        "--token-ids", action="store_true", help="require matching prompt token IDs"
    )
    evaluate.add_argument(
        "--stream", action="store_true", help="stream multimodal responses"
    )
    evaluate.add_argument(
        "--inline-thinking",
        action="store_true",
        help="remove a leading <think> block before exact or WER scoring",
    )
    evaluate.add_argument(
        "--compact-at",
        type=positive,
        default=0,
        help="DeepSWE context threshold in tokens",
    )
    evaluate.add_argument("--replay", type=Path, nargs=2, metavar=("ORIGINAL", "PEER"))
    evaluate.add_argument("--dry-run", action="store_true")
    report = commands.add_parser("compare")
    report.add_argument("left", type=Path)
    report.add_argument("right", type=Path)
    report.add_argument("--draws", type=positive, default=2000)
    report.add_argument(
        "--policy",
        action="store_true",
        help="compare compact vs full DeepSWE history on one server",
    )
    for command in (evaluate, report):
        command.add_argument(
            "--smoke", action="store_true", help="exit nonzero on protocol failures"
        )
    args = parser.parse_args(argv)
    if args.action == "compare":
        if args.left.resolve() == args.right.resolve():
            parser.error("provide two distinct runs")
        result = compare(
            read(args.left), read(args.right), args.draws, policy=args.policy
        )
        ok = result["smoke_ok"]
    else:
        if args.temperature < 0 or args.seed < 0:
            parser.error("temperature and seed must be non-negative")
        if not args.dry_run and not all(
            (args.url, args.model, args.revision, args.output)
        ):
            parser.error("run needs --url, --model, --revision and --output")
        if args.suite == "automation" and args.input:
            parser.error("--input is unsupported for automation")
        if args.suite != "automation" and not args.input:
            parser.error("this suite requires --input")
        if args.suite == "multimodal":
            if args.turns is not None:
                parser.error("--turns requires an agent suite")
        else:
            if args.stream or args.replay or args.inline_thinking:
                parser.error(
                    "--stream, --replay and --inline-thinking require multimodal"
                )
            if args.turns is None:
                args.turns = 30
        if args.compact_at and args.suite != "deepswe":
            parser.error("--compact-at requires deepswe")
        if args.stream and args.token_ids:
            parser.error("token echo requires non-streaming responses")
        result = asyncio.run(run(args))
        ok = not result.get("smoke_failures")
    print(json.dumps(result, indent=2, sort_keys=True))
    return int(args.smoke and not ok)


if __name__ == "__main__":
    raise SystemExit(main())
