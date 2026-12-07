# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Console entry point: ``python -m atomrl.weight_sync build-plan ...``."""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="python -m atomrl.weight_sync", description="atomrl weight sync"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    build = sub.add_parser("build-plan", help="Build or load a cached weight-sync plan")
    build.add_argument("--model", required=True, help="HF checkpoint directory")
    build.add_argument(
        "--trainer",
        required=True,
        help="megatron:<engine_config.json> or path to engine config JSON",
    )
    build.add_argument(
        "--rollout",
        required=True,
        help="vllm:<engine_kwargs.json> or path to vLLM kwargs JSON",
    )
    build.add_argument("--cache-dir", default="~/.cache/atomrl/weight_sync/plans")
    build.add_argument("--n-trainer", type=int, required=True)
    build.add_argument(
        "--n-vllm", type=int, default=1, help="Number of identical vLLM engines"
    )
    build.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    build.add_argument("--out", default=None, help="Write plan path / report JSON here")
    build.add_argument(
        "--verify",
        action="store_true",
        help="Replay plan against real checkpoint loads",
    )
    build.add_argument("--round-mb", type=int, default=512)
    build.add_argument("--max-piece-mb", type=int, default=32)
    build.add_argument("--interleave", action="store_true")
    build.add_argument(
        "--rollout-prepare",
        action="append",
        default=[],
        metavar="MODULE:FUNCTION",
        help="framework hook that patches the rollout engine before it loads "
        "(repeatable, run in order)",
    )
    build.add_argument(
        "--trainer-factory",
        metavar="MODULE:CLASS",
        help="framework TrainerModelFactory that builds each trainer rank "
        "(default: the trainer adapter's own)",
    )

    args = parser.parse_args(argv)
    if args.cmd == "build-plan":
        from atomrl.weight_sync.build.cli import build_plan_main

        build_plan_main(args)
    else:
        parser.error(f"unknown command {args.cmd}")


if __name__ == "__main__":
    main()
