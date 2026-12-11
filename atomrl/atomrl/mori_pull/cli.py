# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Console entry point: ``python -m atomrl.mori_pull build-plan ...``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from argparse import Namespace


def build_plan_main(args: Namespace) -> None:
    from atomrl.mori_pull.planning.builder import build_plan

    def parse_side(spec: str, kind: str) -> tuple[str, dict]:
        if ":" in spec:
            name, path = spec.split(":", 1)
        else:
            name, path = kind, spec
        with open(os.path.expanduser(path)) as f:
            return name, json.load(f)

    trainer_name, trainer_cfg = parse_side(args.trainer, "megatron")
    rollout_name, rollout_cfg = parse_side(args.rollout, "vllm")
    result = build_plan(
        model_dir=args.model,
        trainer=(trainer_name, trainer_cfg),
        rollout=(rollout_name, rollout_cfg),
        n_trainer=args.n_trainer,
        n_vllm=args.n_vllm,
        cache_dir=os.path.expanduser(args.cache_dir),
        device=args.device,
        verify=args.verify,
        round_mb=args.round_mb,
        max_piece_mb=args.max_piece_mb,
        interleave=args.interleave,
        rollout_prepare=args.rollout_prepare,
        trainer_factory=args.trainer_factory,
    )
    print(json.dumps(result, indent=2), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="python -m atomrl.mori_pull", description="atomrl mori_pull weight sync"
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
    build.add_argument("--cache-dir", default="~/.cache/atomrl/mori_pull/plans")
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
        build_plan_main(args)
    else:
        parser.error(f"unknown command {args.cmd}")


if __name__ == "__main__":
    main()
