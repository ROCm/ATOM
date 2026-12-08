# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``python -m atomrl.mori_pull build-plan`` implementation."""

from __future__ import annotations

import json
import os
from argparse import Namespace


def build_plan_main(args: Namespace) -> None:
    from atomrl.mori_pull.build.builder import build_plan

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
