#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Build the token cache before training and report how many rows survive.

The trainer preprocesses the dataset itself, but only after the teachers hold
the GPUs. Running the same function here, on CPU, gives the row count first
(``num_training_steps`` follows from it) and leaves a warm cache for the run.

Every argument below is part of the cache key, the dataset path included. If
one differs from what the trainer passes, this builds a second cache and the
run preprocesses everything again. The defaults match the shipped configs.

    python3 selfcheck/preprocess_dataset.py --dataset "$DATASET_PATH" \
        --tokenizer "$MODEL_PATH" --max-length 32768 --cache-dir "$TOKEN_CACHE_DIR"
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time


def training_steps(num_rows: int, *, eval_samples: int, batch_size: int) -> int:
    """Whole batches in one pass over the rows that are not held out for eval."""
    return (num_rows - eval_samples) // batch_size


def _percentile(sorted_values: list[int], fraction: float) -> int:
    index = min(int(fraction * len(sorted_values)), len(sorted_values) - 1)
    return sorted_values[index]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True)
    parser.add_argument(
        "--tokenizer",
        default=os.environ.get("MODEL_PATH", ""),
        help="the model directory the config's policy.model_name resolves to",
    )
    parser.add_argument("--max-length", type=int, required=True)
    parser.add_argument("--thinking", default="true")
    parser.add_argument("--last-turn-loss-only", default="true")
    parser.add_argument("--min-loss-tokens", type=int, default=14)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=120)
    parser.add_argument("--cache-dir", default="/dev/shm/atomrl_cache")
    parser.add_argument("--eval-samples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    if not args.tokenizer:
        parser.error("--tokenizer is required (or set MODEL_PATH)")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from atomrl.data.dataset import load_and_preprocess_dataset

    started = time.time()
    data = load_and_preprocess_dataset(
        dataset_path=args.dataset,
        tokenizer_path=args.tokenizer,
        max_length=args.max_length,
        chat_template="kimi-k3",
        seed=args.seed,
        last_turn_loss_only=args.last_turn_loss_only,
        min_loss_tokens=args.min_loss_tokens,
        num_workers=args.workers,
        cache_dir=args.cache_dir,
        drop_overlong=True,
        thinking=args.thinking.lower() == "true",
    )

    num_rows = len(data)
    steps = training_steps(
        num_rows, eval_samples=args.eval_samples, batch_size=args.batch_size
    )
    print("\n" + "=" * 72)
    print(
        f"thinking={args.thinking}  max_length={args.max_length}  "
        f"last_turn_loss_only={args.last_turn_loss_only}  "
        f"min_loss_tokens={args.min_loss_tokens}  seed={args.seed}"
    )
    print(f"surviving rows     : {num_rows}")
    print(f"preprocess time    : {(time.time() - started) / 60:.1f} min")
    print(
        f"steps per epoch    : {steps}   "
        f"(rows 0..{steps * args.batch_size - 1}; eval holds the last "
        f"{args.eval_samples} rows, from {num_rows - args.eval_samples})"
    )
    print(f"num_training_steps : {steps * args.epochs}   ({args.epochs} epochs)")

    lengths = sorted(len(row["input_ids"]) for row in data)
    if lengths:
        print("-" * 72)
        print(
            f"row length: mean {sum(lengths) / len(lengths):.0f}   "
            f"p50 {_percentile(lengths, 0.50)}   p90 {_percentile(lengths, 0.90)}   "
            f"p99 {_percentile(lengths, 0.99)}   max {lengths[-1]}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
