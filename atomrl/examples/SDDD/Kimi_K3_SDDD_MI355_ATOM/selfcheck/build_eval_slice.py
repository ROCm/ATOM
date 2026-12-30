#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Write a fixed eval slice so that eval numbers stay comparable between runs.

The trainer's own eval rows are the tail of the shuffled training set, so they
change whenever the dataset does. Two runs on different datasets then report
eval numbers measured on different rows, and the difference between them says
nothing about the drafts. A slice written once to a file, and listed under
``eval.extra_slices``, is evaluated by every run under its own metric prefix.

This runs the trainer's preprocessing and takes the same tail the trainer
would. The arguments are part of the cache key and decide the shuffle, so they
must match the run whose eval rows are being fixed.

    python3 selfcheck/build_eval_slice.py --dataset "$DATASET_PATH" \
        --tokenizer "$MODEL_PATH" --max-length 32768 --num-samples 128 \
        --cache-dir "$TOKEN_CACHE_DIR" --out "$EVAL_FIXED_PATH"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time

import torch

# Rows whose user turn is a JSON content list (an image turn stored as text).
# The teacher never saw the image, so these are tagged apart from text rows.
_CONTENT_LIST = re.compile(r'\[\s*\{\s*"type"\s*:')


def eval_rows(
    data: list, *, num_samples: int, max_length: int
) -> list[dict[str, torch.Tensor]]:
    """The last ``num_samples`` rows, cut the way the trainer cuts its eval rows."""
    rows = []
    for index in range(len(data) - num_samples, len(data)):
        item = data[index]
        ids = torch.as_tensor(item["input_ids"], dtype=torch.long)[: max_length - 1]
        loss_mask = torch.as_tensor(item["loss_mask"], dtype=torch.long)[: len(ids)]
        if len(loss_mask) < len(ids):
            padding = torch.zeros(len(ids) - len(loss_mask), dtype=torch.long)
            loss_mask = torch.cat([loss_mask, padding])
        rows.append({"input_ids": ids, "loss_mask": loss_mask})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--max-length", type=int, required=True)
    parser.add_argument("--thinking", default="true")
    parser.add_argument("--last-turn-loss-only", default="true")
    parser.add_argument("--min-loss-tokens", type=int, default=14)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-samples", type=int, required=True)
    parser.add_argument("--workers", type=int, default=120)
    parser.add_argument("--cache-dir", default="/dev/shm/atomrl_cache")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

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
    if args.num_samples > num_rows:
        raise SystemExit(f"asked for {args.num_samples} rows, dataset has {num_rows}")
    print(f"preprocessed {num_rows} rows in {(time.time() - started) / 60:.1f} min")

    rows = eval_rows(data, num_samples=args.num_samples, max_length=args.max_length)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    tags = []
    for row in rows:
        text = tokenizer.decode(row["input_ids"][:512].tolist())
        tags.append("image" if _CONTENT_LIST.search(text) else "text")

    params = {
        "dataset": args.dataset,
        "tokenizer": args.tokenizer,
        "max_length": args.max_length,
        "thinking": args.thinking,
        "last_turn_loss_only": args.last_turn_loss_only,
        "min_loss_tokens": args.min_loss_tokens,
        "seed": args.seed,
        "num_samples": args.num_samples,
        "dataset_rows_after_preprocess": num_rows,
    }
    # Two slices are the same slice only if their rows are the same, so store a
    # fingerprint of the rows next to the parameters that produced them.
    digest = hashlib.sha256()
    for row in rows:
        digest.update(row["input_ids"].numpy().tobytes())
    fingerprint = digest.hexdigest()[:16]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(
        {
            "rows": rows,
            "tags": tags,
            "meta": {
                "dataset": args.dataset,
                "params": params,
                "fingerprint": fingerprint,
            },
        },
        args.out,
    )

    lengths = sorted(len(row["input_ids"]) for row in rows)
    supervised = sum(int(row["loss_mask"].sum()) for row in rows) / len(rows)
    print("\n" + "=" * 72)
    print(
        f"slice          : rows {num_rows - args.num_samples}..{num_rows - 1} "
        f"of {num_rows}"
    )
    print(f"fingerprint    : {fingerprint}")
    print(f"tags           : image={tags.count('image')} text={tags.count('text')}")
    print(f"length mean    : {sum(lengths) / len(lengths):.1f}")
    print(
        f"length p50/p90 : {lengths[len(lengths) // 2]} / "
        f"{lengths[int(0.9 * len(lengths))]}"
    )
    print(f"supervised tok : {supervised:.1f} per row")
    print(f"-> {args.out}")
    print(json.dumps(params, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
