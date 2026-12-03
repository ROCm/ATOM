#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Warm the token cache and print the steps for the exact packed recipe."""

import argparse
from pathlib import Path

from atomrl.core.config import load_config
from atomrl.data.dataset import load_and_preprocess_dataset
from atomrl.data.multipack import plan_dataset

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/train_from_scratch.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    args = parser.parse_args()
    config = load_config(
        args.config, [*args.overrides, f"dataset.cache_dir={args.cache_dir}"]
    )
    spec, data = config.algorithm.spec_distill, config.dataset
    if spec.anchor_allocation != "packed":
        parser.error("this preprocessor requires a packed DSpark configuration")
    rows = load_and_preprocess_dataset(
        dataset_path=config.reward.dataset,
        tokenizer_path=config.policy.model_name,
        max_length=config.policy.max_total_sequence_length,
        chat_template=data.chat_template,
        seed=config.seed,
        last_turn_loss_only=data.last_turn_loss_only,
        min_loss_tokens=data.min_loss_tokens,
        num_workers=data.num_preprocess_workers,
        cache_dir=data.cache_dir,
        drop_overlong=data.drop_overlong,
        thinking=data.thinking,
    )
    ranks = config.cluster.num_nodes * config.cluster.gpus_per_node
    plans, per_epoch, steps = plan_dataset(rows, config, ranks)
    print(f"Surviving rows: {len(rows)}; draft ranks: {ranks}")
    print(f"Planned steps by epoch: {[len(plan) for plan in plans]}")
    print(f"Training steps per full epoch: {per_epoch}")
    print(f"num_training_steps={steps}")


if __name__ == "__main__":
    main()
