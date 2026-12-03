#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Check the packed Pro recipe in the training image without allocating a GPU."""

import argparse
import sys
from pathlib import Path

from atomrl.core.config import load_config
from atomrl.engine.inference.atom_teacher_engine import _prepare_atom_teacher_settings
from atomrl.models.dspark import require_compiled_flex_attention
from atomrl.trainer.dspark_optimizer import require_muon

EXAMPLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXAMPLE / "benchmark"))
from run_client import check_configs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=EXAMPLE / "configs/train_from_scratch.yaml"
    )
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    args = parser.parse_args()
    config = load_config(args.config, args.overrides)
    if config.num_training_steps <= 0:
        parser.error("set num_training_steps to the value from preprocess_dataset.py")
    if config.policy.optimizer != "muon":
        parser.error("the Pro recipe requires policy.optimizer=muon")
    require_muon()
    spec, teacher = config.algorithm.spec_distill, config.algorithm.teacher
    require_compiled_flex_attention()
    _prepare_atom_teacher_settings(
        teacher.atom, teacher.tensor_parallel_size, spec.aux_hidden_state_layer_ids
    )
    check_configs(Path(teacher.model_name))
    if not Path(config.reward.dataset).is_file():
        parser.error("the prefilled training dataset is not a local file")
    print("Pro configuration, target geometry, Muon and compiled flex are available.")


if __name__ == "__main__":
    main()
