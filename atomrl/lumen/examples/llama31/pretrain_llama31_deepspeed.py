#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""LLaMA 3.1 pretraining entry point for DeepSpeed and Lumen."""

import logging

from atomrl.lumen.models.llama31.deepspeed import DeepSpeedTrainer, get_args


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    DeepSpeedTrainer(get_args()).train()


if __name__ == "__main__":
    main()
