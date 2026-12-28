# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Qwen3-30B-A3B training components.

Backends:

- ``atomrl.lumen.models.qwen3_30b_a3b.megatron`` for Megatron pretraining.
- ``atomrl.lumen.models.qwen3_30b_a3b.fsdp`` for Transformers + FSDP2 DP x EP
  full-parameter training.

Megatron APIs remain re-exported here for backward compatibility.
"""

try:
    from atomrl.lumen.models.qwen3_30b_a3b.megatron import (
        QWEN3_30B_A3B_CONFIG,
        add_pretrain_args,
        apply_fp8_training,
        apply_lora,
        forward_step,
        lumen_gpt_builder,
        train_valid_test_datasets_provider,
    )
except ModuleNotFoundError as exc:
    if not (exc.name or "").startswith("megatron"):
        raise
    __all__: list[str] = []
else:
    __all__ = [
        "QWEN3_30B_A3B_CONFIG",
        "add_pretrain_args",
        "apply_fp8_training",
        "apply_lora",
        "forward_step",
        "lumen_gpt_builder",
        "train_valid_test_datasets_provider",
    ]
