# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

###############################################################################
#
# See LICENSE for license information.
###############################################################################

"""Transformers + FSDP2 backend for Qwen3-30B-A3B."""

from atomrl.lumen.models.qwen3_30b_a3b.fsdp.pretrain import (
    QWEN3_30B_A3B_CONFIG,
    AlpacaDataset,
    EPShardedMoeBlock,
    FSDPTrainer,
    ParallelGroups,
    apply_fsdp2,
    build_model,
    create_parallel_groups,
    get_args,
    main,
    shard_moe_experts,
)

__all__ = [
    "QWEN3_30B_A3B_CONFIG",
    "AlpacaDataset",
    "EPShardedMoeBlock",
    "FSDPTrainer",
    "ParallelGroups",
    "apply_fsdp2",
    "build_model",
    "create_parallel_groups",
    "get_args",
    "main",
    "shard_moe_experts",
]
