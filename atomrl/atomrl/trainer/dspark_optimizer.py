# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Build the online DSpark draft co-training optimizer and its LR scheduler."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LRScheduler

if TYPE_CHECKING:
    from atomrl.core.config import PolicyConfig
    from atomrl.lumen.quantize.optimizer_manager import FP32MasterWeightOptimizer


class _DraftOptimizerOverride:
    def __init__(
        self,
        policy: Any,
        *,
        learning_rate: float | None,
        weight_decay: float | None,
    ) -> None:
        self._policy = policy
        if learning_rate is not None:
            self.learning_rate = float(learning_rate)
        if weight_decay is not None:
            self.weight_decay = float(weight_decay)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._policy, name)


def build_dspark_optimizer(
    model: nn.Module,
    policy: PolicyConfig,
    *,
    total_steps: int,
    learning_rate: float | None = None,
    weight_decay: float | None = None,
) -> tuple[FP32MasterWeightOptimizer, LRScheduler]:
    """Return AtomRL's FP32 master AdamW and its attached scheduler.

    The draft follows the policy's schedule (warmup, decay, min_lr) with its
    own learning rate and weight decay. Only AdamW is supported, as for the
    FSDP policy engine the draft trains next to.
    """
    from atomrl.lumen.quantize.optimizer_manager import (
        FP32MasterWeightOptimizer,
        build_training_scheduler,
    )

    if learning_rate is not None or weight_decay is not None:
        policy = _DraftOptimizerOverride(
            policy,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        )
    # The actor passes the policy's optimizer_type as ``optimizer``.
    name = str(
        getattr(policy, "optimizer", None)
        or getattr(policy, "optimizer_type", None)
        or "adamw"
    ).lower()
    if name != "adamw":
        raise ValueError(
            f"Unsupported draft optimizer {name!r}; online draft co-training "
            "supports only 'adamw'."
        )
    optimizer = FP32MasterWeightOptimizer(
        model.parameters(),
        AdamW,
        lr=policy.learning_rate,
        weight_decay=policy.weight_decay,
    )

    scheduler = build_training_scheduler(optimizer, policy, total_steps=total_steps)
    optimizer.scheduler = scheduler
    return optimizer, scheduler
