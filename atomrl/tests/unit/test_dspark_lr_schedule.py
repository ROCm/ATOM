# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The LR curve the DSpark recipe gets from atomrl's scheduler builder.

The recipe's hyperparameters were tuned against a hand-written warmup + cosine
schedule. The trainer builds its schedule through ``build_training_scheduler``
instead, so this pins that the two produce the same learning rate at every
step.
"""

from __future__ import annotations

import math

import torch
from atomrl.core.config import PolicyConfig

from tests.unit.optimizer_manager_loader import load_optimizer_manager

_optimizer_manager = load_optimizer_manager()
FP32MasterWeightOptimizer = _optimizer_manager.FP32MasterWeightOptimizer
build_training_scheduler = _optimizer_manager.build_training_scheduler

LEARNING_RATE = 5e-5
MIN_LR = 2e-6
WARMUP_RATIO = 0.04
# Any count whose warmup share is not whole, so the rounding down shows.
TOTAL_STEPS = 12345
WARMUP_STEPS = 493


def _reference_lr(step: int) -> float:
    if step <= WARMUP_STEPS:
        return LEARNING_RATE * step / WARMUP_STEPS
    progress = (step - WARMUP_STEPS) / (TOTAL_STEPS - WARMUP_STEPS)
    return MIN_LR + 0.5 * (math.cos(math.pi * progress) + 1.0) * (
        LEARNING_RATE - MIN_LR
    )


def test_k3_cosine_schedule_matches_original_formula():
    assert int(WARMUP_RATIO * TOTAL_STEPS) == WARMUP_STEPS
    policy = PolicyConfig(
        learning_rate=LEARNING_RATE,
        min_lr=MIN_LR,
        warmup_ratio=WARMUP_RATIO,
        lr_decay_style="cosine",
    )
    weight = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    optimizer = FP32MasterWeightOptimizer(
        [weight], torch.optim.AdamW, lr=LEARNING_RATE, weight_decay=0.0
    )
    scheduler = build_training_scheduler(optimizer, policy, total_steps=TOTAL_STEPS)

    # One real step so the scheduler does not warn about being stepped first;
    # the gradient is absent, so it changes nothing.
    optimizer.step()

    worst = 0.0
    for step in range(TOTAL_STEPS + 1):
        actual = optimizer.get_learning_rate()
        expected = _reference_lr(step)
        if expected == 0.0:
            assert actual == 0.0
        else:
            worst = max(worst, abs(actual - expected) / expected)
        scheduler.step()

    assert worst < 1e-9
    # The curve ends on the floor rather than at zero.
    assert math.isclose(_reference_lr(TOTAL_STEPS), MIN_LR, rel_tol=1e-12)
