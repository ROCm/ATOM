# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Build the spec-distillation optimizer and its learning-rate scheduler."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LRScheduler

if TYPE_CHECKING:
    from atomrl.core.config import PolicyConfig
    from atomrl.lumen.quantize.optimizer_manager import FP32MasterWeightOptimizer


# Vocabulary projections and embedding-like factors stay on AdamW, including
# the two factors of DSpark's Markov head (Lumen-RL Pro, 20480977).
_ADAMW_NAME_HINTS = ("embed_tokens", "lm_head", "codebook", "markov_w1", "markov_w2")


def require_muon() -> type[Optimizer]:
    """Return PyTorch's Muon class, or fail before starting a Muon run."""
    muon = getattr(torch.optim, "Muon", None)
    if muon is None:
        raise RuntimeError(
            "policy.optimizer=muon requires torch.optim.Muon; "
            "install a PyTorch build that provides it."
        )
    return muon


def _is_muon_parameter(name: str, param: nn.Parameter) -> bool:
    return (
        param.ndim == 2
        and min(param.shape) > 1
        and not any(hint in name for hint in _ADAMW_NAME_HINTS)
    )


class _MuonAdamW(Optimizer):
    """One PyTorch state dict and group list for two native update rules."""

    def __init__(self, optimizers: dict[str, Optimizer], *, learning_rate: float):
        self._optimizers = optimizers
        groups = [
            {**group, "optimizer": name}
            for name, optimizer in optimizers.items()
            for group in optimizer.param_groups
        ]
        # Transformers uses defaults["lr"] to turn min_lr into a shared
        # ratio, so each group reaches its own proportionally scaled floor.
        super().__init__(groups, defaults={"lr": learning_rate})

    def load_state_dict(self, state_dict):
        # PyTorch validates group counts and lengths, but does not check the
        # algorithm assignment. Do not silently restore a different rule.
        if [group.get("optimizer") for group in state_dict["param_groups"]] != [
            group["optimizer"] for group in self.param_groups
        ]:
            raise ValueError("Checkpoint does not match the Muon/AdamW groups.")
        super().load_state_dict(state_dict)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            optimizer = self._optimizers[group["optimizer"]]
            # Schedulers mutate the parent groups and load_state_dict replaces
            # them and the state mapping. Always use those current objects.
            optimizer.param_groups = [group]
            optimizer.state = self.state
            optimizer.step()
        return loss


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
    """Return AtomRL's FP32 master optimizer and its attached scheduler.

    AdamW remains the default. Muon mode classifies trainable parameters by
    their model names, before the wrapper creates the corresponding masters.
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
    name = getattr(policy, "optimizer", "adamw")
    if name == "adamw":
        optimizer = FP32MasterWeightOptimizer(
            model.parameters(),
            AdamW,
            lr=policy.learning_rate,
            weight_decay=policy.weight_decay,
        )
    elif name == "muon":
        muon_cls = require_muon()
        parameters = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        if not parameters:
            raise ValueError("Muon mode needs at least one trainable parameter.")
        use_muon = [_is_muon_parameter(n, p) for n, p in parameters]

        def optimizer_factory(masters: list[nn.Parameter]) -> Optimizer:
            muon_params, adamw_params = [], []
            for is_muon, param in zip(use_muon, masters, strict=True):
                (muon_params if is_muon else adamw_params).append(param)
            optimizers: dict[str, Optimizer] = {}
            # AdamW runs at policy.learning_rate and remains the primary LR
            # reported by FP32MasterWeightOptimizer.get_learning_rate().
            if adamw_params:
                optimizers["adamw"] = AdamW(
                    adamw_params,
                    lr=policy.learning_rate,
                    weight_decay=policy.weight_decay,
                )
            if muon_params:
                optimizers["muon"] = muon_cls(
                    muon_params,
                    lr=(
                        policy.learning_rate
                        if policy.muon_lr is None
                        else policy.muon_lr
                    ),
                    momentum=policy.muon_momentum,
                    nesterov=policy.muon_nesterov,
                    weight_decay=policy.muon_weight_decay,
                    ns_steps=policy.muon_ns_steps,
                    adjust_lr_fn=policy.muon_adjust_lr_fn,
                )
            return _MuonAdamW(optimizers, learning_rate=policy.learning_rate)

        optimizer = FP32MasterWeightOptimizer(
            (param for _, param in parameters), optimizer_factory, zero_nan_grads=True
        )
    else:
        raise ValueError(f"Unsupported optimizer {name!r}; use 'adamw' or 'muon'.")

    scheduler = build_training_scheduler(optimizer, policy, total_steps=total_steps)
    optimizer.scheduler = scheduler
    return optimizer, scheduler
