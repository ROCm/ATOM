# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Rule-based reward worker: a deterministic placeholder sequence reward.

No trainer constructs it; the trainers score their rollouts with
``reward.scorer`` (``REWARD_REGISTRY``)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import torch

from atomrl.core.protocol import DataProto
from atomrl.workers.base_worker import BaseWorker

logger = logging.getLogger(__name__)


def _default_sequence_reward(batch: DataProto) -> torch.Tensor:
    """Deterministic placeholder reward from token ids (no external deps)."""
    input_ids = batch["input_ids"].float()
    scores = input_ids.sum(dim=-1) / max(1, input_ids.shape[-1])
    return scores


class RewardWorker(BaseWorker):
    """Computes scalar or vector rewards packaged back into :class:`DataProto`."""

    def __init__(
        self, rank: int, world_size: int, config: dict[str, Any] | None = None
    ) -> None:
        super().__init__(rank, world_size, config)
        self._fn: Callable[[DataProto], torch.Tensor] | None = None

    def init_model(self) -> None:
        """Use the built-in placeholder reward; there is no model to load."""
        self._fn = _default_sequence_reward
        self._log.info("RewardWorker: using default_sequence_reward.")

    def compute_rewards(self, batch: DataProto) -> DataProto:
        """Attach ``rewards`` tensor [batch] or [batch, seq] to a new proto."""
        if "input_ids" not in batch.tensors:
            raise KeyError("batch must contain 'input_ids'")
        if self._fn is None:
            raise RuntimeError("init_model() must be called before compute_rewards().")
        rewards = self._fn(batch).detach().cpu()
        return DataProto(
            tensors={"rewards": rewards, "input_ids": batch["input_ids"]},
            meta=dict(batch.meta),
        )

    def cleanup(self) -> None:
        self._fn = None
        super().cleanup()
