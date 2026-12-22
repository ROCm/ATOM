# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CriticWorker.train_step picks its values and mask without tensor truthiness."""

from __future__ import annotations

from contextlib import nullcontext

import pytest
import torch
from atomrl.algorithms.loss_functions import value_loss
from atomrl.core.protocol import DataProto
from atomrl.workers.critic_worker import CriticWorker

_VALUES = torch.tensor([[0.5, -0.2, 0.9, 0.1], [0.3, 0.7, -0.4, 0.8]])


class _TrainEngine:
    """Runs the worker's loss on fixed model outputs, as an engine's train step does."""

    def __init__(self, output_key: str) -> None:
        self.output_key = output_key
        self.losses: list[float] = []
        self.scheduler_steps = 0

    def train_mode(self):
        return nullcontext()

    def train_batch(self, data: dict, loss_fn) -> dict:
        values = _VALUES.clone().requires_grad_(True)
        loss, metrics = loss_fn({self.output_key: values}, data)
        loss.backward()
        self.losses.append(float(loss.detach()))
        return {"loss": float(loss.detach()), "metrics": metrics}

    def lr_scheduler_step(self) -> None:
        self.scheduler_steps += 1


def _batch() -> DataProto:
    return DataProto(
        tensors={
            "input_ids": torch.arange(10).reshape(2, 5),
            # Row 0 is right-padded, row 1 left-padded; prompts are 2 tokens.
            "attention_mask": torch.tensor([[1, 1, 1, 1, 0], [0, 1, 1, 1, 1]]),
            "response_mask": torch.tensor([[0, 1, 1, 0], [0, 0, 1, 1]]),
            "values": torch.tensor([[0.4, 0.0, 0.5, 0.2], [0.1, 0.6, 0.0, 0.5]]),
            "returns": torch.tensor([[0.0, 1.0, 1.0, 1.0], [0.0, 0.0, -1.0, -1.0]]),
        }
    )


# A "log_probs" output stands in for the values only when the config allows it.
_ALLOW_LOG_PROBS = {"critic": {"allow_log_prob_values": True}}


@pytest.mark.parametrize("output_key", ["values", "log_probs"])
def test_train_step_uses_model_values_and_response_mask(output_key: str) -> None:
    # "values" is the value head's output; engines without one give "log_probs".
    worker = CriticWorker(rank=0, world_size=1, config=_ALLOW_LOG_PROBS)
    worker._engine = engine = _TrainEngine(output_key)
    worker._device = torch.device("cpu")
    batch = _batch()

    metrics = worker.train_step(batch)

    t = batch.tensors
    expected = value_loss(
        _VALUES, t["values"], t["returns"], 0.2, mask=t["response_mask"].float()
    )
    # The attention mask, aligned to the returns, would give a different loss.
    unexpected = value_loss(
        _VALUES,
        t["values"],
        t["returns"],
        0.2,
        mask=t["attention_mask"][:, 1:].float(),
    )
    assert float(expected) != pytest.approx(float(unexpected))
    assert engine.losses == [pytest.approx(float(expected))]
    assert metrics["critic_loss"] == pytest.approx(float(expected))
    assert engine.scheduler_steps == 1


@pytest.mark.parametrize("output_key", ["values", "log_probs"])
def test_train_step_falls_back_to_shifted_attention_mask(output_key: str) -> None:
    # Without response_mask the [B, S] attention mask is used without its
    # column 0, so that it lines up with the [B, S-1] returns.
    worker = CriticWorker(rank=0, world_size=1, config=_ALLOW_LOG_PROBS)
    worker._engine = engine = _TrainEngine(output_key)
    worker._device = torch.device("cpu")
    batch = _batch()
    t = batch.tensors
    del t["response_mask"]

    metrics = worker.train_step(batch)

    def loss(mask: torch.Tensor) -> float:
        return float(
            value_loss(_VALUES, t["values"], t["returns"], 0.2, mask=mask.float())
        )

    expected = loss(t["attention_mask"][:, 1:])
    # Dropping the last column instead would give a different loss.
    assert expected != pytest.approx(loss(t["attention_mask"][:, :-1]))
    assert engine.losses == [pytest.approx(expected)]
    assert metrics["critic_loss"] == pytest.approx(expected)


class _NarrowTrainEngine(_TrainEngine):
    """Gives values one column narrower than the returns."""

    def train_batch(self, data: dict, loss_fn) -> dict:
        values = _VALUES[:, :3].clone().requires_grad_(True)
        loss, metrics = loss_fn({self.output_key: values}, data)
        self.losses.append(float(loss.detach()))
        return {"loss": float(loss.detach()), "metrics": metrics}


def test_train_step_cuts_the_mask_like_the_values() -> None:
    # Values narrower than the returns keep their first columns; the mask must
    # keep the same columns, not its last ones.
    worker = CriticWorker(rank=0, world_size=1, config={})
    worker._engine = engine = _NarrowTrainEngine("values")
    worker._device = torch.device("cpu")
    batch = _batch()
    t = batch.tensors

    metrics = worker.train_step(batch)

    def loss(mask: torch.Tensor) -> float:
        return float(
            value_loss(
                _VALUES[:, :3],
                t["values"][:, :3],
                t["returns"][:, :3],
                0.2,
                mask=mask.float(),
            )
        )

    expected = loss(t["response_mask"][:, :3])
    assert expected != pytest.approx(loss(t["response_mask"][:, -3:]))
    assert engine.losses == [pytest.approx(expected)]
    assert metrics["critic_loss"] == pytest.approx(expected)
