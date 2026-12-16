# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CriticWorker warns once when the engine has no value head."""

from __future__ import annotations

import logging
from contextlib import nullcontext

import pytest
import torch
from atomrl.core.protocol import DataProto
from atomrl.workers import critic_worker
from atomrl.workers.critic_worker import CriticWorker

_OUT = torch.tensor([[0.5, -0.2, 0.9, 0.1], [0.3, 0.7, -0.4, 0.8]])


class _Engine:
    """Returns ``output_key`` from both the inference and the training forward."""

    def __init__(self, output_key: str) -> None:
        self.output_key = output_key

    def eval_mode(self):
        return nullcontext()

    def train_mode(self):
        return nullcontext()

    def infer_batch(self, data: dict) -> dict:
        return {"model_output": {self.output_key: _OUT.clone()}}

    def train_batch(self, data: dict, loss_fn) -> dict:
        loss, metrics = loss_fn({self.output_key: _OUT.clone()}, data)
        return {"loss": float(loss.detach()), "metrics": metrics}

    def lr_scheduler_step(self) -> None:
        pass


def _batch() -> DataProto:
    return DataProto(
        tensors={
            "input_ids": torch.arange(10).reshape(2, 5),
            "attention_mask": torch.ones(2, 5, dtype=torch.long),
            "response_mask": torch.tensor([[0, 1, 1, 1], [0, 0, 1, 1]]),
            "returns": torch.tensor([[0.0, 1.0, 1.0, 1.0], [0.0, 0.0, -1.0, -1.0]]),
        }
    )


def _run(
    output_key: str,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> list[str]:
    # The warning is once per process: start as a fresh process would.
    monkeypatch.setattr(CriticWorker, "_no_value_head_warned", False, raising=False)
    worker = CriticWorker(rank=0, world_size=1, config={})
    worker._engine = _Engine(output_key)
    worker._device = torch.device("cpu")
    batch = _batch()
    with caplog.at_level(logging.WARNING, logger=critic_worker.__name__):
        for _ in range(2):
            batch.tensors["values"] = worker.compute_values(batch).tensors["values"]
            worker.train_step(batch)
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == critic_worker.__name__ and r.levelno == logging.WARNING
    ]


def test_log_probs_as_values_warns_once(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The values are still the log-probs; only the warning is new.
    warnings = _run("log_probs", caplog, monkeypatch)
    assert len(warnings) == 1
    assert "no value head" in warnings[0]


def test_value_head_output_does_not_warn(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _run("values", caplog, monkeypatch) == []
