# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CriticWorker without a value head: refused unless allowed, then warned once."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch
from atomrl.core import config as core_config
from atomrl.core.protocol import DataProto
from atomrl.engine.training import config as training_config
from atomrl.engine.training.base_engine import EngineRegistry
from atomrl.trainer.rl_trainer import RLTrainer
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


_ALLOW_LOG_PROBS = {"critic": {"allow_log_prob_values": True}}


def _worker(output_key: str, config: dict) -> CriticWorker:
    worker = CriticWorker(rank=0, world_size=1, config=config)
    worker._engine = _Engine(output_key)
    worker._device = torch.device("cpu")
    return worker


def _run(
    output_key: str,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    config: dict,
) -> list[str]:
    # The warning is once per process: start as a fresh process would.
    monkeypatch.setattr(CriticWorker, "_no_value_head_warned", False, raising=False)
    worker = _worker(output_key, config)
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
    # Allowed, the values are still the log-probs, with one warning.
    warnings = _run("log_probs", caplog, monkeypatch, _ALLOW_LOG_PROBS)
    assert len(warnings) == 1
    assert "no value head" in warnings[0]


def test_value_head_output_does_not_warn(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A value head needs no permission and gets no warning.
    assert _run("values", caplog, monkeypatch, {}) == []


@pytest.mark.parametrize(
    "config", [{}, {"critic": {"allow_log_prob_values": False}}], ids=["unset", "false"]
)
def test_log_probs_as_values_are_refused_by_default(config: dict) -> None:
    worker = _worker("log_probs", config)
    batch = _batch()
    with pytest.raises(ValueError, match="allow_log_prob_values"):
        worker.compute_values(batch)
    batch.tensors["values"] = _OUT.clone()
    with pytest.raises(ValueError, match="allow_log_prob_values"):
        worker.train_step(batch)


class _LanguageModelEngine:
    """Stands in for the FSDP2 language model engine, which has no value head."""

    built: ClassVar[list[str]] = []

    def __init__(self, model_config, engine_config, optimizer_config, model_name):
        self.model_name = model_name

    def initialize(self) -> None:
        _LanguageModelEngine.built.append(self.model_name)


def _registry_without_value_model(monkeypatch: pytest.MonkeyPatch) -> None:
    def get_engine_cls(model_type: str, backend: str) -> type:
        # As EngineRegistry does for a model type it has no engine for.
        assert model_type == "language_model", f"Unknown model_type: {model_type}"
        return _LanguageModelEngine

    monkeypatch.setattr(EngineRegistry, "get_engine_cls", get_engine_cls)
    monkeypatch.setattr(_LanguageModelEngine, "built", [])


def test_init_model_without_value_model_is_refused_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _registry_without_value_model(monkeypatch)
    worker = CriticWorker(rank=0, world_size=1, config={"policy": {"model_name": "m"}})
    with pytest.raises(ValueError, match="no value_model engine .* fsdp2"):
        worker.init_model()
    assert _LanguageModelEngine.built == []


def test_init_model_without_value_model_runs_when_allowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _registry_without_value_model(monkeypatch)
    config = {"critic": {"allow_log_prob_values": True}, "policy": {"model_name": "m"}}
    worker = CriticWorker(rank=0, world_size=1, config=config)
    worker.init_model()
    assert _LanguageModelEngine.built == ["m"]


@pytest.mark.parametrize("allowed", [False, True])
def test_trainer_passes_allow_log_prob_values_to_the_critic(
    monkeypatch: pytest.MonkeyPatch, allowed: bool
) -> None:
    _registry_without_value_model(monkeypatch)
    trainer = object.__new__(RLTrainer)
    trainer.config = SimpleNamespace(
        critic=core_config.CriticConfig(enabled=True, allow_log_prob_values=allowed),
        policy=SimpleNamespace(model_name="m", training=SimpleNamespace()),
    )
    worker = CriticWorker(rank=0, world_size=1, config=trainer._critic_config_dict())
    if allowed:
        worker.init_model()
        assert _LanguageModelEngine.built == ["m"]
    else:
        with pytest.raises(ValueError, match="no value_model engine"):
            worker.init_model()
        assert _LanguageModelEngine.built == []


@pytest.mark.parametrize("module", [core_config, training_config])
def test_allow_log_prob_values_defaults_to_false(module) -> None:
    assert module.CriticConfig().allow_log_prob_values is False
