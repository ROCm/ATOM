# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CriticWorker.compute_values returns values on the device of the batch they join."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import torch
from atomrl.algorithms.advantage_estimators import (
    _gae_returns,
    _scalar_rewards_to_token_rewards,
    compute_gae_advantage,
)
from atomrl.core.protocol import DataProto
from atomrl.trainer.metric_utils import compute_data_metrics
from atomrl.workers.critic_worker import CriticWorker


class _ValueEngine:
    """Returns one value per response position, on the device of its inputs."""

    def eval_mode(self):
        return nullcontext()

    def infer_batch(self, data: dict) -> dict:
        ids = data["input_ids"]
        values = torch.arange(ids.numel() - ids.shape[0], dtype=torch.float32)
        values = values.reshape(ids.shape[0], ids.shape[1] - 1) / 10.0
        return {"model_output": {"values": values.to(ids.device)}}


def _worker(device: str) -> CriticWorker:
    worker = CriticWorker(rank=0, world_size=1, config={})
    worker._engine = _ValueEngine()
    worker._device = torch.device(device)
    return worker


def _batch(device: str) -> DataProto:
    attention_mask = torch.tensor([[1, 1, 1, 1, 1], [0, 1, 1, 1, 1]])
    response_mask = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 1]])
    return DataProto(
        tensors={
            "input_ids": torch.arange(10).reshape(2, 5).to(device),
            "attention_mask": attention_mask.to(device),
            "response_mask": response_mask.to(device),
            "rewards": torch.tensor([1.0, 0.0]).to(device),
        }
    )


def test_values_stay_on_the_batch_device_for_gae() -> None:
    # The critic and the batch on one accelerator; ``meta`` stands in for the
    # GPU so the test runs on CPU. GAE then mixes the values with the rewards
    # and the mask, so they must all be on one device.
    batch = _batch("meta")
    values = _worker("meta").compute_values(batch).tensors["values"]

    assert values.device == batch.tensors["rewards"].device
    mask = batch.tensors["response_mask"].bool()
    token_rewards = _scalar_rewards_to_token_rewards(batch.tensors["rewards"], mask)
    adv, ret = _gae_returns(token_rewards, values, mask.float(), gamma=1.0, lam=1.0)
    assert adv.device == ret.device == batch.tensors["rewards"].device
    assert adv.shape == ret.shape == (2, 4)


def test_cpu_run_keeps_values_and_gae_unchanged() -> None:
    batch = _batch("cpu")
    values = _worker("cpu").compute_values(batch).tensors["values"]
    assert values.device.type == "cpu"
    expected = torch.arange(8, dtype=torch.float32).reshape(2, 4) / 10.0
    torch.testing.assert_close(values, expected)

    batch.tensors["values"] = values
    config = SimpleNamespace(
        algorithm=SimpleNamespace(ppo=SimpleNamespace(discount=1.0, gae_lambda=1.0))
    )
    batch = compute_gae_advantage(batch, config)
    for key in ("advantages", "returns"):
        assert batch.tensors[key].device.type == "cpu"
        assert torch.isfinite(batch.tensors[key]).all()
    metrics = compute_data_metrics(batch, use_critic=True)
    assert "critic/values/mean" in metrics
    assert "critic/vf_explained_var" in metrics
