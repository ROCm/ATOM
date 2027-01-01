# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""PPOAlgorithm.compute_loss masks with the response-aligned mask."""

from __future__ import annotations

import pytest
import torch
from atomrl.algorithms.loss_functions import (
    policy_gradient_loss,
    reference_kl_loss,
    value_loss,
)
from atomrl.algorithms.ppo import PPOAlgorithm
from atomrl.core.config import AtomRLConfig
from atomrl.core.protocol import DataProto


def _algo() -> PPOAlgorithm:
    cfg = AtomRLConfig()
    cfg.algorithm.name = "ppo"
    cfg.algorithm.ppo.clip_ratio = 0.2
    cfg.algorithm.ppo.kl_coeff = 0.1
    return PPOAlgorithm(cfg)


def _batch() -> DataProto:
    # Rollout layout: attention_mask is [B, S]; the log-probs, advantages,
    # values, returns and response_mask are [B, S-1], shifted by one token.
    return DataProto(
        tensors={
            "input_ids": torch.arange(10).reshape(2, 5),
            # Row 0 is right-padded, row 1 left-padded; prompts are 2 tokens.
            "attention_mask": torch.tensor([[1, 1, 1, 1, 0], [0, 1, 1, 1, 1]]),
            "response_mask": torch.tensor([[0, 1, 1, 0], [0, 0, 1, 1]]),
            "log_probs": torch.tensor(
                [[-1.0, -0.6, -1.4, -0.3], [-0.8, -1.2, -0.2, -0.9]]
            ).requires_grad_(True),
            "old_log_probs": torch.tensor(
                [[-1.1, -0.9, -1.0, -0.5], [-0.7, -1.0, -0.6, -0.4]]
            ),
            "ref_log_probs": torch.tensor(
                [[-1.2, -0.5, -1.1, -0.6], [-0.9, -1.1, -0.4, -0.7]]
            ),
            "advantages": torch.tensor([[0.0, 1.0, -0.5, 0.8], [0.0, 0.0, 1.2, -0.7]]),
            "values": torch.tensor([[0.4, 0.0, 0.5, 0.2], [0.1, 0.6, 0.0, 0.5]]),
            "returns": torch.tensor([[0.0, 1.0, 1.0, 1.0], [0.0, 0.0, -1.0, -1.0]]),
        }
    )


def test_compute_loss_uses_response_mask_on_shifted_tensors() -> None:
    batch = _batch()

    loss, metrics = _algo().compute_loss(batch)

    t = batch.tensors
    mask = t["response_mask"].float()
    logp = t["log_probs"].detach()
    pg = policy_gradient_loss(logp, t["old_log_probs"], t["advantages"], 0.2, mask=mask)
    vf = value_loss(t["values"], t["values"], t["returns"], 0.2, mask=mask)
    kl = reference_kl_loss(logp, t["ref_log_probs"], mask=mask, kl_type="kl")
    assert metrics["loss_pg"] == pytest.approx(float(pg))
    assert metrics["loss_vf"] == pytest.approx(float(vf))
    assert metrics["kl"] == pytest.approx(float(kl))
    assert float(loss.detach()) == pytest.approx(float(pg + 0.5 * vf + 0.1 * kl))
    loss.backward()
    # Prompt tokens (response_mask 0) get no gradient.
    assert torch.all(t["log_probs"].grad[t["response_mask"] == 0] == 0)


def test_compute_loss_falls_back_to_shifted_attention_mask() -> None:
    # Without response_mask the [B, S] attention mask is used without its
    # column 0, so that it lines up with the [B, S-1] response tensors.
    batch = _batch()
    t = batch.tensors
    del t["response_mask"]

    _, metrics = _algo().compute_loss(batch)

    logp = t["log_probs"].detach()

    def terms(mask: torch.Tensor) -> tuple[float, float, float]:
        mask = mask.float()
        pg = policy_gradient_loss(
            logp, t["old_log_probs"], t["advantages"], 0.2, mask=mask
        )
        vf = value_loss(t["values"], t["values"], t["returns"], 0.2, mask=mask)
        kl = reference_kl_loss(logp, t["ref_log_probs"], mask=mask, kl_type="kl")
        return float(pg), float(vf), float(kl)

    pg, vf, kl = terms(t["attention_mask"][:, 1:])
    # Dropping the last column instead would give other losses.
    assert (pg, vf, kl) != pytest.approx(terms(t["attention_mask"][:, :-1]))
    assert metrics["loss_pg"] == pytest.approx(pg)
    assert metrics["loss_vf"] == pytest.approx(vf)
    assert metrics["kl"] == pytest.approx(kl)
