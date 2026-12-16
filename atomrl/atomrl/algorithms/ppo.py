# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Proximal Policy Optimization (PPO) with GAE and value loss."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from atomrl.algorithms.base_algorithm import BaseAlgorithm
from atomrl.algorithms.loss_functions import (
    policy_gradient_loss,
    reference_kl_penalty,
    value_loss,
)
from atomrl.core.protocol import DataProto
from atomrl.core.registry import ALGORITHM_REGISTRY
from atomrl.core.types import AlgorithmName


def _response_mask(batch: DataProto, width: int) -> Tensor | None:
    if "response_mask" in batch.tensors:
        return batch.tensors["response_mask"].to(dtype=torch.bool)
    if "attention_mask" in batch.tensors:
        # attention_mask is [B, S]; the response tensors are [B, S-1] and their
        # column t is token t + 1. Keep the last ``width`` columns: this drops
        # column 0, and leaves a mask already of that width as it is.
        return batch.tensors["attention_mask"][:, -width:].to(dtype=torch.bool)
    return None


class PPOAlgorithm(BaseAlgorithm):
    """Standard PPO with clipped surrogate, optional KL to reference, and value loss."""

    def compute_loss(self, batch: DataProto) -> tuple[Tensor, dict[str, Any]]:
        required = ("log_probs", "old_log_probs", "advantages", "values", "returns")
        for k in required:
            if k not in batch.tensors:
                raise KeyError(f"PPO loss missing tensor '{k}'.")

        logp = batch.tensors["log_probs"]
        old_logp = batch.tensors["old_log_probs"]
        adv = batch.tensors["advantages"]
        values = batch.tensors["values"]
        rets = batch.tensors["returns"]
        # The log-probs, advantages, values and returns are response-aligned
        # ([B, S-1]); attention_mask is [B, S].
        mask = _response_mask(batch, adv.shape[-1])
        if mask is None:
            mask_t = torch.ones_like(adv)
        else:
            mask_t = mask.to(dtype=adv.dtype)

        clip = self._config.algorithm.ppo.clip_ratio
        pg = policy_gradient_loss(logp, old_logp, adv, clip, mask=mask_t)

        old_values = batch.tensors.get("old_values", values.detach())
        vf = value_loss(values, old_values, rets, clip, mask=mask_t)

        loss = pg + 0.5 * vf
        metrics: dict[str, Any] = {
            "loss_pg": float(pg.detach().cpu()),
            "loss_vf": float(vf.detach().cpu()),
        }

        ref_kl = reference_kl_penalty(
            self._config.algorithm.name,
            self._kl_settings,
            logp,
            batch.tensors.get("ref_log_probs"),
            mask=mask_t,
        )
        if ref_kl is not None:
            loss = loss + ref_kl.coeff * ref_kl.value
            metrics["kl"] = float(ref_kl.value.detach().cpu())

        # Optional value clip diagnostics
        with torch.no_grad():
            metrics["explained_variance"] = float(
                1.0
                - F.mse_loss(values[mask_t.bool()], rets[mask_t.bool()])
                / torch.var(rets[mask_t.bool()].float()).clamp_min(1e-8)
                if bool(mask_t.sum() > 0)
                else 0.0
            )

        metrics["loss_total"] = float(loss.detach().cpu())
        return loss, metrics


ALGORITHM_REGISTRY.register(AlgorithmName.PPO.value, PPOAlgorithm)
