# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Without response_mask, every consumer aligns the attention mask the same way.

The attention mask is [B, S]; the log-probs, advantages, values and returns are
[B, S-1], and their column t is token t + 1. The fallback must give the same
result as a response mask equal to the attention mask without its column 0,
and a different one from the attention mask without its last column.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from atomrl.algorithms.advantage_estimators import compute_gae_advantage
from atomrl.algorithms.dapo import DAPOAlgorithm
from atomrl.algorithms.grpo import GRPOAlgorithm
from atomrl.algorithms.kl_controller import FixedKLController, apply_kl_penalty
from atomrl.algorithms.opd import OPDAlgorithm
from atomrl.algorithms.rollout_correction import (
    compute_rollout_correction_and_add_to_batch,
)
from atomrl.core.config import AtomRLConfig, RolloutCorrectionConfig
from atomrl.core.protocol import DataProto
from atomrl.trainer.metric_utils import compute_data_metrics
from atomrl.workers.actor_worker import AtomActorWorker

# Row 0 is right-padded, row 1 left-padded.
ATTENTION_MASK = torch.tensor([[1, 1, 1, 1, 0], [0, 1, 1, 1, 1]])
LOGP = torch.tensor([[-1.0, -0.6, -1.4, -0.3], [-0.8, -1.2, -0.2, -0.9]])
OLD_LOGP = torch.tensor([[-1.1, -0.9, -1.0, -0.5], [-0.7, -1.0, -0.6, -0.4]])
REF_LOGP = torch.tensor([[-1.2, -0.5, -1.1, -0.6], [-0.9, -1.1, -0.4, -0.7]])
VALUES = torch.tensor([[0.4, 0.0, 0.5, 0.2], [0.1, 0.6, 0.0, 0.5]])


def _config(name: str) -> AtomRLConfig:
    cfg = AtomRLConfig()
    cfg.algorithm.name = name
    return cfg


def _policy_tensors() -> dict[str, torch.Tensor]:
    return {
        "log_probs": LOGP.clone(),
        "old_log_probs": OLD_LOGP.clone(),
        "advantages": torch.tensor([1.0, -0.5]),
    }


def _grpo(tensors: dict) -> list[torch.Tensor]:
    loss, _ = GRPOAlgorithm(_config("grpo")).compute_loss(DataProto(tensors=tensors))
    return [loss]


def _dapo(tensors: dict) -> list[torch.Tensor]:
    loss, _ = DAPOAlgorithm(_config("dapo")).compute_loss(DataProto(tensors=tensors))
    return [loss]


def _opd_tensors() -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    return {
        "student_logits": torch.randn(2, 4, 3, generator=gen),
        "teacher_logits": torch.randn(2, 4, 3, generator=gen),
    }


def _opd(tensors: dict) -> list[torch.Tensor]:
    loss, _ = OPDAlgorithm(_config("opd")).compute_loss(DataProto(tensors=tensors))
    return [loss]


def _kl_tensors() -> dict[str, torch.Tensor]:
    return {
        "old_log_probs": OLD_LOGP.clone(),
        "ref_log_probs": REF_LOGP.clone(),
        "rewards": torch.tensor([1.0, -1.0]),
    }


def _kl(tensors: dict) -> list[torch.Tensor]:
    batch, _ = apply_kl_penalty(DataProto(tensors=tensors), FixedKLController(0.1))
    return [batch.tensors["rewards"]]


def _gae_tensors() -> dict[str, torch.Tensor]:
    return {"values": VALUES.clone(), "rewards": torch.tensor([1.0, -1.0])}


def _gae(tensors: dict) -> list[torch.Tensor]:
    batch = compute_gae_advantage(DataProto(tensors=tensors), _config("ppo"))
    return [batch.tensors["advantages"], batch.tensors["returns"]]


def _actor(tensors: dict) -> list[torch.Tensor]:
    worker = object.__new__(AtomActorWorker)
    worker._engine = None
    worker._pol_meta = {"algorithm": "grpo", "algo_config": {}}
    data = {k: v for k, v in tensors.items() if k != "log_probs"}
    loss, _ = worker._policy_loss_fn({"log_probs": tensors["log_probs"]}, data)
    return [loss]


def _metrics_tensors() -> dict[str, torch.Tensor]:
    return {
        "old_log_probs": OLD_LOGP.clone(),
        "advantages": torch.tensor([[0.3, 1.0, -0.5, 0.8], [2.0, 0.1, 1.2, -0.7]]),
        "returns": torch.tensor([[0.0, 1.0, 1.0, 3.0], [-2.0, 0.0, -1.0, -1.0]]),
        "values": VALUES.clone(),
    }


def _metrics(tensors: dict) -> list[torch.Tensor]:
    metrics = compute_data_metrics(DataProto(tensors=tensors), use_critic=True)
    # The length metrics count tokens and do not read the response tensors.
    keys = sorted(k for k in metrics if k.startswith("critic/"))
    assert keys
    return [torch.tensor([metrics[k] for k in keys])]


# Position 0 of row 1 (attention column 1) is far off the old log-prob.
_ROLLOUT_LOGP = OLD_LOGP + torch.tensor([[0.0, 0.0, 0.0, 0.0], [-2.0, 0.0, 0.0, 0.0]])
_REJECT = RolloutCorrectionConfig(
    rollout_is="token", rollout_rs="token_k2", rollout_rs_threshold=0.5
)


def _correction_tensors() -> dict[str, torch.Tensor]:
    return {"old_log_probs": OLD_LOGP.clone(), "rollout_log_probs": _ROLLOUT_LOGP}


def _correction(tensors: dict) -> list[torch.Tensor]:
    batch = DataProto(tensors=tensors)
    compute_rollout_correction_and_add_to_batch(batch, _REJECT)
    t = batch.tensors
    # The rejections are written back into the mask the batch carries.
    mask = t["response_mask"] if "response_mask" in t else t["attention_mask"][:, 1:]
    return [mask, t["rollout_is_weights"]]


SITES: dict[str, tuple[Callable[[], dict], Callable[[dict], list]]] = {
    "grpo": (_policy_tensors, _grpo),
    "dapo": (_policy_tensors, _dapo),
    "opd": (_opd_tensors, _opd),
    "kl_penalty": (_kl_tensors, _kl),
    "gae": (_gae_tensors, _gae),
    "actor_worker": (_policy_tensors, _actor),
    "data_metrics": (_metrics_tensors, _metrics),
    "rollout_correction": (_correction_tensors, _correction),
}


def _close(a: list[torch.Tensor], b: list[torch.Tensor]) -> bool:
    return all(
        x.shape == y.shape and torch.allclose(x.float(), y.float(), atol=1e-6)
        for x, y in zip(a, b, strict=True)
    )


@pytest.mark.parametrize("site", list(SITES))
def test_fallback_drops_column_0_of_the_attention_mask(site: str) -> None:
    make, run = SITES[site]

    def with_mask(response_mask: torch.Tensor | None) -> list[torch.Tensor]:
        tensors = make() | {"attention_mask": ATTENTION_MASK.clone()}
        if response_mask is not None:
            tensors["response_mask"] = response_mask.clone()
        return [t.detach() for t in run(tensors)]

    fallback = with_mask(None)
    aligned = with_mask(ATTENTION_MASK[:, 1:])
    last_dropped = with_mask(ATTENTION_MASK[:, :-1])
    assert _close(fallback, aligned)
    assert not _close(aligned, last_dropped)


def test_rollout_correction_rejects_into_the_aligned_columns() -> None:
    tensors = _correction_tensors() | {"attention_mask": ATTENTION_MASK.clone()}
    batch = DataProto(tensors=tensors)

    compute_rollout_correction_and_add_to_batch(batch, _REJECT)

    # Row 1's response position 0 is token 1: its rejection clears attention
    # column 1, and column 0 keeps its flag.
    expected = torch.tensor([[1, 1, 1, 1, 0], [0, 0, 1, 1, 1]])
    assert torch.equal(batch.tensors["attention_mask"], expected)


def test_helper_widths() -> None:
    from atomrl.algorithms.advantage_estimators import (
        _response_mask_from_batch,
        aligned_response_mask,
    )

    tensors = {"attention_mask": ATTENTION_MASK, "old_log_probs": OLD_LOGP}
    # The width comes from the log-probs, or from the caller.
    assert torch.equal(aligned_response_mask(tensors), ATTENTION_MASK[:, 1:])
    assert torch.equal(aligned_response_mask(tensors, 3), ATTENTION_MASK[:, 2:])
    # Token-level advantages give the width; sequence-level ones do not.
    adv = {"attention_mask": ATTENTION_MASK, "advantages": VALUES}
    assert torch.equal(aligned_response_mask(adv), ATTENTION_MASK[:, 1:])
    seq = {"attention_mask": ATTENTION_MASK, "advantages": torch.ones(2)}
    assert torch.equal(aligned_response_mask(seq), ATTENTION_MASK)
    # A mask already as wide as the response tensors is left as it is.
    narrow = {"attention_mask": ATTENTION_MASK[:, 1:], "log_probs": LOGP}
    assert torch.equal(aligned_response_mask(narrow), ATTENTION_MASK[:, 1:])
    # response_mask wins, unchanged; without either mask there is none.
    rm = torch.tensor([[0, 1, 1, 0], [0, 0, 1, 1]])
    assert aligned_response_mask(tensors | {"response_mask": rm}) is rm
    assert aligned_response_mask({"log_probs": LOGP}) is None
    batch = DataProto(tensors=dict(tensors))
    mask = _response_mask_from_batch(batch)
    assert mask.dtype == torch.bool
    assert torch.equal(mask, ATTENTION_MASK[:, 1:].bool())
