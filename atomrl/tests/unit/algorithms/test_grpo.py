# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import torch
from atomrl.algorithms.grpo import GRPOAlgorithm
from atomrl.core.config import AtomRLConfig
from atomrl.core.protocol import DataProto


def test_compute_advantages_group_relative() -> None:
    cfg = AtomRLConfig()
    cfg.algorithm.grpo.num_generations = 2
    algo = GRPOAlgorithm(cfg)
    rewards = torch.tensor([1.0, 3.0, 0.0, 4.0])
    batch = DataProto(tensors={"rewards": rewards})
    out = algo.compute_advantages(batch)
    adv = out.tensors["advantages"].view(-1, 2)
    assert torch.allclose(adv.sum(dim=1), torch.zeros(2), atol=1e-5)


def test_compute_loss_shape() -> None:
    cfg = AtomRLConfig()
    algo = GRPOAlgorithm(cfg)
    b, t = 2, 5
    batch = DataProto(
        tensors={
            "log_probs": torch.randn(b, t, requires_grad=True),
            "old_log_probs": torch.randn(b, t),
            "advantages": torch.randn(b),
        }
    )
    loss, metrics = algo.compute_loss(batch)
    assert loss.ndim == 0
    assert "loss_total" in metrics
    assert "loss_pg" in metrics


def test_compute_loss_uses_miles_asymmetric_sequence_mean() -> None:
    cfg = AtomRLConfig()
    cfg.algorithm.grpo.clip_ratio = 0.2
    cfg.algorithm.clip_ratio_high = 0.28
    cfg.algorithm.loss_agg_mode = "seq-mean-token-mean"
    algo = GRPOAlgorithm(cfg)
    ratios = torch.tensor([[2.0, 1.0], [0.5, 0.5]])
    log_probs = ratios.log().requires_grad_(True)
    batch = DataProto(
        tensors={
            "log_probs": log_probs,
            "old_log_probs": torch.zeros_like(log_probs),
            "advantages": torch.tensor([1.0, -1.0]),
            "response_mask": torch.tensor([[1, 0], [1, 1]]),
        },
        meta={"global_batch_size": 4, "dp_size": 2},
    )

    loss, metrics = algo.compute_loss(batch)

    torch.testing.assert_close(loss, torch.tensor((-1.28 + 0.8) / 2))
    assert metrics["loss_pg"] == float(loss.detach())
    loss.backward()
    torch.testing.assert_close(log_probs.grad, torch.zeros_like(log_probs))


def test_compute_loss_applies_rollout_importance_weights() -> None:
    cfg = AtomRLConfig()
    cfg.algorithm.grpo.clip_ratio = 0.2
    cfg.algorithm.clip_ratio_high = 0.28
    cfg.algorithm.loss_agg_mode = "seq-mean-token-mean"
    algo = GRPOAlgorithm(cfg)
    ratios = torch.tensor([[2.0, 1.0], [0.5, 0.5]])
    log_probs = ratios.log().requires_grad_(True)
    batch = DataProto(
        tensors={
            "log_probs": log_probs,
            "old_log_probs": torch.zeros_like(log_probs),
            "advantages": torch.tensor([1.0, -1.0]),
            "response_mask": torch.tensor([[1, 0], [1, 1]]),
            "rollout_is_weights": torch.tensor([[0.5, 0.0], [2.0, 2.0]]),
        },
        meta={"global_batch_size": 2, "dp_size": 1},
    )

    loss, _ = algo.compute_loss(batch)

    torch.testing.assert_close(
        loss,
        torch.tensor((-1.28 * 0.5 + 0.8 * 2.0) / 2),
    )


def test_gspo_sequence_ratio_token_gradient_and_rollout_weights():
    cfg = AtomRLConfig()
    cfg.algorithm.loss_mode = "gspo"
    cfg.algorithm.clip_ratio_low = 0.1
    cfg.algorithm.clip_ratio_high = 0.25
    # First sequence has geometric mean 1 despite both individual ratios
    # being outside the clip range. The last two rows clip on opposite sides.
    lp = (
        torch.tensor([[2.0, 0.5, 8.0], [2.0, 5.0, 6.0], [0.5, 0.5, 0.5]])
        .log()
        .requires_grad_()
    )
    old = torch.zeros_like(lp, requires_grad=True)
    batch = DataProto(
        tensors={
            "log_probs": lp,
            "old_log_probs": old,
            "advantages": torch.tensor([1.0, 1.0, -1.0]),
            "response_mask": torch.tensor([[1, 1, 0], [1, 0, 0], [1, 1, 1]]),
            "rollout_is_weights": torch.tensor(
                [[0.5, 1.5, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
            ),
        },
        meta={"dp_size": 2, "global_batch_size": 8, "batch_num_tokens": 99},
    )
    loss, metrics = GRPOAlgorithm(cfg).compute_loss(batch)
    torch.testing.assert_close(loss, torch.tensor((-1 - 1.25 + 0.9) / 4))
    loss.backward()
    torch.testing.assert_close(
        lp.grad,
        torch.tensor([[-0.0625, -0.1875, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    )
    assert old.grad is None
    assert abs(metrics["actor/pg_clipfrac"] - 4 / 6) < 1e-6
    assert (
        abs(metrics["actor/ppo_kl"] - 2 * torch.log(torch.tensor(2.0)).item() / 6)
        < 1e-6
    )
    assert metrics["actor/pg_clipfrac_lower"] == 0


def test_gspo_empty_mask_and_log_ratio_cap():
    from atomrl.algorithms.loss_functions import gspo_loss

    lp = torch.full((2, 3), 100.0, requires_grad=True)
    mask = torch.tensor([[0, 0, 0], [1, 1, 0]])
    loss, _ = gspo_loss(lp, torch.zeros_like(lp), -torch.ones_like(lp), 0.2, mask=mask)
    torch.testing.assert_close(loss, torch.tensor(10.0).exp())
    loss.backward()
    torch.testing.assert_close(lp.grad, torch.zeros_like(lp))


def test_gspo_worker_and_megatron_paths():
    from atomrl.engine.training.megatron_base_engine import MegatronBaseEngine
    from atomrl.engine.training.megatron_engine import MegatronEngine
    from atomrl.workers.actor_worker import AtomActorWorker

    cfg = {"loss_mode": "gspo", "clip_ratio": 0.2}
    lp = torch.tensor([[2.0, 0.5, 4.0]]).log().requires_grad_()
    data = {
        "old_log_probs": torch.zeros_like(lp),
        "advantages": torch.ones_like(lp),
        "response_mask": torch.tensor([[1.0, 1.0, 0.0]]),
        "rollout_is_weights": torch.tensor([[0.5, 1.5, 1.0]]),
    }
    worker = object.__new__(AtomActorWorker)
    worker._engine = None
    worker._pol_meta = {"algorithm": "grpo", "algo_config": cfg, "global_batch_size": 2}
    actor, actor_stats = worker._policy_loss_fn({"log_probs": lp}, data)
    native, native_stats = object.__new__(MegatronBaseEngine)._row_policy_loss(
        data,
        r=0,
        start=0,
        token_lp=lp,
        algo_name="grpo",
        cfg_fn=cfg.get,
        bnt=9,
        dp=1,
        loss_agg_mode="token-mean",
        global_batch_size=2,
    )
    legacy_stats = {}
    legacy = MegatronEngine._row_policy_loss(
        "grpo",
        cfg.get,
        lp,
        data["old_log_probs"],
        data["advantages"],
        mask=data["response_mask"],
        rollout_is_weights=data["rollout_is_weights"],
        gspo_metrics=legacy_stats,
        ref_lp=None,
        batch_num_tokens=9,
        dp_size=1,
        loss_agg_mode="token-mean",
        global_batch_size=2,
    )
    for stats in (actor_stats, native_stats, legacy_stats):
        assert stats["gspo_clip_sum"] == 0
        assert stats["gspo_clip_tok"] == 2
    for loss in (actor, native, legacy):
        torch.testing.assert_close(loss, torch.tensor(-0.5))
        (grad,) = torch.autograd.grad(loss, lp)
        torch.testing.assert_close(grad, torch.tensor([[-0.125, -0.375, 0.0]]))


def test_gspo_token_weighted_metrics():
    from atomrl.algorithms.loss_functions import gspo_loss

    sums = {}
    for ratio, mask in [(2.0, [1, 1, 1]), (1.0, [1, 0, 0]), (2.0, [0, 0, 0])]:
        lp = torch.full((1, 3), ratio).log()
        gspo_loss(
            lp,
            torch.zeros_like(lp),
            torch.ones_like(lp),
            0.2,
            mask=torch.tensor([mask]),
            metric_sums=sums,
        )
    assert sums == {"gspo_clip_sum": 3, "gspo_clip_tok": 4}


def test_gspo_zero_clip_bounds_and_weight_dtype():
    from atomrl.algorithms.loss_functions import gspo_loss

    lp = torch.tensor([[0.5], [2.0]]).log()
    for low, high, expected in [(0.0, None, -0.1), (None, 0.0, -0.1), (0.0, 0.0, 0.0)]:
        loss, _ = gspo_loss(
            lp,
            torch.zeros_like(lp),
            torch.tensor([[-1.0], [1.0]]),
            0.2,
            clip_low=low,
            clip_high=high,
            rollout_is_weights=torch.ones_like(lp, dtype=torch.float64),
        )
        torch.testing.assert_close(loss, lp.new_tensor(expected))


def test_gspo_reference_kl_weights_responses_equally():
    cfg = AtomRLConfig()
    cfg.algorithm.loss_mode = "gspo"
    cfg.algorithm.grpo.kl_coeff = 0.5
    cfg.algorithm.loss_agg_mode = "token-mean"
    lp = torch.zeros(2, 3)
    batch = DataProto(
        tensors={
            "log_probs": lp,
            "old_log_probs": lp,
            "ref_log_probs": torch.tensor([[-2.0, -9.0, -9.0], [0.0, 0.0, 0.0]]),
            "advantages": torch.zeros(2),
            "response_mask": torch.tensor([[1, 0, 0], [1, 1, 1]]),
        },
        meta={"global_batch_size": 2, "batch_num_tokens": 4},
    )
    loss, metrics = GRPOAlgorithm(cfg).compute_loss(batch)
    assert metrics["kl"] == 1.0
    torch.testing.assert_close(loss, torch.tensor(0.5))
