# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The superseded async_training trainer says what to use instead, refuses the
options it would ignore and scores with the configured scorer."""

from __future__ import annotations

import pytest
import torch
from atomrl.core.config import AtomRLConfig
from atomrl.trainer import async_trainer
from atomrl.trainer.async_trainer import AsyncRLTrainer


def test_async_training_points_to_the_ray_async_modes(tmp_path, monkeypatch) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        async_trainer.logger,
        "warning",
        lambda msg, *args: warnings.append(msg % args),
    )
    config = AtomRLConfig()
    config.async_training.enabled = True
    config.async_training.weight_sync_dir = str(tmp_path)

    AsyncRLTrainer(config)

    [warning] = warnings
    assert "never loads updated weights" in warning
    assert "controller.ray.fully_async" in warning
    assert "controller.ray.one_step_off_policy" in warning


def _async_config(tmp_path) -> AtomRLConfig:
    config = AtomRLConfig()
    config.async_training.enabled = True
    config.async_training.weight_sync_dir = str(tmp_path)
    return config


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("policy.max_prompt_length", 512),
        ("algorithm.force_on_policy_ratio", True),
        ("policy.lr_warmup_init", 3e-8),
        ("policy.training.megatron_cfg.freeze_moe_router", True),
        ("policy.training.megatron_cfg.skip_nonfinite_grad", True),
    ],
)
def test_an_option_only_rl_trainer_reads_is_refused(tmp_path, option, value) -> None:
    """RLTrainer alone reads these NeMo-RL GRPO options; this trainer used to
    run without them and say nothing."""
    config = _async_config(tmp_path)
    *path, field = option.split(".")
    target = config
    for part in path:
        target = getattr(target, part)
    setattr(target, field, value)
    with pytest.raises(ValueError, match=option):
        AsyncRLTrainer(config)


@pytest.mark.parametrize("kl_penalty", ["abs", "k3+"])
def test_a_kl_penalty_the_loss_cannot_form_is_refused_at_construction(
    tmp_path, kl_penalty
) -> None:
    """With a reference KL in the loss, an estimator it cannot form used to
    fail at the first update, after the models loaded."""
    config = _async_config(tmp_path)
    config.algorithm.kl_penalty = kl_penalty
    config.algorithm.grpo.kl_coeff = 0.01
    with pytest.raises(ValueError, match="algorithm.kl_penalty"):
        AsyncRLTrainer(config)


def test_the_rollout_is_scored_by_the_configured_scorer(tmp_path, monkeypatch) -> None:
    """``reward.scorer`` picks the scorer here as it does on RLTrainer; this
    trainer used to call the string-match reward whatever the config said."""
    from atomrl.rewards import math_verify_reward

    config = _async_config(tmp_path)
    config.reward.scorer = "hf_math_verify"
    trainer = AsyncRLTrainer(config)
    scorers: list[str] = []

    def score(responses, ground_truths, reward_cfg):
        scorers.append(reward_cfg.scorer)
        return torch.zeros(len(responses)), [{} for _ in responses]

    monkeypatch.setattr(math_verify_reward, "score_math_responses", score)

    class _Engine:
        def wake_up(self) -> None:
            pass

        def sleep(self) -> None:
            pass

        def generate(self, prompts, sampling_params):
            return ["r"] * len(prompts)

    def tokenize(texts, **_kwargs):
        ids = torch.ones(len(texts), 4, dtype=torch.long)
        return {"input_ids": ids, "attention_mask": ids}

    trainer._atom_engine = _Engine()
    trainer._tokenizer = tokenize
    trainer._use_rollout_log_probs = False
    trainer._generate_single_sample(["p"], ["1"], num_generations=2)
    assert scorers == ["hf_math_verify"]
