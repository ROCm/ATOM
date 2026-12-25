# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Response-length metrics on AtomRL's whole-sequence response mask."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
from atomrl.core.protocol import DataProto
from atomrl.trainer.metric_utils import compute_data_metrics
from atomrl.trainer.rl_trainer import RLTrainer


def _left_padded(
    prompt_lengths: list[int], response_lengths: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(p + r for p, r in zip(prompt_lengths, response_lengths)) + 2
    attention_mask = torch.zeros(len(prompt_lengths), width, dtype=torch.long)
    for i, (p, r) in enumerate(zip(prompt_lengths, response_lengths)):
        attention_mask[i, width - p - r :] = 1
    trainer = object.__new__(RLTrainer)
    trainer.config = SimpleNamespace(
        policy=SimpleNamespace(max_total_sequence_length=width, max_prompt_length=0)
    )
    response_mask = RLTrainer._build_response_mask(
        trainer,
        attention_mask,
        attention_mask,
        prompt_lengths,
    )
    return attention_mask, response_mask


def test_clip_ratio_counts_responses_that_reach_the_budget() -> None:
    attention_mask, response_mask = _left_padded([3, 2], [5, 3])
    batch = DataProto(
        tensors={"attention_mask": attention_mask, "response_mask": response_mask},
        meta={"max_response_length": 5},
    )

    metrics = compute_data_metrics(batch, use_critic=False)

    assert metrics["response_length/max"] == 5
    assert metrics["response_length/clip_ratio"] == 0.5
    assert metrics["response_length_non_aborted/clip_ratio"] == 0.5


def test_accuracy_unclipped_leaves_out_responses_cut_at_the_budget() -> None:
    attention_mask, response_mask = _left_padded([3, 2, 2, 2], [5, 3, 4, 2])
    batch = DataProto(
        tensors={
            "attention_mask": attention_mask,
            "response_mask": response_mask,
            "token_level_scores": torch.tensor([-1.0, 1.0, -1.0, 1.0]),
        },
        meta={"max_response_length": 5},
    )

    metrics = compute_data_metrics(batch, use_critic=False)

    assert metrics["response_length/clip_ratio"] == 0.25
    assert metrics["response_length/accuracy_unclipped"] == pytest.approx(2 / 3)


def test_validation_clip_metrics_score_only_the_responses_that_finished() -> None:
    acc = torch.tensor([0.0, 1.0, 1.0, 0.0])
    lengths = torch.tensor([2048.0, 900.0, 1500.0, 2048.0])

    metrics = RLTrainer._val_clip_metrics(acc, lengths, 2048, 4)

    assert metrics["val/response_length/clip_ratio"] == 0.5
    assert metrics["val-aux/acc_unclipped/mean@4"] == 1.0


def test_validation_clip_metrics_with_every_response_cut() -> None:
    metrics = RLTrainer._val_clip_metrics(torch.zeros(2), torch.full((2,), 64.0), 64, 1)

    assert metrics == {"val/response_length/clip_ratio": 1.0}


def test_a_response_only_mask_needs_no_budget() -> None:
    response_mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    batch = DataProto(tensors={"response_mask": response_mask}, meta={})

    metrics = compute_data_metrics(batch, use_critic=False)

    assert metrics["response_length/clip_ratio"] == 0.5


def test_an_empty_selection_leaves_its_statistics_out() -> None:
    # Every response was rejected: no token defines an advantage, a return or
    # a value, so the rank reduction must not receive a NaN for them.
    batch = DataProto(
        tensors={
            "response_mask": torch.zeros(2, 3),
            "rewards": torch.tensor([1.0, 0.0]),
            "advantages": torch.tensor([0.5, -0.5]),
            "returns": torch.ones(2, 3),
            "values": torch.ones(2, 3),
        },
        meta={},
    )

    metrics = compute_data_metrics(batch, use_critic=True)

    gone = ("critic/advantages/", "critic/returns/", "critic/values/")
    assert not [k for k in metrics if k.startswith(gone)]
    assert metrics["critic/score/mean"] == 0.5
    assert all(math.isfinite(v) for v in metrics.values())
