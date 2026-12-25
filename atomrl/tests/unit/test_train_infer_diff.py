# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""train_infer_dump: what the trainer writes, and the per-token difference statistics over it."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
from atomrl.trainer.rl_trainer import RLTrainer
from atomrl.utils.train_infer_diff import (
    by_position,
    diff_stats,
    greedy_prefix_noise,
    summarize,
)


def test_diff_stats_over_the_masked_tokens() -> None:
    a = torch.tensor([[0.0, -1.0, -2.0, -9.0]])
    b = torch.tensor([[0.0, -1.1, -2.0, -3.0]])
    mask = torch.tensor([[1, 1, 1, 0]])

    s = diff_stats(a, b, mask)

    assert s["tokens"] == 3
    assert s["bitwise_equal"] == pytest.approx(2 / 3)
    assert s["max_abs"] == pytest.approx(0.1, abs=1e-6)
    assert s["mean_abs"] == pytest.approx(0.1 / 3, abs=1e-6)
    assert s["k3"] == pytest.approx((math.exp(0.1) - 0.1 - 1) / 3, rel=1e-4)


def test_by_position_counts_tokens_from_each_response_start() -> None:
    mask = torch.zeros(1, 70, dtype=torch.long)
    mask[0, 3:70] = 1
    a = torch.zeros(1, 70)
    b = torch.zeros(1, 70)
    b[0, 3 + 64 :] = 0.5

    rows = by_position(a, b, mask)

    assert [(r["from"], r["tokens"]) for r in rows] == [(0, 64), (64, 3)]
    assert rows[0]["max_abs"] == 0.0 and rows[1]["max_abs"] == 0.5


def test_greedy_noise_compares_only_the_common_prefix() -> None:
    run_a = [
        {
            "tokens": torch.tensor([5, 6, 7, 8]),
            "log_probs": torch.tensor([-0.1, -0.2, -0.3, -0.4]),
        }
    ]
    run_b = [
        {
            "tokens": torch.tensor([5, 6, 9]),
            "log_probs": torch.tensor([-0.1, -0.25, -5.0]),
        }
    ]

    g = greedy_prefix_noise([run_a, run_b])

    assert g["pairs"] == 1 and g["identical_rows"] == 0 and g["prefix_mean"] == 2
    assert g["tokens"] == 2
    assert g["max_abs"] == pytest.approx(0.05, abs=1e-6)


def test_summarize_reports_rollout_log_probs_of_exactly_zero() -> None:
    dump = {
        "step": 1,
        "temperature": 0.8,
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
        "response_mask": torch.tensor([[0, 1, 1]]),
        "old_log_probs": torch.tensor([[0.0, -1e-6, -0.5]]),
        "old_log_probs_repeat": torch.tensor([[0.0, -1e-6, -0.5]]),
        "rollout_log_probs": torch.tensor([[0.0, 0.0, -0.4]]),
        "greedy_runs": None,
    }

    s = summarize(dump)

    assert s["response_tokens"] == 2 and s["rollout_exact_zero"] == 1
    assert s["train_vs_rollout"]["tokens"] == 2
    assert s["train_vs_rollout_nonzero"]["tokens"] == 1
    assert s["train_vs_train"]["bitwise_equal"] == 1.0


def test_summarize_lines_up_a_megatron_actor_log_probs_padded_to_the_full_width() -> (
    None
):
    dump = {
        "step": 1,
        "temperature": 1.0,
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
        "response_mask": torch.tensor([[0, 1, 1]]),
        "old_log_probs": torch.tensor([[0.0, -0.2, -0.5, 0.0]]),
        "old_log_probs_repeat": torch.tensor([[0.0, -0.2, -0.5, 0.0]]),
        "rollout_log_probs": torch.tensor([[0.0, -0.2, -0.4]]),
        "greedy_runs": None,
    }

    s = summarize(dump)

    assert s["train_vs_rollout"]["tokens"] == 2
    assert s["train_vs_rollout"]["max_abs"] == pytest.approx(0.1, abs=1e-6)


def _trainer(tmp_path=None, repeats: int = 2) -> RLTrainer:
    trainer = object.__new__(RLTrainer)
    trainer.config = SimpleNamespace(
        train_infer_dump=SimpleNamespace(
            dir=str(tmp_path or ""), steps=1, greedy_repeats=repeats
        ),
        policy=SimpleNamespace(
            max_prompt_length=0,
            generation=SimpleNamespace(vllm_cfg=SimpleNamespace(temperature=0.8)),
        ),
    )
    return trainer


def test_response_rows_take_the_tokens_the_shifted_log_probs_score() -> None:
    seqs = torch.tensor([[0, 11, 12, 13, 14, 15]])
    shifted_mask = torch.tensor([[0, 0, 1, 1, 1]])
    lp = torch.tensor([[-9.0, -9.0, -0.3, -0.4, -0.5]])

    (row,) = RLTrainer._response_rows(seqs, shifted_mask, lp)

    assert row["tokens"].tolist() == [13, 14, 15]
    assert row["log_probs"].tolist() == pytest.approx([-0.3, -0.4, -0.5])


def test_dump_is_due_only_for_the_first_steps_and_with_a_directory(tmp_path) -> None:
    assert _trainer(tmp_path)._train_infer_dump_due(0)
    assert not _trainer(tmp_path)._train_infer_dump_due(1)
    assert not _trainer(None)._train_infer_dump_due(0)


def test_greedy_runs_regenerate_the_step_prompts_one_sample_each_at_temperature_0() -> (
    None
):
    trainer = _trainer()
    trainer._last_rollout_prompts = ["p0", "p1"]
    trainer._ray_sampling_params = lambda want: {
        "max_tokens": 8,
        "temperature": 0.8,
        "top_p": 0.9,
        "top_k": 5,
        "logprobs": 0,
    }
    calls = []

    def generate(prompts, n, sp):
        calls.append((list(prompts), n, dict(sp)))
        seqs = torch.tensor([[1, 2, 3], [1, 4, 5]])
        mask = torch.ones_like(seqs)
        return seqs, mask, [1, 1], torch.tensor([[-0.1, -0.2], [-0.3, -0.4]]), None

    trainer._rollout_with_ray_vllm = generate

    runs = trainer._train_infer_greedy_runs()

    assert len(runs) == 2 and len(calls) == 2
    assert all(c[0] == ["p0", "p1"] and c[1] == 1 for c in calls)
    assert calls[0][2] == {
        "max_tokens": 8,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": -1,
        "logprobs": 0,
    }
    assert runs[0][1]["tokens"].tolist() == [4, 5]


def test_dump_scores_the_sequences_again_and_writes_both(tmp_path) -> None:
    trainer = _trainer(tmp_path)
    trainer._actor_wg = object()
    repeat = torch.tensor([[-0.2, -0.3]])
    trainer._compute_log_probs_with_worker_group = lambda wg, seqs, **kw: (repeat, None)
    seqs = torch.tensor([[1, 2, 3]])

    trainer._write_train_infer_dump(
        0,
        seqs,
        torch.ones_like(seqs),
        torch.tensor([[1, 1]]),
        torch.tensor([[-0.2, -0.31]]),
        torch.tensor([[-0.25, -0.3]]),
        None,
        None,
    )

    dump = torch.load(tmp_path / "step0001.pt", weights_only=False)
    assert dump["step"] == 1 and dump["temperature"] == 0.8
    assert torch.equal(dump["old_log_probs_repeat"], repeat)
    assert summarize(dump)["train_vs_train"]["bitwise_equal"] == 0.5
