# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Validation at extra response budgets (``eval.extra_max_tokens``)."""

from __future__ import annotations

from types import SimpleNamespace

from atomrl.trainer.rl_trainer import RLTrainer


def _trainer(extra: list[int]) -> RLTrainer:
    trainer = object.__new__(RLTrainer)
    trainer.config = SimpleNamespace(
        eval=SimpleNamespace(
            extra_max_tokens=extra, temperature=0.8, top_p=1.0, top_k=-1
        ),
        policy=SimpleNamespace(
            max_response_length=2048, max_total_sequence_length=3072
        ),
    )
    return trainer


def _record(trainer: RLTrainer) -> list[tuple]:
    calls = []

    def once(step=None, max_tokens=None, release=True):
        calls.append((step, max_tokens, release))
        return {
            "val-core/acc/mean@4": 0.5 if max_tokens is None else max_tokens / 10000
        }

    trainer._validate_once = once
    return calls


def test_extra_budgets_run_after_the_training_one_and_release_the_engine_last() -> None:
    trainer = _trainer([8192, 4096])
    calls = _record(trainer)

    metrics = trainer.run_validation(step=39)

    assert calls == [(39, None, False), (39, 8192, False), (39, 4096, True)]
    assert metrics == {
        "val-core/acc/mean@4": 0.5,
        "val@8192/val-core/acc/mean@4": 0.8192,
        "val@4096/val-core/acc/mean@4": 0.4096,
    }


def test_without_extra_budgets_validation_runs_once_and_releases() -> None:
    trainer = _trainer([])
    calls = _record(trainer)

    assert trainer.run_validation() == {"val-core/acc/mean@4": 0.5}
    assert calls == [(None, None, True)]


def test_extra_budgets_come_from_the_command_line_as_ints(tmp_path) -> None:
    from atomrl.core.config import AtomRLConfig

    yaml = tmp_path / "config.yaml"
    yaml.write_text("num_training_steps: 1\n")
    yaml = str(yaml)
    assert AtomRLConfig.from_yaml(yaml).eval.extra_max_tokens == []
    assert AtomRLConfig.from_yaml(
        yaml, ["eval.extra_max_tokens=[8192]"]
    ).eval.extra_max_tokens == [8192]


def test_an_extra_budget_replaces_only_max_tokens() -> None:
    trainer = _trainer([])

    assert trainer._ray_eval_sampling_params()["max_tokens"] == 2048
    assert trainer._ray_eval_sampling_params(8192) == {
        "max_tokens": 8192,
        "temperature": 0.8,
        "top_p": 1.0,
        "top_k": -1,
    }
