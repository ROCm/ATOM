# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

try:
    import resource  # noqa: F401
except ModuleNotFoundError:
    sys.modules["resource"] = SimpleNamespace(
        RUSAGE_SELF=0,
        getrusage=lambda _: SimpleNamespace(ru_maxrss=0),
    )

import pytest
import torch
from atomrl.trainer.callbacks import CheckpointCallback, EvalCallback, WandbCallback
from atomrl.utils.checkpoint import CheckpointManager


def test_wandb_callback_uses_global_step_as_x_axis(monkeypatch) -> None:
    wandb = SimpleNamespace(
        init=Mock(),
        config=SimpleNamespace(update=Mock()),
        define_metric=Mock(),
    )
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    callback = WandbCallback(project="test")
    trainer = SimpleNamespace(
        config=SimpleNamespace(
            algorithm=SimpleNamespace(name="grpo"),
            num_training_steps=200,
        ),
    )

    callback.on_train_begin(trainer)

    assert wandb.define_metric.call_args_list == [
        call("train/global_step"),
        call("*", step_metric="train/global_step"),
    ]


def test_wandb_callback_commits_each_explicit_step() -> None:
    callback = WandbCallback(project="test")
    callback._wandb = Mock()
    callback._enabled = True
    trainer = SimpleNamespace(_rank=0, _last_val_generations=None)

    callback.on_step_end(trainer, step=0, metrics={"loss": 0.25})

    callback._wandb.log.assert_called_once_with(
        {
            "loss": 0.25,
            "train/loss": 0.25,
            "actor/loss": 0.25,
            "actor/pg_loss": 0.25,
            "core/loss": 0.25,
            "train/global_step": 1,
        },
        step=1,
        commit=True,
    )


def _checkpointed_trainer(**extra) -> SimpleNamespace:
    return SimpleNamespace(
        _rank=0,
        _is_distributed=False,
        _actor_model=None,
        _draft_model=torch.nn.Linear(2, 2),
        _optimizer=None,
        config=SimpleNamespace(algorithm=SimpleNamespace(name="spec_distill")),
        **extra,
    )


def _saved_state(checkpoint_dir) -> dict:
    return CheckpointManager.load(checkpoint_dir / "checkpoint_1.pt")["state_dict"]


def test_checkpoint_writes_the_trainers_extra_state(tmp_path) -> None:
    trainer = _checkpointed_trainer(
        checkpoint_extra_state=lambda: {"rng_state": {"marker": 1}}
    )

    CheckpointCallback(str(tmp_path), save_interval=1).on_step_end(trainer, 0, {})

    assert _saved_state(tmp_path)["rng_state"] == {"marker": 1}


def test_checkpoint_without_extra_state_hook_is_unchanged(tmp_path) -> None:
    trainer = _checkpointed_trainer()

    CheckpointCallback(str(tmp_path), save_interval=1).on_step_end(trainer, 0, {})

    assert set(_saved_state(tmp_path)) == {
        "step",
        "metrics",
        "algo",
        "model_state_dict",
    }


def test_save_now_writes_the_given_step_off_the_interval(tmp_path) -> None:
    trainer = _checkpointed_trainer()

    CheckpointCallback(str(tmp_path), save_interval=500).save_now(trainer, 7, {})

    payload = CheckpointManager.load(tmp_path / "checkpoint_7.pt")
    assert payload["step"] == 7
    assert payload["state_dict"]["step"] == 7


def test_on_step_end_still_saves_only_on_the_interval(tmp_path) -> None:
    trainer = _checkpointed_trainer()
    callback = CheckpointCallback(str(tmp_path), save_interval=2)

    for step in range(5):
        callback.on_step_end(trainer, step, {})

    assert sorted(path.name for path in tmp_path.glob("checkpoint_*.pt")) == [
        "checkpoint_2.pt",
        "checkpoint_4.pt",
    ]


class _Validating:
    _rank = 0

    @staticmethod
    def run_validation() -> dict[str, float]:
        return {"eval/loss": 1.0}


@pytest.mark.parametrize(
    ("on_completed_steps", "evaluated"), [(False, [0, 3, 6]), (True, [2, 5])]
)
def test_eval_callback_counts_the_interval_either_way(
    on_completed_steps, evaluated
) -> None:
    callback = EvalCallback(interval=3, interval_on_completed_steps=on_completed_steps)
    seen = []
    for step in range(7):
        metrics: dict[str, float] = {}
        callback.on_step_end(_Validating(), step, metrics)
        if metrics:
            seen.append(step)

    assert seen == evaluated


@pytest.mark.parametrize(("on_completed_steps", "step"), [(False, 3), (True, 2)])
def test_eval_callback_logs_the_number_of_completed_steps(
    caplog, on_completed_steps, step
) -> None:
    callback = EvalCallback(interval=3, interval_on_completed_steps=on_completed_steps)

    with caplog.at_level("INFO", logger="atomrl.trainer.callbacks"):
        callback.on_step_end(_Validating(), step, {})

    assert f"eval step={step + 1} " in caplog.text
