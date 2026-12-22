# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

try:
    import resource  # noqa: F401
except ModuleNotFoundError:
    sys.modules["resource"] = SimpleNamespace(
        RUSAGE_SELF=0,
        getrusage=lambda _: SimpleNamespace(ru_maxrss=0),
    )

import torch
from atomrl.trainer.callbacks import CheckpointCallback, WandbCallback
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


def _ray_trainer(calls, parked=False):
    def execute_all_sync(name, *args, **kwargs):
        calls.append((name, args, kwargs))
        return [True]

    return SimpleNamespace(
        _use_ray_controller=True,
        _actor_wg=SimpleNamespace(execute_all_sync=execute_all_sync),
        _actor_params_parked=parked,
        config=SimpleNamespace(algorithm=SimpleNamespace(name="grpo")),
    )


def test_a_model_only_checkpoint_is_saved_before_the_parameters_park_and_once(
    tmp_path,
) -> None:
    calls = []
    trainer = _ray_trainer(calls)
    cb = CheckpointCallback(str(tmp_path), save_interval=2, save_optimizer=False)

    cb.on_params_parking(trainer, 0)  # global step 1 is not due
    assert calls == []
    cb.on_params_parking(trainer, 1)
    trainer._actor_params_parked = True
    cb.on_step_end(trainer, 1, {})

    saves = [c for c in calls if c[0] == "save_checkpoint"]
    assert saves == [
        (
            "save_checkpoint",
            (str(tmp_path / "global_step_2" / "actor"),),
            {"global_step": 2, "model_only": True},
        ),
    ]
    assert (tmp_path / "latest_checkpointed_iteration.txt").read_text() == "2"


def test_a_due_step_whose_parameters_parked_unsaved_is_refused(tmp_path) -> None:
    calls = []
    cb = CheckpointCallback(str(tmp_path), save_interval=1)

    with pytest.raises(RuntimeError, match="parked"):
        cb.on_step_end(_ray_trainer(calls, parked=True), 0, {})
    assert not [c for c in calls if c[0] == "save_checkpoint"]


def _keeping_cursor(trainer, cursor):
    from atomrl.trainer.rl_trainer import RLTrainer

    trainer._prompt_cursor = cursor
    trainer._rollout_resume_state = lambda: RLTrainer._rollout_resume_state(trainer)
    return trainer


def _resuming(tmp_path, actor_step=None):
    from atomrl.trainer.rl_trainer import RLTrainer

    trainer = object.__new__(RLTrainer)
    trainer.config = SimpleNamespace(
        checkpointing=SimpleNamespace(checkpoint_dir=str(tmp_path), resume=True)
    )
    trainer._rank, trainer._is_distributed = 0, False
    trainer._actor_model = trainer._optimizer = None

    def load_checkpoint(name, actor_dir):
        return [actor_step or int(Path(actor_dir).parent.name.rsplit("_", 1)[1])]

    trainer._actor_wg = SimpleNamespace(execute_all_sync=load_checkpoint)
    return trainer


def test_a_resumed_run_draws_on_from_the_prompt_cursor_its_checkpoint_kept(
    tmp_path,
) -> None:
    """A dynamic-sampling step draws as many rounds as it needs and a streaming rollout runs
    ahead of training, so where the prompts stand is not the step times a round's prompts: the
    checkpoint keeps the cursor (the streaming rollout's when there is one) and a resumed run
    starts from it."""
    trainer = _keeping_cursor(_ray_trainer([]), 37)
    cb = CheckpointCallback(str(tmp_path), save_interval=3)
    cb.on_step_end(trainer, 2, {})
    resumed = _resuming(tmp_path)
    resumed._try_resume_ray_checkpoint()
    assert resumed._resume_step == 3 and resumed._prompt_cursor_at(3) == 37

    trainer._rollout_pipeline = SimpleNamespace(next_index=52)
    cb.on_step_end(trainer, 5, {})
    resumed._try_resume_ray_checkpoint()
    assert resumed._resume_step == 6 and resumed._prompt_cursor_at(6) == 52
    assert resumed._prompt_cursor_at(0) == 0


def test_a_local_checkpoint_keeps_the_prompt_cursor_too(tmp_path) -> None:
    trainer = _keeping_cursor(
        SimpleNamespace(
            _rank=0,
            _is_distributed=False,
            _actor_model=None,
            _optimizer=None,
            config=SimpleNamespace(algorithm=SimpleNamespace(name="dapo")),
        ),
        41,
    )
    CheckpointCallback(str(tmp_path), save_interval=4).on_step_end(trainer, 3, {})
    resumed = _resuming(tmp_path)
    resumed._try_resume_checkpoint()
    assert resumed._resume_step == 4 and resumed._prompt_cursor_at(4) == 41


def test_a_checkpoint_without_the_prompt_cursor_resumes_from_one_round_a_step(
    tmp_path, caplog
) -> None:
    """A checkpoint from before the cursor was kept resumes from one round of prompts a
    step, warning that prompts may come again or be skipped."""
    cb = CheckpointCallback(str(tmp_path), save_interval=1)
    cb.on_step_end(_ray_trainer([]), 0, {})
    resumed = _resuming(tmp_path)
    resumed.config.algorithm = SimpleNamespace(
        name="dapo", dapo=SimpleNamespace(num_generations=8)
    )
    resumed.config.policy = SimpleNamespace(
        train_global_batch_size=512, gen_batch_size=0
    )
    resumed._try_resume_ray_checkpoint()
    assert resumed._resume_step == 1

    with caplog.at_level(logging.WARNING):
        assert resumed._prompt_cursor_at(3) == 3 * 64
    assert "checkpoint_1.pt holds no rollout prompt cursor" in caplog.text
    assert "drawn again or skipped" in caplog.text

    resumed.config.policy.gen_batch_size = 96
    assert resumed._prompt_cursor_at(3) == 3 * 96


def test_actors_resumed_at_another_step_than_the_checkpoints_are_refused(
    tmp_path,
) -> None:
    """They would pair with the wrong checkpoint."""
    cb = CheckpointCallback(str(tmp_path), save_interval=1)
    cb.on_step_end(_keeping_cursor(_ray_trainer([]), 4), 1, {})
    with pytest.raises(RuntimeError, match="step 2's"):
        _resuming(tmp_path, actor_step=3)._try_resume_ray_checkpoint()
