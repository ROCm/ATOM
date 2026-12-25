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


def test_ray_checkpoint_fallback_skips_incomplete_newest_step(tmp_path) -> None:
    from atomrl.trainer.rl_trainer import RLTrainer

    complete = tmp_path / "global_step_4"
    incomplete = tmp_path / "global_step_5"
    for step_dir in (complete, incomplete):
        (step_dir / "actor").mkdir(parents=True)
    torch.save({}, complete / "checkpoint_4.pt")
    trainer = object.__new__(RLTrainer)
    trainer.config = SimpleNamespace(
        checkpointing=SimpleNamespace(checkpoint_dir=str(tmp_path))
    )

    assert trainer._find_latest_ray_checkpoint() == (
        4,
        str(complete / "actor"),
    )


def test_ray_checkpoint_saves_rollout_weight_version(tmp_path) -> None:
    actor_wg = Mock()
    actor_wg.execute_all_sync.return_value = [True]
    trainer = _checkpointed_trainer(
        _use_ray_controller=True,
        _actor_wg=actor_wg,
        _rollout_weight_version=9,
    )

    CheckpointCallback(str(tmp_path), save_interval=1).save_now(trainer, 4, {})

    payload = CheckpointManager.load(tmp_path / "global_step_4" / "checkpoint_4.pt")[
        "state_dict"
    ]
    assert payload["rollout_weight_version"] == 9


@pytest.mark.parametrize(
    ("saved_version", "baseline", "pending"),
    [(0, 0, 1), (7, 6, 7)],
)
def test_ray_resume_always_restores_joint_refit_as_pending_version(
    tmp_path, saved_version, baseline, pending
) -> None:
    from atomrl.trainer.rl_trainer import RLTrainer

    step_dir = tmp_path / "global_step_4"
    actor_dir = step_dir / "actor"
    actor_dir.mkdir(parents=True)
    actor_commit = {"rank": 0, "global_step": 4}
    CheckpointManager.save(
        {
            "step": 4,
            "rollout_weight_version": saved_version,
            "actor_checkpoint_manifest": [actor_commit],
        },
        step_dir / "checkpoint_4.pt",
        step=4,
    )
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("4")
    trainer = object.__new__(RLTrainer)
    trainer.config = SimpleNamespace(
        checkpointing=SimpleNamespace(checkpoint_dir=str(tmp_path), resume=True),
        policy=SimpleNamespace(draft=SimpleNamespace(enabled=True)),
    )
    trainer._actor_wg = SimpleNamespace(
        execute_all_sync=lambda method, *_args, **_kwargs: (
            [actor_commit] if method == "get_checkpoint_commit" else [4]
        )
    )
    trainer._rollout_weight_version = 0
    trainer._pending_rollout_weight_version = None
    trainer._joint_resume_refit_required = False

    trainer._try_resume_ray_checkpoint()

    assert trainer._rollout_weight_version == baseline
    assert trainer._pending_rollout_weight_version == pending
    assert trainer._joint_resume_refit_required is True


def test_on_step_end_still_saves_only_on_the_interval(tmp_path) -> None:
    trainer = _checkpointed_trainer()
    callback = CheckpointCallback(str(tmp_path), save_interval=2)

    for step in range(5):
        callback.on_step_end(trainer, step, {})

    assert sorted(path.name for path in tmp_path.glob("checkpoint_*.pt")) == [
        "checkpoint_2.pt",
        "checkpoint_4.pt",
    ]


@pytest.mark.parametrize(
    ("saved_manifest", "actual_commits"),
    [
        (None, [None]),  # written before per-rank commit files existed
        ([True], [None]),  # Megatron dist-checkpoint save writes no commit file
    ],
)
def test_ray_resume_accepts_checkpoints_without_rank_commit_files(
    tmp_path, saved_manifest, actual_commits
) -> None:
    from atomrl.trainer.rl_trainer import RLTrainer

    step_dir = tmp_path / "global_step_4"
    (step_dir / "actor").mkdir(parents=True)
    state = {"step": 4, "rollout_weight_version": 3}
    if saved_manifest is not None:
        state["actor_checkpoint_manifest"] = saved_manifest
    CheckpointManager.save(state, step_dir / "checkpoint_4.pt", step=4)
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("4")
    trainer = object.__new__(RLTrainer)
    trainer.config = SimpleNamespace(
        checkpointing=SimpleNamespace(checkpoint_dir=str(tmp_path), resume=True),
        policy=SimpleNamespace(draft=SimpleNamespace(enabled=False)),
    )
    trainer._actor_wg = SimpleNamespace(
        execute_all_sync=lambda method, *_args, **_kwargs: (
            actual_commits if method == "get_checkpoint_commit" else [4]
        )
    )
    trainer._rollout_weight_version = 0
    trainer._pending_rollout_weight_version = None
    trainer._joint_resume_refit_required = False

    trainer._try_resume_ray_checkpoint()

    assert trainer._rollout_weight_version == 3
