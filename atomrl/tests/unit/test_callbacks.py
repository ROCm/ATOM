# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import re
import shutil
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


def _committed_ray_checkpoint(root, step: int) -> None:
    step_dir = root / f"global_step_{step}"
    (step_dir / "actor").mkdir(parents=True)
    torch.save({}, step_dir / f"checkpoint_{step}.pt")


def _ray_steps(root) -> list[int]:
    return sorted(int(p.name.rsplit("_", 1)[1]) for p in root.glob("global_step_*"))


@pytest.mark.parametrize(
    ("limit", "during_save", "after_save"),
    [
        # limit - 1 old checkpoints survive the pre-save prune, so peak disk
        # (old + the one being written) is exactly save_total_limit.
        (3, [2, 3], [2, 3, 4]),
        (2, [3], [3, 4]),
        # limit=1 still keeps one committed checkpoint while writing and
        # drops it only after the new one has committed.
        (1, [3], [4]),
    ],
)
def test_ray_checkpoint_prunes_before_saving(
    tmp_path, limit, during_save, after_save
) -> None:
    for step in (1, 2, 3):
        _committed_ray_checkpoint(tmp_path, step)
    seen: dict[str, object] = {}

    def execute_all_sync(method, *args, **kwargs):
        if method == "save_checkpoint":
            seen["on_disk"] = [s for s in _ray_steps(tmp_path) if s != 4]
            return [True]
        seen.setdefault("prune", []).append(args[1])
        return []

    actor_wg = Mock()
    actor_wg.execute_all_sync.side_effect = execute_all_sync
    trainer = _checkpointed_trainer(_use_ray_controller=True, _actor_wg=actor_wg)

    CheckpointCallback(str(tmp_path), save_interval=1, save_total_limit=limit).save_now(
        trainer, 4, {}
    )

    assert seen["on_disk"] == during_save
    assert _ray_steps(tmp_path) == after_save
    assert [c.args[0] for c in actor_wg.execute_all_sync.call_args_list] == [
        "prune_checkpoints",
        "save_checkpoint",
        "prune_checkpoints",
    ]
    assert seen["prune"] == [max(1, limit - 1), limit]


def test_ray_checkpoint_pre_save_prune_ignores_the_step_being_written(
    tmp_path,
) -> None:
    # A leftover dir for the step being (re)written must not count against the
    # limit, or it would evict the last committed checkpoint before the save.
    _committed_ray_checkpoint(tmp_path, 3)
    (tmp_path / "global_step_4" / "actor").mkdir(parents=True)
    seen: dict[str, list[int]] = {}

    def execute_all_sync(method, *args, **kwargs):
        if method == "save_checkpoint":
            seen["on_disk"] = _ray_steps(tmp_path)
        return [True]

    actor_wg = Mock()
    actor_wg.execute_all_sync.side_effect = execute_all_sync
    trainer = _checkpointed_trainer(_use_ray_controller=True, _actor_wg=actor_wg)

    CheckpointCallback(str(tmp_path), save_interval=1, save_total_limit=2).save_now(
        trainer, 4, {}
    )

    assert seen["on_disk"] == [3, 4]
    assert _ray_steps(tmp_path) == [3, 4]


@pytest.mark.parametrize("limit", [1, 2])
def test_ray_checkpoint_stale_step_dir_does_not_evict_last_commit_on_actor_node(
    tmp_path, limit
) -> None:
    # A save at step 4 crashed before the tracker moved; the resumed run reaches
    # step 4 again. The actor-node prune (same filesystem here) has no exclude,
    # so the leftover dir must be gone before it runs or it evicts step 3.
    _committed_ray_checkpoint(tmp_path, 3)
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("3")
    (tmp_path / "global_step_4" / "actor" / "partial").mkdir(parents=True)
    seen: dict[str, list[int]] = {}

    def execute_all_sync(method, *args, **kwargs):
        if method == "prune_checkpoints":
            _root, keep = args
            dirs = sorted(
                (int(m.group(1)), p)
                for p in tmp_path.iterdir()
                if (m := re.match(r"global_step_(\d+)$", p.name))
            )
            while len(dirs) > keep:
                shutil.rmtree(dirs.pop(0)[1])
            return []
        seen["on_disk"] = _ray_steps(tmp_path)
        assert not (tmp_path / "global_step_4" / "actor" / "partial").exists()
        return [True]

    actor_wg = Mock()
    actor_wg.execute_all_sync.side_effect = execute_all_sync
    trainer = _checkpointed_trainer(_use_ray_controller=True, _actor_wg=actor_wg)

    CheckpointCallback(str(tmp_path), save_interval=1, save_total_limit=limit).save_now(
        trainer, 4, {}
    )

    assert seen["on_disk"] == [3, 4]
    assert (tmp_path / "latest_checkpointed_iteration.txt").read_text() == "4"


@pytest.mark.parametrize("limit", [1, 2])
def test_ray_checkpoint_stale_step_on_actor_node_storage_does_not_evict_last_commit(
    tmp_path, limit
) -> None:
    # Controller and actor node use separate checkpoint roots. Step 3 is
    # committed on both; a save at step 4 crashed on the actor node only. The
    # controller has no step-4 dir to drop, so the actor prune has to be told.
    from atomrl.workers.actor_worker import AtomActorWorker

    controller, actor = tmp_path / "controller", tmp_path / "actor"
    controller.mkdir()
    actor.mkdir()
    _committed_ray_checkpoint(controller, 3)
    (controller / "latest_checkpointed_iteration.txt").write_text("3")
    _committed_ray_checkpoint(actor, 3)
    (actor / "global_step_4" / "actor" / "partial").mkdir(parents=True)
    worker = object.__new__(AtomActorWorker)
    worker.rank = 0
    seen: dict[str, list[int]] = {}

    def execute_all_sync(method, *args, **kwargs):
        if method == "prune_checkpoints":
            _root, keep = args
            # The actor node's own filesystem, not the controller's.
            return worker.prune_checkpoints(str(actor), keep, **kwargs)
        seen["actor_on_disk"] = _ray_steps(actor)
        return [True]

    actor_wg = Mock()
    actor_wg.execute_all_sync.side_effect = execute_all_sync
    trainer = _checkpointed_trainer(_use_ray_controller=True, _actor_wg=actor_wg)

    CheckpointCallback(
        str(controller), save_interval=1, save_total_limit=limit
    ).save_now(trainer, 4, {})

    assert seen["actor_on_disk"] == [3]


@pytest.mark.parametrize("limit", [1, 2])
def test_ray_checkpoint_leftover_at_another_step_does_not_evict_last_commit(
    tmp_path, limit
) -> None:
    # Step 3 is committed. A save at step 6 crashed, the resumed run now saves
    # every step, so it saves step 4 next: the leftover step-6 dir is neither the
    # step being saved nor the tracker's. It is newer than the commit, so it is
    # dropped (it must not take a keep slot and push out step 3, now or after
    # later saves), on the controller and on the actor node alike.
    from atomrl.workers.actor_worker import AtomActorWorker

    controller, actor = tmp_path / "controller", tmp_path / "actor"
    controller.mkdir()
    actor.mkdir()
    for root in (controller, actor):
        _committed_ray_checkpoint(root, 3)
        (root / "global_step_6" / "actor" / "partial").mkdir(parents=True)
    (controller / "latest_checkpointed_iteration.txt").write_text("3")
    worker = object.__new__(AtomActorWorker)
    worker.rank = 0
    seen: dict[str, list[int]] = {}

    def execute_all_sync(method, *args, **kwargs):
        if method == "prune_checkpoints":
            _root, keep = args
            return worker.prune_checkpoints(str(actor), keep, **kwargs)
        seen["actor_on_disk"] = _ray_steps(actor)
        seen["controller_on_disk"] = _ray_steps(controller)
        return [True]

    actor_wg = Mock()
    actor_wg.execute_all_sync.side_effect = execute_all_sync
    trainer = _checkpointed_trainer(_use_ray_controller=True, _actor_wg=actor_wg)

    CheckpointCallback(
        str(controller), save_interval=1, save_total_limit=limit
    ).save_now(trainer, 4, {})

    # Step 3 survives, the leftover step 6 is gone, step 4 is the save in flight.
    assert seen["actor_on_disk"] == [3]
    assert seen["controller_on_disk"] == [3, 4]


def test_actor_prune_keeps_the_committed_step_and_drops_newer_ones(tmp_path) -> None:
    from atomrl.workers.actor_worker import AtomActorWorker

    for step in (1, 3, 5, 6):
        _committed_ray_checkpoint(tmp_path, step)
    worker = object.__new__(AtomActorWorker)
    worker.rank = 0

    worker.prune_checkpoints(str(tmp_path), 2, committed_step=3)
    assert _ray_steps(tmp_path) == [1, 3]

    worker.prune_checkpoints(str(tmp_path), 0, committed_step=3)
    assert _ray_steps(tmp_path) == [3]


def test_actor_prune_after_a_commit_only_enforces_the_keep_limit(tmp_path) -> None:
    from atomrl.workers.actor_worker import AtomActorWorker

    for step in (3, 4, 5):
        _committed_ray_checkpoint(tmp_path, step)
    worker = object.__new__(AtomActorWorker)
    worker.rank = 0

    worker.prune_checkpoints(str(tmp_path), 2, committed_step=4, drop_newer=False)

    assert _ray_steps(tmp_path) == [4, 5]


@pytest.mark.parametrize("bad_tracker", ["not-a-step", ""])
def test_ray_checkpoint_unreadable_tracker_skips_the_pre_save_prune(
    tmp_path, bad_tracker
) -> None:
    # The committed step cannot be determined, so nothing may be pruned (or
    # dropped as stale) before the save: an unreadable tracker is not "no commit".
    for step in (2, 3):
        _committed_ray_checkpoint(tmp_path, step)
    (tmp_path / "latest_checkpointed_iteration.txt").write_text(bad_tracker)
    on_disk_at_save: dict[str, list[int]] = {}
    pruned: list[str] = []

    def execute_all_sync(method, *args, **kwargs):
        if method == "prune_checkpoints":
            pruned.append(method)
            return []
        on_disk_at_save["steps"] = _ray_steps(tmp_path)
        return [True]

    actor_wg = Mock()
    actor_wg.execute_all_sync.side_effect = execute_all_sync
    trainer = _checkpointed_trainer(_use_ray_controller=True, _actor_wg=actor_wg)

    CheckpointCallback(str(tmp_path), save_interval=1, save_total_limit=1).save_now(
        trainer, 4, {}
    )

    assert on_disk_at_save["steps"] == [2, 3, 4]
    # Only the post-commit prune ran; the pre-save one was skipped.
    assert pruned == ["prune_checkpoints"]


def test_ray_checkpoint_resaving_an_older_step_keeps_the_newer_committed_one(
    tmp_path,
) -> None:
    # The tracker names step 5 and a run re-saves step 4 (a rewound resume).
    # Once step 4 commits, step 5 is newer than the tracker but it was a real
    # commit, not a crashed leftover: the post-commit prune must only enforce
    # the keep limit, never drop by "newer than the tracker".
    for step in (3, 5):
        _committed_ray_checkpoint(tmp_path, step)
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("5")
    actor_wg = Mock()
    actor_wg.execute_all_sync.return_value = [True]
    trainer = _checkpointed_trainer(_use_ray_controller=True, _actor_wg=actor_wg)

    CheckpointCallback(str(tmp_path), save_interval=1, save_total_limit=3).save_now(
        trainer, 4, {}
    )

    assert _ray_steps(tmp_path) == [3, 4, 5]


def test_ray_checkpoint_reads_the_tracker_once_before_the_save(
    tmp_path, monkeypatch
) -> None:
    _committed_ray_checkpoint(tmp_path, 3)
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("3")
    real = CheckpointCallback._tracker_step
    reads: list[int | None] = []

    def counting(tracker):
        reads.append(real(tracker))
        return reads[-1]

    monkeypatch.setattr(CheckpointCallback, "_tracker_step", staticmethod(counting))
    actor_wg = Mock()
    actor_wg.execute_all_sync.return_value = [True]
    trainer = _checkpointed_trainer(_use_ray_controller=True, _actor_wg=actor_wg)

    CheckpointCallback(str(tmp_path), save_interval=1, save_total_limit=2).save_now(
        trainer, 4, {}
    )

    assert reads == [3]


def test_actor_prune_without_a_stale_step_counts_every_directory(tmp_path) -> None:
    from atomrl.workers.actor_worker import AtomActorWorker

    for step in (1, 2, 3):
        _committed_ray_checkpoint(tmp_path, step)
    worker = object.__new__(AtomActorWorker)
    worker.rank = 0

    worker.prune_checkpoints(str(tmp_path), 2)

    assert _ray_steps(tmp_path) == [2, 3]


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
