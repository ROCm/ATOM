# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import pytest
from atomrl.algorithms.greso import GRESOPrefilter
from atomrl.core.config import DAPOConfig, GRESOConfig


def test_disabled_default():
    assert not DAPOConfig().prefilter.enabled


def test_history():
    s = GRESOPrefilter(GRESOConfig(), 42)
    assert s.select(1)
    s.observe([1, 2], [1, 1, 0, 0])
    assert s.history == {1: 1, 2: -1}
    s.observe([1, 2], [0, 0, 1, 0])
    assert s.history == {1: -1}
    with pytest.raises(ValueError):
        s.observe([1], [0.5, 1])


def test_skip_and_restore():
    s = GRESOPrefilter(GRESOConfig(), 42)
    s.observe([1, 1], [1] * 4)
    state = s.state_dict()
    expected = [s.select(1) for _ in range(1000)]
    assert 200 < sum(expected) < 300
    s.load_state_dict(state)
    assert expected == [s.select(1) for _ in range(1000)]
    assert s.select(1, force=True)
    assert s.end_step()["prefilter/fallback_count"] == 1


@pytest.mark.parametrize("separate", [True, False])
def test_controller(separate):
    s = GRESOPrefilter(GRESOConfig(separate_easy_hard=separate), 42)
    s.observe([1], [0, 0])
    s.end_step()
    assert s.prob["easy"] == (0.51 if separate else 0.49)
    assert s.prob["hard"] == 0.49
    s.end_step()
    assert s.prob["hard"] == 0.49


def _trainer():
    from types import SimpleNamespace

    from atomrl.core.config import AtomRLConfig
    from atomrl.trainer.rl_trainer import RLTrainer

    t = RLTrainer.__new__(RLTrainer)
    t.config = AtomRLConfig()
    t.config.algorithm.name = "dapo"
    dapo = t.config.algorithm.dapo
    dapo.prefilter.enabled = dapo.filter_groups.enable = True
    dapo.num_generations = 2
    t.config.policy.train_global_batch_size = 2
    t.config.policy.gen_batch_size = 1
    t.config.reward.dataset = "toy"
    t.config.reward.shuffle_seed = 0
    t._dataset = [("a", "1"), ("b", "2"), ("c", "3")]
    t._extract_prompt_gt = lambda row: row
    t._prompt_perm = [1, 0, 2]
    t._prompt_cursor = t._resume_step = t._rank = 0
    t._is_distributed = t._use_vllm = False
    t._optimizer = None
    t._tokenizer = SimpleNamespace(pad_token_id=0, decode=lambda *a, **kw: "ok")
    return t


def test_trainer_rejects_unsupported_paths():
    from atomrl.trainer.option_paths import TrainerPath, check_setup

    cfg = _trainer().config
    for path in [
        TrainerPath("async"),
        TrainerPath("rl", rollout="fifo"),
        TrainerPath("opd"),
    ]:
        with pytest.raises(ValueError, match="prefilter.enabled"):
            check_setup(cfg, path)
    ray = TrainerPath("rl", rollout="ray_http")
    check_setup(cfg, ray)
    cfg.algorithm.dapo.filter_groups.metric = "score"
    with pytest.raises(ValueError, match="metric=acc"):
        check_setup(cfg, ray)
    with pytest.raises(ValueError, match="exploration"):
        GRESOConfig(p_e_min=0)


def test_force_after_sixteen_rejections_per_slot():
    t = _trainer()
    t._init_greso(2)
    t._prefilter.history = dict.fromkeys(range(3), 2000)
    assert t._select_greso(2)[2] == [2, 1]
    assert t._prompt_cursor == 34
    assert t._prefilter.stats["fallback"] == 2


@pytest.mark.parametrize("ray", [False, True])
def test_one_step_resume_excludes_prefetched_batch(tmp_path, ray):
    import torch
    from atomrl.trainer.callbacks import CheckpointCallback
    from atomrl.trainer.one_step_off_policy import OneStepOffPolicyRollout
    from atomrl.utils.checkpoint import CheckpointManager

    t = _trainer()
    t._init_greso(2)
    t._ray_use_vllm = True
    t._ray_vllm_engine = object()
    seen = []

    def rollout(prompts, g):
        seen.extend(prompts)
        seq = torch.ones((g, 2), dtype=torch.long)
        return seq, seq, [1] * g, None, {}

    accs = iter([[0, 0], [0, 1], [1, 0]])
    t._rollout_with_ray_vllm = rollout
    t._compute_rewards_full = lambda *args: (torch.zeros(2), [], next(accs))
    t._rollout_pipeline = OneStepOffPolicyRollout(
        lambda s: t._collect_one_step(s, 2), 2
    )
    try:
        t._rollout_pipeline.submit(0, 0)
        batch, _, metrics = t._take_rollout(0, 0, "one_step")
        t._rollout_pipeline.drain()
        assert seen == ["b", "a", "c"]
        assert batch[5] == ["1", "1"]
        assert metrics["prefilter/scanned_prompts"] == 2
        assert t._prompt_cursor == 3
    finally:
        t._rollout_pipeline.close()

    class Actors:
        def execute_all_sync(self, method, *args, **kwargs):
            return [1] if method == "load_checkpoint" else [None]

    t._use_ray_controller = ray
    t._actor_wg = Actors()
    CheckpointCallback(str(tmp_path), 1).on_step_end(t, 0, {})
    root = tmp_path / "global_step_1" if ray else tmp_path
    saved = CheckpointManager.load(root / "checkpoint_1.pt")["state_dict"]["greso"]
    assert saved["cursor"] == 2
    assert saved["sampler"]["history"] == {1: -1}
    restored = _trainer()
    restored.config.checkpointing.checkpoint_dir = str(tmp_path)
    restored.config.checkpointing.resume = True
    if ray:
        restored._actor_wg = Actors()
        restored._try_resume_ray_checkpoint()
    else:
        restored._try_resume_checkpoint()
    restored._init_greso(2)
    assert restored._snapshot_greso() == saved
    assert restored._select_greso(1)[2] == [2]
    restored.config.reward.shuffle_seed = 1
    with pytest.raises(ValueError, match="shuffle order"):
        restored._init_greso(2)


def test_resume_without_shuffle_ignores_seed_and_warns_on_move(caplog):
    t = _trainer()
    t._prompt_perm = None
    t._init_greso(2)
    t._select_greso(1)
    t._saved_greso = t._snapshot_greso()
    t.config.reward.shuffle_seed = 123
    t.config.reward.dataset = "moved"
    t._init_greso(2)
    assert "fingerprint changed" in caplog.text
    assert t._prompt_cursor == 1
    t._dataset.pop()
    with pytest.raises(ValueError, match="dataset size"):
        t._init_greso(2)


def test_streaming_observes_selected_id_before_filtering(monkeypatch):
    import sys
    from types import SimpleNamespace

    import torch
    from atomrl.trainer.rl_trainer import _RayRolloutGroups

    t = _trainer()
    t._init_greso(2)
    server = SimpleNamespace(generate_group=SimpleNamespace(remote=lambda *args: 42))
    t._ray_rollout_mgr = SimpleNamespace(servers=[server])
    t._ray_sampling_params = lambda want_lp: {}
    t._ray_rollout_prompt_ids = lambda prompts: [[1]]
    t._assemble_ray_rollout = lambda *args, **kwargs: (
        torch.ones(2, 2),
        torch.ones(2, 2),
        [1, 1],
        None,
        {},
    )
    t._compute_rewards_full = lambda *args, **kwargs: (torch.ones(2), [], [1, 1])
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(get=lambda handle: []))
    backend = _RayRolloutGroups(t, num_generations=2, use_filter=True)
    assert backend.finish(backend.submit(0)) is None
    assert t._prefilter.history == {1: 1}
