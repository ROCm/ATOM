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


def _trainer(saved=None):
    from types import SimpleNamespace

    from atomrl.trainer.rl_trainer import RLTrainer

    t = RLTrainer.__new__(RLTrainer)
    dapo = DAPOConfig()
    dapo.prefilter.enabled = dapo.filter_groups.enable = True
    t.config = SimpleNamespace(
        algorithm=SimpleNamespace(name="dapo", dapo=dapo),
        reward=SimpleNamespace(dataset="toy", shuffle_seed=0),
        seed=42,
    )
    t._dataset = [("a", "1"), ("b", "2")]
    t._extract_prompt_gt = lambda row: row
    t._prompt_perm = [1, 0]
    t._prompt_cursor = t._resume_step = 0
    t._saved_greso = saved
    return t


def test_trainer_rejects_unsupported_paths():
    t = _trainer()
    with pytest.raises(ValueError, match="Ray rollout"):
        t._init_greso(2, supported=False)
    t.config.algorithm.dapo.filter_groups.metric = "score"
    with pytest.raises(ValueError, match="metric=acc"):
        t._init_greso(2)
    with pytest.raises(ValueError, match="exploration"):
        GRESOConfig(p_e_min=0)


def test_one_step_resume_excludes_prefetched_batch():
    t = _trainer()
    t._init_greso(2)

    def collect(step, group_size):
        prompts, gts, ids = t._select_greso(1)
        t._prefilter.observe(ids, [step] * group_size)
        return prompts, gts, ids

    t._collect_rollout_batch = collect
    batch, metrics, t._greso_boundary = t._collect_one_step(0, 2)
    assert batch == (["b"], ["2"], [1])
    assert metrics["prefilter/scanned_prompts"] == 1
    expected, _, _ = t._collect_one_step(1, 2)
    saved = t._greso_state()
    assert saved["cursor"] == 1
    assert saved["sampler"]["history"] == {1: -1}
    restored = _trainer(saved)
    restored._init_greso(2)
    assert restored._snapshot_greso() == saved
    assert restored._select_greso(1) == expected
    restored.config.reward.shuffle_seed = 1
    with pytest.raises(ValueError, match="shuffle order"):
        restored._init_greso(2)
