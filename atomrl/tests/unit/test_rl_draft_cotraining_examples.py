# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from dataclasses import asdict
from pathlib import Path

import pytest

CONFIGS = (
    Path(__file__).parents[2] / "examples" / "rl-draft-cotraining" / "configs"
)


def _load_pair(monkeypatch, ar_name: str, dspark_name: str):
    from atomrl.core.config import AtomRLConfig

    monkeypatch.setenv("DATA_ROOT", "/repro-data")
    monkeypatch.setenv("ATOMRL_WEIGHT_SYNC_DIR", "/dev/shm/joint-sync")
    return (
        AtomRLConfig.from_yaml(CONFIGS / ar_name),
        AtomRLConfig.from_yaml(CONFIGS / dspark_name),
    )


def _without_dspark(config):
    values = asdict(config)
    values["policy"].pop("draft")
    values["policy"]["generation"]["atom_cfg"].pop("engine_kwargs")
    return values


def test_sync_configs_are_matched_except_for_dspark(monkeypatch) -> None:
    ar, dspark = _load_pair(
        monkeypatch,
        "sync_ar_bf16.yaml",
        "sync_dspark_bf16.yaml",
    )

    assert _without_dspark(ar) == _without_dspark(dspark)
    assert ar.controller.ray.actor.num_workers == 8
    assert ar.controller.ray.rollout.num_workers == 0
    assert ar.policy.generation.vllm_cfg.sleep_level == 2
    assert dspark.policy.draft.learning_rate == pytest.approx(3e-5)
    assert dspark.policy.draft.num_anchors == 64


def test_async_configs_are_matched_except_for_dspark(monkeypatch) -> None:
    ar, dspark = _load_pair(
        monkeypatch,
        "async_4plus4_ar_bf16.yaml",
        "async_4plus4_dspark_bf16.yaml",
    )

    assert _without_dspark(ar) == _without_dspark(dspark)
    assert ar.controller.ray.one_step_off_policy is True
    assert ar.controller.ray.actor.num_workers == 4
    assert ar.controller.ray.rollout.num_workers == 4
    assert ar.weight_sync.backend == "shared_folder"
    assert dspark.policy.draft.learning_rate == pytest.approx(3e-5)
    assert dspark.policy.draft.num_anchors == 64
