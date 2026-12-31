# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""examples/JaxTitan: the JAX run is the torch baseline with another actor, and
setup's checks pass each run for the actor it names."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from atomrl.core.config import AtomRLConfig
from atomrl.trainer.option_paths import TrainerPath, check_setup

from tests.unit.config_leaves import leaves

CONFIGS = Path(__file__).resolve().parents[2] / "examples" / "JaxTitan" / "configs"
BASELINE = CONFIGS / "grpo_qwen3_8b_base_fsdp2x4_vllm_tp4.yaml"
JAX_RUN = CONFIGS / "grpo_qwen3_8b_base_jax_titan_vllm_tp4.yaml"

# A copy of what jax_titan.rl.atomrl_worker.JaxActorWorker declares, at
# ROCm/jax-titan f70c990; jax-titan's tests check the JAX run against the class
# itself, which cannot be imported here.
JAX_TITAN = frozenset(
    {
        "loss:grpo",
        "loss:dapo",
        "loss:ppo",
        "ref_in_actor",
        "weight_sync:shared_folder",
        "weight_sync:rdma",
        "weight_sync:generic",
        "checkpoint",
        "sampled_logprob_vocab_size",
    }
)


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("MAXTEXT_CKPT", str(tmp_path / "qwen3-8b" / "0" / "items"))


def test_the_jax_run_is_the_baseline_with_another_actor() -> None:
    base = leaves(yaml.safe_load(BASELINE.read_text()))
    jax = leaves(yaml.safe_load(JAX_RUN.read_text()))
    assert {k for k in base.keys() | jax.keys() if base.get(k) != jax.get(k)} == {
        "controller.ray.actor.num_workers",
        "controller.ray.actor.gpus_per_worker",
        "controller.ray.actor.resources.jax_trainer",
        "assembly.role_impl_keys.actor",
        "assembly.role_options.actor.maxtext_model",
        "assembly.role_options.actor.load_parameters_path",
        "policy.training_backend",
    }


def test_the_baseline_passes_setup_with_the_built_in_actor() -> None:
    check_setup(AtomRLConfig.from_yaml(BASELINE), TrainerPath("rl", rollout="ray_http"))


def test_the_jax_run_passes_setup_with_the_jax_actor() -> None:
    cfg = AtomRLConfig.from_yaml(JAX_RUN)
    actor = cfg.controller.ray.actor
    assert (actor.num_workers, actor.gpus_per_worker, actor.resources) == (
        1,
        4.0,
        {"jax_trainer": 1},
    )
    assert cfg.assembly.role_options["actor"]["load_parameters_path"].endswith(
        "qwen3-8b/0/items"
    )
    check_setup(
        cfg,
        TrainerPath(
            "rl",
            rollout="ray_http",
            actor_capabilities=JAX_TITAN,
            actor="JaxActorWorker",
        ),
    )
