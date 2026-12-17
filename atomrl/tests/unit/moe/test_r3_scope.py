# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which rollout backends, transports and replay modes an enabled R3 job may use."""

from types import SimpleNamespace

import pytest
from atomrl.core.config import AtomRLConfig
from atomrl.moe.r3_scope import (
    assert_r3_rollout_returns_routes,
    assert_supported_r3,
    atom_transport_from_config,
    r3_fields_from_config,
)
from atomrl.trainer.rl_trainer import RLTrainer
from atomrl.workers.rollout_worker import AtomRolloutWorker


@pytest.mark.parametrize("backend", ["vllm", "atom", "ATOM"])
def test_vllm_and_atom_rollouts_are_supported(backend):
    assert_supported_r3(
        replay_mode="hard_assignment",
        generation_backend=backend,
        atom_transport="ray_http",
    )


@pytest.mark.parametrize("backend", ["sglang", ""])
def test_other_rollout_backends_are_refused(backend):
    with pytest.raises(RuntimeError, match="generation_backend"):
        assert_supported_r3(
            replay_mode="hard_assignment",
            generation_backend=backend,
            atom_transport="ray_http",
        )


def test_distribution_replay_is_refused():
    with pytest.raises(RuntimeError, match="hard_assignment"):
        assert_supported_r3(
            replay_mode="distribution",
            generation_backend="atom",
            atom_transport="ray_http",
        )


@pytest.mark.parametrize("transport", ["fifo", "", "Ray_HTTP", "ray_http "])
def test_an_atom_rollout_off_the_ray_transport_is_refused(transport):
    """Only the Ray ATOM rollout turns capture on; the FIFO AtomEngine returns
    no routes, so the job would train without replay. The trainer takes the Ray
    rollout only on exactly ``ray_http``, so any other spelling is FIFO."""
    with pytest.raises(RuntimeError, match="ray_http"):
        assert_supported_r3(
            replay_mode="hard_assignment",
            generation_backend="atom",
            atom_transport=transport,
        )


def test_a_vllm_rollout_ignores_the_atom_transport():
    assert_supported_r3(
        replay_mode="hard_assignment",
        generation_backend="vllm",
        atom_transport="fifo",
    )


# Either flag asks the rollout for its expert ids, so either one is held to
# the same scope.
R3_FLAGS = ["enabled", "rollout_replay"]


def _r3_atom_config(flag: str) -> AtomRLConfig:
    cfg = AtomRLConfig()
    cfg.policy.generation_backend = "atom"
    setattr(cfg.moe.r3, flag, True)
    return cfg


@pytest.mark.parametrize("flag", R3_FLAGS)
def test_config_admits_r3_with_a_ray_atom_rollout(flag):
    cfg = _r3_atom_config(flag)
    cfg.policy.generation.atom_cfg.transport = "ray_http"
    cfg.__post_init__()


@pytest.mark.parametrize("flag", R3_FLAGS)
def test_config_refuses_r3_with_a_fifo_atom_rollout(flag):
    cfg = _r3_atom_config(flag)
    assert cfg.policy.generation.atom_cfg.transport == "fifo"
    with pytest.raises(RuntimeError, match="ray_http"):
        cfg.__post_init__()


def test_atom_transport_is_read_from_a_dict_config():
    ray = {"policy": {"generation": {"atom_cfg": {"transport": "ray_http"}}}}
    assert atom_transport_from_config(ray) == "ray_http"
    assert atom_transport_from_config({"policy": {}}) == "fifo"


@pytest.mark.parametrize("flag", R3_FLAGS)
def test_either_flag_counts_as_r3_on(flag):
    enabled, _, _ = r3_fields_from_config({"moe": {"r3": {flag: True}}})
    assert enabled
    assert not r3_fields_from_config({"moe": {"r3": {}}})[0]


@pytest.mark.parametrize("flag", R3_FLAGS)
def test_the_fifo_atom_rollout_worker_refuses_r3(monkeypatch, flag):
    monkeypatch.setattr(
        "atomrl.workers.rollout_worker.AtomEngine",
        lambda **kwargs: SimpleNamespace(init=lambda: None),
    )
    worker = AtomRolloutWorker(
        0,
        1,
        {
            "policy": {"generation_backend": "atom"},
            "moe": {"r3": {flag: True}},
        },
    )
    with pytest.raises(RuntimeError, match="ray_http"):
        worker.init_model()


def test_an_atom_rollout_without_the_ray_controller_is_refused():
    with pytest.raises(RuntimeError, match="Ray controller"):
        assert_r3_rollout_returns_routes(
            generation_backend="atom", ray_controller=False
        )


@pytest.mark.parametrize(
    "backend, ray_controller", [("atom", True), ("vllm", False), ("vllm", True)]
)
def test_an_atom_rollout_on_the_ray_controller_or_a_vllm_rollout_passes(
    backend, ray_controller
):
    assert_r3_rollout_returns_routes(
        generation_backend=backend, ray_controller=ray_controller
    )


def _ray_atom_r3_config(flag: str) -> AtomRLConfig:
    cfg = _r3_atom_config(flag)
    cfg.policy.generation.atom_cfg.transport = "ray_http"
    return cfg


@pytest.mark.parametrize("flag", R3_FLAGS)
def test_the_trainer_refuses_r3_on_an_atom_rollout_without_the_ray_controller(
    monkeypatch, flag
):
    """``transport: ray_http`` passes the config check, but without the Ray
    controller the trainer would build the FIFO AtomEngine."""
    monkeypatch.delenv("ATOMRL_USE_RAY_CONTROLLER", raising=False)
    cfg = _ray_atom_r3_config(flag)
    assert not cfg.controller.ray.enabled
    with pytest.raises(RuntimeError, match="Ray controller"):
        RLTrainer(cfg)


@pytest.mark.parametrize("flag", R3_FLAGS)
def test_the_trainer_admits_r3_on_a_ray_atom_rollout(monkeypatch, flag):
    monkeypatch.delenv("ATOMRL_USE_RAY_CONTROLLER", raising=False)
    cfg = _ray_atom_r3_config(flag)
    cfg.controller.ray.enabled = True
    RLTrainer(cfg)


def test_score_centering_is_still_validated_when_r3_is_off():
    """``__post_init__`` must not return early on the R3-off path: main's
    score-centering validation runs on every config."""
    cfg = AtomRLConfig()
    cfg.algorithm.score_centering.enabled = True
    assert not (cfg.moe.r3.enabled or cfg.moe.r3.rollout_replay)
    with pytest.raises(ValueError, match="score_centering.enabled=true"):
        cfg.__post_init__()
