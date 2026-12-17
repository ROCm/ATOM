# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which rollout backends, rollouts and replay modes a requested R3 job may use."""

from types import SimpleNamespace

import pytest
from atomrl.core.config import AtomRLConfig
from atomrl.moe.r3_scope import (
    assert_r3_rollout_returns_routes,
    assert_supported_r3,
    r3_fields_from_config,
    r3_requested,
)
from atomrl.trainer.rl_trainer import RLTrainer
from atomrl.workers.rollout_worker import AtomRolloutWorker


@pytest.mark.parametrize("backend", ["vllm", "atom", "ATOM"])
def test_vllm_and_atom_rollouts_are_supported(backend):
    assert_supported_r3(replay_mode="hard_assignment", generation_backend=backend)


@pytest.mark.parametrize("backend", ["sglang", ""])
def test_other_rollout_backends_are_refused(backend):
    with pytest.raises(RuntimeError, match="generation_backend"):
        assert_supported_r3(replay_mode="hard_assignment", generation_backend=backend)


def test_distribution_replay_is_refused():
    with pytest.raises(RuntimeError, match="hard_assignment"):
        assert_supported_r3(replay_mode="distribution", generation_backend="atom")


# Either flag asks the rollout for its expert ids, so either one is held to
# the same scope.
R3_FLAGS = ["enabled", "rollout_replay"]


@pytest.mark.parametrize("flag", R3_FLAGS)
def test_either_flag_counts_as_requested(flag):
    assert r3_requested({flag: True})
    assert r3_requested(SimpleNamespace(**{flag: True}))
    assert r3_fields_from_config({"moe": {"r3": {flag: True}}})[0]


def test_neither_flag_is_not_requested():
    assert not r3_requested({})
    assert not r3_requested(None)
    assert not r3_requested(SimpleNamespace(enabled=False, rollout_replay=False))
    assert not r3_fields_from_config({"moe": {"r3": {}}})[0]


def _r3_atom_config(flag: str) -> AtomRLConfig:
    cfg = AtomRLConfig()
    cfg.policy.generation_backend = "atom"
    setattr(cfg.moe.r3, flag, True)
    return cfg


@pytest.mark.parametrize("flag", R3_FLAGS)
def test_config_admits_r3_on_an_atom_backend_whatever_the_transport(flag):
    """The config checks the backend and replay mode only; which rollout an
    ATOM job runs on is the trainer's (below)."""
    cfg = _r3_atom_config(flag)
    cfg.__post_init__()
    cfg.policy.generation.atom_cfg.transport = "ray_http"
    cfg.__post_init__()


@pytest.mark.parametrize("flag", R3_FLAGS)
def test_config_refuses_an_unsupported_backend_and_replay_mode(flag):
    cfg = _r3_atom_config(flag)
    cfg.policy.generation_backend = "sglang"
    with pytest.raises(RuntimeError, match="generation_backend"):
        cfg.__post_init__()
    cfg = _r3_atom_config(flag)
    cfg.moe.r3.replay_mode = "distribution"
    with pytest.raises(RuntimeError, match="hard_assignment"):
        cfg.__post_init__()


@pytest.mark.parametrize("flag", R3_FLAGS)
@pytest.mark.parametrize("backend", ["atom", "vllm"])
def test_the_fifo_atom_rollout_worker_refuses_r3_before_the_engine(
    monkeypatch, flag, backend
):
    """The worker drives the FIFO AtomEngine whatever ``generation_backend``
    says, so it refuses R3 on any backend."""
    built = []
    monkeypatch.setattr(
        "atomrl.workers.rollout_worker.AtomEngine",
        lambda **kwargs: built.append(kwargs) or SimpleNamespace(init=lambda: None),
    )
    worker = AtomRolloutWorker(
        0,
        1,
        {
            "policy": {"generation_backend": backend},
            "moe": {"r3": {flag: True}},
        },
    )
    with pytest.raises(RuntimeError, match="ray_http"):
        worker.init_model()
    assert built == []


@pytest.mark.parametrize("rollout_kind", ["fifo", "engine", "hf"])
def test_an_atom_rollout_that_is_not_the_ray_one_is_refused(rollout_kind):
    with pytest.raises(RuntimeError, match="ray_http"):
        assert_r3_rollout_returns_routes(
            generation_backend="atom", rollout_kind=rollout_kind
        )


@pytest.mark.parametrize(
    "backend, rollout_kind",
    [("atom", "ray_http"), ("vllm", "fifo"), ("vllm", "engine"), ("vllm", "ray_http")],
)
def test_the_ray_atom_rollout_or_a_vllm_rollout_passes(backend, rollout_kind):
    assert_r3_rollout_returns_routes(
        generation_backend=backend, rollout_kind=rollout_kind
    )


def _ray_atom_r3_config(flag: str, *, controller: bool, transport: str) -> AtomRLConfig:
    cfg = _r3_atom_config(flag)
    cfg.policy.generation.atom_cfg.transport = transport
    cfg.controller.ray.enabled = controller
    return cfg


@pytest.mark.parametrize("flag", R3_FLAGS)
@pytest.mark.parametrize(
    "controller, transport",
    [
        (False, "ray_http"),  # the transport is read only on the Ray controller
        (False, "fifo"),
        (True, "fifo"),
        (True, "Ray_HTTP"),  # the trainer compares exactly
        (True, "ray_http "),
    ],
)
def test_the_trainer_refuses_r3_on_an_atom_rollout_that_is_not_the_ray_one(
    monkeypatch, flag, controller, transport
):
    monkeypatch.delenv("ATOMRL_USE_RAY_CONTROLLER", raising=False)
    cfg = _ray_atom_r3_config(flag, controller=controller, transport=transport)
    with pytest.raises(RuntimeError, match="ray_http"):
        RLTrainer(cfg)


@pytest.mark.parametrize("flag", R3_FLAGS)
def test_the_trainer_admits_r3_on_a_ray_atom_rollout(monkeypatch, flag):
    monkeypatch.delenv("ATOMRL_USE_RAY_CONTROLLER", raising=False)
    cfg = _ray_atom_r3_config(flag, controller=True, transport="ray_http")
    trainer = RLTrainer(cfg)
    assert trainer._r3_requested
    assert trainer._rollout_kind == "ray_http"


def test_score_centering_is_still_validated_when_r3_is_off():
    """``__post_init__`` must not return early on the R3-off path: main's
    score-centering validation runs on every config."""
    cfg = AtomRLConfig()
    cfg.algorithm.score_centering.enabled = True
    assert not (cfg.moe.r3.enabled or cfg.moe.r3.rollout_replay)
    with pytest.raises(ValueError, match="score_centering.enabled=true"):
        cfg.__post_init__()


class _ReplicasBuilt(Exception):
    pass


@pytest.mark.parametrize("flag", R3_FLAGS)
def test_atom_engine_extras_cannot_turn_capture_off(monkeypatch, flag):
    """``atom_cfg.engine_kwargs`` is merged first and the R3 flag after it, so a
    stale ``enable_return_routed_experts: false`` there cannot switch off the
    routes the job asked for."""
    import atomrl.engine.inference.atom_ray_server as ray_server

    seen = {}

    def replicas(wg, model_name, engine_kwargs, **kwargs):
        seen.update(engine_kwargs)
        raise _ReplicasBuilt

    monkeypatch.setattr(ray_server, "ATOMReplicaManager", replicas)
    monkeypatch.delenv("ATOMRL_USE_RAY_CONTROLLER", raising=False)
    cfg = _ray_atom_r3_config(flag, controller=True, transport="ray_http")
    cfg.policy.generation.atom_cfg.engine_kwargs = {
        "enable_return_routed_experts": False
    }
    trainer = RLTrainer(cfg)
    trainer._actor_wg = object()
    with pytest.raises(_ReplicasBuilt):
        trainer._setup_ray_atom_rollout(
            "m", cfg.policy.generation.vllm_cfg, cfg.policy.generation.atom_cfg
        )
    assert seen["enable_return_routed_experts"] is True
