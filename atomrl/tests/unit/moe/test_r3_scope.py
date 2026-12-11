# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which rollout backends, transports and replay modes an enabled R3 job may use."""

from types import SimpleNamespace

import pytest
from atomrl.core.config import AtomRLConfig
from atomrl.moe.r3_scope import assert_supported_r3, atom_transport_from_config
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


def _r3_atom_config() -> AtomRLConfig:
    cfg = AtomRLConfig()
    cfg.policy.generation_backend = "atom"
    cfg.moe.r3.enabled = True
    return cfg


def test_config_admits_r3_with_a_ray_atom_rollout():
    cfg = _r3_atom_config()
    cfg.policy.generation.atom_cfg.transport = "ray_http"
    cfg.__post_init__()


def test_config_refuses_r3_with_a_fifo_atom_rollout():
    cfg = _r3_atom_config()
    assert cfg.policy.generation.atom_cfg.transport == "fifo"
    with pytest.raises(RuntimeError, match="ray_http"):
        cfg.__post_init__()


def test_atom_transport_is_read_from_a_dict_config():
    ray = {"policy": {"generation": {"atom_cfg": {"transport": "ray_http"}}}}
    assert atom_transport_from_config(ray) == "ray_http"
    assert atom_transport_from_config({"policy": {}}) == "fifo"


def test_the_fifo_atom_rollout_worker_refuses_r3(monkeypatch):
    monkeypatch.setattr(
        "atomrl.workers.rollout_worker.AtomEngine",
        lambda **kwargs: SimpleNamespace(init=lambda: None),
    )
    worker = AtomRolloutWorker(
        0,
        1,
        {
            "policy": {"generation_backend": "atom"},
            "moe": {"r3": {"enabled": True}},
        },
    )
    with pytest.raises(RuntimeError, match="ray_http"):
        worker.init_model()
