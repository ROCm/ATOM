# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""An actor class from another package declares what it serves, and a generic
weight-sync backend what it supports; setup refuses, before a model loads, any
option or combination they do not declare."""

from __future__ import annotations

import re

import pytest
from atomrl.core.config import AtomRLConfig
from atomrl.trainer.option_paths import TrainerPath, check_setup

JAX_LIKE = frozenset(
    {
        "loss:grpo",
        "loss:dapo",
        "ref_in_actor",
        "weight_sync:shared_folder",
        "weight_sync:generic",
    }
)

SEPARATED_VLLM = """
controller:
  ray:
    enabled: true
    ref_in_actor: true
    actor: {num_workers: 1, gpus_per_worker: 4, resources: {jax_trainer: 4},
            runtime_env: {env_vars: {XLA_PYTHON_CLIENT_MEM_FRACTION: "0.9"}}}
    rollout: {num_workers: 4}
assembly:
  role_impl_keys: {actor: actor.jax_titan}
  role_options:
    actor:
      maxtext_model: qwen3-8b
      maxtext_overrides: {scan_layers: true, remat_policy: full}
policy:
  generation_backend: vllm
  generation: {vllm_cfg: {transport: ray_http}}
algorithm:
  name: grpo
  grpo: {kl_coeff: 0.01}
weight_sync:
  backend: {backend}
  options: {device_index: 0, library: /opt/rocm/lib/librccl.so}
"""


def _config(tmp_path, backend: str = "shared_folder", **edits) -> AtomRLConfig:
    """The run above; ``edits`` are set after loading, past the schema's own
    cross-checks, so that only check_setup judges them."""
    path = tmp_path / "run.yaml"
    path.write_text(SEPARATED_VLLM.replace("{backend}", backend))
    cfg = AtomRLConfig.from_yaml(path)
    for key, value in edits.items():
        *parents, field = key.split(".")
        target = cfg
        for part in parents:
            target = getattr(target, part)
        setattr(target, field, value)
    return cfg


def _path(capabilities=JAX_LIKE, rollout="ray_http") -> TrainerPath:
    return TrainerPath(
        "rl", rollout=rollout, actor_capabilities=capabilities, actor="JaxLike"
    )


def test_the_schema_takes_the_new_sections(tmp_path) -> None:
    cfg = _config(tmp_path)
    actor = cfg.controller.ray.actor
    assert (actor.gpus_per_worker, actor.resources) == (4.0, {"jax_trainer": 4})
    assert actor.runtime_env == {"env_vars": {"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.9"}}
    assert cfg.assembly.role_options["actor"]["maxtext_overrides"] == {
        "scan_layers": True,
        "remat_policy": "full",
    }
    assert cfg.weight_sync.options == {
        "device_index": 0,
        "library": "/opt/rocm/lib/librccl.so",
    }


@pytest.mark.parametrize("backend", ["shared_folder", "auto", "vllm_nccl"])
def test_an_actor_that_declares_what_the_run_needs_passes(tmp_path, backend) -> None:
    check_setup(_config(tmp_path, backend), _path())


@pytest.mark.parametrize(
    ("edits", "named"),
    [
        ({"algorithm.name": "ppo", "algorithm.ppo.kl_coeff": 0.01}, "'loss:ppo'"),
        ({"algorithm.score_centering.enabled": True}, "'score_centering'"),
        ({"quantization.training.fp8": "hybrid"}, "'fp8_training'"),
        ({"moe.r3.rollout_replay": True}, "'r3'"),
        ({"controller.ray.fuse_actor_ref": True}, "'fuse_actor_ref'"),
    ],
)
def test_an_option_the_actor_does_not_declare_is_refused(
    tmp_path, edits, named
) -> None:
    cfg = _config(tmp_path, **edits)
    with pytest.raises(ValueError, match=f"JaxLike does not serve this run.*{named}"):
        check_setup(cfg, _path())


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("algorithm.force_on_policy_ratio", True),
        ("policy.lr_warmup_init", 3e-8),
        ("policy.training.megatron_cfg.freeze_moe_router", True),
    ],
)
def test_a_megatron_native_option_is_keyed_on_the_actors_capability(
    tmp_path, option, value
) -> None:
    """The built-in actor honours these under megatron_native only; another
    actor class honours each that it declares."""
    cfg = _config(tmp_path, **{option: value})
    with pytest.raises(ValueError, match=f"{option} needs .* or an actor class"):
        check_setup(cfg, _path())
    capability = option.rsplit(".", 1)[1]
    check_setup(cfg, _path(JAX_LIKE | {capability}))


def test_holding_the_reference_is_a_declared_capability(tmp_path) -> None:
    cfg = _config(tmp_path)
    with pytest.raises(ValueError, match="controller.ray.ref_in_actor needs"):
        check_setup(cfg, _path(JAX_LIKE - {"ref_in_actor"}))
    cfg.algorithm.grpo.kl_coeff = 0.0
    check_setup(cfg, _path(JAX_LIKE - {"ref_in_actor"}))


@pytest.mark.parametrize(
    ("backend", "senders"),
    [
        ("auto", "['weight_sync:ipc', 'weight_sync:shared_folder']"),
        ("rdma", "['weight_sync:rdma']"),
        ("vllm_nccl", "['weight_sync:generic']"),
    ],
)
def test_the_weight_sync_needs_the_actors_sender(tmp_path, backend, senders) -> None:
    cfg = _config(tmp_path, backend)
    with pytest.raises(ValueError, match=re.escape(f"needs one of {senders}")):
        check_setup(cfg, _path(frozenset({"loss:grpo", "ref_in_actor"})))


def test_another_actor_runs_only_on_rl_trainers_ray_path(tmp_path) -> None:
    cfg = _config(tmp_path)
    with pytest.raises(ValueError, match="assembly.role_impl_keys.actor needs"):
        check_setup(cfg, TrainerPath("rl", rollout="hf", actor_capabilities=JAX_LIKE))


@pytest.mark.parametrize(
    ("edits", "named"),
    [
        ({"policy.generation_backend": "atom"}, "a rollout engine it receives on"),
        ({"controller.ray.rollout.num_workers": 0}, "the colocated placement"),
        ({"controller.ray.fully_async.partial_rollout": True}, "a paused engine"),
        (
            {"policy.generation.vllm_cfg.quantization": "fp8_per_block"},
            "an FP8 rollout",
        ),
    ],
)
def test_a_generic_backend_refuses_what_it_does_not_support(
    tmp_path, edits, named
) -> None:
    cfg = _config(tmp_path, "vllm_nccl", **edits)
    with pytest.raises(ValueError, match=f"'vllm_nccl' cannot serve this run.*{named}"):
        check_setup(cfg, _path())


def test_a_generic_backend_needs_an_actor_with_its_sender(tmp_path) -> None:
    cfg = _config(tmp_path, "vllm_nccl")
    cfg.assembly.role_impl_keys = {}
    with pytest.raises(ValueError, match="the built-in torch actor is not"):
        check_setup(cfg, TrainerPath("rl", rollout="ray_http"))


def test_a_generic_backend_runs_only_in_rl_trainers_ray_rollout(tmp_path) -> None:
    cfg = _config(tmp_path, "vllm_nccl")
    cfg.assembly.role_impl_keys = {}
    with pytest.raises(ValueError, match="transport=ray_http"):
        check_setup(cfg, TrainerPath("async"))


def test_an_unknown_backend_is_refused_by_name(tmp_path) -> None:
    with pytest.raises(KeyError, match="Unknown weight_sync 'carrier_pigeon'"):
        check_setup(_config(tmp_path, "carrier_pigeon"), _path())
